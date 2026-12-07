# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch unchanged Q2 SFA batches before reconciling CPU acceptance counts.

Only device metadata is advanced early. All request/bookkeeping mutations still
run through the original runner, with real counts, after successful submission.
"""

from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON, triton
from vllm.v1.utils import record_function_or_nullcontext

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_graph_layout import cp_sequence_lengths, cp_slice
from vllm_ascend.attention.sfa_v1 import _decode_window_save_window_size
from vllm_ascend.attention.utils import staged_sfa_metadata_sparse_route
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.ops.triton.spec_decode.async_mtp import prepare_async_mtp_kernel, prepare_async_mtp_tokens_kernel
from vllm_ascend.utils import StagedSFARouteReason, enable_dsa_cp_decoder, lmhead_tp_enable, sfa_full_graph_enabled
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


@dataclass
class _Snapshot:
    ids: tuple
    requests: tuple
    bases: np.ndarray
    metadata: dict
    common: Any
    shape: tuple
    key: Any
    frontiers: tuple
    boundary: tuple
    window: int
    boundary_values: tuple
    target_name: str


def _shape(kwargs):
    return tuple(
        kwargs.get(k)
        for k in ("num_tokens", "num_tokens_padded", "num_reqs", "num_reqs_padded", "max_query_len", "full_graph")
    )


def _boundary(bases, frontiers, window, preload=None, ids=()):
    if window <= 0:
        return tuple(frontiers)
    if preload:
        return tuple(preload[r] if r in preload else min((int(c) + 1) // window * window, f)
                     for r, c, f in zip(ids, bases, frontiers))
    return tuple(min((int(c) + 1) // window * window, f) for c, f in zip(bases, frontiers))


class AsyncSFAModelRunner(NPUModelRunner):
    def __init__(self, *args, **kwargs):
        self._async_live_execute = False
        self._async_host_write = None
        self._async_query_layout = None
        self._async_padded_logits = None
        super().__init__(*args, **kwargs)
        if not (
            HAS_TRITON
            and sfa_full_graph_enabled(self.vllm_config)
            and self.use_async_scheduling
            and self._fixed_mtp_metadata is not None
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.use_cp
        ):
            raise ValueError("SFA async MTP preparation requires full SFA graphs, async MTP=1, PP=PCP=1 and a supported KV layout")
        self._async_bases = torch.empty(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._async_snapshot = self._async_pending = self._async_built = None
        self._async_validated_route = None
        self._async_counts = None
        self._async_epoch, self._async_counts_epoch = 0, -1
        self.async_mtp_replays = 0
        logger.info("[SFA async MTP] enabled: source=%s", __file__)

    @torch.inference_mode()
    def capture_model(self, *args, **kwargs):
        self._async_snapshot = self._async_query_layout = None
        result = super().capture_model(*args, **kwargs)
        # Compile each metadata specialization outside capture and before serving,
        # using private outputs. Never pay first-use compilation in a live batch.
        groups = self.input_batch.block_table.block_tables
        if len(groups) == 2 and self._sfa_full_graph is not None:
            tables = [group.block_table.gpu for group in groups]
            counts = torch.ones(self.max_num_reqs, dtype=torch.int64, device=self.device)
            dcp = getattr(self, "dsa_decoder_dcp", False)
            origins = self._async_bases.new_zeros(self.max_num_reqs) if dcp else None
            for key in self._sfa_full_graph.entries:
                n, capacity = key.request_capacity, key.token_capacity
                self._async_bases.zero_()
                positions = self.positions.gpu.new_empty(capacity)
                lengths = [self.seq_lens.gpu.new_empty(n + extra) for extra in (0, 1)]
                slots = [group.slot_mapping.gpu.new_empty(capacity) for group in groups]
                layout = {}
                if dcp:
                    layout.update(
                        live_origins=origins, seq_local=lengths[1].new_empty(n + 1),
                        local_capacity=n + 1, DCP_WORLD=self.dcp_size, DCP_RANK=self.dcp_rank,
                    )
                if getattr(self, "_sfa_preload", False) and not dcp:
                    tp = get_tp_group()
                    width = triton.cdiv(capacity, tp.world_size) if enable_dsa_cp_decoder() else 0
                    layout.update(
                        sparse_shifts=torch.zeros_like(lengths[1]), sparse_lengths=torch.empty_like(lengths[1]),
                        SPARSE_CP_WIDTH=width, SPARSE_CP_START=tp.rank_in_group * width,
                    )
                if getattr(self.ascend_config, "indexer_c8_shared_block_factor", 1) == 2:
                    layout.update(
                        slots_c8=slots[1].new_empty(capacity, dtype=torch.long), MIXED_C8=True,
                        table_c8=tables[1], stride_c8=tables[1].stride(0),
                    )
                prepare_async_mtp_kernel[(triton.cdiv(max(capacity // 2, n + 1), 32),)](
                    self._async_bases,
                    counts,
                    positions,
                    *lengths,
                    *tables,
                    *slots,
                    n,
                    capacity,
                    n,
                    n + 1,
                    tables[0].stride(0),
                    tables[1].stride(0),
                    groups[0].block_size,
                    groups[1].block_size,
                    BLOCK=32,
                    **layout,
                )
            # Private token buffers: compile both supported proposal dtypes.
            tokens = self.input_ids.gpu.new_zeros(2 * self.max_num_reqs)
            for dtype in (torch.int32, torch.int64):
                draft = torch.zeros(self.max_num_reqs, dtype=dtype, device=self.device)
                prepare_async_mtp_tokens_kernel[(triton.cdiv(self.max_num_reqs, 32),)](
                    tokens[:self.max_num_reqs].clone(), draft, tokens, tokens.new_empty(self.max_num_reqs),
                    self.max_num_reqs, BLOCK=32,
                )
            self.drafter.warmup_next_mtp_tokens()
            torch.npu.current_stream().synchronize()
        return result

    def execute_model(self, *args, **kwargs):
        self._async_live_execute = True
        try:
            return super().execute_model(*args, **kwargs)
        except BaseException:
            self._async_snapshot = self._async_pending = self._async_query_layout = None
            raise
        finally:
            self._async_live_execute = False
            single = getattr(self, "_sfa_single_agreement", None)
            if single is not None:
                single.discard()

    @contextmanager
    def synchronize_input_prep(self):
        if not self._async_live_execute:
            with super().synchronize_input_prep():
                yield
            return
        self._async_host_write = False
        try:
            yield
        finally:
            try:
                if self._async_host_write and self.prepare_inputs_event is not None:
                    self.prepare_inputs_event.record()
            finally:
                self._async_host_write = None

    def _ensure_host_staging_ready(self):
        # Lazy fence: read-only eligibility and device-only preparation need no
        # host-source protection. Every ordinary writer enters through here.
        if self._async_host_write is False:
            if self.prepare_inputs_event is not None:
                with record_function_or_nullcontext("decode_wait::input_staging"):
                    self.prepare_inputs_event.synchronize()
            self._async_host_write = True

    def _dummy_run(self, *args, **kwargs):
        live, self._async_live_execute = self._async_live_execute, False
        self._sfa_dp_idle = bool(
            kwargs.get("uniform_decode", False)
            and kwargs.get("cudagraph_runtime_mode") is None
            and getattr(self, "dp_size", 1) > 1
        )
        self._async_snapshot = self._async_query_layout = None
        try:
            with ExitStack() as input_prep:
                input_prep.enter_context(super().synchronize_input_prep())
                return super()._dummy_run(*args, _input_prep=input_prep, **kwargs)
        finally:
            self._async_live_execute = live
            self._async_snapshot = self._async_query_layout = None
            self._sfa_dp_idle = False
            single = getattr(self, "_sfa_single_agreement", None)
            if single is not None:
                single.discard()

    def _prepare_single_agreement(self, idle):
        if idle:
            return super()._prepare_single_agreement(True)
        single, snapshot = self._sfa_single_agreement, self._async_snapshot
        if (
            self._async_pending is None
            or snapshot is None
            or single.previous is None
            or single.previous[0] != snapshot.key
            or not single.can_prepare(self, False)
        ):
            return None
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        prepare = getattr(get_kv_transfer_group(), "prepare_warm_sparse_graph_step", None)
        if prepare is None:
            return None
        step = prepare(
            self._async_pending.kv_connector_metadata, self._staged_sfa_layer_names, snapshot.ids, snapshot.frontiers
        )
        if step is None:
            return None
        prepared = None
        try:
            if not self._sfa_full_graph.sources_match(snapshot.key.request_capacity, snapshot.ids, step.sources):
                return None
            fields = ("num_tokens", "num_tokens_padded", "num_reqs", "num_reqs_padded", "max_query_len", "full_graph")
            result = self._build_attention_metadata(**dict(zip(fields, snapshot.shape)))
            prepared = single.prepare(self, result[0], step, snapshot.frontiers, idle=False)
            if prepared is None:
                raise RuntimeError("Warm SFA preparation changed after its eligibility check")
            prepared.metadata = result
            return prepared
        finally:
            if prepared is None:
                step.close()

    def _pad_query_start_loc_for_fia(
        self, num_tokens_padded, num_reqs_padded, num_reqs,
        cudagraph_runtime_mode=None, batch_desc_num_reqs=None, full_graph=False,
    ):
        args = (num_tokens_padded, num_reqs_padded, num_reqs, cudagraph_runtime_mode, batch_desc_num_reqs, full_graph)
        signature = (args, self.compilation_config.cudagraph_mode)
        cached = self._async_query_layout
        if self._async_pending is not None and cached is not None and cached[0] == signature:
            # The caller's SP adjustment can still write the host dummy row.
            if num_tokens_padded == 2 * num_reqs and cached[1] > num_reqs_padded:
                self._ensure_host_staging_ready()
            return cached[1]
        self._ensure_host_staging_ready()
        self._async_query_layout = None
        result = super()._pad_query_start_loc_for_fia(*args)
        self._async_query_layout = signature, result
        return result

    def _copy_valid_sampled_token_count(self, next_token_ids, valid_sampled_tokens_count):
        self._async_counts_epoch = -1
        super()._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)
        if self.valid_sampled_token_count_event is not None:
            self._async_counts = valid_sampled_tokens_count
            self._async_counts_epoch = self._async_epoch

    def _eligible(self, scheduled):
        s, batch = self._async_snapshot, self.input_batch
        if (
            s is None
            or self._async_counts_epoch != self._async_epoch
            or self._async_counts is None
            or self._async_counts.dtype != torch.int64
            or tuple(self._async_counts.shape) != (len(s.ids),)
            or scheduled.scheduled_new_reqs
            or scheduled.finished_req_ids
            or scheduled.scheduled_cached_reqs.resumed_req_ids
            or scheduled.new_block_ids_to_zero
            or scheduled.scheduled_encoder_inputs
            or scheduled.free_encoder_mm_hashes
            or self.num_discarded_requests
            or self.use_cp
            or self.uses_mrope
            or self.uses_xdrope_dim > 0
            or self.calculate_kv_scales
            or self.need_accepted_tokens
            or self.lora_config
            # Ascend enables this flag globally; zero shared-prefix blocks
            # cannot use cascade attention or need reconciled CPU positions.
            or (self.cascade_attn_enabled and any(scheduled.num_common_prefix_blocks))
            or self.enable_prompt_embeds
            or self.input_batch.req_prompt_embeds
            or self.is_multimodal_model
            or self.model_config.is_hybrid
            or self.model_config.enable_return_routed_experts
            or self.debugger is not None
            or self.num_prompt_logprobs
            or self.dynamic_eplb
            or not batch.sampling_metadata.no_penalties
            or batch.sampling_metadata.bad_words_token_ids
            or s.metadata[s.target_name].decode_remap_boundary_buffer._values != s.boundary_values
        ):
            return False
        ids = tuple(batch.req_ids)
        sampled, draft = batch.prev_sampled_token_ids, self._draft_token_ids
        if (
            ids != s.ids
            or set(scheduled.num_scheduled_tokens) != set(ids)
            or any(scheduled.num_scheduled_tokens[r] != 2 for r in ids)
            or any(self.requests[r] is not old for r, old in zip(ids, s.requests))
            or batch.prev_req_id_to_index != batch.req_id_to_index
            or any(len(scheduled.scheduled_spec_decode_tokens.get(r, ())) != 1 for r in ids)
            or any(self.requests[r].prev_num_draft_len != 1 for r in ids)
            or any(
                getattr(getattr(request, "sampling_params", None), field, None)
                for request in s.requests
                for field in ("structured_outputs", "logits_processors", "min_tokens")
            )
            or not isinstance(draft, torch.Tensor)
            or tuple(draft.shape) != (len(ids), 1)
            or not isinstance(sampled, torch.Tensor)
            or tuple(sampled.shape) != (len(ids), 1)
            or sampled.stride(0) != 1 or draft.stride(0) != 1
            or sampled.dtype != self.input_ids.gpu.dtype or sampled.dtype != torch.int32
            or draft.dtype not in (torch.int32, torch.int64)
            or sampled.device != draft.device or sampled.device != self.input_ids.gpu.device
        ):
            return False
        cached = scheduled.scheduled_cached_reqs
        if set(cached.req_ids) != set(ids) or any(blocks and any(blocks) for blocks in cached.new_block_ids):
            return False
        optimistic = dict(zip(cached.req_ids, cached.num_computed_tokens))
        if any(
            optimistic[r] != int(c) + 2 or int(c) < int(batch.num_prompt_tokens[i])
            for i, (r, c) in enumerate(zip(ids, s.bases))
        ):
            return False
        if getattr(self, "_log_sfa_misses", False) and np.any(s.bases < self.dsa_index_topk):
            # The logging denominator needs exact positions below the causal top-k cap.
            return False
        high = s.bases + 2
        if np.any(high + 2 > self.max_model_len):
            return False
        dcp = getattr(s.metadata[s.target_name], "sfa_dcp", None)
        if dcp is not None:
            origins = self._dsa_dcp_live_origins[:len(ids)]
            compact = scheduled.dsa_dcp_compact_req_ids
            if compact is None or any((req in compact) != bool(origin) for req, origin in zip(ids, origins)):
                return False
        preload = getattr(scheduled, "dsa_preload_boundaries", None)
        if preload != getattr(s.common, "sfa_preload_boundaries", None):
            return False
        shifts = None
        if preload and dcp is None and any(v < 0 for v in preload.values()):
            shifts = np.asarray([max(0, ~preload.get(req, 0) >> 15) for req in ids])
        for index, group in enumerate(batch.block_table.block_tables):
            last = high + 1
            if index == 0 and shifts is not None:
                last = last + shifts
            last_column = last // group.block_size
            if dcp is not None and index == 0:
                # Check the full possible stripe extent identically on all TP ranks.
                last_column = last_column // dcp.layout.world_size + origins // group.block_size
            if (
                group._block_table_dirty
                or not group.kernel_sizes
                or group.block_size != group.kernel_sizes[0]
                or np.any(last_column >= group.num_blocks_per_row[:len(ids)])
            ):
                return False
        route = staged_sfa_metadata_sparse_route(scheduled.kv_connector_metadata, ids)
        reason, frontiers, cold = route
        if (
            # Full graphs also support resident rows (zero remap frontier),
            # including batches mixing resident and retrieved prefixes.
            reason not in (
                StagedSFARouteReason.ELIGIBLE,
                StagedSFARouteReason.DENSE_PREFIX_HIT,
                StagedSFARouteReason.MIXED_CONNECTOR_LOAD,
            )
            or cold
            or frontiers != s.frontiers
            or any(getattr(r, "is_decode_window_save", False) for r in scheduled.kv_connector_metadata.requests)
        ):
            return False
        # Without window saving the remap boundary is independent of acceptance.
        if s.window == 0:
            unchanged = frontiers == s.boundary
        else:
            # Both possible acceptance counts must leave the existing boundary exact.
            unchanged = (
                _boundary(s.bases + 1, frontiers, s.window, preload, ids) == s.boundary
                and _boundary(high, frontiers, s.window, preload, ids) == s.boundary
            )
        if unchanged:
            self._async_validated_route = route
        return unchanged

    def _update_states(self, scheduler_output):
        self._async_pending = scheduler_output if self._eligible(scheduler_output) else None
        if self._async_pending is None:
            self._ensure_host_staging_ready()
            self._async_snapshot = None
            super()._update_states(scheduler_output)

    def _staged_sfa_local_route(self, **kwargs):
        pending, snapshot = self._async_pending, self._async_snapshot
        if pending is not None and kwargs["request_ids"] is not None and tuple(kwargs["request_ids"]) == snapshot.ids:
            # _eligible validated this step; no CPU request mutation has run.
            kwargs["_validated_sparse_route"] = (
                pending.kv_connector_metadata,
                self._async_validated_route,
            )
        return super()._staged_sfa_local_route(**kwargs)

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        if self._async_pending is None:
            self._ensure_host_staging_ready()
            self._async_query_layout = None
            return super()._prepare_inputs(scheduler_output, num_scheduled_tokens)
        n = self.input_batch.num_reqs
        self.attn_state, self.with_prefill = AscendAttentionState.SpecDecoding, False
        # _eligible has already validated request order, tensor layout and Q2 scheduling.
        draft_ids = self.input_ids.gpu.new_empty(n)
        prepare_async_mtp_tokens_kernel[(triton.cdiv(n, 32),)](
            self.input_batch.prev_sampled_token_ids, self._draft_token_ids,
            self.input_ids.gpu, draft_ids, n, BLOCK=32,
        )
        spec = self._fixed_spec_decode_metadata(n, self._fixed_decode_cu_num_tokens.dtype, draft_ids)
        self.logits_indices = spec.logits_indices
        logits_indices = spec.logits_indices
        if lmhead_tp_enable():
            key = (n, logits_indices.dtype, logits_indices.device, self.max_num_reqs * self.uniform_decode_query_len)
            cached = self._async_padded_logits
            if cached is None or cached[0] != key:
                cached = key, torch.nn.functional.pad(logits_indices, (0, key[3] - 2 * n))
                self._async_padded_logits = cached
            logits_indices = cached[1]
        return logits_indices, spec, 2 * n

    def _reconcile(self):
        scheduled, self._async_pending = self._async_pending, None
        super()._update_states(scheduled)
        n = self.input_batch.num_reqs
        self.seq_lens.np[:n] = self.input_batch.num_computed_tokens_cpu[:n] + 2
        self.seq_lens.np[n:].fill(0)
        return scheduled

    def _apply_staged_sfa_route(self, route):
        key = super()._apply_staged_sfa_route(route)
        if self._async_pending is not None and key != self._async_snapshot.key:
            self._cancel_single_preparation()
        return key

    def _cancel_single_preparation(self):
        """Rebuild from accepted CPU counts, never advance the async kernel twice."""
        if self._async_pending is not None:
            self._ensure_host_staging_ready()
            scheduled = self._reconcile()
            self._async_snapshot = None
            self._prepare_inputs(scheduled, np.full(self.input_batch.num_reqs, 2, dtype=np.int32))

    def _build_attention_metadata(self, *args, **kwargs):
        single = getattr(self, "_sfa_single_agreement", None)
        if single is not None and single.prepared is not None and single.prepared.metadata is not None:
            # A peer can need the second vote without changing our graph key.
            # Reusing this result is essential: the async kernel advances bases.
            return single.prepared.metadata
        s = self._async_snapshot
        if self._async_pending is None:
            result = super()._build_attention_metadata(*args, **kwargs)
        else:
            if args or _shape(kwargs) != s.shape:
                raise RuntimeError("Async SFA metadata layout changed after route validation")
            target = s.metadata[s.target_name]
            item = copy(target)
            metadata = {name: item if value is target else value for name, value in s.metadata.items()}
            common = copy(s.common)
            # Eligibility excludes current cold resumes. The prior step's
            # restored-frontier proof must not follow advancing MTP positions.
            common.cold_compact_resumes = ()
            n, capacity = len(s.ids), s.key.token_capacity
            groups = self.input_batch.block_table.block_tables
            dcp = getattr(item, "sfa_dcp", None)
            local_capacity = 0
            layout = {}
            if getattr(item, "preload_key_lens", None) is not None:
                cp = item.dsa_cp_context
                layout.update(sparse_shifts=item.preload_shifts, sparse_lengths=item.preload_key_lens,
                              SPARSE_CP_START=cp.local_start if cp is not None else 0,
                              SPARSE_CP_WIDTH=cp.local_end_with_pad - cp.local_start if cp is not None else 0)
            if getattr(item, "indexer_c8_slot_mapping", None) is not None:
                layout.update(
                    slots_c8=item.indexer_c8_slot_mapping, MIXED_C8=True,
                    table_c8=item.indexer_c8_block_table, stride_c8=item.indexer_c8_block_table.stride(0),
                )
            if dcp is not None:
                local_capacity = dcp.local_seq_lens.numel()
                layout.update(
                    live_origins=dcp.layout.live_origins, seq_local=dcp.local_seq_lens,
                    local_capacity=local_capacity, DCP_WORLD=dcp.layout.world_size, DCP_RANK=dcp.layout.rank,
                )
            rows = max(capacity // 2, item.seq_lens.numel(), local_capacity)
            prepare_async_mtp_kernel[(triton.cdiv(rows, 32),)](
                self._async_bases,
                self._async_counts,
                self.positions.gpu,
                common.seq_lens,
                item.seq_lens,
                item.block_table,
                item.indexer_block_table,
                item.slot_mapping,
                item.indexer_slot_mapping,
                n,
                capacity,
                common.seq_lens.numel(),
                item.seq_lens.numel(),
                item.block_table.stride(0),
                item.indexer_block_table.stride(0),
                groups[0].block_size,
                groups[1].block_size,
                BLOCK=32,
                **layout,
            )
            common.seq_lens_cpu = common.num_computed_tokens_cpu = None
            item.seq_lens_cpu = None
            # The boundary is proven unchanged, so no host read/upload is needed.
            item.decode_remap_boundary_ready = True
            item.cos, item.sin = get_cos_and_sin_mla(self.positions.gpu[:capacity].long(), True)
            if item.dsa_cp_context is not None:
                cp = item.dsa_cp_context
                width = cp.local_end_with_pad - cp.local_start
                cp_sequence_lengths(
                    item.cum_query_lens,
                    item.seq_lens,
                    cp.local_start,
                    width,
                    cp.actual_seq_lengths_query,
                    cp.actual_seq_lengths_key,
                )
                cp.slot_mapping_cp.copy_(
                    cp_slice(item.slot_mapping, cp.local_start // width, cp.num_tokens_pad // width, -1)
                )
            result = metadata, common
        self._async_built = (result, _shape(kwargs))
        return result

    def _model_forward(self, *args, **kwargs):
        deferred = self._async_pending is not None
        try:
            output = super()._model_forward(*args, **kwargs)
            if self._async_pending is not None:
                s = self._async_snapshot
                self._reconcile()
                metadata, common = self._async_built[0]
                item = metadata[s.target_name]
                # No CPU view below is a DMA source on this device-only path.
                cpu_lengths = s.metadata[s.target_name].seq_lens_cpu
                cpu_lengths[: len(s.ids)].copy_(self.seq_lens.cpu[: len(s.ids)])
                cpu_lengths[len(s.ids) :].zero_()
                item.seq_lens_cpu = cpu_lengths
                common.seq_lens_cpu = self.seq_lens.cpu[: common.num_reqs]
                common.num_computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu_tensor[: common.num_reqs]
                common.max_seq_len = int(self.seq_lens.np[: len(s.ids)].max())
                self.async_mtp_replays += 1
                if self.async_mtp_replays == 1:
                    logger.info(
                        "[SFA async MTP] first launch-before-reconcile batch: requests=%d connector_route=%s",
                        len(s.ids), self._async_validated_route[0],
                    )
            self._remember(seed=not deferred)
            return output
        except BaseException:
            self._async_snapshot = self._async_pending = None
            raise

    def _remember(self, *, seed=True):
        self._async_epoch += 1
        context = get_forward_context()
        self._async_snapshot = None
        if context.staged_sfa_graph_dummy_run or self._async_built is None or context.staged_sfa_graph_key is None:
            return
        (metadata, common), shape = self._async_built
        ids = tuple(self.input_batch.req_ids)
        names = self._staged_sfa_layer_names
        if not metadata or common is None or not ids or not names:
            return
        item = metadata.get(names[0])
        if item is None or any(metadata.get(name) is not item for name in names):
            return
        groups = self.input_batch.block_table.block_tables
        if (
            shape[0] != 2 * len(ids)
            or (item.dsa_cp_context is not None and not enable_dsa_cp_decoder())
            or len(groups) != 2
            or item.indexer_slot_mapping is None
            or item.decode_remap_boundary_buffer is None
            or common.indexer_slot_mapping is None
            or item.decode_remap_boundary_buffer._values is None
            or item.slot_mapping.data_ptr() != common.slot_mapping.data_ptr()
            or item.indexer_slot_mapping.data_ptr() != common.indexer_slot_mapping.data_ptr()
            or tuple(item.req_ids) != ids
        ):
            return
        bases = self.input_batch.num_computed_tokens_cpu[: len(ids)].copy()
        frontiers = tuple(context.staged_sfa_route.frontiers)
        window = _decode_window_save_window_size()
        if seed:
            # Same-stream read after this target, before sampling/count production.
            # Non-graph and unusable layouts do not copy state they cannot reuse.
            self._async_bases[: len(ids)].copy_(self.positions.gpu[: 2 * len(ids) : 2], non_blocking=True)
        self._async_snapshot = _Snapshot(
            ids,
            tuple(self.requests[r] for r in ids),
            bases,
            dict(metadata),
            copy(common),
            shape,
            context.staged_sfa_graph_key,
            frontiers,
            _boundary(bases, frontiers, window, getattr(common, "sfa_preload_boundaries", None), ids),
            window,
            item.decode_remap_boundary_buffer._values,
            names[0],
        )
