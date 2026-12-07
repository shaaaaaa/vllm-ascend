# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU ordering/gate contracts and an optional actual NPU metadata-kernel test."""

import ast
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sfa_test_support import AsyncMTPTokenKernel, HostTL, Pointer, definitions, extract, load_module
from test_sfa_row_layout_cache import builder as row_builder
from test_sfa_row_layout_cache import common as row_common
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[3]


def test_ring_signature_tracks_row_replacement_and_survives_tail_append():
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    ns = dict(np=np, torch=torch, get_pcp_group=lambda: group, get_dcp_group=lambda: group)
    definitions(ROOT.parent / "vllm/vllm/v1/utils.py", {"CpuGpuBuffer"}, ns)
    definitions(ROOT / "vllm_ascend/worker/block_table.py", {"BlockTable"}, ns)
    table = ns["BlockTable"](128, 2, 12, 16, False, torch.device("cpu"), [128])
    table.add_row([11, 12, 13], 0)
    table.add_row([21, 22, 23], 1)
    original = table.ring_scratch_signature(0, 3, "first")
    table.append_row([71, 99], 0)
    table.commit_block_table(2)
    assert table.ring_scratch_signature(0, 3, "first") is original
    table.swap_row(0, 1)
    assert table.ring_scratch_signature(0, 3, "second") == (21, 22, 23)
    table.move_row(0, 1)
    assert table.ring_scratch_signature(1, 3, "moved") == (21, 22, 23)
    table.add_row([11, 12], 0)
    with pytest.raises(RuntimeError, match="fragmented"):
        table.ring_scratch_signature(0, 3, "restarted")
    table.append_row([13], 0)
    assert table.ring_scratch_signature(0, 3, "restarted") == original
    table.block_table.np[0, 2] = 15
    table.commit_block_table(2, force=True)
    with pytest.raises(RuntimeError, match="fragmented"):
        table.ring_scratch_signature(0, 3, "restarted")
    table.clear()
    assert not table._ring_signatures and table.block_table.cpu.eq(0).all() and table.block_table.gpu.eq(0).all()


KERNEL = ROOT / "vllm_ascend/ops/triton/spec_decode/async_mtp.py"
RUNNER = ROOT / "vllm_ascend/worker/sfa_async_mtp.py"


class Kernel:
    def __init__(self, events):
        self.tl = HostTL()
        self.tl.static_range = range
        self.tl.minimum = lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b))
        self.tl.maximum = lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b))
        self.body = extract(KERNEL, "prepare_async_mtp_kernel", {"tl": self.tl})
        self.events = events

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.events.append("kernel")
            ptrs = [Pointer(t) for t in args[:9]]
            for name in ("slots_c8", "table_c8", "live_origins", "seq_local", "sparse_shifts", "sparse_lengths"):
                if name in kwargs:
                    kwargs[name] = Pointer(kwargs[name])
            self.tl.programs = grid[0]
            for pid in range(grid[0]):
                self.tl.pid = pid
                self.body(*ptrs, *args[9:], **kwargs)

        return launch


class Buffer:
    def __init__(self, size, dtype=torch.int32):
        self.cpu = torch.zeros(size, dtype=dtype)
        self.np = self.cpu.numpy()
        self.gpu = torch.zeros_like(self.cpu)


@pytest.fixture
def setup():
    events = []
    context = SimpleNamespace(staged_sfa_graph_dummy_run=False)
    source = ROOT.parent / "vllm/vllm/v1/worker/gpu_model_runner.py"
    getter = extract(source, "_get_valid_sampled_token_count", {"record_function_or_nullcontext": nullcontext})

    class Base:
        _get_valid_sampled_token_count = getter

        def _update_states(self, scheduled):
            counts = self._get_valid_sampled_token_count()
            events.append("state_update")
            for rid, optimistic in zip(
                scheduled.scheduled_cached_reqs.req_ids, scheduled.scheduled_cached_reqs.num_computed_tokens
            ):
                row = self.input_batch.req_id_to_index[rid]
                actual = optimistic - (2 - counts[row])
                self.input_batch.num_computed_tokens_cpu[row] = actual
                self.requests[rid].num_computed_tokens = actual

        def _prepare_inputs(self, scheduled, widths):
            events.append("normal_prepare")
            n = self.input_batch.num_reqs
            bases = self.input_batch.num_computed_tokens_cpu[:n]
            self.positions.gpu[: 2 * n] = torch.from_numpy(np.repeat(bases, 2) + np.tile([0, 1], n))
            self.seq_lens.np[:n] = bases + 2
            self.seq_lens.gpu[:n] = torch.from_numpy(bases + 2)
            return torch.arange(2 * n), object(), 2 * n

        def _prepare_fixed_mtp_input_ids(self, count):
            events.append("input_ids")

        def _fixed_spec_decode_metadata(self, *args):
            return SimpleNamespace(logits_indices=torch.arange(2 * self.input_batch.num_reqs))

        def _apply_staged_sfa_route(self, route):
            return route

        def _build_attention_metadata(self, **kwargs):
            events.append("normal_build")
            return self.normal_metadata

        def _model_forward(self):
            events.append("replay")
            self.submitted = tuple(
                t.clone()
                for t in (
                    self.positions.gpu,
                    self.seq_lens.gpu,
                    self.item.seq_lens,
                    self.item.slot_mapping,
                    self.item.indexer_slot_mapping,
                )
            )
            return "output"

        def _copy_valid_sampled_token_count(self, tokens, counts):
            self.valid_sampled_token_count_cpu = counts.clone()
            self.input_batch.prev_sampled_token_ids = tokens.view(-1, 1)

        def capture_model(self):
            events.append("capture")
            return "captured"

    def rope(positions, cache):
        events.append("rope")
        return positions.clone(), -positions.clone()

    ns = dict(
        __file__=str(RUNNER),
        np=np,
        logger=SimpleNamespace(info=lambda *args: None),
        torch=torch,
        copy=copy,
        contextmanager=contextmanager,
        ExitStack=ExitStack,
        record_function_or_nullcontext=nullcontext,
        dataclass=dataclass,
        Any=Any,
        NPUModelRunner=Base,
        get_forward_context=lambda: context,
        HAS_TRITON=True,
        sfa_full_graph_enabled=lambda c: True,
        lmhead_tp_enable=lambda: False,
        _mtp_dw_diag_enabled=lambda: False,
        npu_content_diagnostics_enabled=lambda: False,
        _decode_window_save_window_size=lambda: 0,
        staged_sfa_metadata_sparse_route=lambda m, ids: (m.reason, m.frontiers, m.cold),
        StagedSFARouteReason=SimpleNamespace(
            ELIGIBLE="eligible", DENSE_PREFIX_HIT="dense_prefix_hit", MIXED_CONNECTOR_LOAD="mixed_connector_load",
        ),
        AscendAttentionState=SimpleNamespace(SpecDecoding="decode"),
        prepare_async_mtp_kernel=Kernel(events),
        prepare_async_mtp_tokens_kernel=AsyncMTPTokenKernel(events),
        get_cos_and_sin_mla=rope,
        triton=SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
    )
    tree = ast.parse(RUNNER.read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(ast.fix_missing_locations(tree), str(RUNNER), "exec"), ns)
    runner = ns["AsyncSFAModelRunner"].__new__(ns["AsyncSFAModelRunner"])
    n, capacity = 3, 8
    ids = tuple(f"r{i}" for i in range(n))
    bases = np.array([5000, 5100, 5200], dtype=np.int32)
    groups = []
    for block in (128, 64):
        table = torch.arange(5 * 128, dtype=torch.int32).view(5, 128) + 10
        groups.append(
            SimpleNamespace(
                _block_table_dirty=False,
                block_size=block,
                kernel_sizes=[block],
                num_blocks_per_row=np.full(4, 128),
                table=table,
                slot_mapping=Buffer(capacity),
            )
        )
    runner.input_batch = SimpleNamespace(
        num_reqs=n,
        req_ids=list(ids),
        req_id_to_index=dict(zip(ids, range(n))),
        prev_req_id_to_index=dict(zip(ids, range(n))),
        num_computed_tokens_cpu=bases.copy(),
        num_computed_tokens_cpu_tensor=torch.zeros(4, dtype=torch.int32),
        num_prompt_tokens=np.full(n, 4096),
        req_prompt_embeds={},
        block_table=SimpleNamespace(block_tables=groups),
        prev_sampled_token_ids=torch.ones((n, 1), dtype=torch.int32),
        sampling_metadata=SimpleNamespace(no_penalties=True, bad_words_token_ids={}),
    )
    runner.input_batch.num_computed_tokens_cpu_tensor[:n] = torch.from_numpy(bases)
    runner.input_batch.num_computed_tokens_cpu = runner.input_batch.num_computed_tokens_cpu_tensor.numpy()[:n]
    runner.requests = {
        rid: SimpleNamespace(prev_num_draft_len=1, num_computed_tokens=int(base)) for rid, base in zip(ids, bases)
    }
    runner.seq_lens, runner.positions = Buffer(4), Buffer(capacity, torch.int64)
    runner.input_ids = Buffer(capacity)
    runner._async_live_execute = False
    runner._async_host_write = runner._async_query_layout = runner._async_padded_logits = None
    runner.prepare_inputs_event = None
    runner.positions.gpu[: 2 * n] = torch.from_numpy(np.repeat(bases, 2) + np.tile([0, 1], n))
    runner.seq_lens.np[:n] = bases + 2
    runner.seq_lens.gpu.copy_(runner.seq_lens.cpu)
    runner.item = item = SimpleNamespace(
        seq_lens=torch.zeros(5, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(5, dtype=torch.int32),
        block_table=groups[0].table,
        indexer_block_table=groups[1].table,
        slot_mapping=groups[0].slot_mapping.gpu,
        indexer_slot_mapping=groups[1].slot_mapping.gpu,
        dsa_cp_context=None,
        req_ids=ids,
        decode_remap_boundary_buffer=SimpleNamespace(_values=(4096,) * 6 + (0, 0)),
        decode_remap_boundary_ready=True,
    )
    item.seq_lens_cpu[:n] = torch.from_numpy(bases + 2)
    common = SimpleNamespace(
        seq_lens=runner.seq_lens.gpu,
        seq_lens_cpu=runner.seq_lens.cpu,
        num_computed_tokens_cpu=runner.input_batch.num_computed_tokens_cpu_tensor,
        num_reqs=4,
        slot_mapping=item.slot_mapping,
        indexer_slot_mapping=item.indexer_slot_mapping,
    )
    runner.normal_metadata = ({"l0": item, "l1": item}, common)
    shape = dict(num_tokens=6, num_tokens_padded=8, num_reqs=3, num_reqs_padded=4, max_query_len=2, full_graph=True)
    key = SimpleNamespace(token_capacity=8, request_capacity=4)
    context.staged_sfa_graph_key = key
    context.staged_sfa_route = SimpleNamespace(frontiers=(4096,) * n)
    runner._async_snapshot = ns["_Snapshot"](
        ids,
        tuple(runner.requests.values()),
        bases.copy(),
        runner.normal_metadata[0],
        common,
        ns["_shape"](shape),
        key,
        (4096,) * n,
        (4096,) * n,
        0,
        item.decode_remap_boundary_buffer._values,
        "l0",
    )
    runner._staged_sfa_impls = (("l0", object()), ("l1", object()))
    runner._staged_sfa_layer_names = ("l0", "l1")
    runner._async_pending = runner._async_built = None
    runner._async_validated_route = None
    runner._async_epoch = runner._async_counts_epoch = 1
    runner._async_counts = torch.tensor([1, 2, 1], dtype=torch.int64)
    runner._async_bases = torch.from_numpy(bases.copy())
    runner.valid_sampled_token_count_cpu = runner._async_counts.clone()
    runner.valid_sampled_token_count_event = SimpleNamespace(synchronize=lambda: events.append("sync"))
    runner._draft_token_ids = torch.ones((n, 1), dtype=torch.int64)
    runner._fixed_decode_cu_num_tokens = np.arange(2, 33, 2)
    runner.async_mtp_replays = 0
    for flag in (
        "num_discarded_requests",
        "use_cp",
        "uses_mrope",
        "uses_xdrope_dim",
        "calculate_kv_scales",
        "need_accepted_tokens",
        "lora_config",
        "enable_prompt_embeds",
        "is_multimodal_model",
        "num_prompt_logprobs",
        "dynamic_eplb",
    ):
        setattr(runner, flag, False)
    # Ascend normalizes disable_cascade_attn=False even when no batch uses it.
    runner.cascade_attn_enabled = True
    runner.debugger = None
    runner.max_model_len = 16384
    runner.model_config = SimpleNamespace(is_hybrid=False, enable_return_routed_experts=False)
    scheduled = SimpleNamespace(
        scheduled_new_reqs=[],
        finished_req_ids=set(),
        new_block_ids_to_zero=[],
        scheduled_encoder_inputs={},
        free_encoder_mm_hashes=[],
        num_scheduled_tokens=dict.fromkeys(ids, 2),
        num_common_prefix_blocks=[0, 0],
        scheduled_spec_decode_tokens={rid: [-1] for rid in ids},
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(ids), new_block_ids=[None] * n, num_computed_tokens=(bases + 2).tolist(), resumed_req_ids=set(),
            new_block_ids_by_bank=None, new_block_allocation_modes=None
        ),
        kv_connector_metadata=SimpleNamespace(reason="eligible", frontiers=(4096,) * n, cold=(), requests=[]),
    )
    return runner, scheduled, shape, events, ns


def test_ascend_startup_cascade_flag_allows_zero_prefix_batch(setup):
    runner, scheduled, shape, events, _ = setup
    config = SimpleNamespace(
        model_config=SimpleNamespace(disable_cascade_attn=True),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        observability_config=None, scheduler_config=None, speculative_config=None,
        kv_transfer_config=None, attention_config=None,
    )
    normalize = extract(
        ROOT / "vllm_ascend/platform.py", "_fix_incompatible_config",
        {"logger": SimpleNamespace(warning=lambda *args: None)},
    )
    normalize(config)
    runner.cascade_attn_enabled = not config.model_config.disable_cascade_attn
    assert runner.cascade_attn_enabled
    # The real cascade calculation returns before reading unreconciled counts
    # or consulting a backend whenever this group's shared prefix is empty.
    cascade_prefix = extract(
        ROOT.parent / "vllm/vllm/v1/worker/gpu_model_runner.py", "_compute_cascade_attn_prefix_len", {}
    )
    for blocks in scheduled.num_common_prefix_blocks:
        assert cascade_prefix(runner, None, None, blocks, SimpleNamespace(block_size=128), None) == 0
    assert runner._eligible(scheduled)
    runner._update_states(scheduled)
    runner._prepare_inputs(scheduled, np.array([2, 2, 2]))
    runner._build_attention_metadata(**shape)
    runner._model_forward()
    assert events.index("replay") < events.index("sync") < events.index("state_update")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("blocks", [[0, 0], [1, 0], [0, 1], [1, 1]])
def test_cascade_guard_preserves_fallback_for_either_kv_group(setup, enabled, blocks):
    runner, scheduled, _, events, _ = setup
    runner.cascade_attn_enabled = enabled
    scheduled.num_common_prefix_blocks = blocks
    eligible = not (enabled and any(blocks))
    assert runner._eligible(scheduled) == eligible
    runner._update_states(scheduled)
    if eligible:
        assert runner._async_pending is scheduled and events == []
    else:
        runner._prepare_inputs(scheduled, np.array([2, 2, 2]))
        assert runner._async_pending is None
        assert events == ["sync", "state_update", "normal_prepare"]


@pytest.mark.parametrize("accepted", [1, 2])
@pytest.mark.parametrize("cold_row", [0, 2])
def test_continuing_mtp_drops_previous_cold_proof_before_frontier_advances(setup, accepted, cold_row):
    runner, scheduled, shape, events, _ = setup
    namespace = {}
    definitions(ROOT / "vllm_ascend/attention/utils.py", {"ColdResumeMarkers"}, namespace)
    previous = runner._async_snapshot.common
    bases = runner._async_snapshot.bases.copy()
    proof = namespace["ColdResumeMarkers"](tuple(i == cold_row for i in range(3)), tuple(bases))
    previous.cold_compact_resumes = proof
    runner._async_counts.fill_(accepted)
    runner.valid_sampled_token_count_cpu.fill_(accepted)
    # The current connector has no cold load, although the saved step did.
    assert scheduled.kv_connector_metadata.cold == ()
    assert runner._eligible(scheduled)
    runner._update_states(scheduled)
    runner._prepare_inputs(scheduled, np.array([2, 2, 2]))
    _, common = runner._build_attention_metadata(**shape)
    runner._model_forward()
    assert events.index("replay") < events.index("sync")
    assert common.cold_compact_resumes == ()
    assert previous.cold_compact_resumes is proof
    assert runner._async_snapshot.common.cold_compact_resumes == ()
    assert common.num_computed_tokens_cpu[:3].tolist() == (bases + accepted).tolist()

    # Execute the actual padded-MTP constructor and draft attention builder.
    template = row_common(widths=(2, 2, 2), padded=8, computed=bases + accepted, prompts=(4096,) * 3)
    for name, value in vars(template).items():
        if not hasattr(common, name):
            setattr(common, name, value)
    common.num_reqs, common.num_actual_tokens = 3, 6
    proposer = SimpleNamespace(arange=torch.arange(32), pcp_size=1,
                               runner=SimpleNamespace(actual_seq_lengths_q=None, attn_state="spec",
                                                      decode_token_per_req=2))
    prepare = extract(ROOT / "vllm_ascend/spec_decode/eagle_proposer.py", "prepare_inputs_padded",
                      dict(HAS_TRITON=False, torch=torch, AscendCommonAttentionMetadata=SimpleNamespace))
    draft, *_ = prepare(proposer, common, SimpleNamespace(cu_num_draft_tokens=torch.tensor([1, 2, 3])),
                        runner._async_counts)
    builder, _ = row_builder()
    assert builder.build(0, draft).num_decode_tokens == 6
    # Restoring the stale proof reproduces the reported failure: width is valid.
    draft.cold_compact_resumes = proof
    with pytest.raises(RuntimeError, match="Invalid cold-compact resume layout"):
        builder.build(0, draft)


@pytest.mark.parametrize("transition", ["resume", "cold"])
def test_current_recovery_keeps_its_proof_on_the_ordinary_path(setup, transition):
    runner, scheduled, shape, _, _ = setup
    proof = (False, True, False)
    runner.normal_metadata[1].cold_compact_resumes = proof
    if transition == "resume":
        scheduled.scheduled_cached_reqs.resumed_req_ids = {"r1"}
    else:
        scheduled.kv_connector_metadata.cold = proof
    runner._update_states(scheduled)
    assert runner._async_pending is None
    _, common = runner._build_attention_metadata(**shape)
    assert common.cold_compact_resumes is proof


def test_replay_precedes_real_count_readback_and_cpu_update(setup):
    runner, scheduled, shape, events, _ = setup
    original = runner.input_batch.num_computed_tokens_cpu.copy()
    assert runner._eligible(scheduled)
    runner._update_states(scheduled)
    runner._prepare_inputs(scheduled, np.array([2, 2, 2]))
    runner._apply_staged_sfa_route(runner._async_snapshot.key)
    metadata, common = runner._build_attention_metadata(**shape)
    assert common.seq_lens_cpu is None and metadata["l0"].seq_lens_cpu is None
    assert np.array_equal(runner.input_batch.num_computed_tokens_cpu, original)
    assert runner._model_forward() == "output"
    assert events == ["token_kernel", "kernel", "rope", "replay", "sync", "state_update"]
    expected = original + np.array([1, 2, 1])
    assert runner.input_batch.num_computed_tokens_cpu.tolist() == expected.tolist()
    assert runner.positions.gpu[:6].tolist() == (np.repeat(expected, 2) + [0, 1, 0, 1, 0, 1]).tolist()
    assert metadata["l0"].cos[:6].tolist() == runner.positions.gpu[:6].tolist()
    assert metadata["l0"].seq_lens_cpu.tolist() == [5003, 5104, 5203, 0, 0]
    assert common.seq_lens_cpu.tolist() == [5003, 5104, 5203, 0]
    assert runner.async_mtp_replays == 1 and runner._async_pending is None
    for group, slots in zip(
        runner.input_batch.block_table.block_tables, (metadata["l0"].slot_mapping, metadata["l0"].indexer_slot_mapping)
    ):
        oracle = [
            int(group.table[r, p // group.block_size]) * group.block_size + p % group.block_size
            for r, base in enumerate(expected)
            for p in (base, base + 1)
        ]
        assert slots.tolist() == oracle + [-1, -1]


@pytest.mark.parametrize(
    "case",
    [
        "new",
        "finished",
        "resume",
        "zero",
        "blocks",
        "rollback",
        "frontier",
        "cold",
        "store",
        "order",
        "identity",
        "counts",
        "draft",
        "boundary",
        "limit",
    ],
)
def test_ineligible_transitions_read_real_counts_before_preparation(setup, case):
    r, s, _, events, _ = setup
    if case == "new":
        s.scheduled_new_reqs = [object()]
    elif case == "finished":
        s.finished_req_ids = {"r0"}
    elif case == "resume":
        s.scheduled_cached_reqs.resumed_req_ids = {"r0"}
    elif case == "zero":
        s.new_block_ids_to_zero = [1]
    elif case == "blocks":
        s.scheduled_cached_reqs.new_block_ids[0] = ([1], [2])
    elif case == "rollback":
        s.scheduled_cached_reqs.num_computed_tokens[0] -= 1
    elif case == "frontier":
        s.kv_connector_metadata.frontiers = (4000, 4096, 4096)
    elif case == "cold":
        s.kv_connector_metadata.cold = (True, False, False)
    elif case == "store":
        s.kv_connector_metadata.requests = [SimpleNamespace(is_decode_window_save=True)]
    elif case == "order":
        r.input_batch.req_ids.reverse()
    elif case == "identity":
        r.requests["r0"] = copy(r.requests["r0"])
    elif case == "counts":
        r._async_counts_epoch -= 1
    elif case == "draft":
        s.scheduled_spec_decode_tokens["r0"] = []
    elif case == "limit":
        r.max_model_len = 5203
    elif case == "boundary":
        r._async_snapshot.window = 4096
        r._async_snapshot.boundary = (0, 0, 0)
    assert not r._eligible(s)
    r._update_states(s)
    assert events[:2] == ["sync", "state_update"] and r._async_pending is None
    r._prepare_inputs(s, np.full(3, 2))
    assert events[-1] == "normal_prepare" and "input_ids" not in events


def test_changed_graph_key_reconciles_without_submitting_metadata_kernel(setup):
    r, s, _, events, _ = setup
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    assert r._apply_staged_sfa_route(None) is None
    assert events == ["token_kernel", "sync", "state_update", "normal_prepare"]
    assert r._async_pending is None and r._async_snapshot is None


def test_missing_new_count_never_reuses_previous_step_count(setup):
    r, s, shape, _, _ = setup
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    r._build_attention_metadata(**shape)
    r._model_forward()
    s.scheduled_cached_reqs.num_computed_tokens = (r._async_snapshot.bases + 2).tolist()
    assert not r._eligible(s)
    r._copy_valid_sampled_token_count(torch.ones(3, dtype=torch.int32), torch.tensor([2, 1, 2]))
    assert r._eligible(s)


def test_partial_forward_error_does_not_apply_cpu_update_or_retry(setup, monkeypatch):
    r, s, shape, events, ns = setup
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    r._build_attention_metadata(**shape)

    def fail(self):
        raise RuntimeError("partial submission")

    monkeypatch.setattr(ns["NPUModelRunner"], "_model_forward", fail)
    with pytest.raises(RuntimeError, match="partial submission"):
        r._model_forward()
    assert "sync" not in events and r._async_snapshot is None and r._async_pending is None


def test_boundary_shadow_invalidation_uses_normal_path(setup):
    r, scheduled, _, events, _ = setup
    r.item.decode_remap_boundary_buffer._values = None
    r._update_states(scheduled)
    assert events == ["sync", "state_update"] and r._async_pending is None


def test_lmhead_tp_keeps_baseline_logits_index_padding(setup):
    r, scheduled, _, _, ns = setup
    ns["lmhead_tp_enable"] = lambda: True
    r.max_num_reqs, r.uniform_decode_query_len = 16, 2
    r._update_states(scheduled)
    indices, spec, count = r._prepare_inputs(scheduled, np.array([2, 2, 2]))
    expected = torch.nn.functional.pad(spec.logits_indices, (0, 32 - len(spec.logits_indices)))
    torch.testing.assert_close(indices, expected, rtol=0, atol=0)
    assert r.logits_indices is spec.logits_indices and count == 6


@pytest.mark.parametrize("field,value", [("uses_mrope", True), ("uses_xdrope_dim", 3)])
def test_nonstandard_positions_do_not_take_single_axis_kernel(setup, field, value):
    r, scheduled, _, events, _ = setup
    setattr(r, field, value)
    r._update_states(scheduled)
    assert r._async_pending is None and events == ["sync", "state_update"]


def test_non_graph_steps_do_not_copy_unused_device_state(setup):
    r, scheduled, shape, _, ns = setup
    r._async_snapshot = None
    r._async_bases.fill_(-77)
    ns["get_forward_context"]().staged_sfa_graph_key = None
    r._prepare_inputs(scheduled, np.array([2, 2, 2]))
    r._build_attention_metadata(**shape)
    r._model_forward()
    assert r._async_bases.tolist() == [-77, -77, -77]


def test_usable_graph_seeds_after_submission_before_next_count(setup):
    r, scheduled, shape, events, _ = setup
    r._async_snapshot = None
    r._update_states(scheduled)
    r._prepare_inputs(scheduled, np.array([2, 2, 2]))
    r._build_attention_metadata(**shape)
    base_pointer = r._async_bases.data_ptr()

    class ObserveSeed(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default and args[0].data_ptr() == base_pointer:
                events.append("seed")
            return func(*args, **(kwargs or {}))

    with ObserveSeed():
        r._model_forward()
    assert events.index("replay") < events.index("seed")
    assert r._async_bases.tolist() == r._async_snapshot.bases.tolist()
    assert r._async_counts_epoch != r._async_epoch
    r._copy_valid_sampled_token_count(torch.ones(3, dtype=torch.int32), torch.tensor([2, 1, 2]))
    assert r._async_counts_epoch == r._async_epoch


@pytest.mark.parametrize("field", ["structured_outputs", "logits_processors", "min_tokens"])
def test_cpu_sampling_constraints_keep_original_preparation(setup, field):
    r, scheduled, _, events, _ = setup
    r.requests["r0"].sampling_params = SimpleNamespace(**{field: 1})
    r._update_states(scheduled)
    assert events == ["sync", "state_update"] and r._async_pending is None


@pytest.mark.parametrize("unsupported", ["none", "triton", "async", "mtp", "pp", "cp"])
def test_startup_contract_rejects_unsupported_modes(setup, unsupported):
    r, _, _, _, ns = setup
    ns["logger"].info = Mock()
    r.vllm_config, r.device = object(), torch.device("cpu")
    r.max_num_reqs, r.use_async_scheduling, r._fixed_mtp_metadata = 3, True, ()
    r.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    if unsupported == "triton":
        ns["HAS_TRITON"] = False
    elif unsupported == "async":
        r.use_async_scheduling = False
    elif unsupported == "mtp":
        r._fixed_mtp_metadata = None
    elif unsupported == "pp":
        r.parallel_config.pipeline_parallel_size = 2
    elif unsupported == "cp":
        r.use_cp = True
    if unsupported == "none":
        r.__init__()
        assert r._async_bases.shape == (3,)
        ns["logger"].info.assert_called_once_with("[SFA async MTP] enabled: source=%s", str(RUNNER))
    else:
        with pytest.raises(ValueError, match="requires"):
            r.__init__()
        ns["logger"].info.assert_not_called()


def test_non_target_indexer_metadata_does_not_disable_async_entry(setup):
    r, s, shape, _, _ = setup
    r._staged_sfa_impls = (("l0", object()), ("l1", object()))
    r.normal_metadata[0]["indexer"] = None
    r._async_built = (r.normal_metadata, tuple(shape.values()))
    r._remember()
    assert r._async_snapshot is not None
    r._copy_valid_sampled_token_count(torch.ones(3, dtype=torch.int32), r._async_counts)
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    metadata, common = r._build_attention_metadata(**shape)
    assert metadata["indexer"] is None
    assert metadata["l0"] is metadata["l1"]
    r._model_forward()


def test_snapshot_uses_cached_target_names_without_rewalking_registry(setup):
    r, _, shape, _, _ = setup

    class NoTraversal:
        def __iter__(self):
            raise AssertionError("snapshot rebuilt static target names")

    r._staged_sfa_impls = NoTraversal()
    r._async_built = (r.normal_metadata, tuple(shape.values()))
    for _ in range(3):
        r._remember(seed=False)
        assert r._async_snapshot.target_name == r._staged_sfa_layer_names[0]


def test_unpadded_draft_lengths_and_padded_target_lengths(setup):
    r, s, shape, events, _ = setup
    common = r._async_snapshot.common
    common.seq_lens = common.seq_lens[:3]
    common.seq_lens_cpu = common.seq_lens_cpu[:3]
    common.num_reqs = 3
    common.slot_mapping = common.slot_mapping[:6]
    common.indexer_slot_mapping = common.indexer_slot_mapping[:6]
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    metadata, common = r._build_attention_metadata(**shape)
    r._model_forward()
    assert common.seq_lens_cpu.tolist() == [5003, 5104, 5203]
    assert metadata["l0"].seq_lens_cpu.tolist() == [5003, 5104, 5203, 0, 0]
    assert events.index("replay") < events.index("sync")


def test_fixed_tail_async_mtp_writes_shifted_kv_only(setup):
    r, scheduled, shape, _, _ = setup
    rid = r.input_batch.req_ids[0]
    # Exercise a sub-page shift as well as the original indexer/RoPE coordinates.
    shift = 13
    scheduled.dsa_preload_boundaries = {rid: ~((shift << 15) | 4000)}
    r._async_snapshot.common.sfa_preload_boundaries = scheduled.dsa_preload_boundaries
    r.item.preload_shifts = torch.tensor([shift, 0, 0, 0, 0], dtype=torch.int32)
    r.item.preload_key_lens = torch.zeros_like(r.item.seq_lens)
    assert r._eligible(scheduled)
    r._update_states(scheduled)
    r._prepare_inputs(scheduled, np.array([2, 2, 2]))
    metadata, _ = r._build_attention_metadata(**shape)
    m = metadata["l0"]
    assert m.preload_key_lens.tolist() == [5003 + shift, 5104, 5203, 0, 0]
    b0, b1 = (g.block_size for g in r.input_batch.block_table.block_tables)
    for index, pos in enumerate(r.positions.gpu[:6].tolist()):
        row = index // 2
        shifted = pos + (shift if row == 0 else 0)
        assert int(m.slot_mapping[index]) == int(m.block_table[row, shifted // b0]) * b0 + shifted % b0
        assert int(m.indexer_slot_mapping[index]) == int(m.indexer_block_table[row, pos // b1]) * b1 + pos % b1


def _set_residency(r, scheduled, ns, residency):
    frontiers = (0, 0, 0) if residency == "resident" else (4096, 0, 4096)
    r._async_snapshot.frontiers = r._async_snapshot.boundary = frontiers
    boundary = tuple(value for value in frontiers for _ in range(2)) + (0, 0)
    r.item.decode_remap_boundary_buffer._values = r._async_snapshot.boundary_values = boundary
    scheduled.kv_connector_metadata.frontiers = frontiers
    scheduled.kv_connector_metadata.reason = "dense_prefix_hit" if residency == "resident" else "mixed_connector_load"
    ns["get_forward_context"]().staged_sfa_route.frontiers = frontiers


def _dcp_snapshot(r, scheduled, bases, origins, world=4, rank=1):
    n = r.input_batch.num_reqs
    r._async_snapshot.bases[:] = bases
    r.input_batch.num_computed_tokens_cpu[:] = bases
    r._async_bases.copy_(torch.as_tensor(bases))
    scheduled.scheduled_cached_reqs.num_computed_tokens = (np.asarray(bases) + 2).tolist()
    r._dsa_dcp_live_origins = np.array(origins, dtype=np.int32)
    scheduled.dsa_dcp_compact_req_ids = {req for req, origin in zip(r.input_batch.req_ids, origins) if origin}
    r.item.sfa_dcp = r._async_snapshot.common.sfa_dcp = SimpleNamespace(
        layout=SimpleNamespace(world_size=world, rank=rank, live_origins=torch.tensor(origins, dtype=torch.int32)),
        local_seq_lens=torch.full((n + 2,), -77, dtype=torch.int32),
    )


@pytest.mark.parametrize("change", ["none", "origin", "capacity"])
@pytest.mark.parametrize("residency", ["resident", "mixed"])
@pytest.mark.parametrize("world,rank", [(4, 1), (8, 0), (8, 7)])
def test_async_dcp_reconciles_rank_local_slots_before_replay(setup, change, residency, world, rank):
    r, s, shape, events, ns = setup
    bases = np.array([8190, 8318, 8446], dtype=np.int32)
    _set_residency(r, s, ns, residency)
    origins = [0, 0, 0] if residency == "resident" else [4096, 0, 4096]
    _dcp_snapshot(r, s, bases, origins, world, rank)
    group0, group1 = r.input_batch.block_table.block_tables
    group0.num_blocks_per_row[:3] = (bases + 3) // 128 // world + np.asarray(origins) // 128 + 1
    group1.block_size, group1.kernel_sizes = 128, [128]
    if change == "origin":
        s.dsa_dcp_compact_req_ids.add("r1")
    elif change == "capacity":
        # Remove the last column needed by the two-token acceptance case.
        group0.num_blocks_per_row[0] -= 1
    r._update_states(s)
    if change != "none":
        assert r._async_pending is None and events == ["sync", "state_update"]
        return
    assert r._async_pending is s and events == []
    r._prepare_inputs(s, np.array([2, 2, 2]))
    metadata, common = r._build_attention_metadata(**shape)
    assert metadata["l0"].sfa_dcp is common.sfa_dcp
    dcp = common.sfa_dcp
    r._model_forward()
    assert events.index("kernel") < events.index("replay") < events.index("sync")
    current = bases + np.array([1, 2, 1])
    positions = np.repeat(current, 2) + np.tile([0, 1], 3)
    assert r.positions.gpu.tolist() == [*positions, 0, 0]
    for i, (position, origin) in enumerate(zip(positions, np.repeat(r._dsa_dcp_live_origins, 2))):
        stripe, offset = divmod(position, 128)
        expected = (
            int(group0.table[i // 2, origin // 128 + stripe // world]) * 128 + offset
            if stripe % world == rank else -1
        )
        assert r.item.slot_mapping[i] == expected
        assert r.item.indexer_slot_mapping[i] == int(group1.table[i // 2, stripe]) * 128 + offset
    expected_lengths = [
        int(origin) + (end // (128 * world)) * 128 + min(128, max(0, end % (128 * world) - 128 * rank))
        for origin, end in zip(r._dsa_dcp_live_origins, current + 2)
    ]
    assert dcp.local_seq_lens.tolist() == [*expected_lengths, 0, 0]


def test_uniform_graph_cpu_lengths_may_alias_runner_buffer(setup):
    r, s, shape, _, ns = setup
    r.item.seq_lens = r.seq_lens.gpu
    r.item.seq_lens_cpu = r.seq_lens.cpu
    shape["full_graph"] = False
    r._async_snapshot.shape = ns["_shape"](shape)
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    metadata, common = r._build_attention_metadata(**shape)
    r._model_forward()
    assert metadata["l0"].seq_lens_cpu.tolist() == [5003, 5104, 5203, 0]
    assert common.seq_lens_cpu.tolist() == [5003, 5104, 5203, 0]


@pytest.mark.parametrize("dcp", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_kernel_warmup_is_after_capture_and_uses_private_outputs(setup, monkeypatch, dcp, mixed):
    r, _, _, events, ns = setup
    r.max_num_reqs, r.device = 3, torch.device("cpu")
    r._sfa_full_graph = SimpleNamespace(entries=[r._async_snapshot.key])
    r._async_bases = torch.zeros(4, dtype=torch.int32)
    r.max_num_reqs = 4
    r.dsa_decoder_dcp, r.dcp_size, r.dcp_rank = dcp, 4, 1
    r.ascend_config = SimpleNamespace(indexer_c8_shared_block_factor=2 if mixed else 1)
    original = ns["prepare_async_mtp_kernel"]

    class CheckedKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                assert kwargs.get("MIXED_C8", False) == mixed
                assert ("live_origins" in kwargs) == dcp
                original[grid](*args, **kwargs)
            return launch

    ns["prepare_async_mtp_kernel"] = CheckedKernel()
    r.drafter = SimpleNamespace(warmup_next_mtp_tokens=lambda: events.append("next_token_warmup"))
    for group in r.input_batch.block_table.block_tables:
        group.block_table = SimpleNamespace(gpu=group.table)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: events.append("startup_sync"))),
        raising=False,
    )
    before = tuple(t.clone() for t in (r.positions.gpu, r.seq_lens.gpu, r.item.slot_mapping))
    assert r.capture_model() == "captured"
    assert events == ["capture", "kernel", "token_kernel", "token_kernel", "next_token_warmup", "startup_sync"]
    for current, old in zip((r.positions.gpu, r.seq_lens.gpu, r.item.slot_mapping), before):
        torch.testing.assert_close(current, old, rtol=0, atol=0)


def test_deferred_update_matches_actual_vllm_request_bookkeeping(setup, monkeypatch):
    r, s, shape, events, ns = setup
    upstream = ROOT.parent / "vllm/vllm/v1/worker"
    update = extract(
        upstream / "gpu_model_runner.py", "_update_states", {"get_pp_group": lambda: SimpleNamespace(is_last_rank=True)}
    )
    update_spec = extract(upstream / "gpu_input_batch.py", "update_req_spec_token_ids", {})
    r.speculative_config = SimpleNamespace(use_ngram_gpu=lambda: False)
    r.use_async_scheduling = True
    r.late_interaction_runner = SimpleNamespace(on_requests_finished=lambda ids: None)
    r.num_prompt_logprobs, r.encoder_cache = {}, {}
    r._may_reorder_batch = lambda scheduled: None
    batch = r.input_batch
    batch.spec_token_ids = [[] for _ in batch.req_ids]
    batch.num_tokens_no_spec = batch.num_computed_tokens_cpu.copy() + 1
    batch.num_tokens = batch.num_tokens_no_spec.copy()
    batch.token_ids_cpu = np.zeros((3, 16384), dtype=np.int32)
    batch.condense = batch.refresh_metadata = lambda: None
    batch.update_req_spec_token_ids = lambda request, tokens: update_spec(batch, request, tokens)
    s.scheduled_cached_reqs.num_output_tokens = []
    for rid in batch.req_ids:
        req = r.requests[rid]
        req.req_id = rid
        req.block_allocation_mode = None
        req.block_ids_by_bank = None
        req.output_token_ids = [-1] * (req.num_computed_tokens - 4096 + 1)
        s.scheduled_cached_reqs.num_output_tokens.append(len(req.output_token_ids) + 1)
    baseline = copy(r)
    baseline.requests = deepcopy(r.requests)
    baseline.input_batch = copy(batch)
    for name in ("num_tokens_no_spec", "num_tokens", "token_ids_cpu", "num_computed_tokens_cpu"):
        setattr(baseline.input_batch, name, getattr(batch, name).copy())
    baseline.input_batch.spec_token_ids = deepcopy(batch.spec_token_ids)
    baseline.input_batch.update_req_spec_token_ids = lambda request, tokens: update_spec(
        baseline.input_batch, request, tokens
    )
    update(baseline, s)
    events.clear()
    monkeypatch.setattr(ns["NPUModelRunner"], "_update_states", update)
    r._update_states(s)
    r._prepare_inputs(s, np.array([2, 2, 2]))
    r._build_attention_metadata(**shape)
    r._model_forward()
    assert events.index("replay") < events.index("sync")
    for name in ("num_tokens_no_spec", "num_tokens", "token_ids_cpu", "num_computed_tokens_cpu"):
        assert np.array_equal(getattr(batch, name), getattr(baseline.input_batch, name))
    assert batch.spec_token_ids == baseline.input_batch.spec_token_ids
    for rid in batch.req_ids:
        assert vars(r.requests[rid]) == vars(baseline.requests[rid])


@pytest.mark.parametrize("residency", ["sparse", "resident", "mixed"])
def test_many_rejections_never_accumulate_position_drift(setup, residency):
    r, s, shape, events, ns = setup
    if residency != "sparse":
        _set_residency(r, s, ns, residency)
    ns["logger"].info = Mock()
    expected = r._async_snapshot.bases.copy()
    for step in range(60):
        counts = torch.tensor([1 + step % 2, 1, 2], dtype=torch.int64)
        r._copy_valid_sampled_token_count(torch.ones(3, dtype=torch.int32), counts)
        s.scheduled_cached_reqs.num_computed_tokens = (expected + 2).tolist()
        events.clear()
        r._update_states(s)
        assert r._async_pending is s
        r._prepare_inputs(s, np.array([2, 2, 2]))
        r._build_attention_metadata(**shape)
        r._model_forward()
        expected += counts.numpy().astype(np.int32)
        assert np.array_equal(r.input_batch.num_computed_tokens_cpu, expected)
        assert r._async_bases.tolist() == expected.tolist()
        assert events.index("replay") < events.index("sync")
    assert r.async_mtp_replays == 60
    ns["logger"].info.assert_called_once_with(
        "[SFA async MTP] first launch-before-reconcile batch: requests=%d connector_route=%s",
        3, s.kv_connector_metadata.reason,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_selection_happens_only_at_worker_startup(monkeypatch, enabled):
    baseline, optimized = object(), object()
    module = SimpleNamespace(AsyncSFAModelRunner=lambda *args: optimized)
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.sfa_async_mtp", module)
    ns = dict(
        envs_ascend=SimpleNamespace(VLLM_ASCEND_SFA_ASYNC_MTP_PREP=enabled),
        NPUModelRunner=lambda *args: baseline,
        init_workspace_manager=lambda *args: None,
    )
    initialize = extract(ROOT / "vllm_ascend/worker/worker.py", "init_device", ns)
    worker = SimpleNamespace(_init_device=lambda: "npu", use_v2_model_runner=False, vllm_config=object())
    initialize(worker)
    assert worker.model_runner is (optimized if enabled else baseline)
    if enabled:
        worker.use_v2_model_runner = True
        with pytest.raises(ValueError, match="V1"):
            initialize(worker)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("world", [1, 4])
def test_actual_npu_metadata_kernel_matches_cpu_slots_and_padding(monkeypatch, mixed, world):
    pytest.importorskip("torch_npu")
    pytest.importorskip("triton")
    if not torch.npu.is_available():
        pytest.skip("Requires NPU")
    module = load_module(KERNEL, "async_mtp_metadata_npu", monkeypatch)
    held = []
    for n, capacity in ((1, 8), (3, 8), (4, 8), (14, 28), (16, 32), (32, 64), (33, 80)):
        common_capacity = capacity // 2
        # Include the reported startup specialization: 14 rows, 28 output tokens,
        # and the actual unequal block-table strides of a 1M context deployment.
        strides = (8192, 8208) if n == 14 else (128, 128)
        index_block = 128 if mixed or n == 14 else 64
        bases = torch.zeros(n, dtype=torch.int32) if n == 14 else torch.arange(n, dtype=torch.int32) * 127 + 4095
        actual_base = bases.to("npu")
        seq_common = torch.full((common_capacity,), -77, dtype=torch.int32, device="npu")
        seq_target = torch.full((common_capacity + 1,), -77, dtype=torch.int32, device="npu")
        positions = torch.full((capacity,), -77, dtype=torch.int64, device="npu")
        tables = [
            torch.arange(common_capacity * stride, dtype=torch.int32).view(common_capacity, stride) + shift
            for stride, shift in zip(strides, (100, 900))
        ]
        device_tables = [t.to("npu") for t in tables]
        physical_table = (tables[1] * 3 + 7).npu() if mixed else None
        slots = [torch.full((capacity,), -77, dtype=torch.int32, device="npu") for _ in range(3 if mixed else 2)]
        rank = world - 1
        origins = torch.where(torch.arange(common_capacity, dtype=torch.int32) % 2 == 0, 4096, 0)
        layout = {}
        if world > 1:
            seq_local = torch.empty_like(seq_target)
            layout = dict(live_origins=origins.npu(), seq_local=seq_local, local_capacity=seq_local.numel(),
                          DCP_WORLD=world, DCP_RANK=rank)
        for step in range(4):
            counts = torch.ones(n, dtype=torch.int64) if n == 14 and step == 0 else (torch.arange(n) + step) % 2 + 1
            module.prepare_async_mtp_kernel[((common_capacity + 32) // 32,)](
                actual_base,
                counts.to("npu"),
                positions,
                seq_common,
                seq_target,
                *device_tables,
                *slots[:2],
                n,
                capacity,
                common_capacity,
                common_capacity + 1,
                *strides,
                128,
                index_block,
                BLOCK=32,
                **layout,
                **(
                    {"slots_c8": slots[2], "MIXED_C8": True, "table_c8": physical_table, "stride_c8": strides[1]}
                    if mixed
                    else {}
                ),
            )
            bases += counts.int()
            expected_pos = torch.cat(
                ((bases[:, None].long() + torch.arange(2)).flatten(), torch.zeros(capacity - 2 * n, dtype=torch.int64))
            )
            expected_slots = []
            for group, (table, block) in enumerate(zip(tables, (128, index_block))):
                p = expected_pos[: 2 * n]
                row = torch.arange(n).repeat_interleave(2)
                column = p // block
                slot = table[row, column] * block + p % block
                if group == 0 and world > 1:
                    local_column = column // world + origins[row] // block
                    slot = torch.where(column % world == rank, table[row, local_column] * block + p % block, -1)
                expected_slots.append(torch.cat((slot.int(), torch.full((capacity - 2 * n,), -1, dtype=torch.int32))))
            if mixed:
                logical = expected_slots[1]
                expected_slots.append(torch.where(logical >= 0, (logical // 128 * 3 + 7) * 128 + logical % 128, -1))
            held.append(
                (
                    positions.clone(),
                    seq_target.clone(),
                    [t.clone() for t in slots],
                    expected_pos,
                    bases.clone() + 2,
                    expected_slots,
                    seq_local.clone() if world > 1 else None,
                    origins,
                )
            )
    torch.npu.synchronize()
    for positions, lengths, slots, expected_pos, expected_len, expected_slots, local, origins in held:
        torch.testing.assert_close(positions.cpu(), expected_pos, rtol=0, atol=0)
        assert torch.equal(lengths[: len(expected_len)].cpu(), expected_len)
        assert torch.all(lengths[len(expected_len) :] == 0)
        if local is not None:
            tail = (expected_len % (world * 128) - rank * 128).clamp(0, 128)
            assert torch.equal(local[:len(expected_len)].cpu(),
                               origins[:len(expected_len)] + expected_len // (world * 128) * 128 + tail)
            assert torch.all(local[len(expected_len):] == 0)
        for actual, expected in zip(slots, expected_slots):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("valid", [False, True])
def test_zero_window_eligibility_uses_frontiers_without_boundary_rebuild(setup, valid):
    runner, scheduled, _, _, ns = setup
    assert runner._async_snapshot.window == 0
    if not valid:
        runner._async_snapshot.boundary = (0, 0, 0)

    def forbidden(*args):
        raise AssertionError("zero-window eligibility must not rebuild boundaries")

    ns["_boundary"] = forbidden
    assert runner._eligible(scheduled) is valid


@pytest.mark.parametrize("window", [1, 16, 1024, 4096])
@pytest.mark.parametrize("crossing", [False, True])
def test_nonzero_window_retains_acceptance_boundary_checks(setup, window, crossing):
    runner, scheduled, _, _, ns = setup
    snapshot = runner._async_snapshot
    snapshot.window = window
    snapshot.frontiers = scheduled.kv_connector_metadata.frontiers = (8192,) * 3
    if crossing and window <= 1024:
        snapshot.bases[:] = ((5000 // window) + 1) * window - 2
        scheduled.scheduled_cached_reqs.num_computed_tokens = (snapshot.bases + 2).tolist()
    boundary = ns["_boundary"]
    snapshot.boundary = boundary(snapshot.bases, snapshot.frontiers, window)
    expected = (
        boundary(snapshot.bases + 1, snapshot.frontiers, window) == snapshot.boundary
        and boundary(snapshot.bases + 2, snapshot.frontiers, window) == snapshot.boundary
    )
    calls = []

    def observed(*args):
        calls.append(1)
        return boundary(*args)

    ns["_boundary"] = observed
    assert runner._eligible(scheduled) == expected
    assert len(calls) in (1, 2)


@pytest.mark.parametrize("accepted", [1, 2])
@pytest.mark.parametrize("base", [5118, 5119, 5120])
def test_mixed_c8_slots_advance_in_existing_async_kernel(setup, accepted, base):
    r, s, shape, events, _ = setup
    for group in r.input_batch.block_table.block_tables:
        group.block_size = 128
        group.kernel_sizes = [128]
    r._async_bases.fill_(base)
    r._async_counts.fill_(accepted)
    r._async_snapshot.bases[:] = base
    r.input_batch.num_computed_tokens_cpu[:] = base
    s.scheduled_cached_reqs.num_computed_tokens = [base + 2] * 3
    for req in r.requests.values():
        req.num_computed_tokens = base
    item = r.item
    item.indexer_c8_block_table = item.indexer_block_table * 2
    item.indexer_c8_slot_mapping = torch.full_like(item.indexer_slot_mapping, -99)
    pointers = (item.indexer_c8_block_table.data_ptr(), item.indexer_c8_slot_mapping.data_ptr())
    table_before = item.indexer_c8_block_table.clone()
    r._update_states(s)
    assert r._async_pending is s
    metadata, _ = r._build_attention_metadata(**shape)
    result = metadata["l0"]
    logical = result.indexer_slot_mapping
    expected = logical + torch.div(logical, 128, rounding_mode="trunc") * 128
    assert torch.equal(result.indexer_c8_slot_mapping, expected)
    assert result.indexer_c8_slot_mapping[6:].eq(-1).all()
    assert pointers == (result.indexer_c8_block_table.data_ptr(), result.indexer_c8_slot_mapping.data_ptr())
    assert torch.equal(result.indexer_c8_block_table, table_before)
    assert events.count("kernel") == 1 and "sync" not in events
