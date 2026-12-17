# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One target-model ACL graph, including device-selected LMCache transfers."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from time import time_ns
from typing import Any

import torch
from vllm.compilation.counter import compilation_counter
from vllm.compilation.monitor import validate_cudagraph_capturing_enabled
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.platforms import current_platform

from vllm_ascend.compilation.sfa_miss_trace import CapturedMissCounts, SFAMissWriter
from vllm_ascend.compilation.sfa_source_lifetime import SFASourceLease

MAX_PENDING_SOURCE_RETIREMENTS = 64


def tensor_signature(value: Any) -> Any:
    """Describe inputs, inspecting each shared tensor once within THIS call.

    Attention layers often share builder-owned metadata tensors. Never retain
    this memo across forwards: in-place layout/storage changes must be caught.
    """
    tensors: dict[int, tuple[Any, Any]] = {}

    def visit(item: Any) -> Any:
        if isinstance(item, torch.Tensor):
            previous = tensors.get(id(item))
            if previous is not None:
                return previous[1]
            signature = (item.data_ptr(), tuple(item.shape), item.stride(), item.dtype, item.device)
            tensors[id(item)] = (item, signature)
            return signature
        if isinstance(item, dict):
            return tuple((k, visit(v)) for k, v in sorted(item.items()))
        if isinstance(item, (tuple, list)):
            return tuple(visit(v) for v in item)
        if item is None or isinstance(item, (bool, int, float, str)):
            return item
        raise TypeError(f"Unsupported full SFA graph input: {type(item)}")

    return visit(value)


@dataclass
class SFAFullGraphEntry:
    graph: Any
    output: Any
    signature: Any
    miss_counts: CapturedMissCounts | None = None


@dataclass
class SFAValidatedCall:
    """Single-use, same-context handoff from error agreement to graph launch.

    Own the actual model kwargs rather than accepting a boolean 'skip checks'.
    The runner must not mutate input layouts between preparation and run.
    """

    owner: Any
    generation: int
    context: Any
    key: Hashable
    entry: SFAFullGraphEntry | None
    signature: Any
    kwargs: dict[str, Any]
    consumed: bool = False


@dataclass
class SFASourceBinding:
    request_ids: tuple[str, ...]
    sources: tuple[Any, ...]
    lease: Any = None
    completion: Any = None
    host_dma_staging: Any = None

    def matches(self, request_ids: tuple[str, ...], sources: tuple[Any, ...]) -> bool:
        # PreparedSparseSource is an immutable, request-owned snapshot. A store,
        # restore or pointer-table replacement publishes a NEW snapshot. Never
        # compare its dataclass values: tensor equality would run device work.
        # Retaining the objects also prevents Python id/address reuse (ABA).
        return (
            self.request_ids == request_ids
            and len(self.sources) == len(sources)
            and all(old is new for old, new in zip(self.sources, sources))
        )


class SFAFullGraph:
    """Startup-only capture; exactly one replay per authorized target forward.

    FX partitions still exist for compilation, but their ACL wrappers are
    bypassed during root capture. They never execute during root replay.
    """

    def __init__(self) -> None:
        self.retrieval_overlap = None
        self.miss_writer: SFAMissWriter | None = None
        self.entries: dict[Hashable, SFAFullGraphEntry] = {}
        self.sealed = False
        self.replay_count = 0
        self.graph_pool = None
        self.source_bindings: dict[int, SFASourceBinding] = {}
        self.source_binding_count = 0
        self._transfer_bundles: dict[int, tuple] = {}
        self._device_source_layers: dict[int, tuple] = {}
        self._table_history: dict[int, tuple] = {}
        self._generation = 0
        self.retired_sources: list[SFASourceBinding] = []
        self._submission_failed = False
        self._stream = None

    def clear(self) -> None:
        """Discard graphs before profiling's temporary KV storage is released."""
        # Lifecycle boundary only, never a forward boundary. Include partial
        # submissions for which recording a completion event may have failed.
        if (self.entries or self.source_bindings or self.retired_sources or self._transfer_bundles
                or (self.retrieval_overlap is not None and self.retrieval_overlap.stream is not None)):
            torch.npu.synchronize()
        for binding in (*self.source_bindings.values(), *self.retired_sources):
            binding.lease.close()
        if self.retrieval_overlap is not None:
            self.retrieval_overlap.clear()
        if self.miss_writer is not None:
            self.miss_writer.clear()
        self.entries.clear()
        self.sealed = False
        self.replay_count = 0
        self.source_bindings.clear()
        self._transfer_bundles.clear()
        self._device_source_layers.clear()
        self._table_history.clear()
        self.source_binding_count = 0
        self._generation += 1
        self.retired_sources.clear()
        self._submission_failed = False
        self._stream = None

    def collect_retired_sources(self) -> None:
        """Poll retired snapshots without waiting; never release on query error."""
        if self._submission_failed:
            raise RuntimeError("Full SFA submission failed; source leases retained until shutdown")
        if not self.retired_sources:
            return
        pending = []
        for binding in self.retired_sources:
            if binding.completion.query():
                binding.lease.close()
            else:
                pending.append(binding)
        self.retired_sources = pending

    def release_requests(self, request_ids: set[str]) -> None:
        """Retire finished request bindings without blocking scheduler cleanup."""
        if request_ids:
            for capacity, binding in tuple(self.source_bindings.items()):
                if request_ids.intersection(binding.request_ids):
                    self.retired_sources.append(self.source_bindings.pop(capacity))
        if self.retired_sources:
            self.collect_retired_sources()

    def register_transfers(self, capacity: int, transfers: tuple[Any, ...]) -> None:
        """Register startup-owned tables; identical capacities share one bundle."""
        if self.sealed or not get_forward_context().staged_sfa_graph_dummy_run or not transfers:
            raise RuntimeError("Full SFA transfers must be registered during startup")
        previous = self._transfer_bundles.get(capacity)
        if previous is not None:
            if len(previous[0]) != len(transfers) or any(a is not b for a, b in zip(previous[0], transfers)):
                raise RuntimeError("Full SFA transfer bundle changed without clear/recapture")
            return
        first = transfers[0]
        layout = (
            type(first),
            getattr(first, "request_capacity", None),
            getattr(first, "capacity", None),
            getattr(first, "chunk_size", None),
        )
        planner = getattr(first, "plan_bind_update", None)
        if (
            not callable(planner)
            or layout[1] != capacity
            or any(
                (
                    type(t),
                    getattr(t, "request_capacity", None),
                    getattr(t, "capacity", None),
                    getattr(t, "chunk_size", None),
                )
                != layout
                for t in transfers
            )
        ):
            planner = None
        elif getattr(self.retrieval_overlap, "ring_dma", False):
            # A request has the same logical length at every layer. Establish
            # this alias before any graph captures the bounds tensor's address.
            for transfer in transfers[1:]:
                if transfer.valid_tokens.device == first.valid_tokens.device:
                    transfer.valid_tokens = first.valid_tokens
        self._transfer_bundles[capacity] = transfers, planner

    def get_transfers(self, capacity: int) -> tuple[Any, ...]:
        if capacity not in self._transfer_bundles:
            raise RuntimeError("Full SFA transfer bundle was not registered at startup")
        return self._transfer_bundles[capacity][0]

    def sources_match(self, capacity: int, request_ids: tuple[str, ...], sources: tuple[Any, ...]) -> bool:
        """Whether the existing graph lease already owns this exact source batch."""
        binding = self.source_bindings.get(capacity)
        return binding is not None and binding.matches(request_ids, sources)

    def bind_sources(
        self,
        sources: tuple[Any, ...],
        request_ids: tuple[str, ...],
        transfers: Callable[[], tuple[Any, ...]] | None = None,
    ) -> bool:
        """Rebind layers only when the request-owned source batch changes.

        The warm path examines request snapshots, not layers or device tables.
        Transfer enumeration is deliberately lazy. Tables are shared by graph
        keys with the same request capacity, so cache the LAST binding per
        capacity, not per graph key. Old allocation references are retired
        against their last completion event, independently of request cleanup.
        """
        capacity = get_forward_context().staged_sfa_graph_key.request_capacity
        if len(sources) > capacity or len(request_ids) != len(sources):
            raise ValueError("Full SFA source lanes do not match request IDs/capacity")
        self.collect_retired_sources()
        previous = self.source_bindings.get(capacity)
        if previous is not None and previous.matches(request_ids, sources):
            return False
        stream = torch.npu.current_stream()
        if self._stream is not None and self._stream != stream:
            raise RuntimeError("Full SFA metadata, pointer uploads and replay must use the same stream")
        self._stream = stream
        if len(self.retired_sources) >= MAX_PENDING_SOURCE_RETIREMENTS:
            raise RuntimeError("Full SFA source retirements are not completing; refusing unbounded retention")
        bundle = self._transfer_bundles.get(capacity)
        if transfers is None:
            self.get_transfers(capacity)  # Fail before acquiring owners or writing.
        elif bundle is not None:
            raise RuntimeError("Cannot replace registered full SFA transfers with a callback")
        tokens = None
        lanes = None
        if bundle is not None and bundle[1] is not None:
            tokens = tuple(None if s is None else getattr(s, "binding_token", None) for s in sources)
            if any(s is not None and token is None for s, token in zip(sources, tokens)):
                tokens = None
            old = self._table_history.get(capacity)
            if tokens is not None and old is not None:
                changed = tuple(
                    i
                    for i in range(max(len(old), len(tokens)))
                    if (old[i] if i < len(old) else None) is not (tokens[i] if i < len(tokens) else None)
                )
                lanes = bundle[1](sources, changed)
        lease = SFASourceLease(sources)
        try:
            completion = torch.npu.Event()
        except BaseException:
            lease.close()
            raise
        binding = SFASourceBinding(request_ids, sources, lease, completion)
        # A failure can leave partially updated tables. Never allow retrying the
        # old batch to hit the old memoized binding after such a partial write.
        self._table_history.pop(capacity, None)
        self.source_bindings.pop(capacity, None)
        if previous is not None:
            self.retired_sources.append(previous)
        try:
            if lanes != ():
                overlap = self.retrieval_overlap
                pool = overlap.dma_pool if overlap is not None else None
                table = pool.source_tables.get(capacity) if pool is not None else None
                cpu_sources = getattr(table, "native", None) is not None
                if table is not None:
                    stage = table.prepare_upload(sources, lanes)
                    if not cpu_sources:
                        binding.host_dma_staging = stage
                    table.upload(stage)
                device_layers = self._device_source_layers.get(capacity)
                if device_layers is None:
                    device_layers = enumerate(bundle[0] if bundle is not None else transfers())
                previous_limits = None
                for layer_id, transfer in device_layers:
                    if cpu_sources:
                        limits = transfer.valid_tokens
                        transfer.bind_batch(
                            sources,
                            layer_id,
                            lanes=lanes,
                            bind_host_dma=False,
                            bind_limits=limits is not previous_limits,
                        )
                        previous_limits = limits
                    elif table is not None:
                        transfer.bind_batch(sources, layer_id, lanes=lanes, bind_host_dma=False)
                    elif lanes is None:
                        transfer.bind_batch(sources, layer_id)
                    else:
                        transfer.bind_batch(sources, layer_id, lanes=lanes)
        except BaseException:
            # Even a failed bind can have enqueued pointer-table copies.
            self.retired_sources.append(binding)
            try:
                completion.record(stream)
            except BaseException:
                self._submission_failed = True
            raise
        self.source_bindings[capacity] = binding
        try:
            completion.record(stream)
        except BaseException:
            self._submission_failed = True
            raise
        if tokens is not None:
            self._table_history[capacity] = tokens
        self.source_binding_count += 1
        return True

    def seal(self, keys: tuple[Hashable, ...]) -> int:
        """Require precisely one startup graph per authorized shape."""
        if set(self.entries) != set(keys):
            raise RuntimeError(f"Incomplete full SFA capture: expected={keys}, actual={tuple(self.entries)}")
        if self._transfer_bundles and any(
            getattr(key, "request_capacity", None) not in self._transfer_bundles for key in keys
        ):
            raise RuntimeError("Full SFA capture is missing a transfer bundle")
        # Startup capture uses a dedicated stream; live forwards use the runner
        # stream. Finish capture once before allowing that stream handoff.
        if self._stream is not None:
            torch.npu.synchronize()
            self._stream = None
        overlap = self.retrieval_overlap
        pool = getattr(overlap, "dma_pool", None)
        if pool is not None:
            for capacity, table in pool.source_tables.items():
                if getattr(table, "native", None) is not None:
                    # Include readers from every captured key sharing this capacity.
                    # The host table validates its sources when constructing a descriptor.
                    self._device_source_layers[capacity] = tuple(
                        (i, t)
                        for i, t in enumerate(self.get_transfers(capacity))
                        if id(t) not in table.row_by_transfer or t.device_source_read
                    )
        self.sealed = True
        return len(self.entries)

    def validate_inputs(self, *, graph_inputs: Any = None, **kwargs: Any) -> Any:
        """Check replay inputs before entering captured model collectives."""
        context = get_forward_context()
        key = context.staged_sfa_graph_key
        signature = tensor_signature((kwargs, graph_inputs))
        entry = self.entries.get(key)
        if entry is None:
            if self.sealed or not context.staged_sfa_graph_dummy_run:
                raise RuntimeError(f"Full SFA graph missing at runtime: {key}; live capture is prohibited")
        elif entry.signature != signature:
            raise RuntimeError(f"Full SFA graph inputs changed address or layout: {key}")
        return signature

    def validate_idle_metadata(self, layer_names: list[str], inputs: dict[str, Any]) -> None:
        """Check one shared metadata layout; captured KV/transfer owners stay fixed."""
        key = get_forward_context().staged_sfa_graph_key
        entry = self.entries.get(key)
        if entry is None:
            raise RuntimeError(f"Full SFA graph missing at runtime: {key}; live capture is prohibited")
        expected_by_layer = dict(entry.signature[1] or ())
        actual = tensor_signature(inputs)
        for layer_name in layer_names:
            expected = expected_by_layer.get(layer_name)
            if expected is None or actual != tuple((k, v) for k, v in expected if k != "kv_caches"):
                raise RuntimeError(f"Full SFA graph inputs changed address or layout: {key}, layer={layer_name}")

    def prepare_run(self, *, graph_inputs: Any = None, **kwargs: Any) -> SFAValidatedCall:
        """Select the captured entry; inspect tensor layouts only at startup.

        As with ordinary ACL replay, the runner/builder owns stable storage.
        Updating its contents is allowed; replacing storage requires clear and
        recapture. Explicit validate_inputs remains available for diagnostics.
        """
        if self._submission_failed:
            raise RuntimeError("Full SFA submission failed; cannot replay again")
        context = get_forward_context()
        key = context.staged_sfa_graph_key
        entry = self.entries.get(key)
        if context.staged_sfa_graph_dummy_run:
            if self.sealed and entry is not None and graph_inputs is None:
                if tensor_signature(kwargs) != entry.signature[0]:
                    raise RuntimeError(f"Full SFA graph inputs changed address or layout: {key}")
                signature = entry.signature
            else:
                signature = self.validate_inputs(graph_inputs=graph_inputs, **kwargs)
        elif entry is None:
            signature = self.validate_inputs(graph_inputs=graph_inputs, **kwargs)
        else:
            signature = entry.signature
        return SFAValidatedCall(self, self._generation, context, key, entry, signature, kwargs)

    def run(
        self,
        runnable: Callable[..., Any],
        *,
        prepared: SFAValidatedCall | None = None,
        graph_inputs: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Capture or replay a whole target forward using stable runner inputs."""
        context = get_forward_context()
        key = context.staged_sfa_graph_key
        if context.cudagraph_runtime_mode == CUDAGraphMode.NONE:
            if prepared is not None:
                raise RuntimeError("Cannot use validated graph inputs for eager execution")
            return runnable(**kwargs)
        if prepared is None:
            prepared = self.prepare_run(graph_inputs=graph_inputs, **kwargs)
        elif kwargs or graph_inputs is not None:
            raise RuntimeError("Cannot replace already validated full SFA graph inputs")
        if (
            self._submission_failed
            or not isinstance(prepared, SFAValidatedCall)
            or prepared.owner is not self
            or prepared.generation != self._generation
            or prepared.context is not context
            or prepared.key != key
            or prepared.consumed
            or self.entries.get(key) is not prepared.entry
        ):
            raise RuntimeError("Stale, foreign or consumed full SFA graph validation")
        prepared.consumed = True
        signature = prepared.signature
        kwargs = prepared.kwargs
        entry = self.entries.get(key)
        if entry is None:
            if self.sealed or not context.staged_sfa_graph_dummy_run:
                raise RuntimeError("Full SFA capture authorization changed after validation")
            validate_cudagraph_capturing_enabled()
            graph = torch.npu.NPUGraph()
            previous_capturing = context.capturing
            owner = self.retrieval_overlap
            gated = getattr(owner, "main_gate", False)
            previous_router_edges = getattr(context, "sfa_router_copy_edges", None)
            previous_gate = getattr(context, "sfa_copy_gate", None)
            miss_counts = None
            if self.miss_writer is not None:
                tp_misses = getattr(owner, "transfer_tp", None) is not None
                miss_counts = CapturedMissCounts(
                    key.request_capacity, tp_summary_only=tp_misses and self.miss_writer.path is None
                )
            previous_miss_counts = getattr(context, "sfa_miss_capture", None)
            context.sfa_full_graph_active = True
            context.capturing = True
            try:
                pool = self.graph_pool if self.graph_pool is not None else current_platform.get_global_graph_pool()
                with torch.npu.graph(graph, pool=pool):
                    if miss_counts is not None:
                        context.sfa_miss_capture = miss_counts
                    if gated:
                        context.sfa_router_copy_edges = owner.edges(key)[1]
                        context.sfa_copy_gate = next(
                            (edge.gate for edge in context.sfa_router_copy_edges.values()), None
                        )
                    tracker = owner.begin_priority_capture(key) if getattr(owner, "low_priority", False) else None
                    output = runnable(**kwargs)
                    if miss_counts is not None:
                        miss_counts.finish(self.get_transfers(key.request_capacity))
                if miss_counts is not None:
                    if tp_misses:
                        miss_counts.bind_tp(owner.indexer_groups[key].values())
                    self.miss_writer.prepare(miss_counts.table)
                if gated or getattr(owner, "multi_layer", False):
                    owner.finish_capture(key)
                if tracker is not None:
                    owner.finish_priority_capture(key, tracker)
            except BaseException:
                if self.retrieval_overlap is not None:
                    self._submission_failed = True
                raise
            finally:
                if miss_counts is not None:
                    context.sfa_miss_capture = previous_miss_counts
                if gated:
                    context.sfa_router_copy_edges = previous_router_edges
                    context.sfa_copy_gate = previous_gate
                context.sfa_full_graph_active = False
                context.capturing = previous_capturing
            self.entries[key] = SFAFullGraphEntry(graph, output, signature, miss_counts)
            compilation_counter.num_cudagraph_captured += 1
            return output
        binding = self.source_bindings.get(getattr(key, "request_capacity", None))
        if hasattr(key, "request_capacity") and binding is None:
            raise RuntimeError("Full SFA replay requires a bound source batch, including empty lanes")
        stream = torch.npu.current_stream()
        if self._stream is not None and self._stream != stream:
            raise RuntimeError("Full SFA replay stream differs from pointer upload stream")
        self._stream = stream
        try:
            trace_live = (entry.miss_counts is not None and not context.staged_sfa_graph_dummy_run
                          and binding is not None and bool(binding.request_ids))
            if trace_live:
                submit_ns = time_ns()
            with torch.profiler.record_function("sfa_full_graph::target_replay"):
                entry.graph.replay()
            if entry.miss_counts is not None and entry.miss_counts.tp_jobs:
                # The native counters are per captured job. Dummy replays
                # advance them too, even when this step has no log output.
                entry.miss_counts.tp_replay += 1
            if binding is not None:
                # Re-recording covers the latest use of this immutable snapshot.
                # No query, CPU wait or per-layer work on the warm replay path.
                binding.completion.record(stream)
            if trace_live:
                self.miss_writer.submit(entry.miss_counts, key, binding.request_ids, stream, submit_ns)
        except BaseException:
            # The old event no longer proves safety after a partial submission.
            self._submission_failed = True
            raise
        # Same-stream consumers are ordered naturally; graph-external stores
        # already enqueue store_stream.wait_stream(current_stream).
        self.replay_count += 1
        return entry.output
