# SPDX-License-Identifier: Apache-2.0
"""Four-rank DCP latency of one indexer-output + three shared-top-k consumers."""

import itertools
import json
import math
import os
import random
import statistics
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.distributed as dist
from benchmark_sfa_dcp_query_first import QueryFirstPipeline
from benchmark_sfa_target_preparation import BLOCK, LATENT, QUERY_ROWS, ROPE, TOPK, Pipeline, Sources

MODES = ("serial", "adjacent", "grouped_no_a2a_window", "grouped_gate", "adjacent_16", "grouped_gate_1")
COPY_MODES = ("copy_1", "copy_16", "copy_16_token", "copy_16_plan_token")
WINDOW_PAIR = ("grouped_8_events", "grouped_8_compute")
DMA_PROFILES = ("adjacent", "host_dma_single", "host_dma")
DMA_MODES = ("adjacent", "grouped_aiv", "host_dma_abc", "host_dma_indexer_staged", "host_dma_single", "host_dma")
CORES, PIECES = 20, 16
LAYERS = ("indexer", "A", "B", "C")


class LayerValues(NamedTuple):
    attention: torch.Tensor
    projection: torch.Tensor  # TP sum in the timed graph, local contribution in the reference graph.
    hidden: torch.Tensor
    router: torch.Tensor
    shared: torch.Tensor | None = None  # Reduced shared expert in timed arms, local result in the reference.


def workload_inputs(requests, history, new_per_query=205):
    # The two MTP rows have disjoint sets. Replace 205 entries in each.
    # Keep the last slot unchanged: the real current-KV fixture replaces it.
    rng = random.Random(71029)
    prime = torch.empty((requests, QUERY_ROWS, TOPK), dtype=torch.int32)
    target = torch.empty_like(prime)
    for lane in range(requests):
        ids = rng.sample(range(history), QUERY_ROWS * (TOPK + new_per_query))
        for row, pool in enumerate(torch.tensor(ids).reshape(QUERY_ROWS, -1)):
            prime[lane, row] = pool[:TOPK]
            target[lane, row] = pool[:TOPK]
            target[lane, row, :new_per_query] = pool[TOPK:]
    owners = torch.arange(requests, dtype=torch.int32).repeat_interleave(QUERY_ROWS)
    ends = torch.arange(1, requests + 1, dtype=torch.int32) * QUERY_ROWS
    pos = history + 127 + torch.arange(QUERY_ROWS, dtype=torch.int64).repeat(requests)
    frames = [(prime.reshape(-1, 1, TOPK), pos), (target.reshape(-1, 1, TOPK), pos + QUERY_ROWS)]
    return frames, owners, ends


def expected_misses(frames, rank, history):
    before, after = (topk.reshape(-1, QUERY_ROWS * TOPK) for topk, _ in frames)
    result = []
    for first, second in zip(before, after, strict=True):
        new = set(second.tolist()).difference(first.tolist())
        result.append({token for token in new if 0 <= token < history and token // BLOCK % 4 == rank})
    return result


def slowest_rank_report(rank_samples):
    pairs = len(rank_samples[0]["serial"])
    times = {mode: [max(r[mode][i] for r in rank_samples) for i in range(pairs)] for mode in MODES}
    print(
        "[DCP_PREFETCH] median_ms_per_four_layer_group "
        + " ".join(f"{mode}={statistics.median(times[mode]):.3f}" for mode in MODES),
        flush=True,
    )
    for candidate, baseline in (
        ("grouped_gate", "serial"), ("grouped_gate", "adjacent"), ("grouped_gate", "grouped_no_a2a_window"),
        ("adjacent_16", "adjacent"), ("grouped_gate", "grouped_gate_1"),
    ):
        diffs = [old - new for old, new in zip(times[baseline], times[candidate], strict=True)]
        faster, slower = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        n = faster + slower
        # Two-sided exact sign test. Direction refers to whole-group latency.
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(faster, slower) + 1)) / 2**n)
        verdict = "mixed" if p >= 0.05 else ("faster" if faster > slower else "slower")
        pct = statistics.median(100 * delta / old for delta, old in zip(diffs, times[baseline], strict=True))
        print(
            f"[DCP_PREFETCH] {candidate}_vs_{baseline} verdict={verdict} "
            f"paired_saved_ms={statistics.median(diffs):+.3f} paired_saved_pct={pct:+.2f} "
            f"faster_pairs={faster}/{pairs} sign_p={p:.4f}",
            flush=True,
        )


class QuantizedProjection:
    """Use the production dynamic-quant/GEMM window predicates and NZ weight layout."""

    def __init__(self, reference, name):
        import torch_npu

        weight = reference.weight.cpu().float()
        scale = weight.abs().amax(dim=1).clamp_min(1e-8) / 127
        packed = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8).T.contiguous()
        self.weight = torch_npu.npu_format_cast(packed.to(reference.weight.device), 29)
        self.scale = scale.to(device=reference.weight.device, dtype=torch.bfloat16)
        self.name = name

    def __call__(self, x):
        from vllm_ascend.compilation.sfa_copy_windows import current_gate, w8a8_with_gate

        return w8a8_with_gate(current_gate(), x, self.weight, self.scale, None, self.name, False), None


class GroupPipeline(QueryFirstPipeline):
    def __init__(self, args, inputs, sources, dcp_group, *, include_shared=False, host_dma=False,
                 staged_diagnostics=False, abc_diagnostics=False):
        from vllm_ascend.compilation.sfa_retrieval_overlap import (
            EVENT_WINDOWS,
            CopyGate,
            RetrievalEdge,
            SharedPrefetchGroup,
        )

        super().__init__(args, inputs, sources[0], dcp_group, candidate=False)
        for layer, transfer in enumerate(self.transfers):
            transfer.bind_batch(sources[layer].sources, 0)
        side = torch.npu.Stream(device=self.device)
        class BenchmarkGate(CopyGate):
            @contextmanager
            def window(self, *kernels, through_layer=None):
                # Capture-time labels only. Consecutive kernels sharing a
                # grant generate one entry and no extra device instructions.
                if through_layer is not None or all(name in self.compute_windows for name in kernels):
                    self.order.append((self.layer, "+".join(kernels)))
                with super().window(*kernels, through_layer=through_layer):
                    yield

        self.gate = BenchmarkGate(self.device)
        self.gate.local_tp4 = True  # The fixture creates both communicators on this four-card server.
        self.serving_windows = self.gate.compute_windows
        self.event_windows = EVENT_WINDOWS
        self.gate.order = []
        self.window_order = {}

        def edges(pieces, gate=None):
            return tuple(RetrievalEdge(side, transfer, dest, max_aiv_cores=CORES, pieces=pieces, gate=gate)
                         for transfer, dest in zip(self.transfers[1:], self.layer_caches[1:], strict=True))

        self.adjacent = edges(1)
        self.mark_joins = False
        if host_dma:
            from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool

            from vllm_ascend import envs

            self.dma_pool = HostDmaPool(envs.VLLM_ASCEND_SFA_HOST_PACK_THREADS)
            width = self.workspace.miss_tokens.shape[1]
            self.dma_groups = {
                (mode, diag): SharedPrefetchGroup(edges(1), width, dma_pool=self.dma_pool, diagnostics=diag,
                                                  indexer_edge=RetrievalEdge(side, self.transfers[0],
                                                                             self.layer_caches[0], max_aiv_cores=CORES),
                                                  single_thread_pack=mode == "host_dma_single")
                for mode in ("host_dma_single", "host_dma") for diag in (False, True)
            }
            self.dma_aiv_control = SharedPrefetchGroup(edges(1), width)
            for diag in ((False, True) if staged_diagnostics else (False,)):
                self.dma_groups["host_dma_indexer_staged", diag] = SharedPrefetchGroup(
                    edges(1), width, dma_pool=self.dma_pool, direct_scratch=False, diagnostics=diag,
                    indexer_edge=RetrievalEdge(side, self.transfers[0], self.layer_caches[0], max_aiv_cores=CORES),
                )
            for diag in ((False, True) if abc_diagnostics else (False,)):
                self.dma_groups["host_dma_abc", diag] = SharedPrefetchGroup(
                    edges(1), width, dma_pool=self.dma_pool, direct_scratch=False, diagnostics=diag,
                )
            for layer in range(len(self.transfers)):
                self.transfers[layer].bind_batch(sources[layer].sources, 0)
        self.adjacent_16 = edges(PIECES)
        self.prefetch = SharedPrefetchGroup(edges(PIECES, self.gate), self.workspace.miss_tokens.shape[1])
        self.prefetch_one = SharedPrefetchGroup(edges(1, self.gate), self.workspace.miss_tokens.shape[1])
        self.prefetch_eight = SharedPrefetchGroup(edges(8, self.gate), self.workspace.miss_tokens.shape[1])
        assert self.prefetch.copy_plan is not None
        for impl in self.projectors:
            impl.qkv = QuantizedProjection(impl.qkv, "qkv")
            impl.q_proj = QuantizedProjection(impl.q_proj, "q_b")
            impl.o_proj = QuantizedProjection(impl.o_proj, "o_proj")
            impl.v_head_dim = args.value_dim
        rng = torch.Generator().manual_seed(533)
        self.router = [
            torch.randn(args.experts, args.hidden_size, generator=rng).to(self.device) for _ in self.projectors
        ]
        self.shared_experts = []
        self.shared_events = []
        self.reference_shared = []
        if include_shared:
            assert args.shared_width > 0 and args.shared_width % 4 == 0
            local_width = args.shared_width // 4
            rng = torch.Generator().manual_seed(711 + args.rank)

            def projection(name, inputs, outputs):
                weight = (torch.randn(outputs, inputs, generator=rng) * inputs**-0.5).to(
                    device=self.device, dtype=torch.bfloat16
                )
                return QuantizedProjection(SimpleNamespace(weight=weight), name)

            initial_hidden = next(iter(self.frame_inputs.values()))[0]
            for _ in self.projectors:
                self.shared_experts.append((
                    projection("shared_up", args.hidden_size, 2 * local_width),
                    projection("shared_down", local_width, args.hidden_size),
                ))
                self.shared_events.append(tuple(torch.npu.Event(enable_timing=False) for _ in range(3)))
                self.reference_shared.append(torch.zeros_like(initial_hidden))

    def shared_expert_forward(self, layer, hidden):
        import torch_npu

        from vllm_ascend.compilation.sfa_copy_windows import current_gate

        # Model the three same-stream events consumed by the shared expert.
        # The routed expert kernels between their records are outside this
        # four-layer fixture. Both arms record and consume the same events.
        stream = torch.npu.current_stream()
        routed, dispatch, combine = self.shared_events[layer]
        for event in (routed, dispatch, combine):
            event.record(stream)
        gate = current_gate("shared_input_waits")
        with gate.window("shared_input_waits") if gate is not None else nullcontext():
            stream.wait_event(routed)
            stream.wait_event(dispatch)
        up, down = self.shared_experts[layer]
        expanded = up(hidden)[0]
        gate = current_gate("shared_activation_wait")
        with gate.window("shared_activation_wait") if gate is not None else nullcontext():
            stream.wait_event(combine)
        return down(torch_npu.npu_swiglu(expanded))[0]

    def forward_group(self, mode, frame, *, reference_hidden=None):
        from vllm.forward_context import override_forward_context

        from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
        from vllm_ascend.compilation.sfa_copy_windows import current_gate, qkv_grant_fits
        from vllm_ascend.ops.triton.sfa_dcp import execute_sfa_dcp
        from vllm_ascend.patch.worker.patch_unquantized_gemm import sfa_router_gemm

        grouped = mode in ("grouped_gate", "grouped_no_a2a_window", "grouped_gate_1", *WINDOW_PAIR)
        use_dma = mode in ("host_dma_single", "host_dma", "host_dma_abc", "host_dma_indexer_staged")
        group = self.prefetch_one if mode == "grouped_gate_1" else self.prefetch
        if use_dma:
            group = self.dma_groups[mode, self.mark_joins]
        indexer_dma = use_dma and group.indexer_edge is not None
        if mode == "grouped_aiv":
            group = self.dma_aiv_control
        if mode in WINDOW_PAIR:
            group = self.prefetch_eight
        # This Python selection runs during warmup/capture. Both paired arms
        # replay exactly the same inputs, destinations, descriptor and slice count.
        self.gate.compute_windows = self.event_windows if mode == WINDOW_PAIR[0] else self.serving_windows
        adjacent = {"adjacent": self.adjacent, "adjacent_16": self.adjacent_16}
        from_indexer = grouped or use_dma or mode == "grouped_aiv"
        edges = group.edges if from_indexer else adjacent.get(mode, ())
        router_edges = {str(i): edge for i, edge in enumerate(edges)} if grouped else {}
        context = SimpleNamespace(sfa_copy_gate=self.gate if grouped else None, sfa_router_copy_edges=router_edges)
        hidden, cos, sin, current_slots = self.frame_inputs[frame[0].data_ptr()]
        results = []

        def start_indexer_dma(selected, counts, slots):
            if self.mark_joins:
                self.gate.native.set_limit(1)
            group.launch_from_plan(selected, counts, slots)

        def join_indexer():
            if self.mark_joins:
                self.gate.native.set_limit(1)
            group.indexer_edge.join()
            if self.mark_joins:
                self.gate.native.set_limit(0)

        with override_forward_context(context):
            for layer, impl in enumerate(self.projectors):
                self.gate.layer = layer
                incoming = edges[layer - 1] if layer and edges else None
                outgoing = edges[layer] if layer < len(edges) else None
                if grouped and incoming is not None and qkv_grant_fits(current_gate(), hidden, impl.qkv.weight):
                    qkv = incoming.join(impl.qkv, hidden)[0]
                else:
                    if incoming is not None:
                        if self.mark_joins:
                            self.gate.native.set_limit(1)
                        incoming.join()
                        if self.mark_joins:
                            self.gate.native.set_limit(0)
                    qkv = impl.qkv(hidden)[0]
                q_c, kv = qkv.split((self.args.q_rank, LATENT + ROPE), dim=-1)
                q_c = self.rms_norm(q_c, self.norm_weight, epsilon=1e-6)[0]
                caches = self.layer_caches[layer]
                impl.exec_kv(kv, cos, sin, caches, current_slots, None)
                q, rope = impl._q_proj_and_k_up_proj(q_c, prefetch_pending=grouped and incoming is not None)
                rope = impl.rope_single(rope, cos, sin)
                if layer == 0:
                    _, _, topk, selected, counts, slots = self.prepare(
                        frame, **({"on_misses_ready": start_indexer_dma} if indexer_dma else {}),
                    )
                    if self.mark_joins and not indexer_dma:
                        self.gate.native.set_limit(1)  # Hardware timestamp of this replay's completed plan.
                    if from_indexer and not indexer_dma:
                        group.launch(selected, self.bridge[4], slots, producer_counts=counts)
                if incoming is None and not (indexer_dma and layer == 0):
                    self.transfers[layer].load(selected, counts, slots, max_aiv_cores=CORES)
                prefetch = None
                if mode != "grouped_no_a2a_window" and outgoing is not None:
                    prefetch = (outgoing, selected, counts, slots, outgoing.destinations)
                attention = execute_sfa_dcp(
                    q,
                    rope,
                    caches,
                    topk,
                    self.counts,
                    self.attention_table,
                    self.attention_ends,
                    self.local_lens,
                    (LATENT + ROPE) ** -0.5,
                    self.group,
                    prefetch=prefetch,
                    **({"before_attention": join_indexer} if indexer_dma and layer == 0 else {}),
                )
                values = AscendSFAImpl._v_up_proj(impl, attention, copy_edge=outgoing if grouped else None)
                projected = impl.o_proj(values)[0]
                if reference_hidden is None:
                    dist.all_reduce(projected)  # The four TP head owners, on the TP communicator.
                    hidden = hidden + projected
                else:
                    # Validate this layer's local O contribution independently.
                    # Replay the router and the next layer on the observed residual.
                    hidden = reference_hidden[layer]
                logits = sfa_router_gemm(hidden.float(), self.router[layer], str(layer))
                shared = None
                if self.shared_experts:
                    shared = self.shared_expert_forward(layer, hidden)
                    if reference_hidden is None:
                        dist.all_reduce(shared)
                results.append(LayerValues(attention, projected, hidden, logits, shared))
                if shared is not None:
                    hidden = hidden + (shared if reference_hidden is None else self.reference_shared[layer])
        assert all(not edge.pending_join for edge in edges)
        if indexer_dma:
            assert not group.indexer_edge.pending_join
        if grouped:
            assert self.gate.pending == 0 and not self.gate.open
        return results, (q, rope, topk, selected, counts, slots)

    def capture_group(self, mode, frame, *, reference_hidden=None):
        self.forward_group(mode, frame, reference_hidden=reference_hidden)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        self.graphs.append(graph)
        prior = self.gate.counts.copy()
        self.gate.order.clear()
        with torch.npu.graph(graph):
            results, payload = self.forward_group(mode, frame, reference_hidden=reference_hidden)
        self.window_order[mode] = list(self.gate.order)
        if mode in ("grouped_no_a2a_window", "grouped_gate", "grouped_gate_1", *WINDOW_PAIR):
            windows = self.gate.counts - prior
            assert windows["drain"] == 3 and windows.keys() <= self.gate.compute_windows | {"drain"}
            if "vup" in self.gate.compute_windows:
                assert windows["vup"] == windows["router"] == 3
            if mode in WINDOW_PAIR:
                assert windows["shared_input_waits"] == 3
                assert windows["shared_activation_wait"] == (3 if mode == WINDOW_PAIR[0] else 0)
                assert windows["shared_up"] == windows["shared_down"] == (3 if mode == WINDOW_PAIR[1] else 0)
            exchange = ("dcp_all_to_all" in self.gate.compute_windows and mode != "grouped_no_a2a_window"
                        and self.args.heads * self.args.dcp_size == 64 and self.tokens <= 32)
            assert windows["dcp_all_to_all"] == (3 if exchange else 0)
            if mode == "grouped_gate":
                self.captured_windows = dict(windows)
        return graph, results, payload


def check_tp4_sum(parts, actual):
    """Check each reported BF16 sum against the four serial local projections.

    Enumerate the 12 unbalanced and 3 balanced binary addition trees with
    BF16 or FP32 intermediate accumulation. Final output is always BF16.
    """
    assert len(parts) == 4 and actual.dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 and p.shape == actual.shape for p in parts)
    assert torch.isfinite(actual).all() and all(torch.isfinite(p).all() for p in parts)
    fp32_once = (parts[0] + parts[1] + parts[2] + parts[3]).bfloat16()
    different = actual != fp32_once
    n = int(different.sum())
    if n == 0:
        return 0
    values = [p[different] for p in parts]
    target = actual[different]
    matched = torch.zeros_like(target, dtype=torch.bool)

    def intermediates(x):
        return (x, x.bfloat16().float())

    for a, b in itertools.combinations(range(4), 2):
        c, d = [i for i in range(4) if i not in (a, b)]
        for pair in intermediates(values[a] + values[b]):
            if a == 0:  # Enumerate each balanced tree once.
                for other in intermediates(values[c] + values[d]):
                    matched |= (pair + other).bfloat16() == target
            for third, last in ((c, d), (d, c)):
                for triple in intermediates(pair + values[third]):
                    matched |= (triple + values[last]).bfloat16() == target
        if matched.all():
            return n
    bad = int((~matched).nonzero()[0].item())
    index = tuple(different.nonzero()[bad].tolist())
    raise AssertionError(
        f"TP4 sum has {int((~matched).sum())} unreachable values; "
        f"first index={index} rank_terms={[float(v[bad]) for v in values]} "
        f"actual={float(target[bad])}"
    )


class ReplayParityError(AssertionError):
    """The control group has agreed which rank and stage failed."""


def agree_on_error(error, control):
    errors = [None] * 4
    dist.all_gather_object(errors, error, group=control)
    if any(errors):
        raise ReplayParityError("\n".join(e for e in errors if e))


def check_replay(pipeline, mode, arm, prime, expected, reference, reference_hidden, first_hidden, control):
    from benchmark_sfa_target_preparation import assert_snapshots

    graph, results, payload = arm
    pipeline.reset()
    prime.replay()
    graph.replay()
    torch.npu.synchronize()
    stage = "miss_ids"
    error = None
    try:
        pipeline.current_outputs = payload
        selected = payload[3].cpu()
        counts = [len(tokens) for tokens in expected]
        for lane, tokens in enumerate(expected):
            assert set(selected[lane, : counts[lane]].tolist()) == tokens, f"lane={lane}"
        for layer, caches in enumerate(pipeline.layer_caches):
            stage = f"{LAYERS[layer]}.KV"
            assert Pipeline.check_transfer(pipeline, caches=caches, source_layer=layer) == counts
        stage = "snapshot"
        actual = [LayerValues(*(None if t is None else t.cpu() for t in layer)) for layer in results]
        actual_plan = Pipeline.snapshot(pipeline, include_cache=False)
        for buf, layer in zip(reference_hidden, results, strict=True):
            buf.copy_(layer.hidden)
        if actual[0].shared is not None:
            for buf, layer in zip(pipeline.reference_shared, results, strict=True):
                buf.copy_(layer.shared)
    except Exception as exc:
        error = f"rank={dist.get_rank()} mode={mode} stage={stage}: {type(exc).__name__}: {exc}"
    agree_on_error(error, control)

    # The independent, untimed serial graph sees the same input to each layer
    # as the measured arm. A legal change of TP addition order in one layer
    # must not alter the reference QKV inputs for all subsequent layers.
    ref_graph, ref_results, ref_payload = reference
    pipeline.reset()
    prime.replay()
    ref_graph.replay()
    torch.npu.synchronize()
    local = torch.stack([v.projection.cpu().float() for v in ref_results])
    contributions = [torch.empty_like(local) for _ in range(4)]
    dist.all_gather(contributions, local, group=control)
    shared_parts = []
    if actual[0].shared is not None:
        local_shared = torch.stack([v.shared.cpu().float() for v in ref_results])
        shared_parts = [torch.empty_like(local_shared) for _ in range(4)]
        dist.all_gather(shared_parts, local_shared, group=control)
    h = first_hidden
    rounded = []
    try:
        for i, (observed, ref) in enumerate(zip(actual, ref_results, strict=True)):
            stage = f"{LAYERS[i]}.attention"
            torch.testing.assert_close(observed.attention, ref.attention.cpu(), rtol=0, atol=0)
            stage = f"{LAYERS[i]}.O_projection_TP_sum"
            rounded.append(check_tp4_sum([r[i] for r in contributions], observed.projection))
            stage = f"{LAYERS[i]}.residual"
            torch.testing.assert_close(observed.hidden, h + observed.projection, rtol=0, atol=0)
            stage = f"{LAYERS[i]}.router"
            torch.testing.assert_close(observed.router, ref.router.cpu(), rtol=0, atol=0)
            h = observed.hidden
            if shared_parts:
                stage = f"{LAYERS[i]}.shared_expert_TP_sum"
                check_tp4_sum([rank[i] for rank in shared_parts], observed.shared)
                h = h + observed.shared
        stage = "planner_and_query"
        pipeline.current_outputs = ref_payload
        assert_snapshots(actual_plan, Pipeline.snapshot(pipeline, include_cache=False))
    except Exception as exc:
        error = f"rank={dist.get_rank()} mode={mode} stage={stage}: {type(exc).__name__}: {exc}"
    agree_on_error(error, control)
    if dist.get_rank() == 0:
        print(
            f"[DCP_PREFETCH] mode={mode} parity=pass rank0_TP_sums_differing_from_FP32_once_by_layer={rounded}",
            flush=True,
        )


def capture_copy_controls(pipe, arm, prime, expected, control):
    from vllm_ascend.compilation.sfa_retrieval_overlap import CopyGate

    pipe.reset()
    prime.replay()
    arm[0].replay()
    # Freeze this rank's real target payload before the next reset/prime.
    selected, counts, slots = (t.contiguous().clone() for t in arm[2][3:])
    dense = torch.empty_like(counts)
    plan = pipe.transfers[1].allocate_copy_plan(PIECES)
    pipe.transfers[1].publish_copy_plan(counts, dense, plan, selected.size(1), PIECES, CORES)
    gate = CopyGate(pipe.device, compute_windows=("all_copies",))
    side = pipe.prefetch.edges[0].stream
    ready, done = (torch.npu.Event(enable_timing=False) for _ in range(2))
    # Keep all native arguments alive across subsequent captures and replays.
    pipe.copy_control_inputs = SimpleNamespace(payload=(selected, counts, slots, dense), plan=plan,
                                               gate=gate, events=(ready, done))
    graphs = {}

    def enqueue(mode):
        admitted = mode in ("copy_16_token", "copy_16_plan_token")
        planned = mode == "copy_16_plan_token"
        main = torch.npu.current_stream()
        with gate.window("all_copies") if admitted else nullcontext():
            ready.record(main)
            with torch.npu.stream(side):
                side.wait_event(ready)
                for transfer in pipe.transfers[1:]:
                    transfer.load(selected, dense, slots, max_aiv_cores=CORES,
                                  pieces=1 if mode == "copy_1" else PIECES,
                                  admission=gate.native if admitted else None,
                                  copy_plan=plan if planned else None)
                done.record(side)
            main.wait_event(done)

    for mode in COPY_MODES:
        enqueue(mode)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        pipe.graphs.append(graph)
        with torch.npu.graph(graph):
            enqueue(mode)
        pipe.reset()
        graph.replay()
        torch.npu.synchronize()
        error = None
        try:
            pipe.current_outputs = (*arm[2][:3], selected, dense, slots)
            for layer in (1, 2, 3):
                assert Pipeline.check_transfer(pipe, caches=pipe.layer_caches[layer], source_layer=layer) == expected
        except Exception as exc:
            error = f"rank={dist.get_rank()} {mode} KV parity: {exc}"
        agree_on_error(error, control)
        graphs[mode] = graph
    return graphs


def balanced_orders(modes, pairs=12):
    # Even-arm Williams rotations balance position and predecessor. Both
    # experiments have an even number of arms dividing the 12 pairs.
    width = len(modes)
    if width == 3:
        assert pairs % 6 == 0
        orders = list(itertools.permutations(modes)) * (pairs // 6)
        random.Random(19).shuffle(orders)
        return orders
    assert width % 2 == 0 and pairs % width == 0
    offsets = [0, *(j for i in range(1, width // 2) for j in (i, width - i)), width // 2]
    orders = [tuple(modes[(start + offset) % width] for offset in offsets) for start in range(width)] * (pairs // width)
    random.Random(19).shuffle(orders)
    return orders


def profile_breakdown(directory, pipe, prime, graphs, schedule, control, *, on_replay=None):
    import torch_npu

    rank = dist.get_rank()
    rendezvous = torch.zeros(1, device=pipe.device)
    raw = directory / "raw" / f"rank{rank}"
    raw.mkdir(parents=True)
    ranges = []
    primes = prime if isinstance(prime, dict) else dict.fromkeys(graphs, prime)
    # All ranks issue exactly the same HCCL graph sequence. Only the target
    # replay is labelled; reset and the serial prime lie outside its range.
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            export_type=torch_npu.profiler.ExportType.Text),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
            str(raw), worker_name=f"rank{rank}", analyse_flag=False),
    ):
        for pair, mode in schedule:
            pipe.reset()
            primes[mode].replay()
            torch.npu.synchronize()
            dist.barrier(group=control)
            dist.all_reduce(rendezvous)
            torch.npu.synchronize()
            with torch.autograd.profiler.record_function(f"DCP_DETAIL/{pair}/{mode}"):
                lo = time.time_ns()
                graphs[mode].replay()
                torch.npu.synchronize()
                ranges.append((pair, mode, lo, time.time_ns()))
            if on_replay is not None:
                error = None
                try:
                    on_replay(pair, mode)
                except Exception as exc:
                    error = f"rank={rank} {mode} pair={pair} diagnostic error: {exc}"
                agree_on_error(error, control)
    error = None
    try:
        (directory / f"rank{rank}.ranges.json").write_text(json.dumps(ranges))
        profiles = list(raw.glob("*_ascend_pt/PROF_*"))
        if len(profiles) != 1:
            raise ValueError(f"expected one persisted PROF_* under {raw}, found {len(profiles)}")
    except Exception as exc:
        error = f"rank={rank} raw capture failed: {exc}"
    agree_on_error(error, control)


def measure_graphs(pipe, prime, graphs, control, *, experiments=(MODES, COPY_MODES)):
    samples = {mode: [] for mode in graphs}
    primes = prime if isinstance(prime, dict) else dict.fromkeys(graphs, prime)
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    rendezvous = torch.zeros(1, device=pipe.device)
    for order in itertools.chain.from_iterable(balanced_orders(modes) for modes in experiments):
        for mode in order:
            pipe.reset()
            primes[mode].replay()
            torch.npu.synchronize()
            dist.barrier(group=control)
            dist.all_reduce(rendezvous)
            start.record()
            graphs[mode].replay()
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end)
            assert math.isfinite(elapsed) and elapsed > 0
            samples[mode].append(elapsed)
    gathered = [None] * 4
    dist.all_gather_object(gathered, samples, group=control)
    return gathered


def prior_timings(prior, manifest):
    # JSON normalizes the captured (layer, window) tuples to lists.
    for key, value in json.loads(json.dumps(manifest)).items():
        if key != "rank_samples_ms" and prior.get(key) != value:
            raise ValueError(f"profile-only replay differs from the saved workload: {key}")
    samples = prior["rank_samples_ms"]
    if len(samples) != manifest["tp"] or any(
        len(rank.get(m, [])) != manifest["unprofiled_pairs"] for rank in samples for m in manifest["modes"]
    ):
        raise ValueError("incomplete saved unprofiled samples")
    return samples


def sample_native_dma(pipe, prime, graphs, control, record_sample):
    # The paired graphs have already been measured with diagnostics off.
    # Replay each instrumented arm once for its descriptor and host counters.
    for mode, graph in graphs.items():
        pipe.reset()
        prime.replay()
        torch.npu.synchronize()
        dist.barrier(group=control)
        graph.replay()
        torch.npu.synchronize()
        error = None
        try:
            record_sample(0, mode)
        except Exception as exc:
            error = f"rank={dist.get_rank()} {mode} diagnostic error: {exc}"
        agree_on_error(error, control)


def run_group_latency(root, control, profile_from=None, *, window_pair_only=False, host_dma=False, timing_only=False,
                      full_topk_steps=None, full_topk_pages="permuted", scatter_cost=False, abc_transfer=False):
    from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase

    from vllm_ascend.utils import create_hccl_pg_options

    device = torch.device("npu", torch.npu.current_device())
    rank = dist.get_rank()
    config_path = Path("/workspace/models/GLM-5.3-w4a8c8/config.json")
    cfg = json.loads(config_path.read_text()) if config_path.is_file() else {}
    cfg = cfg.get("text_config") or cfg
    heads = cfg.get("num_attention_heads", 64)
    assert heads % 4 == 0 and cfg.get("kv_lora_rank", 512) == LATENT and cfg.get("qk_rope_head_dim", 64) == ROPE
    args = SimpleNamespace(
        dcp_size=4,
        rank=rank,
        requests=16,
        history=24576 if host_dma else 8192,
        live_tokens=127 if full_topk_steps is None else 127 + (full_topk_steps + 1) * QUERY_ROWS,
        layers=4,
        layout="uniform",
        resident=False,
        shared_plan=True,
        overlap_retrieval=False,
        seed=19,
        heads=heads // 4,
        hidden_size=cfg.get("hidden_size", 6144),
        q_rank=cfg.get("q_lora_rank", 2048),
        qk_nope=cfg.get("qk_nope_head_dim", 128),
        value_dim=cfg.get("v_head_dim", 256),
        experts=cfg.get("n_routed_experts", 256),
        shared_width=cfg.get("moe_intermediate_size", 2048) * (cfg.get("n_shared_experts") or 1),
    )
    raw_frames, rows, ends = workload_inputs(args.requests, args.history)
    expected = expected_misses(raw_frames, rank, args.history)
    frames = [(raw.to(device), pos.to(device)) for raw, pos in raw_frames]

    with ExitStack() as cleanup:
        dcp_pg = dist.new_group(backend="hccl", pg_options=create_hccl_pg_options("dcp"))
        cleanup.callback(dist.destroy_process_group, dcp_pg)
        group = SimpleNamespace(world_size=4, device_group=dcp_pg)
        group.all_gather = lambda packet, dim: DeviceCommunicatorBase.all_gather(group, packet, dim)
        pages = []
        for layer in range(args.layers):
            source = Sources(root, args.requests, args.history, device, layer_id=layer)
            cleanup.callback(source.close)
            pages.append(source)
        pipe = GroupPipeline(args, (frames, rows.to(device), ends.to(device)), pages, group,
                             include_shared=window_pair_only or host_dma, host_dma=host_dma,
                             staged_diagnostics=scatter_cost or full_topk_steps is not None,
                             abc_diagnostics=abc_transfer and not timing_only)
        cleanup.callback(pipe.close)
        if abc_transfer:
            from benchmark_sfa_abc_transfer import compare_abc_transfer

            compare_abc_transfer(pipe, frames, expected, control, timing_only=timing_only)
            return
        if scatter_cost:
            from benchmark_sfa_scatter_cost import compare_scatter

            compare_scatter(pipe, frames, expected, control)
            return
        if full_topk_steps is not None:
            from benchmark_sfa_full_topk import compare_full_topk

            compare_full_topk(pipe, frames[1], control, full_topk_steps, full_topk_pages)
            return
        if window_pair_only:
            agree_on_error(None if pipe.gate.supports_decoder_windows else
                           f"rank={rank} unqualified compute windows: {pipe.gate.soc} CANN {pipe.gate.cann}", control)
        prime = pipe.capture_group("serial", frames[0])[0]
        modes = DMA_MODES if host_dma else WINDOW_PAIR if window_pair_only else MODES
        arms = {mode: pipe.capture_group(mode, frames[1]) for mode in modes}
        first_hidden = pipe.frame_inputs[frames[1][0].data_ptr()][0]
        reference_hidden = [first_hidden.clone() for _ in LAYERS]
        reference = pipe.capture_group("serial", frames[1], reference_hidden=reference_hidden)
        first_cpu = first_hidden.cpu()
        failures = []
        for mode in modes:
            try:
                check_replay(pipe, mode, arms[mode], prime, expected, reference, reference_hidden, first_cpu, control)
            except ReplayParityError as exc:
                failures.append(str(exc))
        if failures:
            raise ReplayParityError("\n".join(failures))
        if host_dma:
            # Same executable graph, different device plan. Retain each
            # frame's final current-KV entry, which is outside the CPU history.
            dest = frames[1][0][..., :205]
            saved = dest.clone()
            dest.copy_(frames[0][0][..., :205])
            try:
                check_replay(pipe, "host_dma_zero_misses", arms["host_dma"], prime,
                             [set() for _ in expected], reference, reference_hidden, first_cpu, control)
            finally:
                dest.copy_(saved)
        local_misses = [None] * 4
        dist.all_gather_object(local_misses, sum(map(len, expected)), group=control)
        assert sum(local_misses) == args.requests * 410
        graphs = {mode: arm[0] for mode, arm in arms.items()}
        if host_dma:
            from summarize_sfa_host_dma import print_native_samples, report_pair, summarize_dma

            gathered = measure_graphs(pipe, prime, graphs, control, experiments=(DMA_MODES,))
            folder = [mkdtemp(prefix="dcp-host-dma-", dir=Path.cwd()) if rank == 0 else None]
            dist.broadcast_object_list(folder, src=0, group=control)
            directory = Path(folder[0])
            if rank == 0:
                report_pair(gathered, local_misses, directory)
            # Timing above used plain production jobs. Add device join markers
            # and host clocks only to separate diagnostic graph captures.
            pipe.mark_joins = True
            samples = {mode: dict(samples={}, h2d_event_us={}, dma_ranges={}, h2d_api_calls={})
                       for mode in ("host_dma_single", "host_dma")}
            diag = {mode: pipe.capture_group(mode, frames[1])[0] for mode in (samples if timing_only else DMA_PROFILES)}

            def record_sample(pair, mode):
                if mode in samples:
                    job = pipe.dma_groups[mode, True].host_dma.job
                    samples[mode]["samples"][pair] = job.last_sample()
                    samples[mode]["h2d_event_us"][pair] = job.h2d_time_us()
                    samples[mode]["dma_ranges"][pair] = job.dma_ranges()
                    samples[mode]["h2d_api_calls"][pair] = job.h2d_api_calls()

            if timing_only:
                sample_native_dma(pipe, prime, diag, control, record_sample)
            else:
                orders = balanced_orders(DMA_PROFILES, pairs=6)
                schedule = [(i, mode) for i, order in enumerate(orders) for mode in order]
                profile_breakdown(directory, pipe, prime, diag, schedule, control, on_replay=record_sample)
            dma = pipe.dma_groups["host_dma", True].host_dma
            slot_bytes = pipe.workspace.target_slots.numel() * pipe.workspace.target_slots.element_size()
            host = dict(stream=dma.storage[2].stream_id(), **samples["host_dma"], single=samples["host_dma_single"],
                        direct_scratch=True, slot_bytes=slot_bytes,
                        pack_thread_limit=pipe.dma_pool.pack_threads,
                        staging_hbm_bytes=dma.storage[0].numel(),
                        staging_pinned_kv_bytes=len(dma.handles)*dma.lanes*dma.width*(LATENT + ROPE)*2,
                        metadata_bytes=pipe.workspace.miss_tokens.numel() * pipe.workspace.miss_tokens.element_size()
                         + slot_bytes + args.requests * (4 + 8 * len(dma.handles)),
                        miss_id_bytes=pipe.workspace.miss_tokens.numel() * pipe.workspace.miss_tokens.element_size())
            (directory / f"rank{rank}.host.json").write_text(json.dumps(host))
            for mode, values in samples.items():
                print_native_samples(rank, values["samples"], values["h2d_event_us"], mode,
                                     ranges=values["dma_ranges"], calls=values["h2d_api_calls"])
            dist.barrier(group=control)
            if timing_only:
                if rank == 0:
                    print(f"[HOST_DMA] paired timings and native counters: {directory}", flush=True)
                return
            # Export each rank locally, concurrently, and exchange exceptions.
            error = None
            try:
                summarize_dma(directory, rank, schedule, local_misses[rank])
            except Exception as exc:
                error = f"rank={rank}: {type(exc).__name__}: {exc}; raw profile={directory}"
            agree_on_error(error, control)
            if rank == 0:
                print(f"[HOST_DMA] profile and per-replay breakdown: {directory}", flush=True)
            return
        if window_pair_only:
            gathered = measure_graphs(pipe, prime, graphs, control, experiments=(WINDOW_PAIR,))
            if rank == 0:
                old, new = ([max(pair) for pair in zip(*(r[m] for r in gathered), strict=True)] for m in modes)
                delta = [1000 * (a - b) for a, b in zip(old, new, strict=True)]
                print(
                    f"[DCP_WINDOW_PAIR] TP4/DCP4 pieces=8 AIV={CORES} misses={local_misses} "
                    f"group_median_ms={statistics.median(old):.3f}->{statistics.median(new):.3f} "
                    f"paired_mean_saved_us={statistics.mean(delta):+.2f} "
                    f"paired_median_saved_us={statistics.median(delta):+.2f} "
                    f"faster_pairs={sum(d > 0 for d in delta)}/{len(delta)} "
                    f"rank0_grants={pipe.window_order[WINDOW_PAIR[1]]}", flush=True,
                )
            return
        if rank == 0:
            print(
                f"[DCP_PREFETCH] parity=pass TP4/DCP4 requests=16 query_rows=2 group=indexer+A+B+C "
                f"AIV={CORES} grouped_pieces={PIECES} misses_per_rank_per_layer={local_misses} "
                f"shape={config_path if config_path.is_file() else 'GLM reference'} "
                f"HCCL_OP_EXPANSION_MODE={os.getenv('HCCL_OP_EXPANSION_MODE', 'inherit')} "
                f"DCP_HCCL_HOST={os.getenv('VLLM_ASCEND_DCP_HCCL_HOST', '0')} "
                f"windows={pipe.captured_windows}",
                flush=True,
            )

        graphs.update(capture_copy_controls(pipe, arms["grouped_gate"], prime, list(map(len, expected)), control))
        gathered = measure_graphs(pipe, prime, graphs, control) if profile_from is None else None
        if rank == 0 and gathered is not None:
            slowest_rank_report(gathered)
            copy_times = {m: [1000 * max(r[m][i] for r in gathered) for i in range(len(gathered[0][m]))]
                          for m in COPY_MODES}
            print("[DCP_COPY_ONLY] median_us_per_ABC " + " ".join(
                f"{m}={statistics.median(times):.2f}" for m, times in copy_times.items()), flush=True)
            for before, after in zip(COPY_MODES, COPY_MODES[1:]):
                costs = [a - b for a, b in zip(copy_times[after], copy_times[before], strict=True)]
                print(f"[DCP_COPY_ONLY] {before}->{after} paired_added_us_per_ABC={statistics.median(costs):+.2f} "
                      f"slower_pairs={sum(c > 0 for c in costs)}/{len(costs)}", flush=True)
        folder = [mkdtemp(prefix="dcp-prefetch-detail-", dir=Path.cwd()) if rank == 0 else None]
        dist.broadcast_object_list(folder, src=0, group=control)
        directory = Path(folder[0])
        manifest = dict(rank_samples_ms=gathered, modes=list(graphs), layers=LAYERS, misses_per_rank=local_misses,
                        pieces={m: PIECES if m in ("adjacent_16", "grouped_gate", "grouped_no_a2a_window",
                                                   *COPY_MODES[1:]) else 1 for m in graphs},
                        model_shape=str(config_path) if config_path.is_file() else "GLM reference",
                        requests=args.requests, query_rows=QUERY_ROWS, history=args.history, core_limit=CORES,
                        tp=4, dcp=4,
                        row_bytes=(LATENT + ROPE) * 2, unprofiled_pairs=12, profiled_pairs=4,
                        copy_reference="Only A/B/C. Same frozen local misses, 20 cores and side-stream fork/join. "
                                       "copy_16_token adds a single always-open window with one token per slice. "
                                       "copy_16_plan_token uses the prepublished descriptor (publisher excluded). "
                                       "The full grouped_gate graph includes the publisher.")
        gate_orders = [None] * 4
        dist.all_gather_object(gate_orders, pipe.window_order, group=control)
        manifest["windows_by_rank"] = gate_orders
        # Read the published device descriptor after timing. It stores one
        # request prefix then (begin, end, first_request, last_request) per piece.
        descriptors = pipe.copy_control_inputs.plan.cpu().tolist()[args.requests:]
        layouts = [None] * 4
        dist.all_gather_object(layouts, dict(request_misses=list(map(len, expected)),
                                             planned_rows=[b - a for a, b in zip(descriptors[::4], descriptors[1::4])]),
                               group=control)
        assert all(len(layout["planned_rows"]) == PIECES and sum(layout["planned_rows"]) == local_misses[r]
                   for r, layout in enumerate(layouts))
        manifest["rank_layouts"] = layouts
        schedule = []
        for pair in range(manifest["profiled_pairs"]):
            order = list(graphs)
            random.Random(471 + pair).shuffle(order)
            schedule.extend((pair, mode) for mode in order)
        manifest["schedule"] = schedule
        if profile_from is not None:
            source = Path(profile_from).resolve() / "capture.json"
            previous = json.loads(source.read_text())
            manifest["rank_samples_ms"] = prior_timings(previous, manifest)
            manifest["unprofiled_source"] = previous.get("unprofiled_source", str(source))
            if rank == 0:
                print(f"[DCP_DETAIL] reusing unprofiled samples from {manifest['unprofiled_source']}", flush=True)
        if rank == 0:
            (directory / "capture.json").write_text(json.dumps(manifest, indent=2))
            print(f"[DCP_DETAIL] unprofiled samples saved; profiling four replays per mode: {directory}", flush=True)
        profile_breakdown(directory, pipe, prime, graphs, schedule, control)
    # Analyse after collectively releasing graph buffers and the DCP group.
    if rank == 0:
        from summarize_dcp_group_profile import summarize

        summarize(directory)
