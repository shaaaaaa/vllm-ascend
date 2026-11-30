# SPDX-License-Identifier: Apache-2.0
"""Four-rank DCP latency of one indexer-output + three shared-top-k consumers."""

import itertools
import json
import math
import os
import random
import statistics
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.distributed as dist
from benchmark_sfa_dcp_query_first import QueryFirstPipeline
from benchmark_sfa_target_preparation import BLOCK, LATENT, QUERY_ROWS, ROPE, TOPK, Pipeline, Sources

MODES = ("serial", "adjacent", "grouped_no_a2a_window", "grouped_gate")
CORES, PIECES = 20, 16
LAYERS = ("indexer", "A", "B", "C")


class LayerValues(NamedTuple):
    attention: torch.Tensor
    projection: torch.Tensor  # TP sum in the timed graph, local contribution in the reference graph.
    hidden: torch.Tensor
    router: torch.Tensor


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
    for baseline in ("serial", "adjacent", "grouped_no_a2a_window"):
        diffs = [old - new for old, new in zip(times[baseline], times["grouped_gate"], strict=True)]
        faster, slower = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        n = faster + slower
        # Two-sided exact sign test. Direction refers to whole-group latency.
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(faster, slower) + 1)) / 2**n)
        verdict = "mixed" if p >= 0.05 else ("faster" if faster > slower else "slower")
        pct = statistics.median(100 * delta / old for delta, old in zip(diffs, times[baseline], strict=True))
        print(
            f"[DCP_PREFETCH] grouped_gate_vs_{baseline} verdict={verdict} "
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
    def __init__(self, args, inputs, sources, dcp_group):
        from vllm_ascend.compilation.sfa_retrieval_overlap import CopyGate, RetrievalEdge, SharedPrefetchGroup

        super().__init__(args, inputs, sources[0], dcp_group, candidate=False)
        for layer, transfer in enumerate(self.transfers):
            transfer.bind_batch(sources[layer].sources, 0)
        side = torch.npu.Stream(device=self.device)
        self.gate = CopyGate(self.device)
        self.adjacent, grouped = [], []
        for transfer, dest in zip(self.transfers[1:], self.layer_caches[1:], strict=True):
            self.adjacent.append(RetrievalEdge(side, transfer, dest, max_aiv_cores=CORES))
            grouped.append(RetrievalEdge(side, transfer, dest, max_aiv_cores=CORES, pieces=PIECES, gate=self.gate))
        self.prefetch = SharedPrefetchGroup(tuple(grouped), self.workspace.miss_tokens.shape[1])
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

    def forward_group(self, mode, frame, *, reference_hidden=None):
        from vllm.forward_context import override_forward_context

        from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
        from vllm_ascend.compilation.sfa_copy_windows import current_gate, qkv_grant_fits
        from vllm_ascend.ops.triton.sfa_dcp import execute_sfa_dcp
        from vllm_ascend.patch.worker.patch_unquantized_gemm import sfa_router_gemm

        grouped = mode in ("grouped_gate", "grouped_no_a2a_window")
        edges = self.prefetch.edges if grouped else (self.adjacent if mode == "adjacent" else ())
        router_edges = {str(i): edge for i, edge in enumerate(edges)} if grouped else {}
        context = SimpleNamespace(sfa_copy_gate=self.gate if grouped else None, sfa_router_copy_edges=router_edges)
        hidden, cos, sin, current_slots = self.frame_inputs[frame[0].data_ptr()]
        results = []
        with override_forward_context(context):
            for layer, impl in enumerate(self.projectors):
                incoming = edges[layer - 1] if layer and edges else None
                outgoing = edges[layer] if layer < len(edges) else None
                if grouped and incoming is not None and qkv_grant_fits(current_gate(), hidden, impl.qkv.weight):
                    qkv = incoming.join(impl.qkv, hidden)[0]
                else:
                    if incoming is not None:
                        incoming.join()
                    qkv = impl.qkv(hidden)[0]
                q_c, kv = qkv.split((self.args.q_rank, LATENT + ROPE), dim=-1)
                q_c = self.rms_norm(q_c, self.norm_weight, epsilon=1e-6)[0]
                caches = self.layer_caches[layer]
                impl.exec_kv(kv, cos, sin, caches, current_slots, None)
                q, rope = impl._q_proj_and_k_up_proj(q_c, prefetch_pending=grouped and incoming is not None)
                rope = impl.rope_single(rope, cos, sin)
                if layer == 0:
                    _, _, topk, selected, counts, slots = self.prepare(frame)
                    if grouped:
                        self.prefetch.launch(selected, self.bridge[4], slots, producer_counts=counts)
                if incoming is None:
                    self.transfers[layer].load(selected, counts, slots, max_aiv_cores=CORES)
                prefetch = None
                if mode in ("adjacent", "grouped_gate") and outgoing is not None:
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
                results.append(LayerValues(attention, projected, hidden, logits))
        assert all(not edge.pending_join for edge in edges)
        if grouped:
            assert self.gate.pending == 0 and not self.gate.open
            assert all({"vup", "router"} <= edge.windows_used for edge in edges)
        return results, (q, rope, topk, selected, counts, slots)

    def capture_group(self, mode, frame, *, reference_hidden=None):
        self.forward_group(mode, frame, reference_hidden=reference_hidden)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        self.graphs.append(graph)
        prior = self.gate.counts.copy()
        with torch.npu.graph(graph):
            results, payload = self.forward_group(mode, frame, reference_hidden=reference_hidden)
        if mode in ("grouped_no_a2a_window", "grouped_gate"):
            windows = self.gate.counts - prior
            assert all(windows[name] == 3 for name in ("vup", "router", "drain"))
            assert windows["dcp_all_to_all"] == (3 if mode == "grouped_gate" else 0)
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
        actual = [LayerValues(*(t.cpu() for t in layer)) for layer in results]
        actual_plan = Pipeline.snapshot(pipeline, include_cache=False)
        for buf, layer in zip(reference_hidden, results, strict=True):
            buf.copy_(layer.hidden)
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


def run_group_latency(root, control):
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
        history=8192,
        live_tokens=127,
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
        pipe = GroupPipeline(args, (frames, rows.to(device), ends.to(device)), pages, group)
        cleanup.callback(pipe.close)
        prime = pipe.capture_group("serial", frames[0])[0]
        arms = {mode: pipe.capture_group(mode, frames[1]) for mode in MODES}
        first_hidden = pipe.frame_inputs[frames[1][0].data_ptr()][0]
        reference_hidden = [first_hidden.clone() for _ in LAYERS]
        reference = pipe.capture_group("serial", frames[1], reference_hidden=reference_hidden)
        first_cpu = first_hidden.cpu()
        failures = []
        for mode in MODES:
            try:
                check_replay(pipe, mode, arms[mode], prime, expected, reference, reference_hidden, first_cpu, control)
            except ReplayParityError as exc:
                failures.append(str(exc))
        if failures:
            raise ReplayParityError("\n".join(failures))
        local_misses = [None] * 4
        dist.all_gather_object(local_misses, sum(map(len, expected)), group=control)
        assert sum(local_misses) == args.requests * 410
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

        samples = {mode: [] for mode in MODES}
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        end.synchronize()
        rendezvous = torch.zeros(1, device=device)
        # Each arm occupies each position equally often. Restore the same
        # resident/copy state for every measured replay, including the last pair.
        # In four rotations every arm precedes every other arm once, and
        # occurs once in each position. Three blocks give 12 paired replays.
        orders = [
            tuple(MODES[(start + offset) % 4] for offset in (0, 1, 3, 2))
            for start in range(4)
        ] * 3
        random.Random(19).shuffle(orders)
        for order in orders:
            for mode in order:
                pipe.reset()
                prime.replay()
                torch.npu.synchronize()
                dist.barrier(group=control)
                dist.all_reduce(rendezvous)
                start.record()
                arms[mode][0].replay()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)
                assert math.isfinite(elapsed) and elapsed > 0
                samples[mode].append(elapsed)
        gathered = [None] * 4
        dist.all_gather_object(gathered, samples, group=control)
        if rank == 0:
            slowest_rank_report(gathered)
