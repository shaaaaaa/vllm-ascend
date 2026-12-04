# SPDX-License-Identifier: Apache-2.0
"""Paired TP4/DCP4 measurements with the original indexer in all three arms."""

import json
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from analyze_decode_layer_gaps import is_copy, is_sfa
from benchmark_sfa_dcp_grouped_prefetch import (
    LAYERS,
    agree_on_error,
    balanced_orders,
    check_replay,
    measure_graphs,
    profile_breakdown,
)
from benchmark_sfa_target_preparation import LATENT, ROPE
from summarize_dcp_group_profile import native_timelines, trace_ranges
from summarize_sfa_host_dma import is_scatter
from summarize_sfa_scatter_cost import main_ledger

ORIGINAL, DUMMY, DMA = MODES = ("adjacent", "adjacent_dummy", "host_dma_abc")
ABC = LAYERS[1:]


def capture_arms(pipe, target):
    original = pipe.capture_group(ORIGINAL, target)
    # Replace just the three edge.load calls during eager warmup and capture.
    # The original side stream, fork, done records and consumer waits stay in the graph.
    with ExitStack() as stack:
        noops = [stack.enter_context(patch.object(t, "load", return_value=None)) for t in pipe.transfers[1:]]
        dummy = pipe.capture_group(ORIGINAL, target)
        assert [noop.call_count for noop in noops] == [2, 2, 2], "expected one call per ABC layer in each forward"
    dma = pipe.capture_group(DMA, target)
    return {ORIGINAL: original, DUMMY: dummy, DMA: dma}


class SeededPrime:
    """Restore the captured bytes at miss destinations while preserving the resident planner."""

    def __init__(self, prime, caches, slots, counts):
        self.prime = prime
        slots, counts = slots.cpu(), counts.cpu()
        if counts.shape != (slots.shape[0],) or ((counts < 0) | (counts > slots.shape[1])).any():
            raise ValueError("invalid miss counts for the target slots")
        rows = slots[torch.arange(slots.shape[1]) < counts[:, None]].long()
        if not rows.numel() or rows.unique().numel() != rows.numel():
            raise ValueError("expected nonempty, distinct target KV slots")
        self.rows = rows.to(caches[0][0].device)
        self.planes = []
        for layer in caches:
            for plane in layer:
                dest = plane.view(-1, plane.shape[-1])
                if rows.min() < 0 or rows.max() >= len(dest):
                    raise ValueError("target KV slot outside scratch")
                self.planes.append((dest, dest.index_select(0, self.rows)))

    def replay(self):
        self.prime.replay()
        # Called before the timing events / profiler range for each arm. No host KV reads here.
        for dest, saved in self.planes:
            dest.index_copy_(0, self.rows, saved)


def report_times(scope, samples, unit):
    original, dummy, dma = (np.asarray(samples[m], dtype=float) for m in MODES)
    if not len(original) or not (original.shape == dummy.shape == dma.shape):
        raise ValueError("expected equally many paired samples for all three arms")
    print(
        f"[ABC_TRANSFER] {scope} mean_{unit} original={original.mean():.4f} dummy={dummy.mean():.4f} "
        f"dma={dma.mean():.4f} pairs={len(original)}",
        flush=True,
    )
    for name, diffs in (
        ("original_minus_dummy", original - dummy),
        ("original_minus_dma", original - dma),
        ("dma_minus_dummy", dma - dummy),
    ):
        print(
            f"[ABC_TRANSFER] {scope} {name}_{unit} mean={diffs.mean():+.4f} median={np.median(diffs):+.4f} "
            f"positive_pairs={np.count_nonzero(diffs > 0)}/{len(diffs)}",
            flush=True,
        )


def report_abc(ranks):
    sizes = {len(r[m]) for r in ranks for m in MODES}
    if len(ranks) != 4 or len(sizes) != 1 or 0 in sizes:
        raise ValueError("expected four ranks with matched replay counts")
    n = sizes.pop()
    complete = [i for i in range(n) if all(r[m][i].get("abc_us") is not None for r in ranks for m in MODES)]
    print(f"[ABC_TRANSFER] profiled max_rank_local A_join_to_C_end matched={len(complete)}/{n}", flush=True)
    if complete:
        # The per-layer contributions come from the same slowest whole ABC tail in each arm/replay.
        critical = {
            m: [max((r[m][i]["abc_us"] for r in ranks), key=lambda tail: sum(tail.values())) for i in complete]
            for m in MODES
        }
        report_times("profiled_ABC", {m: [sum(t.values()) for t in critical[m]] for m in MODES}, "us")
        for layer in ABC:
            old, dummy, dma = (mean(t[layer] for t in critical[m]) for m in MODES)
            print(
                f"[ABC_LAYER] {layer} mean_us original={old:.2f} dummy={dummy:.2f} dma={dma:.2f} "
                f"original_minus_dummy={old - dummy:+.2f} original_minus_dma={old - dma:+.2f}",
                flush=True,
            )
    print(
        "[ABC_JOIN] kernel_us measures fused host copy / no copy / HBM scatter; pending_us is KV late at consumption",
        flush=True,
    )
    for rank, info in enumerate(ranks):
        for layer in ABC:
            common = [i for i in range(n) if all(layer in info[m][i]["abc_wait"] for m in MODES)]
            fields = []
            if common:
                for field in ("join_us", "pending_us", "kernel_us"):
                    values = (mean(info[m][i]["abc_wait"][layer][field] for i in common) for m in MODES)
                    fields.append(field + "=" + "/".join(f"{v:.2f}" for v in values))
            host = info[DMA]
            for field in ("cpu_pack_us", "cpu_submit_us", "h2d_event_us"):
                fields.append(f"{field}={mean(r['host'][layer][field] for r in host):.2f}")
            print(
                f"[ABC_JOIN] rank={rank} layer={layer} matched={len(common)}/{n} mean(original/dummy/dma) "
                + " ".join(fields),
                flush=True,
            )


def profile_abc(pipe, primes, frame, expected_rows, control, directory):
    rank = pipe.args.rank
    pipe.mark_joins = True
    graphs = {mode: arm[0] for mode, arm in capture_arms(pipe, frame).items()}
    group = pipe.dma_groups[DMA, True]
    assert group.indexer_edge is None and not group.host_dma.direct
    job = group.host_dma.job
    host = {}

    def record(pair, mode):
        if mode == DMA:
            sample = job.last_sample()
            h2d = job.h2d_time_us()
            layers = {}
            for i, (name, elapsed) in enumerate(zip(ABC, h2d, strict=True)):
                pack, submit, rows, wire_bytes = sample[2 + 4 * i : 6 + 4 * i]
                if rows != expected_rows or wire_bytes < rows * (LATENT + ROPE) * 2:
                    raise ValueError(f"{name}: expected {expected_rows} real K/PE rows, got {rows}, {wire_bytes} B")
                layers[name] = dict(cpu_pack_us=pack, cpu_submit_us=submit, h2d_event_us=elapsed, rows=rows)
            host[pair] = layers

    schedule = [(i, m) for i, order in enumerate(balanced_orders(MODES, pairs=6)) for m in order]
    profile_breakdown(directory, pipe, primes, graphs, schedule, control, on_replay=record)
    data = {m: [] for m in MODES}
    error = None
    try:
        wall = json.loads((directory / f"rank{rank}.ranges.json").read_text())
        paths = native_timelines(directory, rank, None)
        for pair, mode, source, tasks, _ in trace_ranges(
            directory / f"rank{rank}.trace.json",
            schedule,
            native=paths,
            wall_ranges=wall,
            retrieval_task=lambda t: is_sfa(t) or is_scatter(t) or is_copy(t),
        ):
            sample = main_ledger(tasks, mode)
            if "unresolved" in sample:
                raise ValueError(f"pair={pair} {source}: {sample['unresolved']}")
            if pair != len(data[mode]):
                raise ValueError(f"unexpected pair={pair} for {mode}")
            if mode == DMA:
                sample["host"] = host[pair]
            data[mode].append(sample)
        (directory / f"rank{rank}.abc.json").write_text(json.dumps(data), encoding="utf-8")
    except Exception as exc:
        error = f"rank={rank} ABC profile {directory}: {exc}"
    agree_on_error(error, control)
    gathered = [None] * 4
    dist.all_gather_object(gathered, data, group=control)
    if rank == 0:
        report_abc(gathered)


def compare_abc_transfer(pipe, frames, expected, control, *, timing_only=False):
    rank = pipe.args.rank
    prime = pipe.capture_group("serial", frames[0])[0]
    arms = capture_arms(pipe, frames[1])
    group = pipe.dma_groups[DMA, False]
    assert group.indexer_edge is None and not group.host_dma.direct
    # Freeze the real target placements before the next prime overwrites the plan.
    pipe.reset()
    prime.replay()
    arms[ORIGINAL][0].replay()
    torch.npu.synchronize()
    counts, slots = (tensor.cpu() for tensor in arms[ORIGINAL][2][-2:])
    error = None
    try:
        assert counts.tolist() == [len(lane) for lane in expected]
        target_prime = SeededPrime(prime, pipe.layer_caches[1:], slots, counts)
    except Exception as exc:
        error = f"rank={rank} snapshot of target ABC rows: {exc}"
    agree_on_error(error, control)
    # All three arms touch exactly the same rows outside timing. In the real
    # arms those rows retain the original primed bytes; only the dummy gets target KV.
    pipe.reset()
    prime.replay()
    original_prime = SeededPrime(prime, pipe.layer_caches[1:], slots, counts)
    primes = {ORIGINAL: original_prime, DUMMY: target_prime, DMA: original_prime}

    first = pipe.frame_inputs[frames[1][0].data_ptr()][0]
    reference_hidden = [first.clone() for _ in LAYERS]
    reference = pipe.capture_group("serial", frames[1], reference_hidden=reference_hidden)
    first_cpu = first.cpu()
    for mode, arm in arms.items():
        # The two real transfers must populate KV from ordinary priming as well.
        check_replay(
            pipe,
            mode,
            arm,
            target_prime if mode == DUMMY else prime,
            expected,
            reference,
            reference_hidden,
            first_cpu,
            control,
        )

    rows_by_rank = [None] * 4
    rows = sum(map(len, expected))
    dist.all_gather_object(rows_by_rank, rows, group=control)
    assert sum(rows_by_rank) == pipe.args.requests * 410
    graphs = {m: arm[0] for m, arm in arms.items()}
    gathered = measure_graphs(pipe, primes, graphs, control, experiments=(MODES,))
    paths = [mkdtemp(prefix="dcp-abc-transfer-", dir=Path.cwd()) if rank == 0 else None]
    dist.broadcast_object_list(paths, src=0, group=control)
    directory = Path(paths[0])
    if rank == 0:
        (directory / "unprofiled.json").write_text(json.dumps(gathered), encoding="utf-8")
        print(
            f"[ABC_TRANSFER] TP4/DCP4 rows_per_layer_by_rank={rows_by_rank} indexer=original_inline "
            f"dummy=ABC_only service_TPOT=unmeasured directory={directory}",
            flush=True,
        )
        critical = {m: [max(pair) for pair in zip(*(r[m] for r in gathered), strict=True)] for m in MODES}
        report_times("unprofiled_four_layer_group", critical, "ms")
    if not timing_only:
        profile_abc(pipe, primes, frames[1], rows, control, directory)
