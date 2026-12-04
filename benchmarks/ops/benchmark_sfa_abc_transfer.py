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


def capture_dummy(pipe, mode, frame):
    # Skip the three historical KV loads. An adjacent replay keeps its original fork and joins.
    with ExitStack() as stack:
        noops = [stack.enter_context(patch.object(t, "load", return_value=None)) for t in pipe.transfers[1:]]
        arm = pipe.capture_group(mode, frame)
        assert [noop.call_count for noop in noops] == [2, 2, 2], "expected one call per ABC layer in each forward"
    return arm


def capture_arms(pipe, target):
    return {
        ORIGINAL: pipe.capture_group(ORIGINAL, target),
        DUMMY: capture_dummy(pipe, ORIGINAL, target),
        DMA: pipe.capture_group(DMA, target),
    }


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
    dummy_prime = capture_dummy(pipe, "serial", frames[0])[0]
    primes = {ORIGINAL: prime, DUMMY: dummy_prime, DMA: prime}
    arms = capture_arms(pipe, frames[1])
    group = pipe.dma_groups[DMA, False]
    assert group.indexer_edge is None and not group.host_dma.direct

    first = pipe.frame_inputs[frames[1][0].data_ptr()][0]
    reference_hidden = [first.clone() for _ in LAYERS]
    reference = pipe.capture_group("serial", frames[1], reference_hidden=reference_hidden)
    first_cpu = first.cpu()
    for mode, arm in arms.items():
        if mode == DUMMY:
            # Warm the graph with the same unchecked scratch contents it will see during timing.
            pipe.reset()
            dummy_prime.replay()
            arm[0].replay()
            torch.npu.synchronize()
        else:
            check_replay(pipe, mode, arm, prime, expected, reference, reference_hidden, first_cpu, control)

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
            f"dummy=ABC_only dummy_KV=as_is dummy_output=unchecked service_TPOT=unmeasured directory={directory}",
            flush=True,
        )
        critical = {m: [max(pair) for pair in zip(*(r[m] for r in gathered), strict=True)] for m in MODES}
        report_times("unprofiled_four_layer_group", critical, "ms")
    if not timing_only:
        profile_abc(pipe, primes, frames[1], rows, control, directory)
