# SPDX-License-Identifier: Apache-2.0
"""Compare the actual registered-host copy and HBM scatter on identical DCP misses."""

import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
import torch.distributed as dist
from analyze_decode_layer_gaps import is_copy, is_sfa
from benchmark_sfa_dcp_grouped_prefetch import (
    CORES,
    LAYERS,
    agree_on_error,
    balanced_orders,
    measure_graphs,
    profile_breakdown,
)
from benchmark_sfa_target_preparation import Pipeline
from summarize_dcp_group_profile import duration, native_timelines, trace_ranges
from summarize_sfa_host_dma import hccl_active_us, is_dma, is_scatter, stages
from summarize_sfa_scatter_cost import main_ledger, report_attribution, report_controls

DIRECT = "fused_host_copy_only"
SCATTER = "hbm_scatter_only"
STAGED = "host_dma_indexer_staged"
MATCHED_FUSED = "same_fifo_fused"
PRELOADED = "preloaded_scatter"
LIMIT_US = 10.0


def isolated_durations(tasks, mode):
    wanted, other = (is_scatter, is_copy) if mode == SCATTER else (is_copy, is_scatter)
    kernels = sorted((t for t in tasks if wanted(t)), key=lambda t: t.start)
    if any(other(t) or is_dma(t) or is_sfa(t) for t in tasks):
        raise ValueError(f"{mode}: unexpected hardware DMA, other copy kernel or attention inside isolation interval")
    if len(kernels) != len(LAYERS) or len({t.stream for t in kernels}) != 1:
        raise ValueError(f"{mode}: expected four sequential kernels on one stream, got {len(kernels)}")
    if any(a.stop > b.start for a, b in zip(kernels, kernels[1:])) or any(t.stop <= t.start for t in kernels):
        raise ValueError(f"{mode}: invalid device timestamps")
    return [duration(t) for t in kernels]


def scatter_verdict(rank_samples):
    # Each cell is one layer on one rank. Pooling four ranks/layers can hide a slow consumer.
    us = np.asarray(rank_samples, dtype=float)
    if us.ndim != 3 or us.shape[2] != len(LAYERS) or us.shape[1] < 2 or not np.isfinite(us).all() or (us <= 0).any():
        raise ValueError("expected positive hardware times in rank x repeat x layer order")
    p95 = np.percentile(us, 95, axis=1)
    return p95, bool((p95 <= LIMIT_US).all())


def group_details(tasks, comm, mode, host, pair, rows):
    # Keep exact kernel timing and native CPU counters even if the installed
    # profiler folds a metadata marker or omits an external H2D stream.
    try:
        detail = stages(tasks, mode, host, pair, rows)
    except ValueError as exc:
        if mode == "host_dma":
            matched = sorted(t for t in tasks if is_scatter(t))
            if len(matched) != 4 or len({t.stream for t in matched}) != 1 or any(is_copy(t) for t in tasks):
                raise
            sample = host["samples"][str(pair)]
            stage_costs = {}
            for i, (name, task) in enumerate(zip(LAYERS, matched, strict=True)):
                pack, submit, count, size = sample[2 + i*4 : 6 + i*4]
                if count != rows or size < rows*1152 or task.stop <= task.start:
                    raise
                stage_costs[name] = dict(hbm_scatter_us=duration(task), cpu_pack_us=pack, cpu_dma_submit_us=submit,
                                         h2d_event_us=host["h2d_event_us"][str(pair)][i])
            detail = dict(layers=stage_costs, unresolved=[str(exc)], callback_to_worker_us=sample[0],
                          select_rows_cpu_us=sample[1])
        else:
            copies = sorted(t for t in tasks if is_copy(t))
            tracks = [[t for t in copies if t.stream == stream] for stream in sorted({t.stream for t in copies})]
            if sorted(map(len, tracks)) != [1, 3] or any(is_scatter(t) for t in tasks):
                raise
            indexer, abc = sorted(tracks, key=len)
            costs = {name: {"aiv_host_copy_us": duration(t)} for name, t in zip(LAYERS, indexer + abc, strict=True)}
            detail = dict(layers=costs, unresolved=[str(exc)])
    detail["hccl_active_us_by_type"] = hccl_active_us(comm)
    detail["main_time"] = main_ledger(tasks, mode)
    return detail


def capture_isolated(pipe, dma, payload, mode):
    ids, counts, slots = payload[-3:]

    def enqueue():
        for i, transfer in enumerate(pipe.transfers):
            if mode == DIRECT:
                transfer.load(ids, counts, slots, max_aiv_cores=CORES)
            else:
                # The packet and ready word were populated by a completed production
                # staged replay. The binding inserts a ready wait; its device task
                # is excluded from kernel timing. No begin(), host callback or H2D.
                dma.job.scatter(i, CORES, dma.storage[0][i], slots, *pipe.layer_caches[i])

    enqueue()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    pipe.graphs.append(graph)
    with torch.npu.graph(graph):
        enqueue()
    return graph


class PreloadedKV:
    """Benchmark control. Reuse the staged job's ready word, stream, addresses and four joins."""

    def __init__(self, dma, mode):
        self.dma, self.mode = dma, mode

    def begin(self, payload):
        # The fixed target for this trial has already been packed and copied to HBM.
        return None

    def complete_layer(self, i, edge):
        if self.mode == PRELOADED:
            self.dma.complete_layer(i, edge)
        else:
            # The native scatter binding starts with this identical ready-word wait.
            self.dma.job.wait_layer(i)
            edge.transfer.load(*edge.payload, max_aiv_cores=edge.max_aiv_cores)


def capture_matched_controls(pipe, frame, prime, staged, control):
    def replay(graph):
        pipe.reset()
        prime.replay()
        graph.replay()
        torch.npu.synchronize()

    replay(staged[0])
    ids, counts, slots = (t.cpu() for t in staged[2][-3:])
    mask = torch.arange(slots.shape[1]) < counts.reshape(-1, 1)
    agree_on_error(None if mask.any() else f"rank={pipe.args.rank}: preloaded target has no KV rows", control)
    group = pipe.dma_groups[STAGED, False]
    original = group.host_dma
    graphs = {}
    for mode in (MATCHED_FUSED, PRELOADED):
        try:
            group.host_dma = PreloadedKV(original, mode)
            arm = pipe.capture_group(STAGED, frame)
        finally:
            group.host_dma = original
        # Only the normal four-layer staged arm writes the arena. Reset and
        # serial prime change the scratch/residency, preserving the ready packet.
        replay(arm[0])
        err = None
        try:
            candidate_ids, candidate_counts, candidate_slots = (t.cpu() for t in arm[2][-3:])
            torch.testing.assert_close(candidate_counts, counts, rtol=0, atol=0)
            torch.testing.assert_close(candidate_ids[mask], ids[mask], rtol=0, atol=0)
            torch.testing.assert_close(candidate_slots[mask], slots[mask], rtol=0, atol=0)
            pipe.current_outputs = arm[2]
            for i, caches in enumerate(pipe.layer_caches):
                Pipeline.check_transfer(pipe, caches=caches, source_layer=i)
        except Exception as exc:
            err = f"rank={pipe.args.rank} {mode} preloaded KV parity: {exc}"
        agree_on_error(err, control)
        graphs[mode] = arm[0]
    return graphs


def compare_scatter(pipe, frames, expected, control):
    rank = pipe.args.rank
    prime = pipe.capture_group("serial", frames[0])[0]
    adjacent_arm = pipe.capture_group("adjacent", frames[1])
    staged_arm = pipe.capture_group(STAGED, frames[1])
    arms = {"adjacent": adjacent_arm[0],
            **capture_matched_controls(pipe, frames[1], prime, staged_arm, control), STAGED: staged_arm[0]}
    times = measure_graphs(pipe, prime, arms, control, experiments=(tuple(arms),))
    critical = {mode: np.max([r[mode] for r in times], axis=0) for mode in arms}
    ms_by_rank = [{("host_dma" if m == STAGED else m): r[m] for m in arms} for r in times]
    if rank == 0:
        saved = critical["adjacent"] - critical[STAGED]
        print(f"[SCATTER_GROUP] unprofiled slowest_rank_mean_ms/indexer+A+B+C "
              f"adjacent={critical['adjacent'].mean():.4f} staged={critical[STAGED].mean():.4f} "
              f"paired_saved_ms={saved.mean():+.4f} staged_faster={np.count_nonzero(saved > 0)}/{len(saved)} "
              "service_TPOT=unmeasured", flush=True)
        report_controls(ms_by_rank)

    pipe.mark_joins = True
    adjacent = pipe.capture_group("adjacent", frames[1])
    staged = pipe.capture_group(STAGED, frames[1])
    pipe.reset()
    prime.replay()
    staged[0].replay()
    torch.npu.synchronize()
    frozen = (*staged[2][:3], *(t.contiguous().clone() for t in staged[2][-3:]))
    dma = pipe.dma_groups[STAGED, True].host_dma
    rows = sum(map(len, expected))
    error = None
    try:
        ids, counts, slots = (t.cpu() for t in frozen[-3:])
        for lane, want in enumerate(expected):
            assert int(counts[lane]) == len(want) and set(ids[lane, :len(want)].tolist()) == want
        valid = torch.arange(slots.shape[1])[None, :] < counts.reshape(-1, 1)
        assert rows > 0 and slots[valid].unique().numel() == rows
        registers = dma.job.last_sample()
        assert list(registers[4:18:4]) == [rows] * 4
        # Independently verify both kernels from poisoned destinations.
        graphs = {"adjacent": adjacent[0], "host_dma": staged[0]}
        pipe.current_outputs = frozen
        for mode in (DIRECT, SCATTER):
            graphs[mode] = capture_isolated(pipe, dma, frozen, mode)
            pipe.reset()
            graphs[mode].replay()
            torch.npu.synchronize()
            for layer, caches in enumerate(pipe.layer_caches):
                Pipeline.check_transfer(pipe, caches=caches, source_layer=layer)
    except Exception as exc:
        error = f"rank={rank} isolate KV parity: {type(exc).__name__}: {exc}"
    agree_on_error(error, control)

    folder = [mkdtemp(prefix="dcp-scatter-cost-", dir=Path.cwd()) if rank == 0 else None]
    dist.broadcast_object_list(folder, src=0, group=control)
    directory = Path(folder[0])
    if rank == 0:
        (directory / "unprofiled.json").write_text(json.dumps(ms_by_rank), encoding="utf-8")
    ids = frozen[-3]
    host = dict(direct_scratch=False, samples={}, h2d_event_us={}, stream=dma.storage[2].stream_id(),
                metadata_bytes=ids.numel() * ids.element_size() + dma.lanes * (4 + 8 * len(dma.handles)))

    def record(pair, mode):
        if mode == "host_dma":
            host["samples"][str(pair)] = dma.job.last_sample()
            host["h2d_event_us"][str(pair)] = dma.job.h2d_time_us()

    schedule = [(i, m) for i, order in enumerate(balanced_orders(tuple(graphs), pairs=12)) for m in order]
    profile_breakdown(directory, pipe, prime, graphs, schedule, control, on_replay=record)
    wall = json.loads((directory / f"rank{rank}.ranges.json").read_text())
    details = {mode: [] for mode in graphs}
    error = None
    try:
        native = native_timelines(directory, rank, None)
        for pair, mode, method, tasks, comm in trace_ranges(
            directory / f"rank{rank}.trace.json", schedule, native=native, wall_ranges=wall,
            retrieval_task=lambda t: is_copy(t) or is_scatter(t) or is_sfa(t),
        ):
            if not tasks:
                raise ValueError(f"{mode} pair {pair}: {method}")
            if mode in (DIRECT, SCATTER):
                details[mode].append(isolated_durations(tasks, mode))
            else:
                details[mode].append(group_details(tasks, comm, mode, host, pair, rows))
        (directory / f"rank{rank}.scatter.json").write_text(json.dumps(details, indent=2))
    except Exception as exc:
        error = f"rank={rank} scatter trace {directory}: {type(exc).__name__}: {exc}"
    agree_on_error(error, control)
    all_ranks = [None] * dist.get_world_size(control)
    dist.all_gather_object(all_ranks, (rows, details), group=control)
    if rank == 0:
        report_scatter(all_ranks, directory)
        report_attribution([detail for _, detail in all_ranks], (critical["adjacent"].mean(), critical[STAGED].mean()))


def report_scatter(all_ranks, directory):
    p95, passed = scatter_verdict([result[SCATTER] for _, result in all_ranks])
    for rank, (rows, result) in enumerate(all_ranks):
        for mode in ("adjacent", "host_dma"):
            samples = result[mode]
            fields = ("front_core_total_us",) if mode == "adjacent" else (
                "front_core_total_us", "metadata_d2h_active_us", "callback_to_worker_us", "select_rows_cpu_us",
            )
            group_costs = [f"{k}={np.mean([d[k] for d in samples]):.2f}" if all(k in d for d in samples)
                           else f"{k}=unresolved" for k in fields]
            print(f"[SCATTER_GROUP_STAGE] rank={rank} mode={mode} mean " + " ".join(group_costs), flush=True)
        for i, layer in enumerate(LAYERS):
            fused = np.asarray(result[DIRECT])[:, i]
            pure = np.asarray(result[SCATTER])[:, i]
            in_graph = [d["layers"][layer] for d in result["host_dma"]]
            baseline = [d["layers"][layer]["aiv_host_copy_us"] for d in result["adjacent"]]
            print(f"[SCATTER_KERNEL] rank={rank} layer={layer} rows={rows} cap_AIV={CORES} repeats={len(pure)} "
                  f"fused_host_copy_p50/p95_us={np.median(fused):.2f}/{np.percentile(fused, 95):.2f} "
                  f"HBM_scatter_p50/p95_us={np.median(pure):.2f}/{p95[rank, i]:.2f} "
                  f"in_group_fused_p95_us={np.percentile(baseline, 95):.2f} "
                  f"in_group_scatter_p95_us={np.percentile([d['hbm_scatter_us'] for d in in_graph], 95):.2f}",
                  flush=True)
            fields = ("cpu_pack_us", "cpu_dma_submit_us", "h2d_active_us", "h2d_event_us", "hbm_scatter_us",
                      "consumer_wait_us", "kv_pending_us")
            costs = [f"{key}={np.mean([d[key] for d in in_graph]):.2f}" if all(key in d for d in in_graph)
                     else f"{key}=unresolved" for key in fields]
            print(f"[SCATTER_STAGE] rank={rank} layer={layer} mean " + " ".join(costs), flush=True)
    print(f"[SCATTER_LIMIT] isolated_all_rank_layer_p95_le_10us={passed} worst_p95_us={p95.max():.2f} "
          f"device_samples={directory}/rank*.scatter.json", flush=True)
