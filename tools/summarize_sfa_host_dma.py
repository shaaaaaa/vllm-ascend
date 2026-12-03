# SPDX-License-Identifier: Apache-2.0
"""Read the diagnostic replays of the TP4 grouped host DMA test. Times in us."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_decode_layer_gaps import is_copy
from summarize_dcp_group_profile import WAITS, coalesce, collective, duration, native_timelines, trace_ranges

LAYERS = "ABC"
CORE = {
    "AI_CORE",
    "AI_VECTOR_CORE",
    "MIX_AIC",
    "MIX_AIV",
    "KERNEL_AICORE",
    "KERNEL_AIVEC",
    "KERNEL_MIX_AIC",
    "KERNEL_MIX_AIV",
}


def report_pair(gathered, misses, directory):
    old, grouped, new = (
        [max(pair) for pair in zip(*(r[m] for r in gathered), strict=True)]
        for m in ("adjacent", "grouped_aiv", "host_dma")
    )
    delta = [1000 * (a - b) for a, b in zip(old, new, strict=True)]
    wins, losses = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
    n = wins + losses
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    verdict = "mixed" if p >= 0.05 else "faster" if wins > losses else "slower"
    print(
        f"[HOST_DMA] {verdict} slowest_rank_ms/group adjacent={statistics.mean(old):.4f} "
        f"dma={statistics.mean(new):.4f} paired_saved_us/group={statistics.mean(delta):+.2f} "
        f"median_saved_us={statistics.median(delta):+.2f} faster_pairs={wins}/{len(delta)} sign_p={p:.4f} "
        f"local_misses/layer={misses} service_TPOT=unmeasured",
        flush=True,
    )
    dma_only = [1000 * (a - b) for a, b in zip(grouped, new, strict=True)]
    print(
        f"[HOST_DMA_CONTROL] same indexer fork and ABC joins grouped_aiv={statistics.mean(grouped):.4f} ms/group "
        f"dma={statistics.mean(new):.4f} ms/group paired_DMA_saved_us={statistics.mean(dma_only):+.2f} "
        f"faster_pairs={sum(d > 0 for d in dma_only)}/{len(dma_only)}",
        flush=True,
    )
    pack_saved = None
    if "host_dma_single" in gathered[0]:
        single = [max(pair) for pair in zip(*(r["host_dma_single"] for r in gathered), strict=True)]
        pack_saved = [1000 * (a - b) for a, b in zip(single, new, strict=True)]
        print(
            f"[HOST_DMA_PACK] same DMA graph single_ms/group={statistics.mean(single):.4f} "
            f"configured_ms/group={statistics.mean(new):.4f} "
            f"paired_saved_us/group={statistics.mean(pack_saved):+.2f} "
            f"faster_pairs={sum(v > 0 for v in pack_saved)}/{len(pack_saved)}",
            flush=True,
        )
    (directory / "pair.json").write_text(
        json.dumps(
            dict(
                rank_samples_ms=gathered,
                paired_saved_us=delta,
                dma_vs_grouped_us=dma_only,
                pack_vs_single_us=pack_saved,
                misses=misses,
                sign_p=p,
                verdict=verdict,
            ),
            indent=2,
        )
    )


def is_dma(t):
    return t.kind in {"PCIE_DMA_SQE", "SDMA_SQE", "MEMCPY_ASYNC"} or "memcpy" in t.name.lower()


def compute_times(tasks):
    result = Counter()
    for t in tasks:
        if t.kind in CORE and not is_copy(t):
            result[t.name] += duration(t)
    return dict(result)


def hccl_active_us(tracks):
    by_type = defaultdict(list)
    for track in tracks.values():
        for task in track:
            kind = collective(task.name)
            if kind:
                by_type[kind].append((task.start, task.stop))
    return {k: interval_union_us(v) for k, v in by_type.items()}


def interval_union_us(intervals):
    total, end = 0, -1
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total / 1000


def intersect_core_us(burst, main):
    intervals = (
        (max(a.start, b.start), min(a.stop, b.stop))
        for a in burst
        for b in main
        if b.kind in CORE and not is_copy(b) and a.start < b.stop and b.start < a.stop
    )
    return interval_union_us(intervals)


def sampled_threads(sample, layer):
    # First-generation reports contain two group values and four values per layer.
    return int(sample[2 + 4 * len(LAYERS) + layer]) if len(sample) == 2 + 5 * len(LAYERS) else 1


def print_native_samples(rank, samples, h2d, mode="host_dma"):
    # These measurements are saved and printed before the optional timeline
    # attribution so a different HDK task name cannot hide a valid measurement.
    keys = tuple(samples)
    print(
        f"[HOST_DMA_DEVICE] rank={rank} mode={mode} "
        f"callback_to_worker_us={statistics.mean(samples[k][0] for k in keys):.2f} "
        f"select_cpu_us={statistics.mean(samples[k][1] for k in keys):.2f}",
        flush=True,
    )
    for i, layer in enumerate(LAYERS):
        pack, submit, rows, wire = (statistics.mean(samples[k][2 + 4 * i + j] for k in keys) for j in range(4))
        print(
            f"[HOST_DMA_DEVICE] rank={rank} mode={mode} layer={layer} "
            f"pack_threads={sorted({sampled_threads(samples[k], i) for k in keys})} "
            f"cpu_pack_us={pack:.2f} cpu_submit_us={submit:.2f} "
            f"h2d_event_us={statistics.mean(h2d[k][i] for k in keys):.2f} rows={rows:.0f} bytes={wire:.0f}",
            flush=True,
        )


def stages(tasks, mode, host, pair, expected):
    uses_dma = mode in ("host_dma", "host_dma_single")
    side_scatter = sorted(t for t in tasks if "sfadmascatter" in t.name.lower().replace("_", ""))
    copies = [t for t in tasks if is_copy(t)]
    freq = Counter(t.stream for t in copies)
    roots = [s for s, n in freq.items() if n == 1]
    if len(roots) != 1 or len(copies) != (1 if uses_dma else 4):
        raise ValueError(f"{mode}: expected one inline indexer and three consumer loads, copy streams={freq}")
    root = roots[0]
    main = sorted(t for t in tasks if t.stream == root)
    marks = [t for t in main if t.kind == "MEM_WRITE_VALUE" or t.name == "MEM_WRITE_VALUE"]
    if len(marks) != 7:
        raise ValueError(f"{mode}: expected plan plus six consumer markers on stream {root}, got {len(marks)}")
    plan_ready = marks.pop(0).stop
    front = compute_times(main)
    result = dict(front_core_us=front, front_core_total_us=sum(front.values()), layers={})
    ready = side_scatter if uses_dma else sorted(t for t in copies if t.stream != root)
    if len(ready) != 3:
        raise ValueError(f"{mode}: expected three ready layers, got {len(ready)}")
    for i, (start, end) in enumerate(zip(marks[::2], marks[1::2], strict=True)):
        waits = coalesce(t for t in main if t.kind in WAITS and start.start <= t.start <= end.start)
        if len(waits) != 1 or ready[i].stop > waits[0].stop + 1000:
            raise ValueError(f"{mode} {LAYERS[i]}: failed to pair consumer wait with its own layer completion")
        result["layers"][LAYERS[i]] = dict(
            plan_to_ready_us=(ready[i].stop - plan_ready) / 1000,
            plan_to_consumer_us=(waits[0].start - plan_ready) / 1000,
            consumer_wait_us=duration(waits[0]),
            kv_pending_us=max(0, ready[i].stop - waits[0].start) / 1000,
            ready_slack_us=max(0, waits[0].start - ready[i].stop) / 1000,
            **{("hbm_scatter_us" if uses_dma else "aiv_host_copy_us"): duration(ready[i])},
        )
        if mode == "adjacent":
            result["layers"][LAYERS[i]]["copy_intersects_main_core_us"] = intersect_core_us([ready[i]], main)
    if not uses_dma:
        return result
    side = side_scatter[0].stream
    groups = defaultdict(list)
    for t in sorted(tasks):
        if is_dma(t):
            groups[t.stream].append(t)
    meta = [t for t in groups.get(side, ()) if t.stop <= ready[0].start]
    if not meta:
        raise ValueError(f"no metadata D2H on graph side stream {side}")

    # Logical ACL IDs and physical stream IDs sometimes differ in MindStudio.
    # Each H2D finishes before its monotone ready-word update. A single
    # logical H2D may appear as multiple hardware tasks.
    def packets(stream):
        flags = sorted(
            t for t in tasks if t.stream == stream and (t.kind == "MEM_WRITE_VALUE" or t.name == "MEM_WRITE_VALUE")
        )
        if len(flags) != 3:
            return []
        starts = [plan_ready, *(f.stop for f in flags[:-1])]
        batches = [[t for t in groups[stream] if a <= t.start < b.start] for a, b in zip(starts, flags, strict=True)]
        return batches if all(batches) and sum(map(len, batches)) == len(groups[stream]) else []

    streams = {s: b for s in groups if s not in (side, root) and (b := packets(s))}
    stream = host["stream"] if host["stream"] in streams else next(iter(streams)) if len(streams) == 1 else None
    if stream is None:
        raise ValueError(f"could not identify external H2D stream {host['stream']}, candidates={list(streams)}")
    readings = host["single"] if mode == "host_dma_single" else host
    sample = readings["samples"][str(pair)]
    result.update(
        metadata_bytes=host["metadata_bytes"],
        metadata_d2h_active_us=sum(map(duration, meta)),
        plan_to_d2h_start_us=(meta[0].start - plan_ready) / 1000,
        metadata_d2h_span_us=(meta[-1].stop - meta[0].start) / 1000,
        d2h_end_to_first_h2d_start_us=(streams[stream][0][0].start - meta[-1].stop) / 1000,
        callback_to_worker_us=sample[0],
        select_rows_cpu_us=sample[1],
    )
    # Report the callback task when exported; some HDK versions fold it into
    # the following event. The D2H-end to first-H2D interval exists in both.
    callbacks = [
        t
        for t in tasks
        if t.stream == side and "callback" in (t.kind + t.name).lower() and meta[-1].start <= t.start <= ready[0].start
    ]
    if callbacks:
        result["host_callback_device_task_us"] = sum(map(duration, callbacks))
    for i, name in enumerate(LAYERS):
        pack, submit, count, size = sample[2 + 4 * i : 6 + 4 * i]
        if int(count) != expected or int(size) < expected * 1152:
            raise ValueError(f"{name}: expected {expected} rows, got {count}, wire bytes={size}")
        burst = streams[stream][i]
        previous_scatter = ready[i - 1] if i else None
        overlap = (
            sum(max(0, min(t.stop, previous_scatter.stop) - max(t.start, previous_scatter.start)) for t in burst) / 1000
            if previous_scatter
            else 0.0
        )
        result["layers"][name].update(
            rows=int(count),
            wire_bytes=int(size),
            cpu_pack_us=pack,
            pack_threads=sampled_threads(sample, i),
            cpu_dma_submit_us=submit,
            h2d_device_us=sum(map(duration, burst)),
            h2d_event_us=readings["h2d_event_us"][str(pair)][i],
            h2d_intersects_previous_scatter_us=overlap,
            h2d_intersects_main_core_us=intersect_core_us(burst, main),
            h2d_end_to_scatter_start_us=(ready[i].start - burst[-1].stop) / 1000,
        )
    return result


def summarize_dma(directory, rank, schedule, expected):
    host = json.loads((directory / f"rank{rank}.host.json").read_text())
    wall = json.loads((directory / f"rank{rank}.ranges.json").read_text())
    native = native_timelines(directory, rank, None)
    result = {mode: [] for _, mode in schedule}
    for pair, mode, _, tasks, comm in trace_ranges(
        directory / f"rank{rank}.trace.json", schedule, native=native, wall_ranges=wall
    ):
        costs = stages(tasks, mode, host, pair, expected)
        costs["hccl_active_us_by_type"] = hccl_active_us(comm)
        result[mode].append(costs)
    (directory / f"rank{rank}.breakdown.json").write_text(json.dumps(result, indent=2))
    dma = result["host_dma"]

    def means(rows):
        return " ".join(
            f"{k}={statistics.mean(v[k] for v in rows):.2f}"
            for k in rows[0]
            if all(k in v and isinstance(v[k], (int, float)) for v in rows)
        )

    print(f"[HOST_DMA_STAGE] rank={rank} per_indexer {means(dma)}", flush=True)
    for mode, rows in result.items():
        hccl = means([row["hccl_active_us_by_type"] for row in rows])
        if hccl:
            print(f"[HOST_DMA_HCCL] rank={rank} mode={mode} active_us/group {hccl}", flush=True)
    for name in LAYERS:
        off = [s["layers"][name] for s in result["adjacent"]]
        on = [s["layers"][name] for s in dma]
        print(f"[HOST_DMA_STAGE] rank={rank} layer={name} adjacent[{means(off)}] dma[{means(on)}]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    pair_report = json.loads((args.directory / "pair.json").read_text())
    for rank, misses in enumerate(pair_report["misses"]):
        wall = json.loads((args.directory / f"rank{rank}.ranges.json").read_text())
        summarize_dma(args.directory, rank, [(pair, mode) for pair, mode, *_ in wall], misses)
