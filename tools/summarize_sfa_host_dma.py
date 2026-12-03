# SPDX-License-Identifier: Apache-2.0
"""Read the diagnostic replays of the TP4 grouped host DMA test. Times in us."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_decode_layer_gaps import is_copy, is_sfa
from summarize_dcp_group_profile import WAITS, coalesce, collective, duration, native_timelines, trace_ranges

LAYERS = "ABC"
INDEXER_AND_LAYERS = ("indexer", *LAYERS)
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
        f"[HOST_DMA_CONTROL] grouped_aiv={statistics.mean(grouped):.4f} ms/group "
        f"dma={statistics.mean(new):.4f} ms/group paired_DMA_saved_us={statistics.mean(dma_only):+.2f} "
        f"faster_pairs={sum(d > 0 for d in dma_only)}/{len(dma_only)}",
        flush=True,
    )
    pack_saved = None
    indexer_saved = None
    direct_saved = None
    if "host_dma_abc" in gathered[0]:
        previous = [max(pair) for pair in zip(*(r["host_dma_abc"] for r in gathered), strict=True)]
        staged = ([max(pair) for pair in zip(*(r["host_dma_indexer_staged"] for r in gathered), strict=True)]
                  if "host_dma_indexer_staged" in gathered[0] else new)
        indexer_saved = [1000 * (a - b) for a, b in zip(previous, staged, strict=True)]
        print(
            f"[HOST_DMA_INDEXER] ABC_only={statistics.mean(previous):.4f} ms/group "
            f"indexer_plus_ABC_staged={statistics.mean(staged):.4f} ms/group "
            f"paired_saved_us/group={statistics.mean(indexer_saved):+.2f} "
            f"faster_pairs={sum(v > 0 for v in indexer_saved)}/{len(indexer_saved)}",
            flush=True,
        )
        if "host_dma_indexer_staged" in gathered[0]:
            direct_saved = [1000 * (a - b) for a, b in zip(staged, new, strict=True)]
            total_saved = statistics.mean(indexer_saved) + statistics.mean(direct_saved)
            print(f"[HOST_DMA_DIRECT] scatter_to_direct paired_saved_us/group={statistics.mean(direct_saved):+.2f} "
                  f"faster_pairs={sum(v > 0 for v in direct_saved)}/{len(direct_saved)} "
                  f"total_vs_ABC_only_us/group={total_saved:+.2f}", flush=True)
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
                indexer_dma_saved_us=indexer_saved,
                direct_scratch_saved_us=direct_saved,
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


def is_scatter(task):
    return "sfadmascatter" in task.name.lower().replace("_", "")


def sampled_threads(sample, layer, count):
    # First-generation reports contain two group values and four values per layer.
    return int(sample[2 + 4 * count + layer]) if len(sample) == 2 + 5 * count else 1


def print_native_samples(rank, samples, h2d, mode="host_dma"):
    # These measurements are saved and printed before the optional timeline
    # attribution so a different HDK task name cannot hide a valid measurement.
    keys = tuple(samples)
    layers = INDEXER_AND_LAYERS if len(h2d[keys[0]]) == 4 else LAYERS
    print(
        f"[HOST_DMA_DEVICE] rank={rank} mode={mode} "
        f"callback_to_worker_us={statistics.mean(samples[k][0] for k in keys):.2f} "
        f"select_cpu_us={statistics.mean(samples[k][1] for k in keys):.2f}",
        flush=True,
    )
    for i, layer in enumerate(layers):
        pack, submit, rows, wire = (statistics.mean(samples[k][2 + 4 * i + j] for k in keys) for j in range(4))
        print(
            f"[HOST_DMA_DEVICE] rank={rank} mode={mode} layer={layer} "
            f"pack_threads={sorted({sampled_threads(samples[k], i, len(layers)) for k in keys})} "
            f"cpu_pack_us={pack:.2f} cpu_submit_us={submit:.2f} "
            f"h2d_event_us={statistics.mean(h2d[k][i] for k in keys):.2f} rows={rows:.0f} bytes={wire:.0f}",
            flush=True,
        )


def stages(tasks, mode, host, pair, expected):
    uses_dma = mode in ("host_dma", "host_dma_single")
    side_scatter = sorted(t for t in tasks if is_scatter(t))
    direct = uses_dma and host.get("direct_scratch", False)
    if direct and side_scatter:
        raise ValueError("direct scratch capture unexpectedly contains an SFA DMA scatter")
    copies = [t for t in tasks if is_copy(t)]
    freq = Counter(t.stream for t in copies)
    layers = INDEXER_AND_LAYERS if direct or (uses_dma and len(side_scatter) == 4) else LAYERS

    def is_mark(t):
        return t.kind == "MEM_WRITE_VALUE" or t.name == "MEM_WRITE_VALUE"

    marker_count = 1 + 2 * len(layers)
    if layers == INDEXER_AND_LAYERS:
        roots = [s for s, n in Counter(t.stream for t in tasks if is_mark(t)).items() if n == marker_count]
        if copies:
            raise ValueError(f"{mode}: indexer DMA capture also executed an inline AIV host copy")
    else:
        roots = [s for s, n in freq.items() if n == 1]
        if len(copies) != (1 if uses_dma else 4):
            raise ValueError(f"{mode}: unexpected inline and side host copy counts {freq}")
    if len(roots) != 1:
        raise ValueError(f"{mode}: ambiguous main stream {roots}")
    root = roots[0]
    main = sorted(t for t in tasks if t.stream == root)
    marks = [t for t in main if is_mark(t)]
    if len(marks) != marker_count:
        raise ValueError(f"{mode}: expected {marker_count} main-stream markers, got {len(marks)}")
    plan_ready = marks.pop(0).stop
    front = compute_times(main)
    result = dict(front_core_us=front, front_core_total_us=sum(front.values()), layers={})
    ready = side_scatter if uses_dma else sorted(t for t in copies if t.stream != root)
    if direct:
        flags = defaultdict(list)
        for t in sorted(tasks):
            if t.stream != root and is_mark(t):
                flags[t.stream].append(t)
        dma_streams = {t.stream for t in tasks if is_dma(t)}
        side_candidates = [s for s in dma_streams if len(flags[s]) == 3]
        publish_streams = [s for s in dma_streams if len(flags[s]) == len(layers)]
        if len(side_candidates) != 1 or len(publish_streams) != 1:
            raise ValueError(f"direct DMA streams ambiguous: metadata={side_candidates} publication={publish_streams}")
        side = side_candidates[0]
        ready = flags[publish_streams[0]]
    elif uses_dma:
        side = side_scatter[0].stream if side_scatter else None
    if len(ready) != len(layers):
        raise ValueError(f"{mode}: expected {len(layers)} ready layers, got {len(ready)}")
    if not uses_dma:
        inline = next(t for t in copies if t.stream == root)
        result["layers"]["indexer"] = {"aiv_host_copy_us": duration(inline)}
    for i, (start, end) in enumerate(zip(marks[::2], marks[1::2], strict=True)):
        waits = coalesce(t for t in main if t.kind in WAITS and start.start <= t.start <= end.start)
        if len(waits) != 1 or ready[i].stop > waits[0].stop + 1000:
            raise ValueError(f"{mode} {layers[i]}: failed to pair consumer wait with its own layer completion")
        result["layers"][layers[i]] = dict(
            plan_to_ready_us=(ready[i].stop - plan_ready) / 1000,
            plan_to_consumer_us=(waits[0].start - plan_ready) / 1000,
            consumer_wait_us=duration(waits[0]),
            kv_pending_us=max(0, ready[i].stop - waits[0].start) / 1000,
            ready_slack_us=max(0, waits[0].start - ready[i].stop) / 1000,
            **{("hbm_scatter_us" if uses_dma else "aiv_host_copy_us"): 0.0 if direct else duration(ready[i])},
        )
        if mode == "adjacent":
            result["layers"][layers[i]]["copy_intersects_main_core_us"] = intersect_core_us([ready[i]], main)
    if not uses_dma:
        return result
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
        if len(flags) != len(layers):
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
    if "miss_id_bytes" in host:
        markers = sorted(t for t in tasks if t.stream == side and is_mark(t) and t.stop <= ready[0].start)
        if len(markers) != (3 if direct else 2):
            raise ValueError(f"{mode}: missing metadata boundary markers on the graph side stream")
        ids = [t for t in meta if markers[0].stop <= t.start and t.stop <= markers[1].start]
        if not ids:
            raise ValueError(f"{mode}: no hardware DMA task between the miss-ID markers")
        result.update(miss_id_bytes=host["miss_id_bytes"], miss_id_d2h_active_us=sum(map(duration, ids)),
                      miss_id_d2h_span_us=(ids[-1].stop - ids[0].start) / 1000)
        if direct:
            slots = [t for t in meta if markers[1].stop <= t.start and t.stop <= markers[2].start]
            if not slots:
                raise ValueError(f"{mode}: no hardware DMA task between the slot-map markers")
            result.update(slot_map_bytes=host["slot_bytes"], slot_map_d2h_active_us=sum(map(duration, slots)),
                          slot_map_d2h_span_us=(slots[-1].stop - slots[0].start) / 1000)
    # Report the callback task when exported; some HDK versions fold it into
    # the following event. The D2H-end to first-H2D interval exists in both.
    callbacks = [
        t
        for t in tasks
        if t.stream == side and "callback" in (t.kind + t.name).lower() and meta[-1].start <= t.start <= ready[0].start
    ]
    if callbacks:
        result["host_callback_device_task_us"] = sum(map(duration, callbacks))
    for i, name in enumerate(layers):
        pack, submit, count, size = sample[2 + 4 * i : 6 + 4 * i]
        if int(count) != expected or int(size) < expected * 1152:
            raise ValueError(f"{name}: expected {expected} rows, got {count}, wire bytes={size}")
        burst = streams[stream][i]
        previous_scatter = ready[i - 1] if i and not direct else None
        overlap = (
            sum(max(0, min(t.stop, previous_scatter.stop) - max(t.start, previous_scatter.start)) for t in burst) / 1000
            if previous_scatter
            else 0.0
        )
        result["layers"][name].update(
            rows=int(count),
            wire_bytes=int(size),
            cpu_pack_us=pack,
            pack_threads=sampled_threads(sample, i, len(layers)),
            cpu_dma_submit_us=submit,
            h2d_device_us=sum(map(duration, burst)),
            h2d_event_us=readings["h2d_event_us"][str(pair)][i],
            h2d_intersects_previous_scatter_us=overlap,
            h2d_intersects_main_core_us=intersect_core_us(burst, main),
            **{("h2d_end_to_publish_start_us" if direct else "h2d_end_to_scatter_start_us"):
               (ready[i].start - burst[-1].stop) / 1000},
        )
        if "dma_ranges" in readings:
            result["layers"][name]["h2d_ranges"] = readings["dma_ranges"][str(pair)][i]
        if "h2d_api_calls" in readings:
            result["layers"][name]["h2d_api_calls"] = readings["h2d_api_calls"][str(pair)][i]
    return result


def summarize_dma(directory, rank, schedule, expected):
    host = json.loads((directory / f"rank{rank}.host.json").read_text())
    wall = json.loads((directory / f"rank{rank}.ranges.json").read_text())
    native = native_timelines(directory, rank, None)
    result = {mode: [] for _, mode in schedule}
    for pair, mode, _, tasks, comm in trace_ranges(
        directory / f"rank{rank}.trace.json", schedule, native=native, wall_ranges=wall,
        retrieval_task=lambda task: is_copy(task) or is_scatter(task) or is_sfa(task) or task.kind == "MEM_WAIT_VALUE",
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
    for name in dma[0]["layers"]:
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
