# SPDX-License-Identifier: Apache-2.0
"""Read the diagnostic replays of the TP4 grouped host DMA test. Times in us."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze_decode_layer_gaps import Timeline, is_copy, is_sfa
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
    core = Timeline((t.start, t.stop) for t in main if t.kind in CORE and not is_copy(t))
    dma = Timeline((t.start, t.stop) for t in burst)
    return sum(hi - lo - sum(core.gaps(lo, hi)) for lo, hi in dma.spans) / 1000


def is_scatter(task):
    return "sfadmascatter" in task.name.lower().replace("_", "")


def sampled_threads(sample, layer, count):
    # First-generation reports contain two group values and four values per layer.
    return int(sample[2 + 4 * count + layer]) if len(sample) == 2 + 5 * count else 1


def print_native_samples(rank, samples, h2d, mode="host_dma", *, ranges=None, calls=None):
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
        details = ""
        if ranges:
            n = statistics.mean(ranges[k][i] for k in keys)
            details += f" ranges={n:g} bytes_per_range={wire / n if n else 0:.1f}"
        if calls:
            details += f" acl_h2d_calls={statistics.mean(calls[k][i] for k in keys):g}"
        print(
            f"[HOST_DMA_DEVICE] rank={rank} mode={mode} layer={layer} "
            f"pack_threads={sorted({sampled_threads(samples[k], i, len(layers)) for k in keys})} "
            f"cpu_pack_us={pack:.2f} cpu_submit_us={submit:.2f} "
            f"h2d_event_us={statistics.mean(h2d[k][i] for k in keys):.2f} rows={rows:.0f} bytes={wire:.0f}{details}",
            flush=True,
        )


def is_mark(task):
    return task.kind == "MEM_WRITE_VALUE" or task.name == "MEM_WRITE_VALUE"


def published_bursts(track, layer_count):
    batches, pending = [], []
    for t in track:
        if is_dma(t):
            pending.append(t)
        elif is_mark(t):
            if not pending or any(p.stop > t.start for p in pending):
                return []
            batches.append(pending)
            pending = []
    return batches if len(batches) == layer_count and not pending else []


def marked_waits(track):
    return [wait for left, wait, right in zip(track, track[1:], track[2:])
            if is_mark(left) and wait.kind in WAITS and is_mark(right)]


def consumer_waits(main, ready, layers):
    # The fixture puts each join inside two writes. Graph and collective
    # instructions can write other words on the very same physical stream.
    # In the dummy control the fork/join remains, but no data kernel is submitted.
    waits = marked_waits(main)
    before_qkv = {w for w, marker, op in zip(main, main[1:], main[2:])
                  if w.kind in WAITS and is_mark(marker) and "dynamicquant" in op.name.lower().replace("_", "")}
    attention = [t for t in main if is_sfa(t)]
    if len(attention) == 4:
        result = []
        for name, completion in zip(layers, ready, strict=True):
            i = INDEXER_AND_LAYERS.index(name)
            lo = attention[i - 1].stop if i else main[0].start
            choices = [w for w in waits if lo <= w.start and w.stop <= attention[i].start
                       and (completion is None or completion.stop <= w.stop + 1000)]
            if name in LAYERS and len(choices) > 1:
                choices = [w for w in choices if w in before_qkv]
            result.append(choices[0] if len(choices) == 1 else None)
        return result
    if len(waits) == len(layers):
        return [w if r is None or r.stop <= w.stop + 1000 else None for w, r in zip(waits, ready, strict=True)]
    return [None] * len(layers)


def plan_marker(main, layers):
    marks = [t for t in main if is_mark(t)]
    if len(marks) == 1 + 2 * len(layers) and len(marked_waits(main)) == len(layers):
        return marks[0]
    # The baseline records the plan immediately before the inline indexer
    # copy. In the four-layer DMA arm the producer records it after finalize.
    candidates = []
    for previous, current in zip(main, main[1:]):
        if is_mark(previous) and is_copy(current):
            candidates.append(previous)
        name = previous.name.lower()
        if "resident" in name and "finalize" in name and is_mark(current):
            candidates.append(current)
    return candidates[0] if len(set(candidates)) == 1 else None


def stages(tasks, mode, host, pair, expected):
    uses_dma = mode in ("host_dma", "host_dma_single")
    side_scatter = sorted(t for t in tasks if is_scatter(t))
    direct = uses_dma and host.get("direct_scratch", False)
    if direct and side_scatter:
        raise ValueError("direct scratch capture unexpectedly contains an SFA DMA scatter")
    copies = [t for t in tasks if is_copy(t)]
    freq = Counter(t.stream for t in copies)
    layers = INDEXER_AND_LAYERS if direct or (uses_dma and len(side_scatter) == 4) else LAYERS

    tracks = defaultdict(list)
    for t in sorted(tasks):
        tracks[t.stream].append(t)
    if layers == INDEXER_AND_LAYERS:
        if copies:
            raise ValueError(f"{mode}: indexer DMA capture also executed an inline AIV host copy")
        roots = [s for s, track in tracks.items() if sum(is_sfa(t) for t in track) == len(layers)]
        if not roots:
            roots = [s for s, track in tracks.items() if len(marked_waits(coalesce(track))) == len(layers)]
    else:
        roots = [s for s, n in freq.items() if n == 1]
        if len(copies) != (1 if uses_dma else 4):
            raise ValueError(f"{mode}: unexpected inline and side host copy counts {freq}")
    if len(roots) != 1:
        raise ValueError(f"{mode}: ambiguous main stream {roots}")
    root = roots[0]
    main = coalesce(tracks[root])
    plan = plan_marker(main, layers)
    front = compute_times(main)
    result = dict(front_core_us=front, front_core_total_us=sum(front.values()), layers={}, unresolved=[])
    if plan is None:
        result["unresolved"].append("plan marker")
    ready = side_scatter if uses_dma else sorted(t for t in copies if t.stream != root)
    if direct:
        flags = {s: [t for t in track if is_mark(t)] for s, track in tracks.items() if s != root}
        side_candidates = [s for s, marks in flags.items() if len(marks) == 3 and all(
            any(is_dma(t) and a.stop <= t.start and t.stop <= b.start for t in tracks[s])
            for a, b in zip(marks, marks[1:]))]
        publish_streams = [s for s, marks in flags.items() if len(marks) == len(layers)
                           and published_bursts(tracks[s], len(layers))]
        if host["stream"] in publish_streams:
            publish_streams = [host["stream"]]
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
    for name, completion, wait in zip(layers, ready, consumer_waits(main, ready, layers), strict=True):
        metrics = {("hbm_scatter_us" if uses_dma else "aiv_host_copy_us"): 0.0 if direct else duration(completion)}
        result["layers"][name] = metrics
        if plan is not None:
            metrics["plan_to_ready_us"] = (completion.stop - plan.stop) / 1000
        if wait is None:
            result["unresolved"].append(f"{name} consumer wait")
        else:
            metrics.update(consumer_wait_us=duration(wait), kv_pending_us=max(0, completion.stop - wait.start) / 1000,
                           ready_slack_us=max(0, wait.start - completion.stop) / 1000)
            if plan is not None:
                metrics["plan_to_consumer_us"] = (wait.start - plan.stop) / 1000
        if mode == "adjacent":
            metrics["copy_intersects_main_core_us"] = intersect_core_us([completion], main)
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
    streams = {s: b for s in groups if s not in (side, root) and (b := published_bursts(tracks[s], len(layers)))}
    stream = host["stream"] if host["stream"] in streams else next(iter(streams)) if len(streams) == 1 else None
    if stream is None:
        raise ValueError(f"could not identify external H2D stream {host['stream']}, candidates={list(streams)}")
    readings = host["single"] if mode == "host_dma_single" else host
    sample = readings["samples"][str(pair)]
    result.update(
        metadata_bytes=host["metadata_bytes"],
        metadata_d2h_active_us=sum(map(duration, meta)),
        metadata_d2h_span_us=(meta[-1].stop - meta[0].start) / 1000,
        d2h_end_to_first_h2d_start_us=(streams[stream][0][0].start - meta[-1].stop) / 1000,
        callback_to_worker_us=sample[0],
        select_rows_cpu_us=sample[1],
    )
    if plan is not None:
        result["plan_to_d2h_start_us"] = (meta[0].start - plan.stop) / 1000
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
            h2d_active_us=interval_union_us((t.start, t.stop) for t in burst),
            h2d_hardware_tasks=len(burst),
            h2d_span_us=(max(t.stop for t in burst) - burst[0].start) / 1000,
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
        missing = Counter(label for row in rows for label in row["unresolved"])
        if missing:
            print(f"[HOST_DMA_STAGE] rank={rank} mode={mode} unresolved_replays={dict(missing)}", flush=True)
        hccl = means([row["hccl_active_us_by_type"] for row in rows])
        if hccl:
            print(f"[HOST_DMA_HCCL] rank={rank} mode={mode} active_us/group {hccl}", flush=True)
    for name in dma[0]["layers"]:
        off = [s["layers"][name] for s in result["adjacent"]]
        on = [s["layers"][name] for s in dma]
        print(f"[HOST_DMA_STAGE] rank={rank} layer={name} adjacent[{means(off)}] dma[{means(on)}]", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, help="Read one rank (default: all ranks)")
    parser.add_argument("--host-only", action="store_true",
                        help="Read saved timings, descriptor counts and ACL calls without opening MindStudio files")
    args = parser.parse_args(argv)
    pair_report = json.loads((args.directory / "pair.json").read_text())
    misses = pair_report["misses"]
    if args.rank is not None and not 0 <= args.rank < len(misses):
        parser.error(f"--rank must be between 0 and {len(misses) - 1}")
    if "paired_saved_us" in pair_report:
        saved = statistics.mean(pair_report["paired_saved_us"]) / 1000
        print(f"[HOST_DMA] paired_saved_ms/group_vs_adjacent={saved:+.4f} service_TPOT=unmeasured", flush=True)
    for rank in range(len(misses)) if args.rank is None else [args.rank]:
        host = json.loads((args.directory / f"rank{rank}.host.json").read_text())
        for mode, readings in (("host_dma", host), ("host_dma_single", host.get("single"))):
            if readings is not None:
                print_native_samples(rank, readings["samples"], readings["h2d_event_us"], mode,
                                     ranges=readings.get("dma_ranges"), calls=readings.get("h2d_api_calls"))
        if not args.host_only:
            wall = json.loads((args.directory / f"rank{rank}.ranges.json").read_text())
            summarize_dma(args.directory, rank, [(pair, mode) for pair, mode, *_ in wall], misses[rank])


if __name__ == "__main__":
    main()
