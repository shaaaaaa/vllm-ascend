#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read a completed dcp-scatter-cost capture and attribute elapsed time on the consumer stream."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from analyze_decode_layer_gaps import CONTROL, is_copy, is_sfa
from summarize_dcp_group_profile import WAITS, coalesce, collective, compact_name, native_timelines, trace_ranges
from summarize_sfa_host_dma import CORE, consumer_waits, is_mark, is_scatter, marked_waits

LAYERS = ("indexer", "A", "B", "C")
MODES = ("adjacent", "host_dma")
CATEGORIES = ("inline_copy", "kv_join", "front_core", "main_collective", "other_wait", "control", "other", "gap")


def wait_parts(layer):
    """Intersect each stage with this replay's actual join, in microseconds relative to join arrival."""
    if not {"consumer_wait_us", "kv_pending_us", "ready_slack_us", "hbm_scatter_us"} <= layer.keys():
        return {}
    wait = layer["consumer_wait_us"]
    end = layer["kv_pending_us"] - layer["ready_slack_us"]
    start = end - layer["hbm_scatter_us"]
    if min(wait, layer["hbm_scatter_us"]) < 0 or end > wait + 1.000001:
        return {"invalid_clock": True}

    def clip(t):
        return max(0., min(wait, t))

    result = dict(wait_us=wait, before_scatter_us=clip(start), scatter_in_wait_us=clip(end) - clip(start),
                  event_tail_us=wait - clip(end))
    if {"h2d_span_us", "h2d_end_to_scatter_start_us"} <= layer.keys():
        # H2D -> scatter is a device-side dependency. CANN streams can differ by sub-us in the export.
        gap = layer["h2d_end_to_scatter_start_us"]
        if gap < -1.000001 or layer["h2d_span_us"] < 0:
            result["invalid_clock"] = True
            return result
        last = start - max(0., gap)
        first = last - layer["h2d_span_us"]
        result.update(h2d_ready_at_join=last <= 0., h2d_end_minus_join_us=last,
                      before_first_h2d_us=clip(first), h2d_span_in_wait_us=clip(last) - clip(first),
                      after_h2d_before_scatter_us=clip(start) - clip(last))
    return result


def main_ledger(tasks, mode):
    tracks = defaultdict(list)
    for t in tasks:
        tracks[t.stream].append(t)
    inline_indexer = mode in ("adjacent", "adjacent_dummy", "host_dma_abc")
    if inline_indexer:
        roots = [s for s, track in tracks.items() if sum(map(is_copy, track)) == 1]
    else:
        roots = [s for s, track in tracks.items() if sum(map(is_sfa, track)) == 4]
        if not roots:
            roots = [s for s, track in tracks.items() if len(marked_waits(coalesce(track))) == 4]
    if len(roots) != 1:
        return {"unresolved": f"{mode}: main stream candidates {roots}"}
    root = roots[0]
    main = coalesce(tracks[root])
    names = LAYERS[1:] if inline_indexer else LAYERS
    completion_op = is_scatter if mode in ("host_dma", "host_dma_abc") else is_copy
    ready = sorted(t for t in tasks if completion_op(t) and t.stream != root)
    wanted = 0 if mode == "adjacent_dummy" else len(names)
    if len(ready) != wanted or len({t.stream for t in ready}) > 1:
        return {"unresolved": f"{mode}: expected {wanted} background completions in FIFO order, got {len(ready)}"}
    if inline_indexer and (
        sum(map(is_copy, tasks)) != (4 if mode == "adjacent" else 1)
        or sum(map(is_scatter, tasks)) != (3 if mode == "host_dma_abc" else 0)
    ):
        return {"unresolved": f"{mode}: unexpected fused copy or scatter in target replay"}
    if mode == "adjacent_dummy":
        ready = [None] * len(names)
    paired_joins = consumer_waits(main, ready, names)
    joins = set(paired_joins) - {None}
    elapsed = dict.fromkeys(CATEGORIES, 0)
    cursor = start = main[0].start
    for t in main:
        if t in joins:
            key = "kv_join"
        elif is_copy(t):
            key = "inline_copy"
        elif t.kind in WAITS or t.kind.endswith("_WAIT") or t.kind == "MEM_WAIT_VALUE":
            key = "other_wait"
        elif collective(t.name):
            key = "main_collective"
        elif t.kind in CORE:
            key = "front_core"
        elif t.kind in CONTROL:
            key = "control"
        else:
            key = "other"
        elapsed["gap"] += max(0, t.start - cursor)
        elapsed[key] += max(0, t.stop - max(t.start, cursor))
        cursor = max(t.stop, cursor)
    assert sum(elapsed.values()) == cursor - start
    # Both captures mark the A/B/C joins immediately before that layer's QKV.
    # Keep their waits, calculation and collectives, including gaps on the main stream.
    abc_us = None
    intervals = [(w.start, w.stop) if w is not None else None for w in paired_joins[-3:]]
    if mode == "adjacent_dummy" and None in intervals:
        # An empty side branch may have its wait folded out. The original two
        # marker writes then directly precede the consumer's QKV DynamicQuant.
        folded = [(a.stop, b.start) for a, b, q in zip(main, main[1:], main[2:])
                  if is_mark(a) and is_mark(b) and a.stop <= b.start
                  and "dynamicquant" in q.name.lower().replace("_", "")]
        attention = [t for t in main if is_sfa(t)]
        if len(attention) == 4:
            for i, (left, right) in enumerate(zip(attention, attention[1:])):
                options = [span for span in folded if left.stop <= span[0] <= span[1] <= right.start]
                if intervals[i] is None and len(options) == 1:
                    intervals[i] = options[0]
        elif intervals == [None] * 3 and len(folded) == 3:
            intervals = folded
    if None not in intervals:
        bounds = [span[0] for span in intervals] + [cursor]
        if all(lo < hi for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)):
            abc_us = {
                layer: (hi - lo) / 1000
                for layer, lo, hi in zip(LAYERS[1:], bounds[:-1], bounds[1:], strict=True)
            }
    abc_wait = {}
    for layer, done, span in zip(LAYERS[1:], ready[-3:], intervals, strict=True):
        if span is not None:
            arrival, release = span
            abc_wait[layer] = {
                "join_us": (release - arrival) / 1000,
                "pending_us": max(0, done.stop - arrival) / 1000 if done is not None else 0.0,
                "kernel_us": (done.stop - done.start) / 1000 if done is not None else 0.0,
            }
    return dict(span_us=(cursor - start)/1000, us={k: n/1000 for k, n in elapsed.items()}, stream=root,
                assigned_kv_joins=len(joins), expected_kv_joins=len(names), abc_us=abc_us, abc_wait=abc_wait)


def show(values, field):
    numbers = [v[field] for v in values if field in v]
    if not numbers:
        return f"unresolved(0/{len(values)})"
    coverage = "" if len(numbers) == len(values) else f"({len(numbers)}/{len(values)})"
    return f"{mean(numbers):.2f}{coverage}"


def report_deadlines(rank, before, after):
    """Report matched repetitions. The original indexer runs its copy inline, ABC join a background copy."""
    for name in LAYERS:
        old = [s["layers"][name] for s in before]
        new = [s["layers"][name] for s in after]
        parts = [wait_parts(layer) for layer in new]
        old_field = "aiv_host_copy_us" if name == "indexer" else "consumer_wait_us"
        delta = [{"us": b["consumer_wait_us"] - a[old_field]} if old_field in a and "consumer_wait_us" in b else {}
                 for a, b in zip(old, new, strict=True)]
        flags = [p["h2d_ready_at_join"] for p in parts if "h2d_ready_at_join" in p]
        ready = f"{sum(flags)}/{len(flags)}" if flags else "unresolved"
        print(f"[SCATTER_DEADLINE] rank={rank} layer={name} matched={len(old)} "
              f"original_fused_us={show(old, 'aiv_host_copy_us')} staged_scatter_us={show(new, 'hbm_scatter_us')} "
              f"original_main_KV_us={show(old, old_field)} staged_main_wait_us={show(new, 'consumer_wait_us')} "
              f"added_main_KV_us={show(delta, 'us')} H2D_finished_by_join={ready} valid={len(flags)}/{len(parts)} "
              f"H2D_end_minus_join_us={show(parts, 'h2d_end_minus_join_us')} "
              f"invalid_device_clock_samples={sum('invalid_clock' in p for p in parts)}")
        fields = ("before_first_h2d_us", "h2d_span_in_wait_us", "after_h2d_before_scatter_us", "scatter_in_wait_us",
                  "event_tail_us")
        print(f"[SCATTER_WAIT_PARTS] rank={rank} layer={name} mean_device_us "
              + " ".join(f"{f}={show(parts, f)}" for f in fields)
              + f" total={show(parts, 'wait_us')} before_scatter={show(parts, 'before_scatter_us')}")


def report_front(rank, before, after):
    if any("front_core_us" not in sample for sample in before + after):
        return
    costs = []
    for runs in (before, after):
        total = Counter()
        for sample in runs:
            for name, us in sample["front_core_us"].items():
                total[compact_name(name)] += us / len(runs)
        costs.append(total)
    old, new = costs
    keys = sorted(old.keys() | new.keys(), key=lambda k: abs(new[k] - old[k]), reverse=True)[:5]
    print(f"[SCATTER_FRONT] rank={rank} mean_main_core_us/group {sum(old.values()):.2f}->{sum(new.values()):.2f} "
          f"delta={sum(new.values()) - sum(old.values()):+.2f} top_old/new/delta_us "
          + " ".join(f"{k}={old[k]:.2f}/{new[k]:.2f}/{new[k]-old[k]:+.2f}" for k in keys))
    if all("hccl_active_us_by_type" in s for s in before + after):
        kinds = sorted({k for s in before + after for k in s["hccl_active_us_by_type"]})
        fields = []
        for k in kinds:
            a, b = (mean(s["hccl_active_us_by_type"].get(k, 0) for s in runs) for runs in (before, after))
            fields.append(f"{k}={a:.2f}/{b:.2f}/{b-a:+.2f}")
        if fields:
            print(f"[SCATTER_HCCL] rank={rank} separate_comm_track_active_us/group old/new/delta " + " ".join(fields))


def critical_ledger(ranks):
    spans = []
    for pair in range(len(ranks[0]["adjacent"])):
        winners = []
        for mode in MODES:
            readings = [r[mode][pair].get("main_time", {}) for r in ranks]
            if any("span_us" not in entry for entry in readings):
                return None
            rank = max(range(len(ranks)), key=lambda i: readings[i]["span_us"])
            winners.append((rank, readings[rank]))
        spans.append(winners)
    old = [row[0][1] for row in spans]
    new = [row[1][1] for row in spans]
    delta = {k: mean(b["us"][k] - a["us"][k] for a, b in zip(old, new, strict=True)) for k in CATEGORIES}
    change = mean(b["span_us"] - a["span_us"] for a, b in zip(old, new, strict=True))
    if not math.isclose(sum(delta.values()), change, abs_tol=1e-5):
        raise ValueError("main-stream categories do not reconcile to the paired device span")
    return dict(old_us=mean(s["span_us"] for s in old), new_us=mean(s["span_us"] for s in new),
                delta_us=change, terms=delta, winners=[[w[0] for w in pair] for pair in spans],
                missing_joins=sum(v["expected_kv_joins"] - v["assigned_kv_joins"] for v in old+new))


def report_abc(ranks):
    # Select the slowest *whole tail* on each side of a matched replay. Taking the
    # maximum independently per layer would splice together parts of different ranks.
    count = len(ranks[0]["adjacent"])
    matched = []
    for i in range(count):
        pair = []
        for mode in MODES:
            tails = [r[mode][i].get("main_time", {}).get("abc_us") for r in ranks]
            if any(tail is None for tail in tails):
                break
            pair.append(max(tails, key=lambda tail: sum(tail.values())))
        if len(pair) == 2:
            matched.append(pair)
    if not matched:
        print(f"[SCATTER_ABC] matched=0/{count} A/B/C join boundaries unavailable")
        return
    old = [sum(a.values()) for a, _ in matched]
    new = [sum(b.values()) for _, b in matched]
    delta = mean(b-a for a, b in zip(old, new, strict=True))
    faster = sum(b < a for a, b in zip(old, new, strict=True))
    stages = []
    for name in LAYERS[1:]:
        a, b = (mean(pair[side][name] for pair in matched) for side in (0, 1))
        stages.append(f"{name}={a:.2f}/{b:.2f}/{b-a:+.2f}")
    print(f"[SCATTER_ABC] A_join_to_last_main_task max_rank_local_us mean={mean(old):.2f}->{mean(new):.2f} "
          f"staged_minus_original_us={delta:+.2f} faster_pairs={faster}/{len(matched)} matched={len(matched)}/{count} "
          "selected_tail_rank old/new/delta_us " + " ".join(stages))


def report_controls(ms_by_rank):
    modes = ("adjacent", "same_fifo_fused", "preloaded_scatter", "host_dma")
    if not all(all(mode in r for mode in modes) for r in ms_by_rank):
        return
    samples = [[1000*max(pair) for pair in zip(*(r[m] for r in ms_by_rank), strict=True)] for m in modes]
    deltas = [[b-a for a, b in zip(before, after, strict=True)] for before, after in zip(samples[:-1], samples[1:])]
    net = [b-a for a, b in zip(samples[0], samples[-1], strict=True)]
    if not all(math.isclose(sum(d), n, abs_tol=1e-6) for d, n in zip(zip(*deltas, strict=True), net, strict=True)):
        raise ValueError("controlled graph changes do not reconcile to the measured net time")
    for name, values in zip(("schedule_and_ready_controls", "scatter_vs_fused_same_fifo", "live_vs_preloaded"),
                            deltas, strict=True):
        print(f"[SCATTER_CAUSE] {name} paired_added_us/group mean={mean(values):+.2f} "
              f"p50={median(values):+.2f} slower_pairs={sum(v > 0 for v in values)}/{len(values)}", flush=True)
    print(f"[SCATTER_CAUSE] sum_us/group={sum(mean(v) for v in deltas):+.2f} "
          f"observed_staged_minus_original_us/group={mean(net):+.2f}", flush=True)


def report_attribution(ranks, group_ms=None):
    sizes = {len(r[mode]) for r in ranks for mode in MODES}
    if len(ranks) != 4 or len(sizes) != 1 or not next(iter(sizes)):
        raise ValueError("expected four TP ranks and equally many paired replays")
    report_abc(ranks)
    for i, r in enumerate(ranks):
        report_deadlines(i, r["adjacent"], r["host_dma"])
        report_front(i, r["adjacent"], r["host_dma"])
    summary = critical_ledger(ranks)
    if summary:
        delta = summary["delta_us"]
        print(f"[SCATTER_MAIN_LEDGER] profiled_slowest_main_stream_us/group "
              f"{summary['old_us']:.2f}->{summary['new_us']:.2f} delta={delta:+.2f} "
              + " ".join(f"{k}={v:+.2f}" for k, v in summary["terms"].items())
              + f" sum={sum(summary['terms'].values()):+.2f} "
              f"unassigned_KV_joins_in_other_wait={summary['missing_joins']}")
        if group_ms:
            real = 1000*(group_ms[1] - group_ms[0])
            print(f"[SCATTER_GROUP_CHECK] unprofiled_slowest_rank_delta_us={real:+.2f} "
                  f"profiled_main_span_delta_us={delta:+.2f} difference_between_measurements_us={real-delta:+.2f}")
    else:
        print("[SCATTER_MAIN_LEDGER] main-stream spans unavailable in these files")


def load_capture(directory):
    result = []
    for rank in range(4):
        data = json.loads((directory / f"rank{rank}.scatter.json").read_text(encoding="utf-8"))
        if any("main_time" not in s or ("span_us" in s["main_time"] and "abc_us" not in s["main_time"])
               for m in MODES for s in data[m]):
            # Previous test versions persisted timings and the exported device timeline.
            # Read those files without launching a graph or invoking the profiler exporter.
            try:
                paths = native_timelines(directory, rank, None, export=False)
                print(f"[SCATTER_MAIN_LEDGER] rank={rank} reading saved device timeline", flush=True)
                wall = json.loads((directory / f"rank{rank}.ranges.json").read_text(encoding="utf-8"))
                schedule = [(p, m) for p, m, _, _ in wall]
                for p, m, _, tasks, _ in trace_ranges(directory / f"rank{rank}.trace.json", schedule, native=paths,
                                                       wall_ranges=wall, retrieval_task=lambda t: is_scatter(t) or
                                                       is_copy(t) or is_sfa(t)):
                    if m in MODES:
                        saved = data[m][p].get("main_time", {})
                        recovered = main_ledger(tasks, m)
                        if "span_us" in recovered or "span_us" not in saved:
                            data[m][p]["main_time"] = recovered
            except (OSError, ValueError) as exc:
                print(f"[SCATTER_MAIN_LEDGER] rank={rank} optional device timeline: {exc}", flush=True)
        result.append(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group-ms", type=float, nargs=2, metavar=("ADJACENT", "STAGED"),
                        help="Unprofiled four-layer means printed by an older run.")
    args = parser.parse_args()
    times = args.directory / "unprofiled.json"
    if times.exists():
        ranks = json.loads(times.read_text(encoding="utf-8"))
        report_controls(ranks)
        if args.group_ms is None:
            args.group_ms = [mean(max(pair) for pair in zip(*(r[m] for r in ranks), strict=True)) for m in MODES]
    report_attribution(load_capture(args.directory), args.group_ms)


if __name__ == "__main__":
    main()
