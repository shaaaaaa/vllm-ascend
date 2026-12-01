#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Identify contention in the OFF capture using hardware execution intervals (one pass per trace)."""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import analyze_decode_moe_copy as trace
from analyze_decode_prefetch import Index, graph_name, pick_baseline, resolve, samples_from

MIN_REPLAYS = 3
NS_PER_MS = 1_000_000


class View:
    def __init__(self, sample):
        self.side = trace.span(sample.side_tasks)
        self.inline = trace.span(sample.inline_tasks)
        self.unknown = trace.span(sample.unattributed)
        self.front = {}
        mult = Counter(k[:2] for k in sample.slots)
        for k, t in sample.slots.items():
            self.front[(*k, mult[k[:2]], t.name, t.shape)] = t
        self.findex = Index(self.front.items())
        self.front_active = trace.span(self.front.values())
        # One FIFO in this optimization. Raw side tasks are available even if
        # the consumer wait was absent from the export.
        self.single_fifo = len({t.stream for t in sample.side_tasks}) <= 1
        self.copy = {(j, len(sample.side_tasks), t.name, t.shape): t for j, t in enumerate(sample.side_tasks)}
        self.cindex = Index(self.copy.items())

    def clean_slot(self, t):
        return not (
            self.side.overlap(t.start, t.end)
            or self.inline.overlap(t.start, t.end)
            or self.unknown.overlap(t.start, t.end)
        )

    def isolated_span(self, keys, foreground):
        lookup, index = (self.front, self.findex) if foreground else (self.copy, self.cindex)
        tasks = [lookup.get(k) for k in keys]
        if not keys or any(t is None for t in tasks):
            return None
        lo, hi = min(t.start for t in tasks), max(t.end for t in tasks)
        concurrent = self.side if foreground else self.front_active
        if concurrent.overlap(lo, hi) or self.inline.overlap(lo, hi) or self.unknown.overlap(lo, hi):
            return None
        if {k for k, _ in index.during(lo, hi)} != set(keys):
            return None
        return hi - lo

    def windows(self):
        # Shared foreground kernels connect copy slices into a single measurement.
        # Include the whole kernel duration. Cutting at copy.end would erase its tail.
        intervals = [(t.start, t.end) for t in self.copy.values()]
        intervals.extend((t.start, t.end) for t in self.front.values() if self.side.overlap(t.start, t.end))
        bounds = []
        for lo, hi in sorted(intervals):
            if bounds and lo < bounds[-1][1]:
                bounds[-1] = (bounds[-1][0], max(bounds[-1][1], hi))
            else:
                bounds.append((lo, hi))
        for lo, hi in bounds:
            fg = self.findex.during(lo, hi)
            cp = self.cindex.during(lo, hi)
            valid = (
                self.single_fifo
                and bool(fg)
                and not self.inline.overlap(lo, hi)
                and not self.unknown.overlap(lo, hi)
                and all(lo <= t.start and t.end <= hi for _, t in fg)
            )
            yield hi - lo, tuple(sorted(k for k, _ in fg)), tuple(k for k, _ in cp), valid


def sample_windows(base, reference):
    refs = {}
    total_windows = matched = gross_copy = referenced_copy = 0
    net = opportunity = isolated_copy = isolated_front = 0
    model_ceiling = with_reference = 0
    for v in base:
        for elapsed, front, parts, valid in v.windows():
            total_windows += 1
            active = sum(v.copy[k].end - v.copy[k].start for k in parts)
            gross_copy += active
            # Optimistic direct local budget on uncovered windows. Copy may be
            # moved off the critical path, with all other waits held fixed.
            model_ceiling += active
            if not valid or any(k[0] < 0 for k in front):
                continue
            for keys, foreground in ((front, True), (parts, False)):
                cache_key = (foreground, keys)
                if cache_key in refs:
                    continue
                clean = [t for r in base if (t := r.isolated_span(keys, foreground)) is not None]
                if foreground and len(clean) < MIN_REPLAYS:
                    clean = [t for r in reference if (t := r.isolated_span(keys, True)) is not None]
                refs[cache_key] = statistics.median(clean) if len(clean) >= MIN_REPLAYS else None
            f, c = refs[True, front], refs[False, parts]
            if f is not None:
                floor = max(f, c or 0)
                if floor <= elapsed:
                    # Keep the reference work and its internal order. Even an ideal
                    # schedule must execute that work. Reserve full copy budget on
                    # unmatched or inconsistent references rather than extrapolating.
                    model_ceiling -= max(0, active - (elapsed - floor))
                    with_reference += active
            if f is None or c is None:
                continue
            matched += 1
            referenced_copy += active
            isolated_front += f
            isolated_copy += c
            net += f + c - elapsed
            opportunity += elapsed - max(f, c)
    divisor = len(base) * NS_PER_MS
    return {
        "total_windows": total_windows,
        "matched_windows": matched,
        "matched_pct_of_observed_copy": trace.pct(referenced_copy, gross_copy),
        "reference_conditioned_local_ceiling_ms_per_replay": model_ceiling / divisor,
        "pct_of_copy_with_consistent_foreground_reference": trace.pct(with_reference, gross_copy),
        "front_alone_ms_per_replay_on_matched_windows": isolated_front / divisor if matched else None,
        "copy_alone_ms_per_replay_on_matched_windows": isolated_copy / divisor if matched else None,
        "net_overlap_ms_per_replay_on_matched_windows": net / divisor if matched else None,
        "net_pct_of_isolated_copy_on_matched_windows": trace.pct(net, isolated_copy),
        "ideal_extra_ms_per_replay_on_matched_windows": opportunity / divisor if matched else None,
    }


def graph_contention(samples, control_samples=()):
    base = [View(s) for s in samples]
    reference = [View(s) for s in control_samples]
    clean_off, hits = defaultdict(list), defaultdict(lambda: defaultdict(list))
    clean_on = defaultdict(list)
    op_intersections = Counter()
    hit_count = Counter()
    for v in base:
        by_op = defaultdict(list)
        for k, t in v.front.items():
            hit = v.side.overlap(t.start, t.end)
            if hit:
                by_op[k[1]].append((t.start, t.end))
                hit_count[k[1]] += 1
                if k[0] >= 0 and not v.unknown.overlap(t.start, t.end) and not v.inline.overlap(t.start, t.end):
                    group = "at_entry" if v.side.includes(t.start) else "arrived_during"
                    hits[k][group].append(t.end - t.start)
            elif v.clean_slot(t):
                clean_off[k].append(t.end - t.start)
        for op, intervals in by_op.items():
            op_intersections[op] += trace.Intervals(intervals).intersect(v.side)
    for v in reference:
        for k, t in v.front.items():
            if k in hits and v.clean_slot(t):
                clean_on[k].append(t.end - t.start)

    # Compare within a layer, kernel variant, shape, occurrence and multiplicity.
    # Weight the two medians by the number of OFF exposed calls in that position.
    positions = []
    per_op = defaultdict(lambda: defaultdict(Counter))
    for k, groups in hits.items():
        clean, source = clean_off[k], "OFF"
        if len(clean) < MIN_REPLAYS:
            clean, source = clean_on[k], "ON"
        for group, exposed in groups.items():
            row = {
                "layer": k[0],
                "op": k[1],
                "occurrence": k[2],
                "multiplicity": k[3],
                "kernel": k[4],
                "shape_or_bytes": k[5],
                "exposure": group,
                "num_exposed": len(exposed),
                "clean_off_n": len(clean_off[k]),
                "clean_on_n": len(clean_on[k]),
            }
            positions.append(row)
            bucket = per_op[k[1]][group]
            n = len(exposed)
            bucket["hits"] += n
            if min(n, len(clean)) < MIN_REPLAYS:
                continue
            old, observed = statistics.median(clean), statistics.median(exposed)
            row.update(
                reference=source,
                clean_p50_us=old / 1000,
                exposed_p50_us=observed / 1000,
                delta_us=(observed - old) / 1000,
            )
            bucket["compared"] += n
            bucket["ref_" + source] += n
            bucket["clean_sum"] += n * old
            bucket["hit_sum"] += n * observed

    def summarize(b):
        n = b["compared"]
        return {
            "exposed_n": b["hits"],
            "compared_n": n,
            "reference_off_n": b["ref_OFF"],
            "reference_on_n": b["ref_ON"],
            "matched_clean_us": b["clean_sum"] / n / 1000 if n else None,
            "matched_exposed_us": b["hit_sum"] / n / 1000 if n else None,
            "matched_delta_us": (b["hit_sum"] - b["clean_sum"]) / n / 1000 if n else None,
        }

    n = len(base)
    copy = sum(v.side.prefix[-1] for v in base)
    both = sum(v.side.intersect(v.front_active) for v in base)
    return {
        "replays": n,
        "off_device_ms": statistics.fmean(s.values["graph_ms"] for s in samples),
        "local_copy_time_budget_ms": copy / n / NS_PER_MS,
        "outside_foreground_ms": (copy - both) / n / NS_PER_MS,
        "op_intersections_are_nonadditive_across_concurrent_streams": True,
        "operators": {
            name: {
                "side_intersection_ms_per_replay": value / n / NS_PER_MS,
                "exposed_calls": hit_count[name],
                **{g: summarize(per_op[name][g]) for g in ("at_entry", "arrived_during")},
            }
            for name, value in op_intersections.most_common()
        },
        "positions": positions,
        "windows": sample_windows(base, reference),
    }


def fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def show(name, data):
    win = data["windows"]
    print(
        f"[OFF] graph {name} n={data['replays']}  device={data['off_device_ms']:.3f} ms/replay, "
        f"side copy={data['local_copy_time_budget_ms']:.3f}, outside foreground={data['outside_foreground_ms']:.3f}"
    )
    print(
        "  operator: intersection ms/replay; matched clean -> exposed us/call "
        "(entry and late separately, matched/exposed)"
    )
    operators = data["operators"]
    shown = list(operators)[:10]
    for op in (
        "dispatch",
        "expert_gemm",
        "combine",
        "fused_moe",
        "dynamic_quant",
        "v_up",
        "sfa",
        "allreduce",
        "allgather",
        "alltoall",
        "hccl",
    ):
        if op in operators and op not in shown:
            shown.append(op)
    for op in shown:
        detail = operators[op]
        items = []
        for group in ("at_entry", "arrived_during"):
            g = detail[group]
            items.append(
                f"{group} {fmt(g['matched_clean_us'])}->{fmt(g['matched_exposed_us'])} "
                f"({g['compared_n']}/{g['exposed_n']})"
            )
        print(
            f"    {op}: {detail['side_intersection_ms_per_replay']:.4f}, {detail['exposed_calls']} hits; "
            + ", ".join(items)
        )
    print(
        f"  whole-work windows matched={win['matched_windows']}/{win['total_windows']}, "
        f"share of OFF copy={fmt(win['matched_pct_of_observed_copy'])}%, "
        f"effective overlap={fmt(win['net_overlap_ms_per_replay_on_matched_windows'])} ms/replay, "
        f"ideal extra on matched windows={fmt(win['ideal_extra_ms_per_replay_on_matched_windows'])} ms/replay"
    )
    print(
        f"  reference-conditioned local ceiling={win['reference_conditioned_local_ceiling_ms_per_replay']:.3f}"
        f" ms/replay; foreground reference covers {fmt(win['pct_of_copy_with_consistent_foreground_reference'])}% "
        "of OFF copy; remainder budgeted at its full device duration"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("off", type=Path)
    cli.add_argument("--reference", type=Path, help="Optional ON trace, fallback for clean foreground samples only")
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--layers", type=int, default=78)
    cli.add_argument("--output", type=Path, default=Path("decode-off-contention.json"))
    args = cli.parse_args()
    off_path, off_meta = resolve(args.off, args.rank)
    off, _, omitted = samples_from(off_path, args.layers, read_controls=False)
    on = {}
    if args.reference:
        on_path, on_meta = resolve(args.reference, args.rank)
        for key in ("model", "concurrency", "prefix_tokens", "output_tokens", "prompt_sha256"):
            if key in off_meta and key in on_meta and off_meta[key] != on_meta[key]:
                raise ValueError(f"Workload mismatch in {key}")
        on, _, _ = samples_from(on_path, args.layers, read_controls=False)
    matches = {key: pick_baseline(samples, on, None) for key, samples in off.items()} if on else {}
    usage = Counter(options[0] for options in matches.values() if len(options) == 1)
    report = {
        "off": str(off_path),
        "excluded_off_replays": omitted,
        "graphs": {},
        "scope": "OFF rank-local hardware time. Clean/exposed differences are observational. "
        "Dynamic KV misses, routed expert load and peer arrival times are unobserved. "
        "Whole-work estimates require isolated references for both streams; shared windows count once. "
        "Ideal model assumes simultaneous readiness, perfect overlap and fixed work. "
        "No extrapolation from matched windows to unmatched or to TPOT.",
    }
    for key, samples in sorted(off.items()):
        choices = matches.get(key, [])
        matched = len(choices) == 1 and usage[choices[0]] == 1
        data = graph_contention(samples, on[choices[0]] if matched else ())
        data["fallback_reference_graph"] = graph_name(choices[0]) if matched else None
        report["graphs"][graph_name(key)] = data
        show(graph_name(key), data)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[OFF] full operator list and per-position results: {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"[OFF] {exc}")
