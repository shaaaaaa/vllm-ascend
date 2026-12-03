#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attribute four-rank DCP benchmark replays using hardware timestamps. Units: us."""

import argparse
import bisect
import json
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from itertools import chain
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_decode_layer_gaps import CONTROL, Task, Timeline, is_copy, ns
from summarize_prefill_profile import complete_events

LAYERS = ("indexer", "A", "B", "C")
WAITS = {"EVENT_WAIT", "CAPTURE_WAIT"}
LEDGER = (
    "inline_copy",
    "plan",
    "consumer_wait",
    "close_wait",
    "other_wait",
    "main_comm",
    "foreground",
    "other_control",
    "gap",
)


def duration(task):
    return (task.stop - task.start) / 1000


def collective(name):
    name = re.sub(r"[^a-z0-9]", "", name.lower())
    return next((kind for kind in ("alltoall", "allreduce", "allgather") if kind in name), None)


def compact_name(name):
    return re.sub(r"_\d+$", "", name.lower())


def trace_id(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return -1


def native_timelines(directory, rank, stamp, *, export=True):
    if stamp is None:
        root = directory / "raw" / f"rank{rank}"
        captures = list(root.glob("*_ascend_pt"))
    else:
        root = directory.parent / "export_only_prof_dir"
        captures = [p for p in root.glob(f"*_{stamp}*_ascend_pt") if (p / f"profiler_info_{rank}.json").is_file()]
    if len(captures) != 1:
        raise ValueError(f"rank{rank}: expected one raw capture under {root} (stamp={stamp}), found {len(captures)}")
    profiles = [p for p in captures[0].glob("PROF_*") if p.is_dir()]
    if len(profiles) != 1:
        raise ValueError(f"rank{rank}: expected one PROF_* under {captures[0]}, found {len(profiles)}")
    profile = profiles[0]
    output = profile / "mindstudio_profiler_output"

    def files():
        return sorted(p for p in output.glob("msprof_*.json") if re.fullmatch(r"msprof_(?:slice_)?\d+.*\.json", p.name))

    paths = files()
    if not paths:
        if not export:
            raise FileNotFoundError(f"no exported msprof timeline under {output}")
        log = directory / f"rank{rank}.msprof.log"
        print(f"[DCP_DETAIL] exporting {profile}; log={log}", flush=True)
        with log.open("w") as stream:
            status = subprocess.run(
                ["msprof", "--export=on", f"--output={profile.resolve()}"], stdout=stream, stderr=subprocess.STDOUT
            )
        paths = files()
        if status.returncode or not paths:
            raise ValueError(f"rank{rank}: msprof rc={status.returncode}, {len(paths)} timeline files; see {log}")
    return paths


def record_marker(markers, event):
    match = re.fullmatch(r"DCP_DETAIL/(\d+)/([^/]+)", str(event.get("name", "")))
    if match and event.get("ph") == "X":
        lo = ns(event["ts"])
        markers[int(match[1]), match[2]] = (lo, lo + ns(event.get("dur", 0)))


def trace_ranges(path, schedule, *, native=(), wall_ranges=None, retrieval_task=is_copy):
    hardware, comm, markers = defaultdict(list), defaultdict(list), {}
    if native and path.is_file():
        # The old framework exporter writes CPU ranges before it appends CANN.
        # Recover only complete labels from that prefix. All device tasks still
        # come from strictly parsed native files.
        try:
            for event in complete_events(path):
                record_marker(markers, event)
        except ValueError as exc:
            if "Incomplete trace event" not in str(exc):
                print(f"[DCP_DETAIL] {path.name}: CPU markers unavailable ({exc})", flush=True)
    labels = {}
    for event in chain.from_iterable(complete_events(p) for p in (native or [path])):
        name, pid = str(event.get("name", "")), str(event.get("pid"))
        args = event.get("args") or {}
        if event.get("ph") == "M" and name == "process_name":
            labels[pid] = str(args.get("name", "")).lower()
        if event.get("ph") != "X":
            continue
        start = ns(event["ts"])
        stop = start + ns(event.get("dur", 0))
        if name.startswith("DCP_DETAIL/"):
            record_marker(markers, event)
        process = labels.get(pid, "")
        named_comm = collective(name)
        physical = process == "ascend hardware" or "Physic Stream Id" in args or "Task Type" in args
        if not (physical or named_comm):
            continue
        stream = args.get("Physic Stream Id", event.get("tid", -1))
        task = Task(
            start,
            stop,
            trace_id(stream),
            trace_id(args.get("Model Id")),
            trace_id(args.get("Task Id")),
            name,
            args.get("Task Type") or (name if name in CONTROL else ""),
        )
        if named_comm:
            comm[pid].append(task)
        if physical:
            hardware[pid].append(task)
    comm = {
        pid: track
        for pid, track in comm.items()
        if any(label in labels.get(pid, "") for label in ("hccl", "communication"))
    }
    owners = [pid for pid, rows in hardware.items() if any(retrieval_task(t) for t in rows)]
    if len(owners) != 1:
        raise ValueError(f"expected one hardware copy device in {path.name}, found {owners}")
    tasks = sorted(hardware[owners[0]])
    launches = sorted({t.start for t in tasks if t.kind == "MODEL_EXECUTE"})
    copy_starts = [t.start for t in tasks if retrieval_task(t)]
    windows = {(pair, mode): (lo, hi) for pair, mode, lo, hi in (wall_ranges or [])}
    for index, (pair, mode) in enumerate(schedule):
        bounds = markers.get((pair, mode))
        method = "CPU record_function enclosing synchronized target"
        if not bounds:
            bounds = windows.get((pair, mode))
            method = "host wall clock enclosing synchronized target"
        if bounds and bisect.bisect_left(copy_starts, bounds[0]) == bisect.bisect_left(copy_starts, bounds[1]):
            bounds = None
        if not bounds:
            # Each target has exactly one prime replay. MODEL_EXECUTE duration
            # is submission time; the NEXT launch bounds this target instead.
            if len(launches) != 2 * len(schedule):
                yield pair, mode, f"missing marker; got {len(launches)} model launches", [], {}
                continue
            bounds = (
                launches[2 * index + 1],
                launches[2 * index + 2] if index + 1 < len(schedule) else max(t.stop for t in tasks) + 1,
            )
            method = "validated alternating prime/target model launches"
        lo, hi = bounds
        yield (
            pair,
            mode,
            method,
            [t for t in tasks if lo <= t.start < hi and t.kind != "MODEL_EXECUTE"],
            {pid: [t for t in rows if lo <= t.start < hi] for pid, rows in comm.items()},
        )


def coalesce(rows):
    result = []
    for t in sorted(rows):
        if (
            result
            and t.kind in WAITS | {"NOTIFY_WAIT", "MEM_WAIT_VALUE"}
            and t.task >= 0
            and (t.task, t.model, t.kind) == (result[-1].task, result[-1].model, result[-1].kind)
        ):
            result[-1] = result[-1]._replace(stop=max(result[-1].stop, t.stop))
        else:
            result.append(t)
    return result


def window_net(sample, serial, isolated):
    """Compare identical whole slices and foreground work, counting a shared grant once."""
    if any("gate-to-piece" in note for note in sample["notes"]):
        return
    serial_ops = {(op["layer"], op["key"]): op for op in serial["ops"]}
    for g in sample["windows"]:
        if g["name"] == "drain" and not g["op_keys"]:
            continue
        layer = g["layer"]
        if g["name"] == "dcp_all_to_all":
            front = serial["layers"][layer].get("alltoall_us")
        elif g["op_keys"] and all((layer, key) in serial_ops for key in g["op_keys"]):
            ops = [serial_ops[layer, key] for key in g["op_keys"]]
            lo, hi = min(op["start_us"] for op in ops), max(op["start_us"] + op["us"] for op in ops)
            in_span = [op for op in serial["ops"] if lo <= op["start_us"] < hi]
            copy_in_span = any(
                t["start_us"] < hi and t["stop_us"] > lo for row in serial["layers"].values() for t in row["pieces"]
            )
            front = hi - lo if len(in_span) == len(ops) and not copy_in_span else None
        else:
            front = None
        if front is None:
            continue
        ids = g["piece_ids"]
        if ids:
            # Include inter-piece FIFO overhead in the isolated reference.
            # Only a contiguous run of whole copies is comparable.
            order = [(name, j) for name in LAYERS[1:] for j in range(len(isolated["layers"][name]["pieces"]))]
            indices = [order.index(tuple(key)) for key in ids]
            if indices != list(range(indices[0], indices[-1] + 1)):
                continue
            parts = [sample["layers"][name]["pieces"][j] for name, j in ids]
            if any(t["stop_us"] > g["start_us"] + g["elapsed_us"] + 1 for t in parts):
                continue
            first, last = (isolated["layers"][name]["pieces"][j] for name, j in (ids[0], ids[-1]))
            copy = last["stop_us"] - first["start_us"]
        else:
            copy = 0.0
        net = front + copy - g["elapsed_us"]
        g.update(
            front_alone_us=front,
            copy_alone_span_us=copy,
            net_saved_us=net,
            exposed_vs_front_us=g["elapsed_us"] - front,
            net_pct_of_copy=100 * net / copy if copy else None,
        )


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(
        n=len(ordered),
        mean=statistics.mean(ordered),
        median=statistics.median(ordered),
        p95=ordered[ceil(0.95 * len(ordered)) - 1],
        min=ordered[0],
        max=ordered[-1],
    )


def critical_deltas(rank_results, timings, candidate, baseline):
    # Critical rank is selected separately on each replay in each arm.
    # Only arithmetic means of paired deltas have an additive breakdown.
    profiled = []
    pairs = sorted({p for rank in rank_results for (p, mode) in rank if mode == baseline})
    for p in pairs:
        if not all((p, m) in rank for m in (candidate, baseline) for rank in rank_results):
            continue
        before, after = [
            max((rank[p, m] for rank in rank_results), key=lambda r: r["main_span_us"]) for m in (baseline, candidate)
        ]
        if not all(s.get("ledger_attribution_complete", True) for s in (before, after)):
            continue
        delta = {k: before["ledger_us"][k] - after["ledger_us"][k] for k in LEDGER}
        span_delta = before["main_span_us"] - after["main_span_us"]
        if abs(sum(delta.values()) - span_delta) > 0.01:
            raise ValueError("critical-path ledger does not reconcile")
        profiled.append(
            dict(
                pair=p, before_rank=before["rank"], after_rank=after["rank"], saved_us=span_delta, ledger_saved_us=delta
            )
        )
    saved = [
        1000 * (max(r[baseline][i] for r in timings) - max(r[candidate][i] for r in timings))
        for i in range(len(timings[0][baseline]))
    ]
    ledger = {k: statistics.mean(s["ledger_saved_us"][k] for s in profiled) for k in LEDGER} if profiled else None
    return dict(
        unprofiled_paired_saved_us=describe(saved),
        profile_pairs=profiled,
        profile_paired_saved_us=describe([s["saved_us"] for s in profiled]),
        profile_mean_ledger_saved_us=ledger,
    )


def show(value):
    return "-" if value is None else f"{value:.2f}"


def summarize(directory, *, raw_stamp=None):
    directory = Path(directory)
    if raw_stamp is not None and not re.fullmatch(r"\d{14,17}", raw_stamp):
        raise ValueError("--raw-stamp expects 14 to 17 timestamp digits from the *_ascend_pt directory name")
    meta = json.loads((directory / "capture.json").read_text())
    ranks, inputs, issues = [], {}, Counter()
    for rank, labels in enumerate(meta["windows_by_rank"]):
        data = {}
        path = directory / f"rank{rank}.trace.json"
        try:
            native = []
            if raw_stamp or (directory / "raw").is_dir():
                native = native_timelines(directory, rank, raw_stamp)
            inputs[rank] = [str(p.resolve()) for p in (native or [path])]
            ranges_file = directory / f"rank{rank}.ranges.json"
            wall_ranges = json.loads(ranges_file.read_text()) if ranges_file.is_file() else []
            print(f"[DCP_DETAIL] reading rank{rank} from {inputs[rank][0]} ({len(inputs[rank])} file(s))", flush=True)
            targets = trace_ranges(path, meta["schedule"], native=native, wall_ranges=wall_ranges)
            for pair, mode, method, rows, comm in targets:
                try:
                    sample = replay_stats(rows, comm, mode, meta["pieces"][mode], labels.get(mode, []))
                except (ValueError, IndexError) as exc:
                    issues[f"rank{rank}:{mode}: {exc} ({method})"] += 1
                    continue
                sample.update(rank=rank, pair=pair, mode=mode, target_selection=method)
                for row in sample["layers"].values():
                    row["payload_bytes"] = meta["misses_per_rank"][rank] * meta["row_bytes"]
                    if row["copy_active_us"] > 0:
                        row["payload_GB_s_active"] = row["payload_bytes"] / (1000 * row["copy_active_us"])
                    parts = row["pieces"]
                    quotient, extra = divmod(meta["misses_per_rank"][rank], len(parts))
                    sizes = [quotient + (j < extra) for j in range(len(parts))]
                    if len(parts) > 1 and mode in ("grouped_gate", "grouped_no_a2a_window", "copy_16_plan_token"):
                        sizes = meta["rank_layouts"][rank]["planned_rows"]
                    for part, size in zip(parts, sizes, strict=True):
                        part["rows"] = size
                        part["payload_bytes"] = size * meta["row_bytes"]
                for note in sample["notes"]:
                    issues[f"rank{rank}:{mode}: {note}"] += 1
                data[pair, mode] = sample
        except (ValueError, OSError) as exc:
            issues[f"rank{rank}: {exc}"] += 1
        for (pair, mode), sample in data.items():
            if not sample["windows"]:
                continue
            pure = "copy_1" if meta["pieces"][mode] == 1 else "copy_16_plan_token"
            if (pair, "serial") in data and (pair, pure) in data:
                window_net(sample, data[pair, "serial"], data[pair, pure])
        ranks.append(data)

    columns = (
        "layer_span_us",
        "copy_active_us",
        "copy_span_us",
        "piece_p95_us",
        "consumer_wait_us",
        "kv_pending_us",
        "close_wait_us",
        "alltoall_us",
        "alltoall_copy_intersection_us",
        "pack_to_combine_us",
        "allgather_us",
        "allreduce_us",
    )
    print("[DCP_LAYER] rank mode layer | medians (us): " + " ".join(columns), flush=True)
    layer_stats, window_stats, op_stats = [], [], []
    for rank, data in enumerate(ranks):
        for mode in meta["modes"]:
            samples = [s for (_, m), s in data.items() if m == mode]
            for layer in LAYERS:
                rows = [s["layers"][layer] for s in samples if layer in s["layers"]]
                if not rows:
                    continue
                keys = {k for row in rows for k in row if k != "pieces"}
                stats = {k: describe([row[k] for row in rows if k in row]) for k in keys}
                layer_stats.append(dict(rank=rank, mode=mode, layer=layer, stats=stats))
                print(
                    f"[DCP_LAYER] {rank} {mode} {layer} | "
                    + " ".join(show(stats[k]["median"] if k in stats else None) for k in columns)
                )
            grants, ops = defaultdict(list), defaultdict(list)
            for s in samples:
                for g in s["windows"]:
                    grants[g["layer"], g["name"]].append(g)
                for op in s["ops"]:
                    ops[op["layer"], op["key"]].append(op)
            for (layer, name), gs in grants.items():
                fields = (
                    "elapsed_us",
                    "grant_body_us",
                    "close_wait_us",
                    "copy_body_us",
                    "copy_at_close_us",
                    "front_alone_us",
                    "copy_alone_span_us",
                    "net_saved_us",
                    "exposed_vs_front_us",
                )
                stats = {k: describe([g[k] for g in gs if g.get(k) is not None]) for k in fields}
                stats["pieces"] = describe([len(g["piece_ids"]) for g in gs])
                window_stats.append(dict(rank=rank, mode=mode, layer=layer, window=name, stats=stats))
            for (layer, key), matches in ops.items():
                op_stats.append(
                    dict(
                        rank=rank,
                        mode=mode,
                        layer=layer,
                        key=key,
                        time_us=describe([op["us"] for op in matches]),
                        copy_intersection_us=describe([op["copy_intersection_us"] for op in matches]),
                    )
                )

    contrasts = {}
    for baseline in ("adjacent", "grouped_no_a2a_window", "grouped_gate_1", "serial"):
        result = critical_deltas(ranks, meta["rank_samples_ms"], "grouped_gate", baseline)
        contrasts[baseline] = result
        ledger = result["profile_mean_ledger_saved_us"]
        if ledger:
            print(
                f"[DCP_LEDGER] {baseline} -> grouped_gate mean saved us; "
                f"unprofiled={show(result['unprofiled_paired_saved_us']['mean'])} "
                f"profile_main_span={show(result['profile_paired_saved_us']['mean'])} | "
                + " ".join(f"{k}={v:+.2f}" for k, v in ledger.items())
            )
    timings = meta["rank_samples_ms"]
    route = ("adjacent", "adjacent_16", "grouped_no_a2a_window", "grouped_gate")
    bridge = {}
    for old, new in zip(route, route[1:]):
        costs = [
            1000 * (max(rank[new][i] for rank in timings) - max(rank[old][i] for rank in timings))
            for i in range(len(timings[0][old]))
        ]
        bridge[f"{old}->{new}"] = describe(costs)
    total = sum(s["mean"] for s in bridge.values())
    assert abs(total + contrasts["adjacent"]["unprofiled_paired_saved_us"]["mean"]) < 0.01
    print(
        "[DCP_BRIDGE] unprofiled mean added us/four layers: "
        + " ".join(f"{key}={s['mean']:+.2f}" for key, s in bridge.items())
        + f" total={total:+.2f}"
    )
    arrival = []
    for pair, mode in meta["schedule"]:
        if mode.startswith("copy_") or any((pair, mode) not in rank for rank in ranks):
            continue
        for layer in LAYERS:
            for kind in ("allgather", "alltoall", "allreduce"):
                offsets = [r[pair, mode]["layers"][layer].get(kind + "_start_us") for r in ranks]
                if all(x is not None for x in offsets):
                    arrival.append(
                        dict(
                            pair=pair,
                            mode=mode,
                            layer=layer,
                            collective=kind,
                            entry_offsets_us=offsets,
                            relative_entry_spread_us=max(offsets) - min(offsets),
                        )
                    )
    # Compare matched per-operator execution separately from the main-stream ledger.
    op_lookup = {(s["rank"], s["mode"], s["layer"], s["key"]): s for s in op_stats}
    for s in op_stats:
        s["median_delta_us"] = {}
        for base in ("serial", "adjacent", "grouped_no_a2a_window"):
            ref = op_lookup.get((s["rank"], base, s["layer"], s["key"]))
            if ref:
                s["median_delta_us"][base] = s["time_us"]["median"] - ref["time_us"]["median"]
    for rank in range(len(ranks)):
        rows = [
            s
            for s in op_stats
            if s["rank"] == rank and s["mode"] == "grouped_gate" and "adjacent" in s["median_delta_us"]
        ]
        for s in sorted(rows, key=lambda op: abs(op["median_delta_us"]["adjacent"]), reverse=True)[:5]:
            print(
                f"[DCP_OP] rank={rank} {s['layer']} {s['key']} "
                f"median_grouped_minus_adjacent_us={s['median_delta_us']['adjacent']:+.2f} "
                f"timeline_copy_intersection_us={show(s['copy_intersection_us']['median'])}"
            )
    print("[DCP_WINDOW] grouped_gate, medians us: rank layer window pieces elapsed close_wait copy_at_close net_saved")
    for s in window_stats:
        if s["mode"] == "grouped_gate":
            print(
                f"[DCP_WINDOW] {s['rank']} {s['layer']} {s['window']} "
                + " ".join(
                    show(s["stats"][k]["median"] if s["stats"][k] else None)
                    for k in ("pieces", "elapsed_us", "close_wait_us", "copy_at_close_us", "net_saved_us")
                )
            )
    result = dict(
        units="timing fields in microseconds except capture.rank_samples_ms",
        capture=meta,
        timeline_inputs=inputs,
        scope="one indexer plus A/B/C, four ranks, no expert FFN",
        ledger="only main-stream spans are additive; positive saved = baseline minus candidate",
        coverage="timeline intersection is descriptive. Net = matched serial foreground span + "
        "matched isolated copy span - window open through reacquire. Drain excluded. "
        "A2A uses an identified device collective; pack_to_combine is a separate proxy.",
        bridge_unprofiled_added_us=bridge,
        bridge_terms="split adjacent without a plan; switch producer, plan and gates at 16 pieces; "
        "then add the AllToAll window. Paired means telescope to the measured total.",
        collective_entry="offsets measured from each rank's own graph main-stream start",
        relative_collective_arrival=arrival,
        issues=issues,
        contrasts=contrasts,
        layers=layer_stats,
        windows=window_stats,
        operators=op_stats,
        replays=[s for rank in ranks for s in rank.values()],
    )
    decoded = len(result["replays"])
    expected = len(meta["schedule"]) * len(ranks)
    out = directory / ("summary.json" if decoded == expected else "summary.partial.json")
    with TemporaryDirectory(dir=directory) as staging:
        tmp = Path(staging) / out.name
        with tmp.open("w") as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        tmp.replace(out)
    print(
        f"[DCP_DETAIL] {decoded}/{expected} target rank-replays; "
        f"{len(issues)} distinct unavailable-field diagnostics; report={out.resolve()}",
        flush=True,
    )
    for issue, count in issues.items():
        print(f"[DCP_DETAIL] unavailable ({count}): {issue}")
    if decoded != expected:
        raise ValueError(f"decoded {decoded}/{expected} target rank-replays; partial diagnostics in {out}")
    return result


def gate_pairs(main, labels):
    if not labels:
        return []
    # ACL graph prologues/epilogues can write several unrelated words and
    # record a Notify. All real windows lie after the inline indexer copy,
    # and their last close precedes the final consumer's ungated router.
    first = next(t.stop for t in main if is_copy(t))
    last = max(t.stop for t in main if t.kind not in CONTROL)
    candidates = [i for i, t in enumerate(main) if first <= t.start < last and t.kind == "MEM_WRITE_VALUE"]
    if candidates and not any(main[i + 1].kind in ("NOTIFY_RECORD", "NOTIFY_WAIT") for i in candidates):
        if len(candidates) != 2 * len(labels):
            raise ValueError(f"{len(candidates)} device writes for {len(labels)} value-gate labels")
        result = []
        for (layer, name), a, b in zip(labels, candidates[::2], candidates[1::2], strict=True):
            op, cl = main[a], main[b]
            if name == "drain" and (b != a + 2 or main[a + 1].kind not in WAITS or cl.task != op.task + 2):
                raise ValueError(f"missing layer-scoped KV wait for {LAYERS[layer]}")
            result.append((layer, name, op, op, cl, cl._replace(start=cl.stop)))
        return result
    writes = [
        i
        for i, (t, n) in enumerate(zip(main, main[1:]))
        if first <= t.start < last
        and t.kind == "MEM_WRITE_VALUE"
        and n.task == t.task + 1
        and n.kind in ("NOTIFY_RECORD", "NOTIFY_WAIT")
    ]
    if len(writes) != 2 * len(labels):
        raise ValueError(f"{len(writes)} main write/notify pairs for {len(labels)} capture-labelled grants")
    result = []
    for (layer, name), a, b in zip(labels, writes[::2], writes[1::2], strict=True):
        if b + 1 >= len(main) or main[a + 1].kind != "NOTIFY_RECORD" or main[b + 1].kind != "NOTIFY_WAIT":
            raise ValueError(f"incomplete gate record/take for {LAYERS[layer]}/{name}")
        result.append((layer, name, main[a], main[a + 1], main[b], main[b + 1]))
    return result


def overlap_us(rows, lo, hi):
    return sum(max(0, min(hi, b) - max(lo, a)) for a, b in Timeline((t.start, t.stop) for t in rows).spans) / 1000


def part_rows(copies, layers, pieces):
    if len(copies) != len(layers) * pieces:
        raise ValueError(f"expected {len(layers)} x {pieces} copies, saw {len(copies)}")
    return {layer: copies[i * pieces : (i + 1) * pieces] for i, layer in enumerate(layers)}


def replay_stats(rows, logical, mode, pieces, labels):
    copies = sorted(t for t in rows if is_copy(t))
    only = mode.startswith("copy_")
    notes = []
    if not copies:
        raise ValueError("target has no device copy kernels")
    if only:
        batches = part_rows(copies, range(1, 4), pieces)
        main_stream = copies[0].stream
        if any(t.stream != main_stream for t in copies):
            raise ValueError("copy-only graph had multiple copy streams")
    elif mode == "serial":
        batches = part_rows(copies, range(4), 1)
        main_stream = copies[0].stream
        if any(t.stream != main_stream for t in copies):
            raise ValueError("serial KV copies are on different streams")
    else:
        streams = Counter(t.stream for t in copies)
        root = [s for s, n in streams.items() if n == 1]
        if len(root) != 1 or len(streams) != 2:
            raise ValueError(f"unexpected inline/side stream counts {streams}")
        main_stream = root[0]
        batches = part_rows([t for t in copies if t.stream != main_stream], range(1, 4), pieces)
        batches[0] = [next(t for t in copies if t.stream == main_stream)]
    main = coalesce([t for t in rows if t.stream == main_stream])
    begin, end = main[0].start, max(t.stop for t in main)
    result = {
        "main_stream": main_stream,
        "main_span_us": (end - begin) / 1000,
        "layers": {},
        "windows": [],
        "ops": [],
        "notes": notes,
        "ledger_us": None,
    }
    side = [] if mode == "serial" or only else [t for t in copies if t.stream != main_stream]
    for i, batch in sorted(batches.items()):
        elapsed = (batch[-1].stop - batch[0].start) / 1000
        entries = [
            {
                "start_us": (t.start - begin) / 1000,
                "stop_us": (t.stop - begin) / 1000,
                "us": duration(t),
                "task": t.task,
                "stream": t.stream,
            }
            for t in batch
        ]
        active = sum(v["us"] for v in entries)
        result["layers"][LAYERS[i]] = {
            "copy_active_us": active,
            "copy_span_us": elapsed,
            "copy_gap_us": elapsed - active,
            "piece_p95_us": sorted(v["us"] for v in entries)[ceil(0.95 * len(entries)) - 1],
            "pieces": entries,
        }
    if only:
        result.update(main_stream=None, main_span_us=None, copy_stream=main_stream)
        return result
    try:
        gates = gate_pairs(main, labels)
    except ValueError as exc:
        notes.append(str(exc))
        gates = []
    routers = [
        t
        for t in main
        if "matmul" in t.name.lower() and "fp32" in t.name.lower() and not is_copy(t) and "quant" not in t.name.lower()
    ]
    # The fixture runs one FP32 router GEMM at the end of each layer.
    # Fallback for kernels whose name omits dtype: first three router grants.
    router_ends = [t.stop for t in routers[:3]] if len(routers) == 4 else []
    router_closes = {i: acquire.stop for i, name, _, _, _, acquire in gates if name == "router"}
    if set(router_closes) == {0, 1, 2}:
        router_ends = [router_closes[i] for i in range(3)]
    if not router_ends:
        notes.append(f"layer boundaries unavailable: {len(routers)} FP32 routers")

    def layer_of(task):
        return bisect.bisect_right(router_ends, task.start) if router_ends else None

    waits = {}
    for i in (1, 2, 3):
        if mode == "serial":
            continue
        drains = [(a.stop, b.start) for layer, name, _, a, b, _ in gates if layer == i and name == "drain"]
        if not labels and router_ends:
            lo = router_ends[i - 1]
            # The immediately following consumer joins before its first QKV.
            first_compute = next((t for t in main if t.start >= lo and t.kind not in CONTROL), None)
            if first_compute:
                drains = [(lo, first_compute.start)]
        candidates = [t for lo, hi in drains for t in main if lo <= t.start < hi and t.kind in WAITS]
        last = batches[i][-1].stop
        if len(candidates) != 1 or last > candidates[0].stop + 1000:
            notes.append(f"{LAYERS[i]}: KV join not uniquely matched ({len(candidates)} candidates)")
            continue
        wait = candidates[0]
        waits[wait] = i
        result["layers"][LAYERS[i]].update(
            consumer_wait_us=duration(wait),
            kv_pending_us=max(0, min(last, wait.stop) - wait.start) / 1000,
            own_copy_active_during_wait_us=overlap_us(batches[i], wait.start, wait.stop),
            ready_before_consumer_us=max(0, wait.start - last) / 1000,
        )

    close_tasks = {g[-1] for g in gates}
    ledger = dict.fromkeys(LEDGER, 0.0)
    cursor = begin
    op_index = Counter()
    main_ops = []
    for t in main:
        if t in close_tasks:
            kind = "close_wait"
        elif t in waits:
            kind = "consumer_wait"
        elif t.kind.endswith("_WAIT") or t.kind == "MEM_WAIT_VALUE":
            kind = "other_wait"
        elif is_copy(t):
            kind = "inline_copy"
        elif "sparsepublishsliceplan" in t.name.lower().replace("_", ""):
            kind = "plan"
        elif collective(t.name):
            kind = "main_comm"
        elif t.kind in CONTROL:
            kind = "other_control"
        else:
            kind = "foreground"
        # One ledger entry per consumed ns of the MAIN stream. Side kernels
        # and HCCL streams are separate diagnostics and never added to it.
        ledger["gap"] += max(0, t.start - cursor) / 1000
        ledger[kind] += max(0, t.stop - max(cursor, t.start)) / 1000
        cursor = max(cursor, t.stop)
        if kind in ("foreground", "main_comm", "plan"):
            i = layer_of(t)
            key = (i, compact_name(t.name))
            op_index[key] += 1
            op = {
                "layer": LAYERS[i] if i is not None else None,
                "key": f"{key[1]}#{op_index[key]}",
                "name": t.name,
                "start_us": (t.start - begin) / 1000,
                "us": duration(t),
                "copy_intersection_us": overlap_us(side, t.start, t.stop),
            }
            main_ops.append((t, op))
            result["ops"].append(op)
    result["ledger_us"] = ledger
    result["ledger_attribution_complete"] = len(gates) == len(labels) and (mode == "serial" or len(waits) == 3)
    result["foreground_copy_intersection_us"] = sum(
        overlap_us(side, a, b) for a, b in Timeline((t.start, t.stop) for t, _ in main_ops).spans
    )
    for i, layer in enumerate(LAYERS):
        if router_ends:
            lo, hi = ([begin, *router_ends][i], [*router_ends, end][i])
            result["layers"][layer]["layer_span_us"] = (hi - lo) / 1000
        if gates or not labels:
            result["layers"][layer]["close_wait_us"] = sum(duration(g[-1]) for g in gates if g[0] == i)

    for comm_kind in ("alltoall", "allgather", "allreduce"):
        candidates = [[t for t in track if collective(t.name) == comm_kind] for track in logical.values()]
        candidates.append([t for t in rows if collective(t.name) == comm_kind])
        # Match four outer calls in order. Never sum child SDMA/notify tasks
        # or use a CPU submission as a communication duration.
        calls = None
        for track in candidates:
            outer = []
            for t in sorted(
                (t for t in track if begin <= t.start and t.stop <= end + 1000), key=lambda x: (x.start, -x.stop)
            ):
                if not outer or t.start >= outer[-1].stop:
                    outer.append(t)
                elif t.stop > outer[-1].stop:
                    outer = []
                    break
            if len(outer) == 4 and all(t.stop > t.start for t in outer):
                if router_ends and any(layer_of(t) != i for i, t in enumerate(outer)):
                    continue
                calls = outer
                break
        if calls:
            for i, t in enumerate(calls):
                row = result["layers"][LAYERS[i]]
                row[comm_kind + "_us"] = duration(t)
                row[comm_kind + "_start_us"] = (t.start - begin) / 1000
                row[comm_kind + "_copy_intersection_us"] = overlap_us(side, t.start, t.stop)
        else:
            notes.append(f"{comm_kind}: missing four identifiable device collective ranges")
    for layer in LAYERS:
        ops = [t for t, op in main_ops if op["layer"] == layer]
        packs = [t for t in ops if re.search(r"(?:^|_)pack(?:_|$)", t.name.lower())]
        combines = [t for t in ops if re.search(r"(?:^|_)combine(?:_|$)", t.name.lower())]
        if len(packs) == len(combines) == 1 and combines[0].start >= packs[0].stop:
            result["layers"][layer]["pack_to_combine_us"] = (combines[0].start - packs[0].stop) / 1000
    for i, name, opening, grant, closing, acquire in gates:
        parts = [
            (LAYERS[j], k) for j in (1, 2, 3) for k, t in enumerate(batches[j]) if grant.start <= t.start < acquire.stop
        ]
        inside = [op["key"] for t, op in main_ops if grant.start <= t.start < closing.start]
        result["windows"].append(
            {
                "layer": LAYERS[i],
                "name": name,
                "piece_ids": parts,
                "op_keys": inside,
                "start_us": (opening.start - begin) / 1000,
                "elapsed_us": (acquire.stop - opening.start) / 1000,
                "grant_body_us": (closing.start - grant.stop) / 1000,
                "close_wait_us": duration(acquire),
                "copy_body_us": overlap_us(side, grant.stop, closing.start),
                "copy_at_close_us": overlap_us(side, closing.start, acquire.stop),
            }
        )
    if labels:
        seen = [(layer, k) for g in result["windows"] for layer, k in g["piece_ids"]]
        if len(set(seen)) != len(side) or len(seen) != len(side):
            notes.append(f"gate-to-piece pairing incomplete: {len(set(seen))}/{len(side)}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="dcp-prefetch-detail-* capture directory")
    parser.add_argument("--raw-stamp", help="legacy export_only_prof_dir capture timestamp, e.g. 20261130122005")
    args = parser.parse_args()
    try:
        summarize(args.directory, raw_stamp=args.raw_stamp)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"[DCP_DETAIL] {exc}\n")
