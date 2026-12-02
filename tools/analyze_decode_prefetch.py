#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline analysis of a serving decode capture. Accepts a client run directory or a rank trace.

    python tools/analyze_decode_prefetch.py decode-profile-ON
    python tools/analyze_decode_prefetch.py decode-profile-ON --baseline decode-profile-OFF

Selects rank 0 by default. No NPU, torch or MindStudio installation is needed.
"""

import argparse
import bisect
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import analyze_decode_moe_copy as trace


def dist(values):
    xs = sorted(values)
    if not xs:
        return None
    return {
        "n": len(xs),
        "mean": statistics.fmean(xs),
        "p50": trace.quantile(xs, 0.5),
        "p95": trace.quantile(xs, 0.95),
        "max": xs[-1],
    }


def rank_of(path):
    for parent in (path, *path.parents):
        for part in parent.name.split("_"):
            if part.startswith("rank") and part[4:].isdecimal():
                return int(part[4:])
        if parent.name.endswith("_ascend_pt"):
            info = list(parent.glob("profiler_info_*.json"))
            if len(info) == 1 and info[0].stem.split("_")[-1].isdigit():
                return int(info[0].stem.split("_")[-1])
    return None


def client_metadata(path):
    # Only use an explicit manifest reference to this worker or this very trace.
    # Multiple runs can reside under the same D_dp0 directory.
    destination = path.resolve()
    worker = next((p for p in destination.parents if p.name.endswith("_ascend_pt")), None)
    if worker is None:
        return {}
    matches = []
    for manifest in Path.cwd().glob("decode-profile-*/result.json"):
        try:
            info = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if any(Path(x).resolve() == destination for x in info.get("traces", [])) or any(
            Path(x).resolve() == worker for x in info.get("raw_profiles", [])
        ):
            matches.append(info)
    return matches[0] if len(matches) == 1 else {}


def resolve(source, rank):
    if source.name == "result.json":
        source = source.parent
    if source.is_file():
        known = rank_of(source)
        if known is not None and known != rank:
            raise ValueError(f"{source} belongs to rank {known}, requested rank {rank}")
        return source, client_metadata(source)
    if not source.is_dir():
        raise ValueError(f"Missing input {source}")
    result_file = source / "result.json"
    meta = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
    if result_file.exists():
        files = {Path(x) for x in meta.get("traces", []) if Path(x).is_file()}
        for folder in meta.get("raw_profiles", []):
            files.update(Path(folder).glob("ASCEND_PROFILER_OUTPUT/trace_view.json"))
    else:
        files = set(source.rglob("trace_view.json"))
    hits = sorted(f for f in files if rank_of(f) == rank)
    if not hits and len(files) == 1 and rank_of(next(iter(files))) is None:
        hits = list(files)
    if len(hits) != 1:
        raise ValueError(f"{source}: {len(hits)} traces for rank {rank}; pass the individual trace_view.json")
    return hits[0], meta or client_metadata(hits[0])


class Task(NamedTuple):
    start: int
    end: int
    stream: int
    model: int
    task: int
    op: str
    name: str
    shape: str


@lru_cache(maxsize=4096)
def family(name):
    n = name.lower().replace("_", "")
    return next((op for op in ("alltoall", "allreduce", "allgather", "reducescatter", "broadcast") if op in n), None)


def read_device(path):
    annotations = {}

    def annotated():
        for e in trace.events(path):
            a = e.get("args") or {}
            if e.get("ph") == "X" and "stream id" in a and "kernel" in e.get("name", "").lower():
                cname = family(e["name"])
                if cname:
                    lo = trace.ns(e["ts"])
                    key = (
                        trace.device_id(a["stream id"]),
                        trace.device_id(a.get("task id")),
                        lo,
                        lo + trace.ns(e.get("dur", 0)),
                    )
                    value = (cname, str(a.get("size(Byte)", "")))
                    annotations[key] = value if annotations.get(key, value) == value else None
            yield e

    hardware, physical = set(), set()
    tasks = defaultdict(list)
    for pid, stream, kind, name, a, lo, hi in trace.device_events(
        path, trace.CORE | {"COMMUNICATION"}, hardware, source=annotated()
    ):
        if hi <= lo:
            continue
        if "Physic Stream Id" in a:
            physical.add(pid)
        shape = a.get("Input Shapes") or a.get("Input Dims") or ""
        shape = json.dumps(shape, separators=(",", ":")) if shape not in ("", "N/A", "[]", []) else ""
        op = "hccl" if kind == "COMMUNICATION" else trace.operator(name)
        if op == "hccl":
            shape = str(a.get("size(Byte)", ""))
        if "publishsliceplan" in name.lower().replace("_", ""):
            op = "copy_plan"
        tasks[pid].append(
            Task(
                lo,
                hi,
                stream,
                trace.device_id(a.get("Model Id")),
                trace.device_id(a.get("Task Id")),
                op,
                sys.intern(name),
                sys.intern(shape),
            )
        )
    devices = {}
    for pid in tasks.keys() & (hardware | physical):
        streams, comm = defaultdict(list), []
        for t in tasks[pid]:
            if t.op == "hccl":
                cname, size = annotations.get((t.stream, t.task, t.start, t.end)) or (family(t.name) or "hccl", t.shape)
                comm.append(t._replace(name=cname, shape=sys.intern(size)))
            else:
                streams[t.stream].append(t)
        for lane in streams.values():
            lane.sort(key=lambda t: (t.start, t.task))
        devices[pid] = streams, sorted(comm)
    return devices


def grants(rep, pairs):
    """Bound value-only windows by the inline producer and its last verified KV join."""
    drains = trace.layer_scoped_drains(rep)
    if drains:
        # A shared-expert wait can also be bracketed by two writes. Use KV
        # joins paired to side completions as the anchors, not every such wait.
        consumer_waits = {wait for _, wait, _, _ in pairs}
        anchors = {tid for tid, wait in drains.items() if wait in consumer_waits}
        if not anchors or len(anchors) != len(consumer_waits):
            return None
        producers = sorted(t.task for t in rep.main if t.op in trace.COPY)
        groups = {}
        for tid in sorted(anchors):
            i = bisect.bisect_left(producers, tid) - 1
            if i < 0:
                return None
            groups[producers[i]] = tid + 1
        writes = sorted(t for s, t, k in rep.controls if s == rep.stream and k == "write")
        out = []
        matched = set()
        for producer, last in groups.items():
            ids = writes[bisect.bisect_right(writes, producer):bisect.bisect_right(writes, last)]
            if len(ids) % 2:
                return None
            for start, stop in zip(ids[::2], ids[1::2]):
                opening, closing = (rep.controls[rep.stream, t, "write"] for t in (start, stop))
                if stop == start + 2 and start + 1 in anchors:
                    matched.add(start + 1)
                if opening[1] > closing[0]:
                    return None
                out.append((opening[0], opening[1], closing[0], closing[1], closing[1]))
        if matched != anchors:
            return None
        return out
    pending = None
    out = []
    for (s, task, code), write in sorted(rep.controls.items()):
        if s != rep.stream or code != "write":
            continue
        give = rep.controls.get((s, task + 1, "give"))
        take = rep.controls.get((s, task + 1, "take"))
        if give:
            if pending is not None:
                return None
            pending = (write[0], give[0])
        if take:
            if pending is None or not pending[0] <= pending[1] <= write[0] <= take[1]:
                return None
            out.append((*pending, write[0], take[0], take[1]))
            pending = None
    return out if pending is None else None


def whole(rows):
    return trace.span(rows).prefix[-1]


def intersection_ranges(a, b):
    pieces = []
    i = j = 0
    while i < len(a.starts) and j < len(b.starts):
        lo, hi = max(a.starts[i], b.starts[j]), min(a.ends[i], b.ends[j])
        if lo < hi:
            pieces.append((lo, hi))
        if a.ends[i] <= b.ends[j]:
            i += 1
        else:
            j += 1
    return trace.Intervals(pieces)


def norm_starts(rep):
    starts = []
    left = 0
    times = [t.start for t in rep.main]
    for layer, sfa in enumerate(rep.sfas):
        right = bisect.bisect_left(times, sfa.start)
        before = rep.main[left:right]
        kv = next((i for i, t in enumerate(before) if t.op == "kv_norm"), None)
        if kv is None:
            return None
        ns = [t.start for t in before[:kv] if t.op == ("input_add_norm" if layer else "rms_norm")]
        if not ns:
            return None
        starts.append(ns[-1] if layer else ns[0])
        left = right + 1
    return starts


@dataclass
class Sample:
    start: int
    end: int
    values: dict
    slots: dict
    copy_layers: dict
    piece_ids: dict
    waits: dict
    gates: list | None
    issue: str | None
    shapes: tuple
    deadline_groups: list
    layers: dict = field(default_factory=dict)
    unattributed: tuple = ()
    long_calls: tuple = ()
    side_tasks: tuple = ()
    inline_tasks: tuple = ()


def make_sample(rep, comm, aux=(), unattributed=()):
    starts = norm_starts(rep)
    pairs, issue = trace.pair_copies(rep)
    gs = grants(rep, pairs)
    if gs == [] and any(t.op == "copy_piece" for t in rep.side) and any(k[2] == "give" for k in rep.controls):
        gs = None
    side = trace.span(rep.side)
    all_rows = [*rep.main, *comm, *aux]
    copies = [*rep.side, *(t for t in rep.main if t.op in trace.COPY)]
    all_copy = trace.span(copies)
    front = [t for t in all_rows if t.op not in trace.COPY]
    fg = trace.span(front)
    compute = trace.span(t for t in rep.main if t.op not in trace.COPY)
    total = rep.end - rep.start
    intersection = fg.intersect(all_copy)
    values = {
        "graph_ms": total,
        "foreground_union_ms": fg.prefix[-1],
        "copy_union_ms": all_copy.prefix[-1],
        "side_copy_ms": side.prefix[-1],
        "inline_copy_ms": whole(t for t in rep.main if t.op in trace.COPY),
        "copy_x_foreground_ms": intersection,
        "side_x_main_compute_ms": compute.intersect(side),
        "side_x_hccl_ms": trace.span(comm).intersect(side),
        "side_x_other_graph_compute_ms": trace.span(aux).intersect(side),
        "side_x_unattributed_compute_ms": trace.span(unattributed).intersect(side),
        "outside_foreground_and_copy_ms": total - fg.prefix[-1] - all_copy.prefix[-1] + intersection,
        "plan_ms": whole(t for t in rep.main if t.op == "copy_plan"),
    }
    slots = {}
    counts = Counter()
    shapes = set()
    copy_layers = defaultdict(list)
    for t in sorted(all_rows):
        layer = bisect.bisect_right(starts, t.start) - 1 if starts else -1
        if t.op in trace.COPY:
            if starts:
                copy_layers[layer].append(t)
            continue
        name = t.name if t.op in {"other_compute", "hccl"} else t.op
        if t.stream != rep.stream and t.op != "hccl":
            name = "aux/" + name
        key = (layer, name)
        counts[key] += 1
        slots[(*key, counts[key])] = t
        if t.shape and t.op in {"sfa", "quant_matmul", "hccl"}:
            shapes.add((name, t.shape))
    waits, piece_ids = {}, {}
    layers = {}
    for layer, wait, parts, pending in pairs:
        copy_layers[layer] = parts
        waits[layer] = wait[0]
        for j, t in enumerate(parts):
            piece_ids[t] = (layer, j, len(parts))
        layers[layer] = {
            "kv_pending_us": pending / 1000,
            "join_us": (wait[1] - wait[0]) / 1000,
            "ready_early_us": max(0, wait[0] - parts[-1].end) / 1000,
        }
    if not issue:
        values["kv_pending_ms"] = sum(p for _, _, _, p in pairs)
        values["consumer_join_ms"] = sum(w[1] - w[0] for _, w, _, _ in pairs)
    if gs is not None:
        values["close_wait_ms"] = sum(end - take for _, _, _, take, end in gs)
        values["close_with_copy_ms"] = sum(side.overlap(take, end) for _, _, _, take, end in gs)
        values["admitted_foreground_ms"] = sum(fg.overlap(give, shut) for _, give, shut, _, _ in gs)
        values["side_outside_grant_ms"] = side.prefix[-1] - sum(side.overlap(give, end) for _, give, _, _, end in gs)
        if gs and not issue and trace.layer_scoped_drains(rep):
            consume = sorted(w[0] for _, w, _, _ in pairs)
            early = [(give, shut) for _, give, shut, _, _ in gs
                     if bisect.bisect_left(consume, give) == bisect.bisect_right(consume, shut)]
            body = trace.Intervals(early)
            values["early_window_body_ms"] = body.prefix[-1]
            values["side_copy_in_early_windows_ms"] = body.intersect(side)
            # Count only physical copy outside all grants that overlaps real
            # foreground work. The intersection measures exposure, not delay.
            granted = trace.Intervals((give, end) for _, give, _, _, end in gs)
            side_with_front = intersection_ranges(side, fg)
            values["side_outside_grant_x_foreground_ms"] = (
                side_with_front.prefix[-1] - granted.intersect(side_with_front)
            )
    for layer, parts in copy_layers.items():
        layers.setdefault(layer, {}).update(
            copy_us=whole(parts) / 1000,
            pieces=len(parts),
            piece_p95_us=trace.quantile(sorted(t.end - t.start for t in parts), 0.95) / 1000,
            copy_span_us=(parts[-1].end - parts[0].start) / 1000,
            copy_x_foreground_us=trace.span(parts).intersect(fg) / 1000,
        )
    # Each consecutive run of side consumers follows one inline indexer in grouped GLM.
    # Verify the producer's fork record before its own copy and the first dependent copy.
    groups = []
    if starts and not issue:
        for layer in sorted(waits):
            if (rep.stream, rep.sfas[layer - 1].task + 1, "record") in rep.controls:
                continue  # A new adjacent post-SFA fork is not a shared-indexer grant.
            if groups and layer == groups[-1][1][-1] + 1:
                groups[-1][1].append(layer)
                continue
            roots = copy_layers.get(layer - 1)
            if not roots or roots[0].stream != rep.stream:
                continue
            records = [
                hi
                for (s, tid, code), (_, hi) in rep.controls.items()
                if s == rep.stream
                and code == "record"
                and tid < roots[0].task
                and starts[layer - 1] <= hi <= roots[0].start + trace.SKEW_NS
                and hi <= copy_layers[layer][0].start + trace.SKEW_NS
            ]
            if records:
                groups.append((max(records), [layer]))
    if gs and waits and {k for _, group in groups for k in group} == set(waits):
        pending = trace.Intervals((release, copy_layers[group[-1]][-1].end) for release, group in groups)
        open_gate = trace.Intervals((give, shut) for _, give, shut, _, _ in gs)
        opportunity = intersection_ranges(intersection_ranges(open_gate, pending), fg)
        values["admitted_front_with_backlog_ms"] = opportunity.prefix[-1]
        values["admitted_front_with_backlog_but_copy_idle_ms"] = opportunity.prefix[-1] - opportunity.intersect(side)
    long_calls = tuple(
        (name, layer, t.start, t.end - t.start, side.overlap(t.start, t.end))
        for (layer, name, _), t in slots.items()
        if name in {"allreduce", "dispatch"} and t.end - t.start >= 1_000_000
    )
    return Sample(
        rep.start,
        rep.end,
        {k: v / 1e6 for k, v in values.items()},
        slots,
        dict(copy_layers),
        piece_ids,
        waits,
        gs,
        issue,
        tuple(sorted(shapes)),
        groups,
        layers,
        tuple(unattributed),
        long_calls,
        tuple(rep.side),
        tuple(t for t in rep.main if t.op in trace.COPY),
    )


class Index:
    def __init__(self, items):
        self.items = sorted(items, key=lambda p: p[1].start)
        self.starts = [t.start for _, t in self.items]
        self.max_ends = []
        for _, t in self.items:
            self.max_ends.append(max(t.end, self.max_ends[-1] if self.max_ends else t.end))

    def during(self, lo, hi):
        left = bisect.bisect_right(self.max_ends, lo)
        right = bisect.bisect_left(self.starts, hi)
        return [(k, t) for k, t in self.items[left:right] if t.end > lo]


class Windows:
    def __init__(self, sample):
        self.sample = sample
        self.front = Index(sample.slots.items())
        self.side = Index((key, t) for t, key in sample.piece_ids.items())
        self.copy = trace.span(t for parts in sample.copy_layers.values() for t in parts)
        self.unknown = trace.span(sample.unattributed)
        self.all_by_id = {
            (layer, j, len(parts)): t for layer, parts in sample.copy_layers.items() for j, t in enumerate(parts)
        }
        self.all_parts = Index(self.all_by_id.items())
        self.shuts = [g[2] for g in sample.gates or []]

    def clean_front(self, keys):
        tasks = [self.sample.slots.get(k) for k in keys]
        if not tasks or any(t is None for t in tasks) or self.sample.issue:
            return None
        lo, hi = min(t.start for t in tasks), max(t.end for t in tasks)
        if (
            self.copy.overlap(lo, hi)
            or self.unknown.overlap(lo, hi)
            or {k for k, _ in self.front.during(lo, hi)} != set(keys)
        ):
            return None
        # The foreground-alone span must not include a KV join or a gate drain.
        if any(lo <= t < hi for t in self.sample.waits.values()) or (
            bisect.bisect_left(self.shuts, hi) > bisect.bisect_left(self.shuts, lo)
        ):
            return None
        return hi - lo, whole(tasks)

    def clean_copy(self, ids):
        tasks = [self.all_by_id.get(k) for k in ids]
        if self.sample.issue or not ids or any(t is None for t in tasks):
            return None
        lo, hi = tasks[0].start, tasks[-1].end
        if (
            self.unknown.overlap(lo, hi)
            or self.front.during(lo, hi)
            or [k for k, _ in self.all_parts.during(lo, hi)] != list(ids)
        ):
            return None
        # An intentional pause between grants is not part of isolated copy cost.
        if bisect.bisect_left(self.shuts, hi) != bisect.bisect_left(self.shuts, lo):
            return None
        return hi - lo


def replay_budget(sample, demand, slots, *, observed=None):
    """Fluid FIFO bound. Each layer expires at its own consumer, even if later grants are idle."""
    if not sample.waits or set(sample.waits) != {k for _, group in sample.deadline_groups for k in group}:
        return None
    saved = 0
    for release, group in sample.deadline_groups:
        if any(demand.get(layer) is None for layer in group):
            return None
        remaining = [demand[layer] for layer in group]
        for i, layer in enumerate(group):
            deadline = sample.waits[layer]
            budget = observed.overlap(release, deadline) if observed is not None else 0
            for start, end, amount in slots:
                if release <= start and end <= deadline:
                    if amount is None:
                        return None
                    budget += amount
                elif start < deadline < end or start < release < end:
                    # Boundary through an unresolved shared grant: decline the estimate.
                    return None
            for j in range(i, len(group)):
                take = min(remaining[j], budget)
                saved += take
                remaining[j] -= take
                budget -= take
            release = deadline
    return saved


def window_report(samples, baseline):
    # For the potential use baseline-only references when a baseline was supplied.
    chosen = [Windows(s) for s in samples]
    refs = [Windows(s) for s in baseline] if baseline else chosen
    copy_refs = refs + chosen if baseline else refs
    runs, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
    counts = Counter()

    @cache
    def front_ref(keys):
        if not keys:
            return 0, 0
        values = [v for r in refs if (v := r.clean_front(keys)) is not None]
        return tuple(statistics.fmean(x) for x in zip(*values)) if values else (None, None)

    @cache
    def copy_ref(ids):
        if not ids:
            return 0
        values = [v for r in copy_refs if (v := r.clean_copy(ids)) is not None]
        return statistics.fmean(values) if values else None

    @cache
    def layer_cost(layer):
        # A serial baseline often moves a whole layer in one kernel. Its cost is
        # useful for the ideal bound; it is not a reference for a particular slice.
        times = []
        for r in refs:
            parts = r.sample.copy_layers.get(layer, [])
            if parts and not r.sample.issue and all(not r.front.during(t.start, t.end) for t in parts):
                times.append(whole(parts))
        return statistics.fmean(times) if times else None

    for index in chosen:
        s = index.sample
        if not s.gates or s.issue:
            counts["replays_without_verified_grants_or_KV"] += 1
            continue
        isolated_slots = []
        measured_net = measured_copy = 0
        for lo, _, shut, _, end in s.gates:
            fs = index.front.during(lo, end)
            cs = index.side.during(lo, end)
            keys = tuple(k for k, _ in fs)
            ids = tuple(k for k, _ in cs)
            label = "+".join(k[1] for k in keys) or "drain/control"
            report = groups[label]
            elapsed = end - lo
            report["elapsed_us"].append(elapsed / 1000)
            report["pieces"].append(len(ids))
            report["closing_tail_us"].append((end - shut) / 1000)
            counts["grants"] += 1
            counts["assigned_pieces"] += len(ids)
            fspan = trace.span(t for _, t in fs)
            cspan = trace.span(t for _, t in cs)
            report["timeline_intersection_us"].append(fspan.intersect(cspan) / 1000)
            # Partial external HCCL or a straddling piece has no whole-work comparison.
            if any(t.start < lo or t.end > end for _, t in fs + cs):
                counts["partial_task_windows"] += 1
                isolated_slots.extend((a, b, None) for a, b in zip(fspan.starts, fspan.ends))
                continue
            front, active = front_ref(keys)
            if keys:
                # A grant may include the consumer wait followed by QKV. Timestamp
                # only the foreground portion, so post-join QKV goes to later layers.
                first, last = min(t.start for _, t in fs), max(t.end for _, t in fs)
                isolated_slots.append((first, last, active))
            copy = copy_ref(ids)
            if keys and front is not None and copy is not None and not index.unknown.overlap(lo, end):
                net = front + copy - elapsed
                report["net_saved_us"].append(net / 1000)
                report["front_alone_us"].append(front / 1000)
                report["copy_alone_us"].append(copy / 1000)
                report["exposed_vs_front_us"].append((elapsed - front) / 1000)
                counts["referenced_windows"] += 1
                counts["referenced_pieces"] += len(ids)
                measured_net += net
                measured_copy += copy
            elif ids:
                counts["windows_with_copy_missing_reference"] += 1
        if measured_copy:
            runs["matched_windows_net_ms"].append(measured_net / 1e6)
            runs["matched_windows_copy_reference_ms"].append(measured_copy / 1e6)
        demand = {k: whole(s.copy_layers[k]) for k in s.waits}
        # A DCP collective can cross both grant and consumer boundaries.
        # Split the measured hardware intervals exactly at each FIFO deadline.
        admitted = trace.Intervals((give, shut) for _, give, shut, _, _ in s.gates)
        observed = intersection_ranges(admitted, trace.span(s.slots.values()))
        frozen = replay_budget(s, demand, (), observed=observed)
        if frozen is not None:
            runs["observed_duration_FIFO_ceiling_ms"].append(frozen / 1e6)
            runs["observed_duration_side_demand_ms"].append(sum(demand.values()) / 1e6)
            runs["observed_duration_min_exposed_ms"].append((sum(demand.values()) - frozen) / 1e6)
        costs = {k: layer_cost(k) for k in s.waits}
        bound = replay_budget(s, costs, isolated_slots)
        if bound is not None:
            runs["isolated_reference_FIFO_ceiling_ms"].append(bound / 1e6)
            runs["isolated_reference_side_demand_ms"].append(sum(costs.values()) / 1e6)
            runs["isolated_reference_min_exposed_ms"].append((sum(costs.values()) - bound) / 1e6)
    fractions = {}
    for label, numerator, denominator in (
        ("observed_duration_FIFO_pct", "observed_duration_FIFO_ceiling_ms", "observed_duration_side_demand_ms"),
        ("isolated_reference_FIFO_pct", "isolated_reference_FIFO_ceiling_ms", "isolated_reference_side_demand_ms"),
        ("matched_grants_net_pct", "matched_windows_net_ms", "matched_windows_copy_reference_ms"),
    ):
        fractions[label] = trace.pct(sum(runs.get(numerator, [])), sum(runs.get(denominator, [])))
    counts["paired_side_pieces"] = sum(len(s.piece_ids) for s in samples)
    return {
        "counts": dict(counts),
        "per_replay": {k: dist(v) for k, v in runs.items()},
        "percent": fractions,
        "windows": {k: {m: dist(v) for m, v in d.items()} for k, d in groups.items()},
        "reference": "Window net = isolated foreground span + isolated span of identical ordinal slice(s) "
        "- whole grant elapsed including close. References are averages across replays; "
        "row misses per request are not encoded. A partial reference covers only reported grants.",
        "ceiling": "Fractionally divisible FIFO work, same observed grants, each layer's fork and deadline; "
        "zero admission overhead/competition. The observed-duration scenario freezes ON durations. "
        "The isolated-reference scenario uses clean foreground and layer copy costs.",
    }


def samples_from(path, layers, *, read_controls=True):
    print(f"[PREFETCH] {path}: reading hardware kernels and HCCL", file=sys.stderr, flush=True)
    devices = read_device(path)
    found = {pid: trace.discover(streams, layers) for pid, (streams, _) in devices.items()}
    candidates = [pid for pid, reps in found.items() if any(r.mode == "target_decode" for r in reps)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one device with a target SFA graph, found {candidates}")
    pid = candidates[0]
    reps = found[pid]
    if read_controls:
        print(
            f"[PREFETCH] reading device gate and consumer events ({len(reps)} candidate replays)",
            file=sys.stderr,
            flush=True,
        )
        trace.load_controls(path, {pid: reps})
    comm = devices[pid][1]
    comm_index = Index((0, t) for t in comm)
    streams = devices[pid][0]
    extra = {lane: Index((0, t) for t in tasks if t.op not in trace.COPY) for lane, tasks in streams.items()}
    last = {}
    for rep in reps:
        key = rep.stream, rep.model
        last[key] = max(last.get(key, -1), max(t.task for t in rep.main if t.model == rep.model))
    graphs, omitted, sequence = defaultdict(list), Counter(), []
    for rep in reps:
        if rep.mode != "target_decode" or not rep.complete or rep.parallel or rep.crossing_copy:
            omitted["partial_or_ambiguous"] += 1
            sequence.append(None)
            continue
        if not any(t.model == rep.model and t.task == last[rep.stream, rep.model] for t in rep.main):
            omitted["truncated_graph_tail"] += 1
            sequence.append(None)
            continue
        track = [
            t
            for _, t in comm_index.during(rep.start, rep.end)
            if t.start >= rep.start and t.end <= rep.end and t.model in {rep.model, *trace.BAD_ID}
        ]
        aux, unknown = [], []
        for lane, index in extra.items():
            if lane == rep.stream:
                continue
            for _, t in index.during(rep.start, rep.end):
                if rep.start <= t.start and t.end <= rep.end and t.model == rep.model:
                    aux.append(t)
                else:
                    unknown.append(t)
        sample = make_sample(rep, track, aux, unknown)
        graphs[rep.model, rep.stream].append(sample)
        sequence.append((rep.model, rep.stream, rep.start))
    if not graphs:
        raise ValueError("No complete decode replays; check --layers and trace export")
    return graphs, sequence, dict(omitted)


def serving(meta, bench_path):
    times, tpots = [], []
    for req in meta.get("measurements", []):
        if "request_seconds" in req:
            times.append(1000 * req["request_seconds"])
            if req.get("ttft_seconds") is not None and req.get("completion_tokens", 0) > 1:
                tpots.append(1000 * (req["request_seconds"] - req["ttft_seconds"]) / (req["completion_tokens"] - 1))
    out = {
        "request_e2e_ms": dist(times),
        "request_tpot_ms": dist(tpots),
        "tpot_source": "request timestamps"
        if tpots
        else "unavailable: non-streaming profile client has no first-token timestamp",
        "workload": {
            k: meta[k] for k in ("model", "concurrency", "prefix_tokens", "output_tokens", "prompt_sha256") if k in meta
        },
    }
    if bench_path:
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        if "mean_tpot_ms" not in bench:
            raise ValueError(f"{bench_path}: expected vllm bench serve JSON with mean_tpot_ms")
        out["request_tpot_ms"] = {
            q: bench[k]
            for q, k in (("mean", "mean_tpot_ms"), ("p50", "median_tpot_ms"), ("p95", "p95_tpot_ms"))
            if k in bench
        }
        out["tpot_source"] = str(bench_path)
    return out


def graph_report(samples, cadences):
    values, layer_values, ops = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for s in samples:
        for k, v in s.values.items():
            values[k].append(v)
        for layer, metrics in s.layers.items():
            for k, v in metrics.items():
                layer_values[layer][k].append(v)
        for (_, name, _), task in s.slots.items():
            ops[name].append((task.end - task.start) / 1000)
    tails = {}
    for name in ("allreduce", "dispatch"):
        calls = [call for s in samples for call in s.long_calls if call[0] == name]
        if not calls:
            continue
        _, layer, ts, duration, concurrent = max(calls, key=lambda c: c[3])
        tails[name] = {
            "calls_ge_1ms": len(calls),
            "long_call_ms_per_replay": sum(c[3] for c in calls) / len(samples) / 1e6,
            "worst_layer": layer,
            "worst_start_ns": ts,
            "worst_ms": duration / 1e6,
            "side_copy_during_worst_us": concurrent / 1000,
        }
    return {
        "replays": len(samples),
        "ms_per_replay": {k: dist(v) for k, v in values.items()},
        "consecutive_start_interval_ms": dist(cadences),
        "join_pairing_errors": dict(Counter(s.issue for s in samples if s.issue)),
        "gate_parse_errors": sum(s.gates is None for s in samples),
        "observed_gated_replays": sum(bool(s.gates) for s in samples),
        "verified_indexer_group_sizes": dict(Counter(len(group) for s in samples for _, group in s.deadline_groups)),
        "layers": {k: {m: dist(xs) for m, xs in v.items()} for k, v in layer_values.items()},
        "operator_us": {name: dist(v) for name, v in ops.items()},
        "long_calls": tails,
    }


def signature(samples):
    # Graph ids are process-local. The SFA family distinguishes DCP from replicated SFA.
    s = samples[0]
    layers = tuple(
        (k[0], t.name.lower().replace("_", "").split("sparseflashattention")[-1][:3] == "dcp", t.op)
        for k, t in s.slots.items()
        if t.op in {"sfa", "dispatch", "fused_moe"}
    )
    shapes = {shape for rep in samples for shape in rep.shapes}
    return layers, shapes


def pick_baseline(active, graphs, forced):
    a, a_shapes = signature(active)
    choices = []
    for key, samples in graphs.items():
        if forced is not None and key[0] != forced:
            continue
        b, b_shapes = signature(samples)
        # Metadata can be absent from one export. Check all common named shapes.
        labels = {x[0] for x in a_shapes} & {x[0] for x in b_shapes}
        compatible = all(
            {x[1] for x in a_shapes if x[0] == label} == {x[1] for x in b_shapes if x[0] == label} for label in labels
        )
        if a == b and compatible:
            choices.append(key)
    return choices


def per_op_delta(on, off):
    # Compare the same layer/name/ordinal rather than pooling a different mix of layers.
    def positions(samples):
        rows = defaultdict(list)
        for s in samples:
            for k, t in s.slots.items():
                rows[k].append((t.end - t.start) / 1000)
        return rows

    new, old = positions(on), positions(off)
    totals = defaultdict(float)
    for k in new.keys() & old.keys():
        if len(new[k]) == len(on) and len(old[k]) == len(off):
            totals[k[1]] += (statistics.fmean(new[k]) - statistics.fmean(old[k])) / 1000
    return dict(sorted(totals.items(), key=lambda item: -item[1]))


def compare_graph(on, off):
    def diff(key):
        return statistics.fmean(s.values[key] for s in off) - statistics.fmean(s.values[key] for s in on)

    parts = {
        "foreground_shorter_ms": diff("foreground_union_ms"),
        "copy_shorter_ms": diff("copy_union_ms"),
        "additional_intersection_ms": -diff("copy_x_foreground_ms"),
        "outside_both_shorter_ms": diff("outside_foreground_and_copy_ms"),
    }
    saved = diff("graph_ms")
    return {
        "device_saved_ms_per_replay": saved,
        "device_saved_pct": trace.pct(saved, statistics.fmean(s.values["graph_ms"] for s in off)),
        "contributions_ms": parts,
        "reconciliation_error_ms": saved - sum(parts.values()),
        "main_and_hccl_growth_ms_by_op": per_op_delta(on, off),
    }


def choose_latest():
    paths = sorted(Path.cwd().glob("decode-profile-*/result.json"), key=lambda p: p.parent.name, reverse=True)
    if not paths:
        raise ValueError("No decode-profile-*/result.json here; pass a run directory or trace file")
    return paths[0].parent


def capture(source, rank, layers, bench):
    path, meta = resolve(source, rank)
    graphs, seq, skips = samples_from(path, layers)
    summaries = {}
    for key, samples in graphs.items():
        cadence = [(n[2] - p[2]) / 1e6 for p, n in zip(seq, seq[1:]) if p and n and p[:2] == key and n[:2] == key]
        summaries[key] = graph_report(samples, cadence)
    service = serving(meta, bench)
    requests = meta.get("measurements", [])
    tokens = {r.get("completion_tokens", 0) for r in requests}
    complete = [s for samples in graphs.values() for s in samples]
    # A batch makespan includes the last session's tail. Dividing by a common
    # per-session output length is meaningful for the fixed-length client only.
    service["batch_target_graph_span_ms"] = (max(s.end for s in complete) - min(s.start for s in complete)) / 1e6
    if (
        len(tokens) == 1
        and min(tokens) > 1
        and len(requests) == meta.get("concurrency")
        and not skips
        and meta.get("prefill_batch_barrier")
        and meta.get("target_d_url")
        and all(len(r.get("routes", ())) == 1 for r in requests)
    ):
        service["batch_device_span_ms_per_output_interval"] = service["batch_target_graph_span_ms"] / (min(tokens) - 1)
    return (
        {
            "trace": str(path),
            "excluded": skips,
            "serving": service,
            "graphs": {graph_name(k): v for k, v in summaries.items()},
        },
        graphs,
    )


def graph_name(key):
    return f"{key[0]}/stream{key[1]}"


def value(x):
    return "n/a" if x is None else f"{x:.3f}"


def avg(mapping, key):
    return (mapping.get(key) or {}).get("mean")


def show(report):
    for prefix in ("enabled", "baseline"):
        cap = report.get(prefix)
        if not cap:
            continue
        sr = cap["serving"]
        print(f"[{prefix}] {cap['trace']}; excluded replays={cap['excluded']}")
        print(
            f"  request E2E {value(avg(sr, 'request_e2e_ms'))} ms/request, "
            f"TPOT {value(avg(sr, 'request_tpot_ms'))} ms/output token ({sr['tpot_source']})"
        )
        print(
            f"  target first-to-last graph {value(sr['batch_target_graph_span_ms'])} ms; "
            f"batch device span / (output length - 1)={value(sr.get('batch_device_span_ms_per_output_interval'))} ms"
        )
        for key, data in cap["graphs"].items():
            ms = data["ms_per_replay"]
            print(
                f"  graph {key} n={data['replays']} device={value(avg(ms, 'graph_ms'))} ms/replay, "
                f"start-to-start={value(avg(data, 'consecutive_start_interval_ms'))} ms/step"
            )
            print(
                f"    copy inline/side={value(avg(ms, 'inline_copy_ms'))}/{value(avg(ms, 'side_copy_ms'))}, "
                f"side x compute/HCCL={value(avg(ms, 'side_x_main_compute_ms'))}/{value(avg(ms, 'side_x_hccl_ms'))}, "
                f"KV pending/close={value(avg(ms, 'kv_pending_ms'))}/{value(avg(ms, 'close_wait_ms'))} ms/replay"
            )
            print(
                f"    gated={data['observed_gated_replays']}/{data['replays']}, "
                f"group sizes={data['verified_indexer_group_sizes']}, join errors={data['join_pairing_errors']}, "
                f"gate parse errors={data['gate_parse_errors']}"
            )
            for name in ("dispatch", "expert_gemm", "combine", "dynamic_quant", "allreduce", "alltoall"):
                op = data["operator_us"].get(name)
                if op:
                    print(f"    {name} mean/p95/max {op['mean']:.2f}/{op['p95']:.2f}/{op['max']:.2f} us/call")
            for name, tail in data["long_calls"].items():
                print(
                    f"    {name} >=1 ms: {tail['calls_ge_1ms']} calls, "
                    f"{tail['long_call_ms_per_replay']:.3f} ms/replay; worst L{tail['worst_layer']} "
                    f"{tail['worst_ms']:.3f} ms, local side copy during it {tail['side_copy_during_worst_us']:.2f} us"
                )
            print(
                f"    open + backlog + foreground={value(avg(ms, 'admitted_front_with_backlog_ms'))} ms/replay; "
                f"of which copy idle={value(avg(ms, 'admitted_front_with_backlog_but_copy_idle_ms'))} ms/replay"
            )
            if data["observed_gated_replays"]:
                print(
                    f"    close wait coincident with copy={value(avg(ms, 'close_with_copy_ms'))}, "
                    f"side copy outside grant including drain={value(avg(ms, 'side_outside_grant_ms'))} ms/replay"
                )
            if "early_window_body_ms" in ms:
                print(
                    f"    early window body/copy in body={value(avg(ms, 'early_window_body_ms'))}/"
                    f"{value(avg(ms, 'side_copy_in_early_windows_ms'))} ms/replay, "
                    f"closed-gate copy x foreground={value(avg(ms, 'side_outside_grant_x_foreground_ms'))} ms/replay"
                )
    if "serving_gain" in report:
        for k, v in report["serving_gain"].items():
            print(f"[serving] {k}: {value(v)}")
    for key, data in report["analysis"].items():
        delta = data.get("comparison")
        if delta:
            print(
                f"[gain] {key} vs {data['baseline_graph']}: {delta['device_saved_ms_per_replay']:+.3f} ms/replay "
                f"({delta['device_saved_pct']:+.2f}%), ledger {json.dumps(delta['contributions_ms'])}"
            )
            print(
                "  matched operators, largest increases (ms/replay):",
                [(k, round(v, 3)) for k, v in delta["main_and_hccl_growth_ms_by_op"].items() if v > 0][:5],
            )
        if data.get("comparison_status"):
            print(f"[match] {key}: {data['comparison_status']}")
        w = data["window_analysis"]
        m = w["per_replay"]
        print(
            f"[windows] {key} verified={w['counts']}, "
            f"FIFO ceiling observed/isolated={value(avg(m, 'observed_duration_FIFO_ceiling_ms'))}/"
            f"{value(avg(m, 'isolated_reference_FIFO_ceiling_ms'))} ms/replay, "
            f"net on referenced grants={value(avg(m, 'matched_windows_net_ms'))} ms/replay"
        )
        print("  coverage (%):", w["percent"])
        print(
            "  exposed copy even with ideal scheduling (observed/isolated costs):",
            value(avg(m, "observed_duration_min_exposed_ms")),
            "/",
            value(avg(m, "isolated_reference_min_exposed_ms")),
            "ms/replay",
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument(
        "enabled",
        nargs="?",
        type=Path,
        help="Enabled client run, worker directory or rank trace; "
        "default: latest decode-profile-* in current directory",
    )
    cli.add_argument("--baseline", type=Path, help="Same DCP/workload with the optimization disabled")
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--layers", type=int, default=78, help="Target layer count (GLM-5.3 default: 78)")
    cli.add_argument("--graph", type=int, help="Select enabled graph ID")
    cli.add_argument(
        "--baseline-graph", type=int, help="Explicit baseline graph when workload signatures are ambiguous"
    )
    cli.add_argument("--serving", type=Path, help="Optional vllm bench serve JSON for the enabled workload")
    cli.add_argument("--baseline-serving", type=Path, help="Corresponding baseline serving benchmark JSON")
    cli.add_argument("--output", type=Path, default=Path("decode-prefetch-report.json"))
    args = cli.parse_args()
    if args.baseline_graph is not None and (not args.baseline or args.graph is None):
        cli.error("--baseline-graph requires --baseline and --graph")
    if args.baseline_serving and not args.baseline:
        cli.error("--baseline-serving requires --baseline")
    if args.layers < 2 or args.rank < 0:
        cli.error("set --layers >= 2 and --rank >= 0")
    cap, active = capture(args.enabled or choose_latest(), args.rank, args.layers, args.serving)
    out = {
        "enabled": cap,
        "analysis": {},
        "rank": args.rank,
        "device_scope": "Per-rank target graph, first through last main AI kernel. Foreground is main compute, "
        "same-graph auxiliary compute and physical HCCL within replay. Intersection is wall time.",
        "group_scope": "Consumer waits require one side FIFO with completion records matched to main waits. "
        "Theoretical budgets use verified consecutive consumer layers after an inline producer.",
    }
    off = {}
    if args.baseline:
        base, off = capture(args.baseline, args.rank, args.layers, args.baseline_serving)
        out["baseline"] = base
        a, b = cap["serving"], base["serving"]
        mismatch = [k for k in a["workload"].keys() & b["workload"].keys() if a["workload"][k] != b["workload"][k]]
        if mismatch:
            raise ValueError(f"Client workload differs in {mismatch}; compare captures of the same workload")
        gain = {}
        for key in ("request_e2e_ms", "request_tpot_ms"):
            left, right = avg(b, key), avg(a, key)
            if left is not None and right is not None:
                gain[key + "_saved"] = left - right
        out["serving_gain"] = gain
    selected = {key: rows for key, rows in active.items() if args.graph is None or key[0] == args.graph}
    if not selected:
        raise ValueError(f"Graph {args.graph} absent. Available: {list(active)}")
    matches = {key: pick_baseline(rows, off, args.baseline_graph) for key, rows in selected.items()}
    usage = Counter(opts[0] for opts in matches.values() if len(opts) == 1)
    for key, samples in selected.items():
        analysis = {}
        refs = []
        choices = matches[key]
        if len(choices) == 1 and usage[choices[0]] == 1:
            refs = off[choices[0]]
            analysis.update(baseline_graph=graph_name(choices[0]), comparison=compare_graph(samples, refs))
        elif off:
            analysis["comparison_status"] = (
                f"Candidates {list(map(graph_name, choices))}; check workload and use "
                "--graph and --baseline-graph to resolve shared/ambiguous signatures."
            )
        analysis["window_analysis"] = window_report(samples, refs)
        out["analysis"][graph_name(key)] = analysis
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    show(out)
    print(f"[PREFETCH] report {args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"[PREFETCH] {exc}")
