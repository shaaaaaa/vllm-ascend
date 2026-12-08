#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare DCP-on and DCP-off decode wall time and diagnose long TP AllReduces from exported traces."""

from __future__ import annotations

import argparse
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

import compare_decode_host_dma as tr
from decode_pack_trace import attach_pack_samples, report_pack_pairs

NO_DCP = "dp0_pp0_tp0_dcp0_ep0_rank0_283551_20261206215234078_ascend_pt"
MS = 1_000_000
US = 1_000


class Scope(NamedTuple):
    start: int
    end: int
    name: str
    size: int


class Approach(NamedTuple):
    previous: tuple
    elapsed: int
    main_gap: int
    sfa: int
    copy: int
    dma: int


@dataclass
class Site:
    task: tr.Task
    layer: int | None
    role: str
    predecessor: str
    pred_duration: int
    pred_gap: int | None
    outside_main: int
    copy: int
    h2d: int
    untyped_dma: int
    approach: Approach | None = None


@dataclass
class Round:
    start: int
    end: int
    sites: dict = field(default_factory=dict)
    allreduce_ns: int = 0
    uncovered_ns: int = 0
    long_uncovered_ns: int = 0


def site_windows(rep, starts):
    """Only source-anchored projection-to-consumer intervals can identify TP sites."""
    if len(starts) != rep.expected:
        return []
    times = [t.start for t in rep.main]
    windows = []
    head = rep.main[: bisect_left(times, starts[0])]
    embedding = next((t for t in reversed(head) if "maskedfill" in t.name.lower().replace("_", "")), None)
    if embedding:
        windows.append((-1, "embedding", embedding.end, starts[0]))
    for layer, (sfa, stop) in enumerate(zip(rep.sfas, [*starts[1:], rep.end])):
        post = rep.main[bisect_left(times, sfa.end) : bisect_left(times, stop)]
        ffn = next(
            (
                t
                for t in post
                if t.op == "input_add_norm" or t.name.lower().replace("_", "").startswith("addrmsnormdynamicquant")
            ),
            None,
        )
        if ffn is None:
            continue
        vup = next((t for t in post if t.op == "v_up" and t.end <= ffn.start), None)
        if vup:
            gemms = [t for t in post if t.op == "quant_matmul" and vup.end <= t.start and t.end <= ffn.start]
            if gemms:
                windows.append((layer, "O projection", gemms[-1].end, ffn.start))
        tail = post
        if layer == rep.expected - 1:
            final = next((t for t in reversed(post) if t.op == "input_add_norm" and t.start > ffn.end), None)
            if final is None:
                continue
            stop = final.start
            tail = [t for t in post if t.end <= stop]
        swiglu = next((t for t in tail if t.op == "swiglu" and t.start >= ffn.end), None)
        if swiglu:
            gemms = [t for t in tail if t.op == "quant_matmul" and t.start >= swiglu.end]
            if gemms:
                windows.append((layer, "MLP", gemms[-1].end, stop))
    return windows


class RankTrace:
    def __init__(self, long_ns=1_800_000):
        self.long_ns = long_ns
        self.scopes = defaultdict(set)
        self.open_scopes = {}
        self.rounds = {}
        self.order = []
        self.hits = {}
        self.physical = []
        self.unknown_hccl = 0
        self.rows = []
        self.other_hccl = tr.Intervals(())

    def observe_event(self, event, name, args):
        phase = event.get("ph")
        if phase not in ("X", "B", "E") or "Task Type" in args:
            return
        lane = event.get("pid"), event.get("tid")
        if phase == "E":
            if lane not in self.open_scopes:
                return
            entry = self.open_scopes[lane].pop()
            if not self.open_scopes[lane]:
                del self.open_scopes[lane]
            if entry:
                tag, start, name, size = entry
                self.scopes[tag].add(Scope(start, tr.ns(event["ts"]), name, size))
            return
        tag = None
        if "reduce" in name.lower() and tr.collective(name) == "allreduce":
            category = event.get("cat")
            if category == "cpu_op":
                tag = "host Gloo" if "gloo" in name.lower() else "host Torch op"
            elif name.lower().startswith("hcom_"):
                tag = "device hcom envelope"
            elif name.startswith("AscendCL@"):
                tag = "host AscendCL API"
        if tag is None:
            if phase == "B" and lane in self.open_scopes:
                self.open_scopes[lane].append(None)
            return
        start = tr.ns(event["ts"])
        count = tr.device_id(args.get("count"))
        unit = {"BFP16": 2, "BF16": 2, "FP16": 2, "FP32": 4, "INT32": 4, "INT8": 1}.get(
            str(args.get("data_type", "")).upper()
        )
        size = count * unit if unit and count >= 0 else -1
        if phase == "B":
            self.open_scopes.setdefault(lane, []).append((tag, start, name, size))
        elif "dur" in event:
            self.scopes[tag].add(Scope(start, start + tr.ns(event["dur"]), name, size))

    def inspect_device(self, core, comm, transfers, candidates, kept):
        # Prefer hardware tasks labelled by the communication-plane record. A logical hcom span is a different track.
        physical = {(t.stream, t.task, t.start, t.end): t for t in comm.rows if t.op == "allreduce"}
        for track in core.values():
            for t in track:
                if tr.collective(t.name) == "allreduce":
                    physical.setdefault((t.stream, t.task, t.start, t.end), t)
        self.unknown_hccl = sum(t.op == "hccl" for t in comm.rows)
        self.other_hccl = tr.span(t for t in comm.rows if t.op != "allreduce")
        index = tr.TimeIndex(physical.values())
        self.physical = index.rows
        self.order = [r.start for r in candidates]
        for rep in kept:
            rr = self.rounds[rep.start] = Round(rep.start, rep.end)
            calls = [t for t in index.inside(rep.start, rep.end) if t.model in tr.BAD_ID or t.model == rep.model]
            if not calls:
                continue
            starts, _, _ = tr.layer_layout(rep)
            ar = tr.TimeIndex(calls)
            roles = {}
            for layer, role, lo, hi in site_windows(rep, starts):
                hits = ar.inside(lo - tr.SKEW_NS, hi + tr.SKEW_NS)
                if len(hits) == 1:
                    roles[hits[0]] = (layer, role)
            main = tr.span(rep.main)
            active = tr.span(calls)
            rr.allreduce_ns = active.prefix[-1]
            rr.uncovered_ns = rr.allreduce_ns - active.intersect(main)
            long = tr.span(t for t in calls if t.end - t.start >= self.long_ns)
            rr.long_uncovered_ns = long.prefix[-1] - long.intersect(main)
            sfa = tr.span(rep.sfas)
            copy = tr.span(t for t in (*rep.main, *rep.side) if t.op in tr.COPY)
            moves = [t for track in transfers.values() for t in track.inside(rep.start, rep.end) if t.op == "dma"]
            dma = tr.span(moves)
            h2d = tr.span(t for t in moves if t.direction == "H2D")
            untyped = tr.span(t for t in moves if not t.direction)
            front = sorted(rep.main, key=lambda t: t.end)
            ends = [t.end for t in front]
            previous = None
            for t in calls:
                layer, role = roles.get(t, (bisect_right(starts, t.start) - 1 if starts else None, "unmapped"))
                last = bisect_right(ends, t.start) - 1
                pred = front[last] if last >= 0 else None
                site = Site(
                    t,
                    layer,
                    role,
                    pred.name if pred else "-",
                    pred.end - pred.start if pred else 0,
                    t.start - pred.end if pred else None,
                    t.end - t.start - main.overlap(t.start, t.end),
                    copy.overlap(t.start, t.end),
                    h2d.overlap(t.start, t.end),
                    untyped.overlap(t.start, t.end),
                )
                self.hits[t] = rep.start, site
                if t in roles:
                    key = layer, role
                    rr.sites[key] = site
                    if previous and previous.task.end <= t.start:
                        a, b = previous.task.end, t.start
                        site.approach = Approach(
                            (previous.layer, previous.role),
                            b - a,
                            b - a - main.overlap(a, b),
                            sfa.overlap(a, b),
                            copy.overlap(a, b),
                            dma.overlap(a, b),
                        )
                    previous = site


def read_primary(path, layers, long_ns=1_800_000, *, kv_delivery=False, pack_dir=None):
    data = RankTrace(long_ns)
    data.rows, skipped = tr.capture(path, layers, inspector=data, kv_delivery=kv_delivery)
    if not data.rows:
        raise ValueError(f"{path}: no complete {layers}-layer target decode graph ({skipped})")
    data.has_pack = kv_delivery and attach_pack_samples(data.rows, tr.worker_directory(path), pack_dir)
    return data


def read_peer(path, layers):
    # One pass per exported peer. Only rank 0 needs the extra pass for the KV-consumer ledger.
    data = RankTrace()
    found = []
    for core, comm, transfers in tr.read_hardware(path).values():
        reps = tr.discover(core, layers)
        kept, _ = tr.complete_targets(reps)
        if kept:
            found.append((core, comm, transfers, reps, kept))
    if len(found) != 1:
        raise ValueError(f"{path}: found {len(found)} devices with complete target graphs")
    data.inspect_device(*found[0])
    return data


def shape_pairs(before, after):
    """Match the unchanged TP activation/operand size. DCP intentionally changes the SFA input shape."""
    left, right = (tr.grouped(rows) for rows in (before, after))
    edges = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            x, y = a[0], b[0]
            if x["layers"] != y["layers"] or (
                x["layout_observed"] and y["layout_observed"] and x["routed"] != y["routed"]
            ):
                continue
            keys = [k for k in ("qkv_shape", "tp_bytes") if x[k] and y[k]]
            if keys and all(x[k] == y[k] for k in keys):
                edges[i, j] = " ".join(f"{k}={x[k]}" for k in keys)
    return [
        (left[i], right[j], label)
        for (i, j), label in edges.items()
        if sum(a == i for a, _ in edges) == sum(b == j for _, b in edges) == 1
    ]


def bucket(name):
    if name.startswith("gap/"):
        return name
    if name == "sfa":
        return "attention/SFA"
    if name in tr.COPY:
        return "main/KV copy"
    if tr.collective(name) == "allreduce":
        return "main/AllReduce"
    if name in tr.RESIDENT_KERNELS | tr.RING_PLANNERS or name == "resident_plan":
        return "main/KV plan"
    if name in ("fused_moe", "expert_gemm", "combine", "dispatch"):
        return "main/MoE"
    if name in ("dynamic_quant", "quant_matmul", "v_up"):
        return "main/" + name
    if "sfa_dcp" in name.lower():
        return "main/DCP helper"
    return "main/other kernels"


def control_ledger(rows):
    out = Counter()
    for row in rows:
        for name, ms in row["ledger"].items():
            out[bucket(name)] += ms / len(rows)
    return out


def compare_runs(before, after, same_inputs):
    pairs = shape_pairs(before.rows, after.rows)
    for label, run in (("baseline", before), ("DCP-off", after)):
        print(
            f"[{label}] complete={len(run.rows)} attention={dict(Counter(r['dcp'] for r in run.rows))} "
            f"KV routes={dict(Counter(r['route'] for r in run.rows))} "
            f"observed mean target={mean(r['metrics']['device_ms'] for r in run.rows):.3f} ms/replay"
        )
    if {r["route"] for r in before.rows} != {r["route"] for r in after.rows}:
        print("[CONFIG] KV retrieval route also changed; these deltas include both changes.")
    totals = Counter()
    other_kernels = Counter()
    count = sum(len(a) for a, _, _ in pairs)
    groups = [{}, {}]
    peers = {}
    for i, (a, b, label) in enumerate(pairs):
        values = [mean(r["metrics"]["device_ms"] for r in rows) for rows in (a, b)]
        print(
            f"[SHAPE] {label} n={len(a)}/{len(b)} target={values[0]:.3f}->{values[1]:.3f} "
            f"delta={values[1] - values[0]:+.3f} ms/replay; SFA input={a[0]['sfa_shape'] or 'n/a'}"
            f"->{b[0]['sfa_shape'] or 'n/a'}"
        )
        old, new = control_ledger(a), control_ledger(b)
        for k in old.keys() | new.keys():
            totals[k] += (new[k] - old[k]) * len(a) / count
        for rows, sign in ((a, -1), (b, 1)):
            weight = sign * len(a) / (count * len(rows))
            for r in rows:
                for name, ms in r["ledger"].items():
                    if bucket(name) == "main/other kernels":
                        other_kernels[name] += ms * weight
        for side, rows in enumerate((a, b)):
            groups[side].update((r["start"], i) for r in rows)
        for r in b:
            peers[r["start"]] = a
    if not pairs:
        print("[MATCH] no unique common QKV shape or TP payload; reporting per-capture AllReduce evidence")
        for label, run in (("baseline", before), ("DCP-off", after)):
            for rows in tr.grouped(run.rows):
                r = rows[0]
                print(
                    f"  {label} graph={r['id']} qkv={r['qkv_shape']} TP bytes={r['tp_bytes']} "
                    f"n={len(rows)} mean target={mean(x['metrics']['device_ms'] for x in rows):.3f} ms/replay"
                )
        return peers
    print(
        f"[DECODE] common shapes rank0 coverage={count}/{len(before.rows)} and "
        f"{sum(len(b) for _, b, _ in pairs)}/{len(after.rows)}; baseline-weighted delta={sum(totals.values()):+.3f} "
        f"ms/target replay (positive=slower); workload={same_inputs}"
    )
    for k, ms in sorted(totals.items(), key=lambda item: -abs(item[1])):
        if abs(ms) >= 0.001:
            print(f"  {k:30} {ms:+8.3f} ms/replay")
            if k == "main/other kernels":
                for op, sub_ms in sorted(other_kernels.items(), key=lambda item: -abs(item[1]))[:3]:
                    if abs(sub_ms) >= 0.001:
                        print(f"    includes {op}: {sub_ms:+.3f} ms/replay")
    for op in ("allgather", "alltoall"):
        values = []
        for side in (0, 1):
            weighted = sum(len(pair[0]) * mean(r["ops"].get(op, {}).get("ms", 0) for r in pair[side]) for pair in pairs)
            values.append(weighted / count)
        print(f"  observed {op} device activity: {values[0]:.3f}->{values[1]:.3f} ms/replay (all labelled sites)")
    for attr, name in (
        ("allreduce_ns", "identified physical AllReduce wall"),
        ("uncovered_ns", "AllReduce outside main kernels"),
        ("long_uncovered_ns", "long AllReduce outside main kernels"),
    ):
        values = []
        for side, run in enumerate((before, after)):
            weighted = sum(
                len(pair[0]) * mean(getattr(run.rounds[r["start"]], attr) for r in pair[side]) for pair in pairs
            )
            values.append(weighted / count / MS)
        print(
            f"  observed {name}: {values[0]:.3f}->{values[1]:.3f}, {values[1] - values[0]:+.3f} ms/replay"
            " (timeline union; included in the wall ledger)"
        )
    for key in ("kv_pending_ms", "side_aiv_copy_ms", "kv_h2d_ms", "kv_h2d_mib", "identified_h2d_active_ms"):
        means = []
        for a, b, _ in pairs:
            both = [[r["metrics"][key] for r in rows] for rows in (a, b)]
            if all(all(v is not None for v in vs) for vs in both):
                means.append((len(a), mean(both[0]), mean(both[1])))
        n = sum(w for w, _, _ in means)
        if n:
            old = sum(w * x for w, x, _ in means) / n
            new = sum(w * y for w, _, y in means) / n
            print(
                f"  observed {key}: {old:.3f}->{new:.3f}"
                f" per replay (paired-shape baseline weight {n}/{count}, overlaps the wall ledger)"
            )
        elif key in ("kv_pending_ms", "kv_h2d_mib"):
            print(f"  {key}: n/a (incomplete consumer pairing or DMA size coverage)")
    by_transition = []
    for run, mapping in zip((before, after), groups):
        table = defaultdict(list)
        gloo = tr.span(run.scopes["host Gloo"])
        for x, y in zip(run.order, run.order[1:]):
            if x in mapping and y in mapping and run.rounds[x].end <= y:
                end = run.rounds[x].end
                table[mapping[x], mapping[y]].append(((y - end) / MS, (y - x) / MS, gloo.overlap(end, y) / MS))
        by_transition.append(table)
    a, b = by_transition
    common = a.keys() & b.keys()
    n = sum(len(a[k]) for k in common)
    if n:
        for col, name in enumerate(("between targets", "start to next start", "host Gloo active in gap")):
            values = [sum(len(a[k]) * mean(v[col] for v in run[k]) for k in common) / n for run in (a, b)]
            print(
                f"[CADENCE] {name}: {values[0]:.3f}->{values[1]:.3f}, {values[1] - values[0]:+.3f} ms/transition "
                f"(same previous/next shapes, n={n}/{sum(len(b[k]) for k in common)})"
            )
    return peers


def timestamp(ns):
    return f"{ns // US}.{ns % US:03d}"


def around_two_ms(events, threshold):
    long = [t for t in events if t.end - t.start >= threshold]
    if not long:
        return []
    closest = min(long, key=lambda t: (abs(t.end - t.start - 2 * MS), t.start))
    worst = max(long, key=lambda t: t.end - t.start)
    return list(dict.fromkeys((closest, worst)))


def placement(run, t):
    i = bisect_right(run.order, t.start) - 1
    if i >= 0:
        r = run.rounds.get(run.order[i])
        if r and t.end <= r.end:
            return "inside target", r
        if (
            r
            and r.end <= t.start
            and i + 1 < len(run.order)
            and run.order[i + 1] in run.rounds
            and t.end <= run.order[i + 1]
        ):
            return "between adjacent targets", None
    return "outside or crossing complete targets", None


def scope_report(before, after, threshold):
    print(f"[ALLREDUCE] full rank-0 captures, cutoff={threshold / US:g} us, baseline -> DCP-off")
    kinds = ("physical device AllReduce", "device hcom envelope", "host AscendCL API", "host Torch op", "host Gloo")
    for kind in kinds:
        cells = []
        for run in (before, after):
            events = run.physical if kind == kinds[0] else run.scopes[kind]
            d = [t.end - t.start for t in events]
            if not d:
                cells.append("unobserved")
                continue
            long = [t for t in events if t.end - t.start >= threshold]
            target = tr.Intervals((r.start, r.end) for r in run.rounds.values())
            inside = sum(target.overlap(t.start, t.end) == t.end - t.start for t in long)
            cells.append(
                f"n={len(d)} p50/p95/max_us={median(d) / US:.1f}/{tr.fraction(d, 0.95) / US:.1f}/{max(d) / US:.1f}"
                f" long={len(long)} (inside target={inside})"
            )
        print(f"  {kind}: {cells[0]} -> {cells[1]}")
    print(f"  hardware HCCL tasks without a collective family: {before.unknown_hccl}/{after.unknown_hccl}")
    associated = []
    for kind in kinds[1:]:
        for frame in around_two_ms(after.scopes[kind], threshold):
            context, rr = placement(after, frame)
            hits = [t for t in after.physical if t.start < frame.end and frame.start < t.end]
            window = tr.Intervals([(frame.start, frame.end)])
            active = tr.span(hits)
            overlap = active.intersect(window)
            print(
                f"  {kind} {frame.name} ts_us={timestamp(frame.start)} "
                f"duration_us={(frame.end - frame.start) / US:.1f} "
                f"bytes={frame.size if frame.size > 0 else 'n/a'} {context}; "
                f"physical AR in same interval_us={overlap / US:.1f}"
            )
            if kind == "device hcom envelope":
                other = window.subtract(active).intersect(after.other_hccl)
                print(
                    f"    other hardware HCCL outside AR_us={other / US:.1f} envelope outside identified HCCL_us="
                    f"{(frame.end - frame.start - overlap - other) / US:.1f}"
                )
                if rr and len(hits) == 1 and frame.size > 0:
                    t = hits[0]
                    if (
                        frame.start - tr.SKEW_NS <= t.start
                        and t.end <= frame.end + tr.SKEW_NS
                        and t.size == frame.size
                        and t in after.hits
                        and after.hits[t][0] == rr.start
                    ):
                        associated.append(t)
    return associated


def print_tail(before, after, baseline_rows, task):
    dur = (task.end - task.start) / US
    base = (
        f"[DEVICE AR] rank0 ts_us={timestamp(task.start)} duration_us={dur:.1f} stream/task={task.stream}/{task.task}"
    )
    if task not in after.hits:
        print(f"{base} {placement(after, task)[0]}")
        return
    start, s = after.hits[task]
    row = next(r for r in after.rows if r["start"] == start)
    key = s.layer, s.role
    where = f"L{s.layer} {s.role}" if s.layer is not None and s.layer >= 0 else s.role
    print(f"{base} graph={row['id']} {where} bytes={task.size if task.size > 0 else 'n/a'}")
    print(
        f"  last finished main kernel={s.predecessor} kernel_us={s.pred_duration / US:.1f} "
        f"end_to_AR_us={tr.fmt(s.pred_gap / US if s.pred_gap is not None else None, 1)} "
        f"AR_outside_main_us={s.outside_main / US:.1f} copy_overlap_us={s.copy / US:.1f} "
        f"tagged_H2D_overlap_us={s.h2d / US:.1f} untyped_DMA_overlap_us={s.untyped_dma / US:.1f}"
    )
    waits = row["layer_stats"].get(s.layer, {})
    print(
        f"  this layer consumer KV_pending_us={tr.fmt(waits.get('pending_us'), 1)}; "
        f"KV_H2D_active_us={tr.fmt(waits.get('kv_h2d_us'), 1)}"
    )
    typical = []
    for other in baseline_rows.get(start, ()):
        match = before.rounds[other["start"]].sites.get(key)
        if match and task.size > 0 and match.task.size == task.size:
            typical.append((match.task.end - match.task.start) / US)
    if typical:
        print(
            f"  baseline same shape/layer/site/bytes n={len(typical)} "
            f"p50/p95/max_us={median(typical):.1f}/{tr.fraction(typical, 0.95):.1f}/{max(typical):.1f}"
        )


def aligned_rounds(reference, peer):
    choices = {}
    for r in reference.values():
        hits = []
        for p in peer.values():
            overlap = min(r.end, p.end) - max(r.start, p.start)
            short = min(r.end - r.start, p.end - p.start)
            if 2 * overlap <= short:
                continue
            common = r.sites.keys() & p.sites.keys()
            known = [
                (r.sites[k].task, p.sites[k].task)
                for k in common
                if min(r.sites[k].task.size, p.sites[k].task.size) > 0
            ]
            if (
                len(known) >= 2
                and all(a.size == b.size for a, b in known)
                and median(abs(a.end - b.end) for a, b in known) < short / 8
            ):
                hits.append(p.start)
        choices[r.start] = hits
    used = Counter(t for items in choices.values() for t in items)
    return {s: peer[h[0]] for s, h in choices.items() if len(h) == 1 and used[h[0]] == 1}


def matched_sites(rounds, key):
    if not all(key in r.sites for r in rounds):
        return []
    sites = [r.sites[key] for r in rounds]
    sizes = {s.task.size for s in sites}
    return sites if len(sizes) == 1 and sites[0].task.size > 0 else []


def clock_bounds(cohorts, count):
    # A matching TP collective must start on each participant before it can finish on any participant.
    # u[i][j] bounds offset[j]-offset[i]. Retain clock uncertainty throughout the attribution.
    u = [[0 if i == j else float("inf") for j in range(count)] for i in range(count)]
    anchors = 0
    for rounds in cohorts.values():
        for key in rounds[0].sites:
            sites = matched_sites(rounds, key)
            if not sites:
                continue
            anchors += 1
            for i, a in enumerate(sites):
                for j, b in enumerate(sites):
                    u[i][j] = min(u[i][j], a.task.end - b.task.start + tr.SKEW_NS)
    for k in range(count):
        for i in range(count):
            for j in range(count):
                u[i][j] = min(u[i][j], u[i][k] + u[k][j])
    return (u if anchors >= 2 and all(u[i][i] >= 0 for i in range(count)) else None), anchors


def arrival_bounds(sites, ids, u):
    t = sites[0].task
    d = t.end - t.start
    low = min(d, max(0, max(s.task.start - t.start - u[j][0] for j, s in enumerate(sites))))
    high = min(d, max(0, max(s.task.start - t.start + u[0][j] for j, s in enumerate(sites))))
    for i, s in enumerate(sites):
        if all(i == j or s.task.start - other.task.start > u[i][j] for j, other in enumerate(sites)):
            return low, high, ids[i]
    return low, high, None


def report_host_paths(pairs, rank):
    """Compare local worker intervals for the exact same late TP site on both ranks."""
    steps = ("meta", "A", "B", "C")
    by_role = defaultdict(list)
    original_deltas = []
    contributions = Counter()
    uses = Counter()
    complete = 0
    for a, b in pairs:
        linked = "to_submit_us" in a and "to_submit_us" in b
        if linked:
            delta = b["to_submit_us"] - a["to_submit_us"]
            original_deltas.append(delta)
        left, right = a.get("host_path"), b.get("host_path")
        if left and right and left[:2] == right[:2]:
            role = left[1]
            x, y = left[2], right[2]
            by_role[role].append((x, y))
            if linked and role in x and role in y:
                prefix = steps[1 : steps.index(role)]
                complete += all(k in x and k in y for k in prefix)
                route = ["meta"]
                for prev in prefix:
                    route.extend(k for k in (prev, prev + ".return") if k in x and k in y)
                route.append(role)
                for start, end in zip(route, route[1:]):
                    key = f"{start}->{end}"
                    contributions[key] += ((y[end] - y[start]) - (x[end] - x[start])) / US
                    uses[key] += 1
                continue
        if linked:
            contributions["ungrouped"] += delta
            uses["ungrouped"] += 1
    if not by_role and not original_deltas:
        return
    print(
        f"[KV HOST] paired r0/r{rank} us per late site; A/B/C = first H2D API entry, .return = host ready-write return"
    )

    def observed(paths, *keys):
        return [(a, b) for a, b in paths if all(k in a and k in b for k in keys)]

    def interval(paths, start, end):
        if not paths:
            return "n/a[n=0]"
        a, b = (mean((p[end] - p[start]) / US for p in side) for side in zip(*paths))
        return f"{a:.1f}/{b:.1f}({b - a:+.1f},n={len(paths)})"

    if original_deltas:
        n = len(original_deltas)
        print(
            f"  original linked targets={n} meta->target {mean(original_deltas):+.1f} us/site; "
            f"complete entry chains={complete}/{n}"
        )
        # Each site uses disjoint observed boundaries up to its own deadline.
        # Bridge missing internal anchors in one measured interval.
        detail = ", ".join(
            f"{key} {value / n:+.1f}(n={uses[key]})"
            for key, value in sorted(contributions.items(), key=lambda item: -abs(item[1]))
        )
        print(
            f"    additive across all {n} original sites, signed us/site: {detail}; "
            f"sum={sum(contributions.values()) / n:+.1f}"
        )
    for index, role in enumerate(steps[1:], 1):
        paths = by_role.get(role)
        if not paths:
            continue
        prefix = steps[: index + 1]
        full = observed(paths, *prefix)
        target = observed(paths, role)
        print(f"  target={role} pairs={len(paths)} meta->{role}={interval(target, 'meta', role)} complete={len(full)}")
        if index > 1 and full:
            print(
                "    additive entries: "
                + " ".join(f"{a}->{b}={interval(full, a, b)}" for a, b in zip(prefix, prefix[1:]))
            )
        if index > 1 and len(full) < len(paths):
            print(
                "    available entries: "
                + " ".join(f"{a}->{b}={interval(observed(paths, a, b), a, b)}" for a, b in zip(prefix, prefix[1:]))
            )
        if len(target) < len(paths):
            cut = role + ".return"
            print(f"    meta->{cut}={interval(observed(paths, cut), 'meta', cut)}")
        for prev, nxt in zip(prefix[1:], prefix[2:]):
            cut = prev + ".return"
            split = observed(paths, prev, cut, nxt)
            if split:
                print(
                    f"    {prev}->{nxt} split: {prev}->{cut}={interval(split, prev, cut)} "
                    f"{cut}->{nxt}={interval(split, cut, nxt)}"
                )
            # The ready write is independently identifiable when the first
            # layer's DMA direction or API link is missing.
            ready = observed(paths, cut, nxt)
            if len(ready) > len(split):
                print(
                    f"    ready anchor: meta->{cut}={interval(ready, 'meta', cut)} "
                    f"{cut}->{nxt}={interval(ready, cut, nxt)}"
                )


def report_delivery(pairs, rank, label):
    """Same replay, layer and TP site. All subtractions are on rank-local clocks."""
    print(f"[KV DELIVERY] {label}; paired mean r0/r{rank} (r{rank} minus r0), us unless stated")
    if not pairs:
        print("  zero verified pairs")
        return

    def show(key, rows=pairs, divisor=1):
        values = [(a[key] / divisor, b[key] / divisor) for a, b in rows if key in a and key in b]
        if not values:
            return "n/a[n=0]"
        a, b = map(mean, zip(*values))
        return f"{a:.1f}/{b:.1f}({b - a:+.1f},n={len(values)})"

    print(
        "  consumer wait breakdown: "
        + " ".join(
            f"{name}={show('wait_' + name + '_us')}"
            for name in ("before", "active", "gaps", "tail", "empty", "unknown")
        )
    )
    print(
        f"  from group metadata DMA end: consumer_needs_KV={show('need_us')} first_H2D={show('first_us')} "
        f"ready={show('ready_us')}"
    )
    print(
        f"  whole layer: H2D_active={show('h2d_us')} between_H2Ds={show('gaps_us')} last_end_to_ready={show('tail_us')}"
    )
    print(
        f"  linked first H2D: metadata_to_API_entry={show('to_submit_us')} "
        f"inside_API_before_start={show('submitting_us')} API_return_to_start={show('after_submit_us')}"
    )
    sized = [(a, b) for a, b in pairs if "bytes" in a and "bytes" in b]
    equal = [(a, b) for a, b in sized if a["bytes"] == b["bytes"]]
    more = sum(b["bytes"] > a["bytes"] for a, b in sized)
    print(
        f"  layer_KiB={show('bytes', divisor=1024)} r{rank}_more/equal/less={more}/{len(equal)}/"
        f"{len(sized) - more - len(equal)} missing_bytes={len(pairs) - len(sized)}/{len(pairs)} "
        f"equal_byte_H2D_active={show('h2d_us', equal)}"
    )
    report_host_paths(pairs, rank)


def long_tail_summary(ref, cohorts, clocks, ids, layer_stats, kv_rank=None):
    # The population includes unmapped calls. Only unique, byte-matched sites enter the arrival breakdown.
    tails = [t for t in ref.physical if t.end - t.start >= ref.long_ns and placement(ref, t)[0] == "inside target"]
    if not tails:
        return
    total, before_lo, before_hi = 0, 0, 0
    last_ranks, roles, majority = Counter(), Counter(), Counter()
    kv_pairs = defaultdict(list)
    deliveries = []
    late_packs = []
    for t in tails:
        if t not in ref.hits:
            continue
        start, hit = ref.hits[t]
        rounds = cohorts.get(start)
        u = clocks.get(start)
        if not rounds or u is None:
            continue
        sites = matched_sites(rounds, (hit.layer, hit.role))
        if not sites or sites[0].task != t:
            continue
        lo, hi, last = arrival_bounds(sites, ids, u)
        duration = t.end - t.start
        total += duration
        before_lo += lo
        before_hi += hi
        last_ranks[last if last is not None else "unresolved"] += 1
        roles[hit.role] += 1
        majority["before" if lo > duration / 2 else "after" if hi < duration / 2 else "unresolved"] += 1
        if hit.role == "O projection" and last not in (None, 0):
            stats = [layer_stats.get((i, rounds[ids.index(i)].start, hit.layer), {}) for i in (0, last)]
            if last == kv_rank and all("host_pack" in s for s in stats):
                late_packs.append(tuple(s["host_pack"] for s in stats))
            pair = [s.get("pending_us") for s in stats]
            if all(value is not None for value in pair):
                kv_pairs[last].append(pair)
                if last == kv_rank:
                    deliveries.append(tuple(s.get("delivery", {}) for s in stats))
    all_ms = sum(t.end - t.start for t in tails) / MS
    print(
        f"[TP LONG] rank0 in-target cutoff={ref.long_ns / US:g} us; "
        f"four-rank bounded {sum(roles.values())}/{len(tails)} calls, "
        f"{total / MS:.3f}/{all_ms:.3f} summed task ms"
    )
    if total:
        print(
            f"  bounded calls, duration-weighted before last TP entry=[{100 * before_lo / total:.1f},"
            f"{100 * before_hi / total:.1f}]%, after last entry=[{100 * (1 - before_hi / total):.1f},"
            f"{100 * (1 - before_lo / total):.1f}]%; majority counts={dict(majority)}"
        )
        print(f"  bounded sites={dict(roles)} latest rank counts={dict(last_ranks)}")
    for rank, pairs in sorted(kv_pairs.items()):
        a, b = map(mean, zip(*pairs))
        print(
            f"  O projections with r{rank} uniquely last and verified layer KV waits n={len(pairs)}: "
            f"mean consumer KV_pending_us r0={a:.1f} r{rank}={b:.1f} diff={b - a:+.1f}"
        )
    if kv_rank is not None:
        report_pack_pairs(late_packs, kv_rank, f"r{kv_rank} uniquely last at O projection")
        report_delivery(
            deliveries, kv_rank, f"r{kv_rank} uniquely last at O projection; {len(deliveries)} verified KV wait pairs"
        )


def peers_report(ranks, targets, kv_rank=None):
    if len(ranks) == 1:
        print("[TP] rank 0 only; peer entry and post-rendezvous time=n/a")
        return
    ids = sorted(ranks)
    ref = ranks[0]
    links = [aligned_rounds(ref.rounds, ranks[i].rounds) for i in ids[1:]]
    cohorts = {k: [r, *(m[k] for m in links)] for k, r in ref.rounds.items() if all(k in m for m in links)}
    u, anchors = clock_bounds(cohorts, len(ids))
    # Long captures may have clock drift. If a global correction conflicts with the observations,
    # bound each replay using only collective rendezvous observed during that replay.
    clocks = {k: u if u is not None else clock_bounds({k: rounds}, len(ids))[0] for k, rounds in cohorts.items()}
    layer_stats = {
        (i, r["start"], layer): stats
        for i, run in ranks.items()
        for r in run.rows
        for layer, stats in r["layer_stats"].items()
    }
    if kv_rank in ranks and getattr(ref, "has_pack", False):
        # Match the replay on the same collectives used by the TP timing comparison.
        # Other ranks may have raw-only profiles; they are not needed for this population.
        peer_links = links[ids.index(kv_rank) - 1]
        pairs = []
        for row in ref.rows:
            peer = peer_links.get(row["start"])
            if peer is None:
                continue
            for layer, stats in row["layer_stats"].items():
                other = layer_stats.get((kv_rank, peer.start, layer), {})
                if "host_pack" in stats and "host_pack" in other:
                    pairs.append((stats["host_pack"], other["host_pack"]))
        report_pack_pairs(pairs, kv_rank, "all matched replays and layers")
    print(
        f"[TP] ranks={ids} uniquely matched replays={len(cohorts)}/{len(ref.rounds)} same-site clock anchors={anchors} "
        f"clock scope={'capture' if u is not None else 'per replay'}, "
        f"bounded replays={sum(v is not None for v in clocks.values())}"
    )
    if ids == [0, 1, 2, 3]:
        long_tail_summary(ref, cohorts, clocks, ids, layer_stats, kv_rank)
    for t in targets:
        if t not in ref.hits:
            continue
        start, hit = ref.hits[t]
        rs = cohorts.get(start)
        sites = matched_sites(rs, (hit.layer, hit.role)) if rs else []
        if not sites:
            print(f"  ts_us={timestamp(t.start)} peer site/bytes ambiguous or unobserved")
            continue
        print(
            f"  ts_us={timestamp(t.start)} L{hit.layer} {hit.role} kernel duration_us="
            + " ".join(f"r{rank}:{(s.task.end - s.task.start) / US:.1f}" for rank, s in zip(ids, sites))
        )
        clock = clocks.get(start)
        if clock is None:
            print("    clock bounds unavailable; showing within-rank approach times")
        else:
            d = t.end - t.start
            low, high, last = arrival_bounds(sites, ids, clock)
            if ids == [0, 1, 2, 3]:
                print(
                    f"    rank0 before last TP entry_us=[{low / US:.1f},{high / US:.1f}] "
                    f"after last entry_us=[{(d - high) / US:.1f},{(d - low) / US:.1f}] "
                    f"latest rank={last if last is not None else 'unresolved within clock bounds'}"
                )
                if low > d / 2:
                    print("    most of rank0's interval elapses before the last participant enters")
                elif high < d / 2:
                    print("    most of rank0's interval elapses with all four participants already in the collective")
            else:
                print(
                    f"    rank0 before last observed peer entry_us=[{low / US:.1f},{high / US:.1f}]; "
                    f"all-four-rank post-entry time=n/a"
                )
        if (
            hit.approach
            and matched_sites(rs, hit.approach.previous)
            and all(s.approach and s.approach.previous == hit.approach.previous for s in sites)
        ):
            print(f"    from previous TP {hit.approach.previous} end to this entry (local us); overlaps are inclusive")
            for rank, s, replay in zip(ids, sites, rs):
                a = s.approach
                gap_us = s.pred_gap / US if s.pred_gap is not None else None
                pending = layer_stats.get((rank, replay.start, hit.layer), {}).get("pending_us")
                print(
                    f"      r{rank} elapsed={a.elapsed / US:.1f} vs_r0={(a.elapsed - hit.approach.elapsed) / US:+.1f} "
                    f"main_gap={a.main_gap / US:.1f} SFA={a.sfa / US:.1f} "
                    f"copy={a.copy / US:.1f} DMA={a.dma / US:.1f} last_main={s.predecessor} "
                    f"last_kernel={s.pred_duration / US:.1f} end_to_entry={tr.fmt(gap_us, 1)} "
                    f"this_layer_consumer_KV_pending={tr.fmt(pending, 1)}"
                )
        if kv_rank in ids and hit.role == "O projection":
            pair = [layer_stats.get((i, rs[ids.index(i)].start, hit.layer), {}).get("delivery") for i in (0, kv_rank)]
            if all(item is not None for item in pair):
                report_delivery([pair], kv_rank, f"rank0_ts_us={timestamp(t.start)} L{hit.layer}")


def print_service(manifests):
    services = [tr.serving(m, source) for m, source in manifests]
    status = tr.workload_status(*services)
    print(
        f"[SERVICE] workload={status} mean request E2E ms="
        + "/".join(tr.fmt(s["e2e_ms"]["mean"]) for s in services)
        + " TPOT ms/output token="
        + "/".join(tr.fmt(s["tpot_ms_per_output_token"]["mean"]) for s in services),
        flush=True,
    )
    if status.startswith("different_"):
        print("[SERVICE] workload differs; matched device deltas below describe padded graph work.")
    ready = all(s["requests"] and s["tpot_ms_per_output_token"]["n"] == s["requests"] for s in services)
    if status == "same_inputs" and ready and services[0]["actual_tokens_total"] == services[1]["actual_tokens_total"]:
        print(
            f"[TPOT] DCP-off minus baseline="
            f"{services[1]['tpot_ms_per_output_token']['mean'] - services[0]['tpot_ms_per_output_token']['mean']:+.3f} "
            f"ms/output token; timed requests={services[0]['requests']}/{services[1]['requests']}"
        )
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", nargs="?", help="baseline capture, or DCP-off capture with --tp-only")
    parser.add_argument("no_dcp", nargs="?")
    parser.add_argument("--profile-root", type=Path, default=Path("vllm_profile/D_dp0"))
    parser.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        choices=range(4),
        default=[0, 1, 2, 3],
        help="candidate TP ranks to inspect for late entries; uses existing exports",
    )
    parser.add_argument("--long-us", type=float, default=1800)
    parser.add_argument("--tp-only", action="store_true", help="inspect collective tails in the candidate capture only")
    parser.add_argument(
        "--kv-rank",
        type=int,
        choices=(1, 2, 3),
        help="compare layer KV delivery and the worker's A/B/C DMA submission times against rank 0 in existing exports",
    )
    parser.add_argument("--export-missing", action="store_true", help="export only this DCP-off capture's raw TP peers")
    parser.add_argument("--pack-dir", type=Path, help="native CPU timing directory (default: alongside *_ascend_pt)")
    parser.add_argument("--layers", type=int, default=78)
    args = parser.parse_args(argv)
    if args.pack_dir is not None and args.kv_rank != 1:
        parser.error("--pack-dir requires --kv-rank 1")
    if args.layers < 2 or not 0 < args.long_us < float("inf"):
        parser.error("use at least two layers and a finite positive --long-us")
    selectors = (
        [args.no_dcp or args.baseline or NO_DCP]
        if args.tp_only
        else [args.baseline or tr.BEFORE, args.no_dcp or NO_DCP]
    )
    paths = [tr.resolve_input(s, args.profile_root) for s in selectors]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Rank 0 needs an exported trace_view.json: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Select two distinct captures.")
    manifests = [tr.manifest_for(p, None) for p in paths]
    threshold = round(args.long_us * US)
    before, matches, associated = None, {}, []
    if not args.tp_only:
        status = print_service(manifests)
        before = read_primary(paths[0], args.layers, threshold)
    after = read_primary(
        paths[-1], args.layers, threshold, kv_delivery=args.kv_rank is not None, pack_dir=args.pack_dir
    )
    if before is not None:
        matches = compare_runs(before, after, status)
        associated = scope_report(before, after, threshold)
    targets = around_two_ms(after.physical, threshold)
    # A global tail can fall in draft/sampling. Include a verified target TP site tail as well.
    anchored = [t for t, (_, s) in after.hits.items() if s.role != "unmapped"]
    targets = list(dict.fromkeys([*targets, *around_two_ms(anchored, threshold), *associated]))
    for t in targets:
        print_tail(before, after, matches, t)
    if after.has_pack or any(t in after.hits and after.hits[t][1].role != "unmapped" for t in targets):
        ranks = {0: after}
        wanted = set(args.ranks) | {0}
        if args.kv_rank is not None:
            wanted.add(args.kv_rank)
        cohort = tr.discover_workers(paths[-1], manifests[-1][0], sorted(wanted), timedelta(seconds=3))
        if args.export_missing:
            tr.export_missing_workers([cohort], [rank for rank in cohort if rank])
        need_kv_waits = any(
            stats.get("pending_us") is not None for r in after.rows for stats in r["layer_stats"].values()
        )
        for rank, worker in sorted(cohort.items()):
            if not rank:
                continue
            if worker.trace is None:
                print(f"[PEER] r{rank} {worker.status}")
                continue
            print(f"[PEER] r{rank} reading {worker.trace}", file=sys.stderr, flush=True)
            try:
                ranks[rank] = (
                    read_primary(
                        worker.trace, args.layers, threshold, kv_delivery=rank == args.kv_rank, pack_dir=args.pack_dir
                    )
                    if rank == args.kv_rank or (need_kv_waits and args.kv_rank is None)
                    else read_peer(worker.trace, args.layers)
                )
            except (ValueError, OSError) as error:
                print(f"[PEER] r{rank} unavailable: {error}")
        peers_report(ranks, targets, args.kv_rank)
    elif args.tp_only:
        print(f"[TP] no matched in-target TP site at or above {args.long_us:g} us on rank 0")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
