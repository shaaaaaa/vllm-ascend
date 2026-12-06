#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Explain rank-0 GLM-5.3 replay gaps. Place next to compare_decode_host_dma.py."""

import argparse
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import compare_decode_host_dma as prof

LATE = "before next host submit"
API = "next submit in progress"
QUEUED = "after submit, before device dispatch"
START = "device dispatch to first target kernel"
WAITS = {"EVENT_WAIT", "NOTIFY_WAIT", "CAPTURE_WAIT", "MEM_WAIT_VALUE", "STREAM_WAIT"}
OTHER_ISSUER_TASKS = {"AI_CPU", "DSA_SQE"}


class Activity:
    def __init__(self):
        self.scopes = defaultdict(set)
        self.apis = defaultdict(set)
        self.dispatch = defaultdict(set)
        self.host = defaultdict(list)
        self.issuer = defaultdict(list)
        self.stack = defaultdict(list)

    def observe(self, event, name, args):
        phase = event.get("ph")
        pid, tid = event.get("pid"), str(args.get("Thread Id", event.get("tid")))
        key = (pid, event.get("tid"))
        if phase == "E":
            if not self.stack.get(key):
                return
            begin = self.stack[key].pop()
            if begin is None:
                return
            lo, name, opening_args, tid, category = begin
            args = {**opening_args, **args}
            hi = prof.ns(event["ts"])
        elif phase in ("X", "B"):
            category = event.get("cat")
            task = args.get("Task Type")
            api = name.rsplit("@", 1)[-1].lower()
            relevant = (
                task == "MODEL_EXECUTE"
                or task in WAITS
                or task in OTHER_ISSUER_TASKS
                or name == prof.HOST_TARGET
                or api == "aclmdlriexecuteasync"
                or "synchronize" in api
                or category == "cpu_op"
            )
            if phase == "B":
                self.stack[key].append((prof.ns(event["ts"]), name, args, tid, category) if relevant else None)
                return
            if not relevant or "dur" not in event:
                return
            lo = prof.ns(event["ts"])
            hi = lo + prof.ns(event["dur"])
        else:
            return
        kind = args.get("Task Type")
        if kind:
            lane = prof.device_id(args.get("Physic Stream Id", event.get("tid")))
            if kind == "MODEL_EXECUTE":
                cid = prof.dma_connection(args)
                if cid >= 0:
                    self.dispatch[pid].add((lo, lane, cid))
            elif (kind in WAITS or kind in OTHER_ISSUER_TASKS) and hi > lo:
                self.issuer[pid, lane, kind].append((lo, hi))
            return
        api = name.rsplit("@", 1)[-1].lower()
        if name == prof.HOST_TARGET:
            self.scopes[tid].add((lo, hi))
        elif api == "aclmdlriexecuteasync":
            cid = prof.dma_connection(args)
            if cid >= 0:
                self.apis[cid].add((lo, hi, tid))
        elif hi > lo:
            if api.startswith(("aclrtsynchronize", "rtstreamsynchronize", "rteventsynchronize")) or api in (
                "event::synchronize",
                "stream::synchronize",
            ):
                family = "caller synchronization"
            elif category == "cpu_op":
                if any(word in api for word in ("mtp", "draft", "reject", "sample", "sampling")):
                    family = "caller MTP or sampling op"
                elif api in ("aten::fill_", "aten::zero_", "aten::copy_", "aten::select", "aten::slice"):
                    family = "caller tensor fill/copy/select/slice"
                else:
                    family = "other caller CPU op"
            else:
                return
            self.host[tid, family].append((lo, hi))

    def linked_dispatches(self, pid):
        scopes = {tid: sorted(spans) for tid, spans in self.scopes.items()}
        dispatches = sorted(self.dispatch[pid])
        counts = Counter(cid for _, _, cid in dispatches)
        linked = {}
        for _, _, cid in dispatches:
            apis = self.apis.get(cid, ())
            if len(apis) != 1 or counts[cid] != 1:
                continue
            lo, hi, tid = next(iter(apis))
            scopes_here = scopes.get(tid, [])
            i = bisect_right(scopes_here, (lo, float("inf"))) - 1
            if i >= 0 and hi <= scopes_here[i][1]:
                linked[cid] = (lo, hi, tid)
        return dispatches, linked


def partition(lo, hi, activities, rest_label, result):
    left = prof.Intervals([(lo, hi)])
    for label, spans in activities:
        if not left.starts:
            break
        rest = left.subtract(spans)
        result[label] += left.prefix[-1] - rest.prefix[-1]
        left = rest
    result[rest_label] += left.prefix[-1]


def scan(folder):
    path = folder if folder.is_file() else prof.exported_trace(folder)
    if not path or not path.is_file():
        raise ValueError(f"No exported trace in {folder}")
    print(f"[READ] {path}", file=sys.stderr, flush=True)
    activity = Activity()
    found = []
    for pid, (core, comm, moves) in prof.read_hardware(path, worker_calls=activity).items():
        candidates = prof.discover(core, 78)
        kept, _ = prof.complete_targets(candidates)
        if len(kept) >= 2:
            found.append((pid, core, comm, moves, candidates, kept))
    if len(found) != 1:
        raise ValueError(f"Expected one rank with complete target replays, found {len(found)}")
    pid, core, comm, moves, candidates, kept = found[0]
    retained = set(kept)
    all_gaps = prof.Intervals((a.end, b.start) for a, b in zip(kept, kept[1:]))
    excluded = prof.Intervals((r.start, r.end) for r in candidates if r not in retained)
    stages, reasons, by_shape = Counter(), Counter(), defaultdict(list)
    dispatches, linked = activity.linked_dispatches(pid)
    dispatch_ts = [d[0] for d in dispatches]
    host_spans = defaultdict(list)
    for (tid, tag), spans in activity.host.items():
        host_spans[tid].append((tag, prof.Intervals(spans)))
    priority = [
        "caller synchronization",
        "caller MTP or sampling op",
        "caller tensor fill/copy/select/slice",
        "other caller CPU op",
    ]
    for spans in host_spans.values():
        spans.sort(key=lambda pair: priority.index(pair[0]))
    device_spans, queued_spans = {}, defaultdict(list)
    other_hccl = prof.span(comm.rows)
    device_compute = prof.Intervals((t.start, t.end) for track in core.values() for t in track)
    for lane in {d[1] for d in dispatches}:
        rows = [
            (f"submit stream {kind}", prof.Intervals(activity.issuer.get((pid, lane, kind), ())))
            for kind in sorted(WAITS) + sorted(OTHER_ISSUER_TASKS)
        ]
        rows.extend(
            [
                ("submit stream compute", prof.span(core.get(lane, ()))),
                ("submit stream HCCL", prof.span(t for t in comm.rows if t.stream == lane)),
                (
                    "submit stream DMA",
                    prof.span(t for t in moves[lane].rows if t.op == "dma") if lane in moves else prof.Intervals(()),
                ),
                ("other-stream HCCL observed", other_hccl),
                ("other-stream compute observed", device_compute),
            ]
        )
        device_spans[lane] = rows
    shapes = {}
    tp_reduce = prof.TimeIndex(t for t in comm.rows if t.op == "allreduce")
    for r in kept:
        # Model IDs are local to each run. Compare actual operand shapes.
        _, qkv, _ = prof.layer_layout(r)
        sfa = [s for t in r.sfas if (s := prof.first_operand(t.shape))]
        q, s = prof.stable_anchor(qkv, 78), prof.stable_anchor(sfa, 78)
        payload = None
        if not (q or s):
            sizes = []
            for attn, stop in zip(r.sfas, r.sfa_times[1:] + [r.end]):
                hits = tp_reduce.inside(attn.end, stop)
                if hits and hits[0].size > 0:
                    sizes.append(hits[0].size)
            payload = prof.stable_anchor(sizes, 78)
        shapes[r] = (
            q,
            s,
            payload,
            tuple(sorted({"DCP" if "dcp" in t.name.lower() else "ordinary" for t in r.sfas})),
        )
    eligible = matched = queued_early = 0
    for prev, cur in zip(candidates, candidates[1:]):
        if prev not in retained or cur not in retained or cur.start < prev.end:
            continue
        eligible += 1
        a, b = prev.end, cur.start
        left = bisect_left(dispatch_ts, a)
        right = bisect_right(dispatch_ts, b + prof.SKEW_NS)
        # The last physical model dispatch in this gap must itself match a host target call.
        # A draft or an unlinked intervening dispatch makes the boundary ambiguous.
        if (
            right == left
            or dispatches[right - 1][2] not in linked
            or sum(d[2] in linked for d in dispatches[left:right]) != 1
            or (right - left > 1 and dispatch_ts[right - 2] == dispatch_ts[right - 1])
        ):
            continue
        dispatch, lane, cid = dispatches[right - 1]
        host_begin, host_end, tid = linked[cid]
        if host_begin > dispatch + prof.SKEW_NS:
            continue
        d = min(dispatch, b)
        x = min(d, max(a, host_begin))
        y = min(d, max(x, host_end))
        row = Counter({LATE: x - a, API: y - x, QUEUED: d - y, START: b - d})
        assert sum(row.values()) == b - a
        matched += 1
        queued_early += host_end <= a
        stages.update(row)
        queued_spans[lane].append((y, d))
        detail = Counter()
        partition(a, x, host_spans.get(tid, ()), "before submit, outside named caller ops", detail)
        partition(y, d, device_spans[lane], "after submit, remaining device timeline", detail)
        reasons.update(detail)
        if any(shapes[prev][:3]) and any(shapes[cur][:3]):
            by_shape[shapes[prev], shapes[cur]].append((row, detail))
    wall = all_gaps.prefix[-1]
    excluded_ns = all_gaps.intersect(excluded)
    unresolved = wall - excluded_ns - sum(stages.values())
    if unresolved < 0 or sum(reasons.values()) != stages[LATE] + stages[QUEUED]:
        raise ValueError("Replay gap ledger failed to reconcile")
    kernels = Counter()
    for lane, spans in queued_spans.items():
        times = prof.Intervals(spans)
        for t in core.get(lane, ()):
            duration = times.overlap(t.start, t.end)
            if duration:
                family = (
                    re.split(r"_[0-9a-fA-F]{16,}(?:_|$)", t.name, maxsplit=1)[0] if t.op == "other_compute" else t.op
                )
                kernels[family] += duration
    return dict(
        wall=wall,
        excluded=excluded_ns,
        unresolved=unresolved,
        stages=stages,
        reasons=reasons,
        pairs=matched,
        eligible=eligible,
        early=queued_early,
        kept=len(kept),
        by_shape=by_shape,
        kernels=kernels,
    )


def compare(before, after):
    for title, capture in (("baseline", before), ("type3", after)):
        print(
            f"[{title}] retained={capture['kept']} linked/clean gaps={capture['pairs']}/{capture['eligible']} "
            f"next submit returned before previous target ended={capture['early']}/{capture['pairs']}"
        )
    print("rank-0 device gaps, ms/batch                         baseline       type3     growth")

    def line(label, a, b):
        print(f"  {label:<49} {a / 1e6:9.3f} {b / 1e6:11.3f} {(b - a) / 1e6:+10.3f}")

    for tag in ("wall", "excluded", "unresolved"):
        line(
            {
                "wall": "between retained targets",
                "excluded": "excluded candidate span inside gaps",
                "unresolved": "surrounding excluded / unlinked transitions",
            }[tag],
            before[tag],
            after[tag],
        )
    for tag in (LATE, API, QUEUED, START):
        line(tag, before["stages"][tag], after["stages"][tag])
    tags = before["reasons"].keys() | after["reasons"].keys()
    for tag in sorted(tags, key=lambda k: abs(after["reasons"][k] - before["reasons"][k]), reverse=True):
        a, b = before["reasons"][tag], after["reasons"][tag]
        if max(a, b):
            line("  detail: " + tag, a, b)
    ka, kb = before["kernels"], after["kernels"]
    changed = [k for k in ka.keys() | kb.keys() if abs(kb[k] - ka[k]) >= 1000]
    for tag in sorted(changed, key=lambda k: (-abs(kb[k] - ka[k]), k))[:3]:
        line("  submit-stream kernel: " + tag, ka[tag], kb[tag])
    old, new = before["by_shape"], after["by_shape"]
    shared = old.keys() & new.keys()
    count = sum(len(old[k]) for k in shared)
    if count:
        delta = Counter()
        for k in shared:
            for tag in (LATE, API, QUEUED, START):
                delta[tag] += (
                    (sum(x[0][tag] for x in new[k]) * len(old[k]) / len(new[k]) - sum(x[0][tag] for x in old[k]))
                    / count
                    / 1e6
                )
        print(
            f"[same previous/next shapes] matched baseline gaps={count}/{before['eligible']}; "
            f"growth={sum(delta.values()):+.3f} ms/gap "
            f"(before host submit {delta[LATE]:+.3f}, submitting {delta[API]:+.3f}, "
            f"submitted to dispatch {delta[QUEUED]:+.3f}, dispatch to first kernel {delta[START]:+.3f})"
        )
        detail = Counter()
        for k in shared:
            for _, row in old[k]:
                detail.subtract(row)
            for _, row in new[k]:
                for tag, duration in row.items():
                    detail[tag] += duration * len(old[k]) / len(new[k])
        for tag, value in detail.most_common(3):
            if value / count >= 1000:
                print(f"  same-shape gap growth: {tag} {value / count / 1e6:+.3f} ms/gap")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("baseline", type=Path)
    args.add_argument("candidate", type=Path)
    pair = args.parse_args()
    try:
        compare(scan(pair.baseline), scan(pair.candidate))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
