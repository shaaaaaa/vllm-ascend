#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare GLM-5.3 target replays and inspect one ring-DMA stream."""

import argparse
import bisect
import csv
import gzip
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

BASE = "dp0_pp0_tp0_dcp0_ep0_rank0_40731_20261201140435652_ascend_pt"
CORE = set(
    [
        "AI_CORE",
        "AI_VECTOR_CORE",
        "MIX_AIC",
        "MIX_AIV",
        "KERNEL_AICORE",
        "KERNEL_AIVEC",
        "KERNEL_MIX_AIC",
        "KERNEL_MIX_AIV",
    ]
)
DMA = set(["PCIE_DMA_SQE", "SDMA_SQE", "MEMCPY_ASYNC", "MEMCPY", "MEMCPY_SQE", "MEMCPY_BATCH_ASYNC"])
DEVICE_TASKS = (
    CORE
    | DMA
    | set(
        [
            "CAPTURE_WAIT",
            "EVENT_WAIT",
            "CAPTURE_RECORD",
            "EVENT_RECORD",
            "MEM_WRITE_VALUE",
            "MEM_WAIT_VALUE",
            "NOTIFY_WAIT",
            "NOTIFY_RECORD",
            "COMMUNICATION",
        ]
    )
)


def trace(path):
    if path.is_file():
        return path.resolve()
    for folder in (path / "ASCEND_PROFILER_OUTPUT", path):
        for name in ("trace_view.json", "trace_view.json.gz"):
            if (folder / name).is_file():
                return (folder / name).resolve()
    raise ValueError(f"Exported trace_view.json missing from {path}")


def events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    decoder = json.JSONDecoder(parse_float=str)
    with opener(path, "rt", encoding="utf-8-sig") as f:

        def read():
            return f.read(1 << 20)

        buf = read().lstrip()
        while not buf.startswith("["):
            match = re.search(r'"traceEvents"\s*:\s*\[', buf)
            if match:
                buf = buf[match.end() - 1 :]
                break
            chunk = read()
            if not chunk:
                raise ValueError(f"Missing traceEvents array in {path}")
            buf += chunk
            buf = buf.lstrip()
        pos = 1
        while True:
            while pos < len(buf) and buf[pos] in ", \r\n\t":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                item, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError as error:
                if not error.msg.startswith("Unterminated string") and error.pos + 8 < len(buf):
                    raise ValueError(f"Malformed trace event in {path}: {error}") from error
                chunk = read()
                if not chunk:
                    raise ValueError(f"Incomplete trace event in {path}") from error
                buf, pos = buf[pos:] + chunk, 0
                continue
            if isinstance(item, dict):
                yield item


def ns(value):
    whole, _, frac = str(value).partition(".")
    if whole.isdigit() and (not frac or frac.isdigit()):
        return int(whole) * 1000 + int((frac + "000")[:3])
    return int(Decimal(str(value)) * 1000)


def number(value):
    try:
        value = int(value)
        return value if 0 <= value < 0xFFFFFFFF else -1
    except (ValueError, TypeError):
        return -1


def shape(args):
    for key in ("Input Shapes", "Input Dims", "Input Shape", "input_shapes"):
        value = args.get(key)
        if not value:
            continue
        if isinstance(value, list):
            value = value[0] if isinstance(value[0], (list, str)) else value
        first = re.split(r"[;|]|\]\s*,\s*\[|\)\s*,\s*\(", str(value), maxsplit=1)[0].strip(" []()'\"")
        if re.fullmatch(r"[0-9, xX]+", first):
            return "x".join(re.findall(r"\d+", first))
    return ""


class Graph:
    """Keep the boundary instructions and SFA landmarks; other kernel events need no storage."""

    def __init__(self):
        self.first, self.last = math.inf, -1
        self.starts, self.ends, self.sfa, self.modes = [], [], defaultdict(list), set()
        self.qkv, self.vup, self.vup_starts = math.inf, -1, []

    def add(self, task, name, lo, hi):
        if task < self.first:
            self.first, self.starts = task, []
        if task == self.first:
            self.starts.append(lo)
        if task > self.last:
            self.last, self.ends = task, []
        if task == self.last:
            self.ends.append((lo, hi))
        if "sparseflashattention" in name:
            self.sfa[task].append((lo, hi))
            self.modes.add("DCP" if "dcp" in name else "ordinary")
        if "quantbatchmatmul" in name:
            self.qkv = min(self.qkv, task)
        if name.startswith(("transposebatchmatmul", "batchmatmultranspose")):
            if task > self.vup:
                self.vup, self.vup_starts = task, []
            if task == self.vup:
                self.vup_starts.append(lo)

    def replays(self, layers):
        if len(self.sfa) != layers or len(self.modes) != 1:
            return []
        starts, ends = sorted(set(self.starts)), sorted(set(self.ends))
        sfas = sorted({(lo, task, hi) for task, spans in self.sfa.items() for lo, hi in spans})
        times, expected = [s[0] for s in sfas], sorted(self.sfa)
        vups = sorted(set(self.vup_starts))
        samples = []
        for i, lo in enumerate(starts):
            limit = starts[i + 1] if i + 1 < len(starts) else math.inf
            tails = ends[bisect.bisect_left(ends, (lo,)) : bisect.bisect_left(ends, (limit,))]
            block = sfas[bisect.bisect_left(times, lo) : bisect.bisect_left(times, limit)]
            if len(tails) != 1 or [s[1] for s in block] != expected:
                continue
            hi = tails[0][1]
            if block[-1][2] > hi or hi > limit:
                continue
            tail_vups = vups[bisect.bisect_left(vups, lo) : bisect.bisect_right(vups, hi)]
            if vups and (len(tail_vups) != 1 or tail_vups[0] + 1000 < block[-1][2]):
                continue
            samples.append((lo, hi))
        return samples


def worker(path):
    return next((p for p in path.parents if p.name.endswith("_ascend_pt")), None)


def read_shapes(path, wanted, dims):
    folder = worker(path)
    csvs = [path.parent / "kernel_details.csv"]
    if not csvs[0].is_file():
        csvs = sorted(folder.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")) if folder else []
    for file in csvs:
        with file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = tuple(number(row.get(k, row.get(k.title()))) for k in ("Model ID", "Stream ID", "Task ID"))
                if key in wanted and (value := shape(row)):
                    dims[key].add(value)


def flow_id(event):
    key = event.get("id", event.get("id2"))
    if key is not None:
        return str(event.get("scope", "")), str(key)


def scan(paths, stream, graphs=False):
    plans, dims = defaultdict(Graph), defaultdict(set)
    copies, batches, finishes, other_dma = defaultdict(set), set(), defaultdict(set), defaultdict(set)
    side_copy = defaultdict(list)
    reduces = set()
    hardware, stack = set(), defaultdict(list)
    for path in paths:
        for e in events(path):
            ph, pid, tid = e.get("ph"), e.get("pid"), e.get("tid")
            a, name = e.get("args") or {}, e.get("name", "")
            if ph == "M" and name == "process_name" and a.get("name") == "Ascend Hardware":
                hardware.add(pid)
            if ph == "f" and e.get("cat") == "HostToDevice" and number(a.get("Physic Stream Id", tid)) == stream:
                if (key := flow_id(e)) is not None:
                    finishes[pid, ns(e["ts"])].add(key)
            if ph == "B":
                stack[pid, tid].append((ns(e["ts"]), name, a))
                continue
            if ph == "E" and stack.get((pid, tid)):
                lo, name, args = stack[pid, tid].pop()
                a, hi = {**args, **a}, ns(e["ts"])
            elif ph == "X" and "dur" in e:
                lo = ns(e["ts"])
                hi = lo + ns(e["dur"])
            else:
                continue
            if hi < lo:
                continue
            if a.get("Physic Stream Id") is not None:
                hardware.add(pid)
            kind = a.get("Task Type") or (name if name in DEVICE_TASKS else None)
            lane = number(a.get("Physic Stream Id", tid))
            if graphs and "stream id" in a and "allreduce" in name.lower() and "kernel" in name.lower():
                if (size := number(a.get("size(Byte)"))) > 0:
                    reduces.add((lo, hi, size))
            if graphs and kind in CORE and hi > lo:
                op = name.lower().replace("_", "")
                if "sfacopy" in op or "sfadmascatter" in op:
                    side_copy[pid, lane].append((lo, hi))
                model, task = number(a.get("Model Id")), number(a.get("Task Id"))
                if min(model, task, lane) >= 0:
                    plans[pid, lane, model].add(task, op, lo, hi)
                    if ("sparseflashattention" in op or "quantbatchmatmul" in op) and (value := shape(a)):
                        dims[model, lane, task].add(value)
            if stream is None:
                continue
            conn = number(a.get("connection_id", a.get("Connection ID", a.get("Connection Id", a.get("connectionId")))))
            if not kind and name.lower().rsplit("@", 1)[-1] in (
                "aclrtmemcpybatchasync",
                "aclrtmemcpybatchasyncv2",
            ):
                batches.add((lo, hi, pid, tid, conn))
            elif lane == stream and kind and hi >= lo:
                copies[pid].add((lo, hi, number(a.get("Task Id")), kind, conn))
            elif kind in DMA and hi > lo:
                other_dma[pid].add((lo, hi))
    plans = {k: v for k, v in plans.items() if k[0] in hardware}
    copies = {k: v for k, v in copies.items() if k in hardware}
    return plans, dims, copies, batches, finishes, other_dma, side_copy, sorted(reduces)


def tp_bytes(graph, samples, reduces):
    """Shape-free exports still record the TP AllReduce payload after each layer's attention."""
    edges = sorted(end for rows in graph.sfa.values() for _, end in rows)
    sizes = set()
    for lo, hi in samples:
        layer_ends = edges[bisect.bisect_left(edges, lo) : bisect.bisect_right(edges, hi)]
        for edge, stop in zip(layer_ends, layer_ends[1:] + [hi]):
            i = bisect.bisect_left(reduces, (edge,))
            if i == len(reduces) or reduces[i][1] > stop:
                return 0
            sizes.add(reduces[i][2])
    return sizes.pop() if len(sizes) == 1 else 0


def replay_summary(path, data, layers=78):
    plans, dims = data[:2]
    targets = {k: g for k, g in plans.items() if len(g.sfa) == layers}
    if len({k[0] for k in targets}) > 1:
        raise ValueError("Use one rank trace per capture")
    needed = {(model, lane, task) for (_, lane, model), g in targets.items() for task in [g.qkv, *g.sfa]}
    if any(not dims.get(key) for key in needed):
        read_shapes(path, needed, dims)
    samples_by_graph = {key: g.replays(layers) for key, g in targets.items()}
    excluded, active = set(), []
    for sample in sorted(s for samples in samples_by_graph.values() for s in samples):
        active = [r for r in active if r[1] > sample[0]]
        if active:
            excluded.update(active)
            excluded.add(sample)
        active.append(sample)
    groups, timeline = defaultdict(list), []
    for (pid, lane, model), g in targets.items():
        q = dims.get((model, lane, g.qkv), set())
        s = set().union(*(dims.get((model, lane, t), set()) for t in g.sfa))
        other = sorted(
            (lo, hi)
            for (device, stream), spans in data[6].items()
            if device == pid and stream != lane
            for lo, hi in spans
        )
        starts, max_ends = [], []
        for lo, hi in other:
            starts.append(lo)
            max_ends.append(max(hi, max_ends[-1]) if max_ends else hi)

        def crossing(t, starts=starts, max_ends=max_ends):
            idx = bisect.bisect_left(starts, t) - 1
            return idx >= 0 and max_ends[idx] > t

        samples = [s for s in samples_by_graph[pid, lane, model] if s not in excluded and not any(map(crossing, s))]
        timeline.extend(samples)
        if len(q) > 1 or len(s) > 1 or not samples:
            continue
        payload = 0 if q or s else tp_bytes(g, samples, data[7])
        if not (q or s or payload):
            continue
        key = (next(iter(g.modes)), next(iter(q), ""), next(iter(s), ""), payload)
        groups[key].append(samples)
    return {k: v[0] for k, v in groups.items() if len(v) == 1}, sorted(timeline)


def match_calls(paths, pid, rows, batches, finishes):
    by_id, by_thread = defaultdict(list), defaultdict(list)
    for call in sorted(batches):
        by_id[call[-1]].append(call)
        by_thread[call[2:4]].append(call)
    owners, needed = {}, set()
    for t in rows:
        if t[3] not in DMA:
            continue
        calls = by_id.get(t[4], ())
        if t[4] >= 0 and len(calls) == 1 and calls[0][0] <= t[0]:
            owners[t] = calls[0]
        else:
            needed.update(finishes.get((pid, t[0]), ()))
    if not batches or not needed:
        return owners
    begins = {k: [b[0] for b in v] for k, v in by_thread.items()}
    flows = defaultdict(set)
    for path in paths:
        for e in events(path):
            if e.get("ph") != "s" or e.get("cat") != "HostToDevice":
                continue
            key, lane = flow_id(e), (e.get("pid"), e.get("tid"))
            if key in needed and lane in begins:
                at = ns(e["ts"])
                i = bisect.bisect_right(begins[lane], at) - 1
                calls = by_thread[lane]
                if i >= 0 and at <= calls[i][1]:
                    flows[key].add(calls[i])
                    if i and at <= calls[i - 1][1]:
                        flows[key].add(calls[i - 1])
    for t in rows:
        if t[3] in DMA and t not in owners:
            matches = set().union(*(flows[k] for k in finishes.get((pid, t[0]), ())))
            if len(matches) == 1 and (b := matches.pop())[0] <= t[0]:
                owners[t] = b
    return owners


def overlap(left, right):
    merged = []
    for a, b in sorted(right):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    total = pos = 0
    for a, b in left:
        while pos < len(merged) and merged[pos][1] <= a:
            pos += 1
        i = pos
        while i < len(merged) and merged[i][0] < b:
            total += max(0, min(b, merged[i][1]) - max(a, merged[i][0]))
            i += 1
    return total


def gaps(paths, data, stream):
    copies, batches, finishes, other = data[2:6]
    pids = [p for p in copies if any(t[3] in DMA for t in copies[p])]
    if len(pids) != 1:
        print(f"[DMA] stream={stream}: matched {len(pids)} device tracks with copies")
        return False
    pid = pids[0]
    rows = sorted(copies[pid])
    owners = match_calls(paths, pid, rows, batches, finishes)
    linked, after, unknown, pairs = [], 0, 0, 0
    prev, end = None, 0
    for t in rows:
        if t[3] not in DMA:
            prev = None
            continue
        if prev is not None:
            b = owners.get(t)
            if b and b == owners.get(prev):
                pairs += 1
                if t[0] > end:
                    linked.append((end, t[0]))
                    after += max(0, t[0] - max(end, b[1]))
            elif b is None or prev not in owners:
                unknown += max(0, t[0] - end)
        prev, end = t, max(t[1], end)
    total = sum(b - a for a, b in linked)
    print(
        f"[DMA] stream={stream} linked/observed copies={len(owners)}/{sum(t[3] in DMA for t in rows)} "
        f"linked host calls={len(set(owners.values()))} same-batch pairs={pairs} "
        f"unassigned adjacent gaps={unknown / 1e6:.3f} ms"
    )
    if pairs:
        widths = sorted([0] * (pairs - len(linked)) + [b - a for a, b in linked])
        print(
            f"[DMA] within-batch gaps={total / 1e6:.3f} ms | before API return={(total - after) / 1e6:.3f} ms "
            f"| after return={after / 1e6:.3f} ms "
            f"| overlapping DMA on other streams={overlap(linked, other[pid]) / 1e6:.3f} ms "
            f"| gap p50/p95={st.median(widths) / 1000:.2f}/{widths[math.ceil(0.95 * pairs) - 1] / 1000:.2f} us"
        )
    return pairs > 0


def services(path):
    w = worker(path)
    if not w:
        return None
    matches = []
    for p in {p for base in list(w.parents)[:3] for p in base.glob("decode-profile-*/result.json")}:
        try:
            info = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        refs = [*info.get("traces", []), *info.get("raw_profiles", [])]
        if any(w.name in re.split(r"[/\\]", str(ref)) for ref in refs):
            matches.append(info)
    if len(matches) != 1:
        return None
    m = matches[0]
    rows = m.get("measurements") or ([m["measurement"]] if m.get("measurement") else [])
    work = tuple(m.get(k) for k in ("model", "concurrency", "prefix_tokens", "output_tokens", "prompt_sha256"))
    if None in work or len(rows) != work[1] or not rows:
        return None
    e2e, tpot = [], []
    for r in rows:
        sec, first, n = r.get("request_seconds"), r.get("ttft_seconds"), r.get("completion_tokens")
        if not isinstance(sec, (int, float)) or sec < 0 or n != work[3]:
            return None
        e2e.append(sec * 1000)
        if n > 1 and isinstance(first, (int, float)) and 0 <= first <= sec:
            tpot.append(1000 * (sec - first) / (n - 1))
    return work, st.mean(e2e), st.mean(tpot) if len(tpot) == len(rows) else None


def compare(before, after, left, right):
    old, t0 = replay_summary(before, left)
    new, t1 = replay_summary(after, right)
    matched = old.keys() & new.keys()
    if not matched:
        print("[REPLAY] No uniquely matched complete 78-layer shapes; inspect kernel_details.csv for operand shapes.")
    saved = count = 0
    for key in sorted(matched, key=lambda k: [int(x) for x in (k[1] or k[2] or str(k[3])).split("x")]):
        mode, q, s, payload = key
        a, b = old[key], new[key]
        x, y = (st.mean((hi - lo) / 1e6 for lo, hi in samples) for samples in (a, b))
        print(
            f"[REPLAY] {mode} {('QKV ' + q) if q else ('SFA ' + s) if s else f'TP AllReduce bytes={payload}'} "
            f"n={len(a)}/{len(b)} "
            f"{x:.3f} -> {y:.3f} ms/replay | saved={x - y:+.3f}"
        )
        saved += (x - y) * len(a)
        count += len(a)
    if count:
        print(f"[REPLAY] baseline-weighted saved={saved / count:+.3f} ms/replay | matched baseline={count}/{len(t0)}")
    if t0 and t1:
        spans = [(max(hi for _, hi in t) - t[0][0]) / 1e6 for t in (t0, t1)]
        sums = [sum(hi - lo for lo, hi in t) / 1e6 for t in (t0, t1)]
        delta = spans[1] - spans[0]
        print(
            f"[D BATCH] first to last complete target {spans[0]:.3f} -> {spans[1]:.3f} ms | "
            f"target count {len(t0)}/{len(t1)} | target sum change {sums[1] - sums[0]:+.3f} ms | "
            f"between retained targets change {delta - sums[1] + sums[0]:+.3f} ms"
        )
    a, b = services(before), services(after)
    if a and b and a[0] == b[0]:
        tpot = f"{a[2]:.3f} -> {b[2]:.3f} ms/token" if a[2] is not None and b[2] is not None else "n/a (TTFT missing)"
        print(f"[SERVICE] mean request E2E {a[1]:.3f} -> {b[1]:.3f} ms | TPOT {tpot}")
    else:
        print("[SERVICE] TPOT n/a (matched client records unavailable)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("after", type=Path, help="new rank-0 capture directory or exported trace file")
    cli.add_argument("--baseline", type=Path, default=Path(BASE))
    cli.add_argument("--stream", type=int, default=89)
    cli.add_argument("--gaps-only", action="store_true", help="read only the new capture")
    a = cli.parse_args()
    path = trace(a.after)
    if not a.gaps_only:
        before = trace(a.baseline)
        if before == path:
            cli.error("Baseline and candidate are the same file")
        print("[READ] baseline", file=sys.stderr, flush=True)
        left = scan([before], None, True)
    print("[READ] candidate", file=sys.stderr, flush=True)
    right = scan([path], a.stream, not a.gaps_only)
    if not a.gaps_only:
        compare(before, path, left, right)
    if gaps([path], right, a.stream):
        return
    w = worker(path)
    if w and path.name in ("trace_view.json", "trace_view.json.gz"):
        raw = sorted(
            p
            for p in w.glob("PROF_*/mindstudio_profiler_output/msprof_*.json*")
            if p.name.endswith((".json", ".json.gz"))
        )
        if raw and len({p.parent for p in raw}) == 1:
            print("[READ] native MindStudio timeline for batch links", file=sys.stderr, flush=True)
            gaps(raw, scan(raw, a.stream), a.stream)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
