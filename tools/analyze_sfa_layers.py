#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure GLM-5.3 non-DCP type-3 decode from one exported MindStudio worker.

python tools/analyze_sfa_layers.py /path/to/*_rank0_..._ascend_pt [--log D_dp0_port7920.log]
The adjacent sfa-pack-tp*-PID-*.bin and miss-dp*-tp*-*-PID-*.jsonl are optional.
Use --pack or --miss if saved elsewhere. Times are ms, MB and GB/s are decimal.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from statistics import mean
from zipfile import BadZipFile

import analyze_sfa_pack as pack

LAYERS = 78  # Target only. The MTP draft is a separate graph.
PRODUCERS = (0, 1, *range(2, LAYERS, 4))
GROUPS = PRODUCERS[2:]
ROW_BYTES = (512 + 64) * 2
TOPK_PER_REQUEST = 2048 * 2
SKEW_NS = 1000
MS = pack.MS


@dataclass
class Layer:
    index: int
    sfa: pack.Task | None
    norm: int | None
    wall: int | None = None
    wait: int | None = None
    start: int | None = None
    span: int | None = None
    active: int | None = None
    cpu: int | None = None
    size: int | None = None
    source: str = ""

    @property
    def role(self):
        return "idx" if self.index in PRODUCERS else "ABC"[(self.index - 3) % 4]

    def payload(self, size, source):
        if size < 0 or size % ROW_BYTES:
            raise ValueError(f"Unexpected {source} KV bytes at L{self.index}: {size}")
        if self.size is not None and self.size != size:
            raise ValueError(f"Conflicting payload at L{self.index}: {self.source}={self.size}, {source}={size}")
        if self.size is None:
            self.size, self.source = size, source


@dataclass
class Replay:
    layers: list[Layer]
    forward: int | None = None
    requests: int | None = None
    misses: int | None = None

    @property
    def start(self):
        return next(r.sfa.start for r in self.layers if r.sfa is not None)

    @property
    def end(self):
        return next(r.sfa.end for r in reversed(self.layers) if r.sfa is not None)


def layer_events(index, before, sfa):
    # The last AddRmsNorm before the QKV prolog belongs to this layer, the
    # earlier one belongs to the preceding MLP. Do not count MoE waits.
    norms = [t for t in before if t.name.lower().startswith("addrmsnorm" if index else "rmsnorm")]
    norm = (norms[-1] if index else norms[0]).start if norms else None
    row = Layer(index, sfa, norm)
    copies = [t for t in before if "sfa_copy" in t.name.lower()]
    if copies:
        if index not in PRODUCERS or len(copies) != 1:
            return None
        row.start = copies[0].start
        row.span = row.active = copies[0].end - row.start
    elif norm is not None and index not in PRODUCERS:
        prolog = [t for t in before if t.start >= norm and t.kind not in pack.DMA]
        if len(prolog) >= 3 and prolog[1].kind == "CAPTURE_WAIT" and prolog[2].name.lower().startswith("dynamicquant"):
            row.wait = prolog[1].end - prolog[1].start
    return row


def graph_runs(tasks):
    """Split on captured SFA task IDs. A connection ID can span many replays."""
    anchors = [i for i, t in enumerate(tasks) if "sparseflashattention" in t.name.lower()]
    templates = defaultdict(set)
    for i in anchors:
        t = tasks[i]
        if str(t.ident).isdigit():
            templates[t.model].add(int(t.ident))
    indices = {
        model: {task: j for j, task in enumerate(sorted(ids))} for model, ids in templates.items() if len(ids) == LAYERS
    }
    # A recorded graph may end early or lose some instructions. Keep the
    # model layer IDs of surviving kernels rather than renumbering the suffix.
    runs = []
    current = []
    prior = None
    for pos in anchors:
        t = tasks[pos]
        idx = indices.get(t.model, {}).get(int(t.ident)) if str(t.ident).isdigit() else None
        if current and (
            prior.model != t.model
            or (idx is not None and idx <= current[-1][0])
            or (idx is None and (prior.conn != t.conn or len(current) == LAYERS))
        ):
            runs.append(current)
            current = []
        current.append((idx if idx is not None else len(current), pos))
        prior = t
    if current:
        runs.append(current)
    left = 0
    for k, run in enumerate(runs):
        right = runs[k + 1][0][1] if k + 1 < len(runs) else len(tasks)
        # Ignore standalone MTP and unidentifiable fragments.
        if len(run) == LAYERS or (len(run) > 1 and tasks[run[0][1]].model in indices):
            yield left, run, right
        left = run[-1][1] + 1


def replays(hw):
    result = []
    for track in hw.values():
        if not any("sparseflashattention" in t.name.lower() for t in track):
            continue
        tasks = pack.merge_polls(track)
        for prev, anchors, right in graph_runs(tasks):
            rows = [Layer(i, None, None) for i in range(LAYERS)]
            last = -1
            for i, end in anchors:
                if not tasks[end].partial:
                    if i == last + 1:
                        row = layer_events(i, tasks[prev:end], tasks[end])
                        if row is not None:
                            rows[i] = row
                    else:
                        rows[i].sfa = tasks[end]
                prev, last = end + 1, i
            if not any(r.span is not None or r.wait is not None for r in rows):
                continue
            for r, nxt in zip(rows, rows[1:]):
                if r.norm is not None and nxt.norm is not None:
                    r.wall = nxt.norm - r.norm
            # The final norm closes the last block and starts the output head.
            tail = next((t for t in tasks[prev:right] if t.name.lower().startswith("muls_")), None)
            if tail and rows[-1].norm is not None:
                final = next(
                    (
                        t
                        for t in tasks[prev:right]
                        if t.start >= tail.end and t.name.lower().startswith(("addrmsnorm", "rmsnorm"))
                    ),
                    None,
                )
                if final:
                    rows[-1].wall = final.start - rows[-1].norm
            result.append(Replay(rows))
    return sorted(result, key=lambda rep: rep.start)


def device_batches(hw, hosts):
    """Pair complete DMA bursts with their ready writes, even in device-only exports."""
    linked = pack.link_batches(hw, hosts, [])
    if linked:
        return [(b.tasks, b.ready) for b in linked if b.complete]
    # No host API track. The KV writer stream has a PCIe burst followed
    # by a ready word. The ID download stream also has MEM_WAIT_VALUE polls.
    candidates = []
    for track in hw.values():
        if not any(t.kind == "PCIE_DMA_SQE" for t in track) or any(t.kind == "MEM_WAIT_VALUE" for t in track):
            continue
        bursts, pending = [], []
        for t in sorted(track, key=lambda op: op.start):
            if t.kind in pack.DMA and not t.partial:
                pending.append(t)
                continue
            if t.kind == "MEM_WRITE_VALUE" and not t.partial and pending and pending[-1].end <= t.start:
                bursts.append((pending, t))
            pending = []
        if len(bursts) >= 3:
            candidates.append(bursts)
    if len(candidates) == 1:
        print("[trace] using device DMA and ready writes without host batch links")
        return candidates[0]
    return []


def bind_dma(rounds, batches):
    """One FIFO per group. A missing batch invalidates only its own group."""
    batches = sorted(batches, key=lambda b: b[0][0].start)
    starts = [tasks[0].start for tasks, _ in batches]
    linked = 0
    for rep in rounds:
        rows = rep.layers
        for i in GROUPS:
            # The previous C has already consumed its KV. This group's C must
            # consume its own KV before its SFA. No next producer in this window.
            if any(rows[j].sfa is None for j in (i - 1, i + 1, i + 2, i + 3)):
                continue
            a = bisect_left(starts, rows[i - 1].sfa.end)
            b = bisect_left(starts, rows[i + 3].sfa.start)
            triple = batches[a:b]
            if len(triple) != 3 or len({ready.lane for _, ready in triple}) != 1:
                continue
            consumers = rows[i + 1 : i + 4]
            if any(ready.end > r.sfa.start + SKEW_NS for (_, ready), r in zip(triple, consumers)):
                continue
            for (tasks, _), r in zip(triple, consumers):
                intervals = pack.union((op.start, op.end) for op in tasks)
                if not intervals:
                    continue
                r.start = intervals[0][0]
                r.span = intervals[-1][1] - r.start
                r.active = pack.duration(intervals)
                if all(op.nbytes is not None for op in tasks):
                    r.payload(sum(op.nbytes for op in tasks), "trace")
                linked += 1
    return linked


def bind_packs(rounds, files, bounds):
    # Match by epoch within the device replay and by model layer. Profiler clock
    # conversion can move an ACL call outside its native microsecond brackets.
    starts = [rep.start for rep in rounds]
    groups = defaultdict(list)
    for p in pack.read_packs(files, bounds):
        groups[p.group].append(p)
    linked = 0
    for group in groups.values():
        group.sort(key=lambda p: p.layer)
        i = group[0].layer - 1
        if i not in GROUPS or [p.layer for p in group] != [i + 1, i + 2, i + 3]:
            continue
        if len({(p.rows, p.size) for p in group}) != 1 or group[0].size != group[0].rows * ROW_BYTES:
            raise ValueError(f"Inconsistent A/B/C pack at L{i + 1}")
        k = bisect_left(starts, group[0].api0) - 1
        if k < 0:
            continue
        layers = rounds[k].layers
        if group[-1].api0 >= rounds[k].end:
            continue
        for p in group:
            r = layers[p.layer]
            if r.cpu is not None:
                raise ValueError(f"Multiple pack records for replay {k + 1} L{p.layer}")
            r.cpu = p.pack
            r.payload(p.size, "pack")
            linked += 1
    return linked


def read_totals(log, pid):
    if not log:
        return {}
    results = {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "[SFA_MISS]" not in line:
                continue
            line = pack.ANSI_COLOR.sub("", line)
            if f"pid={pid})" not in line:
                continue
            fields = dict(word.split("=", 1) for word in line.partition("[SFA_MISS]")[2].split() if "=" in word)
            if fields.get("dcp_size") != "1":
                continue
            f, count, total = (int(fields[key]) for key in ("forward", "miss_topk", "total_topk"))
            requests, extra = divmod(total, LAYERS * TOPK_PER_REQUEST)
            if results.get(f) == (requests, count):
                continue
            if extra or not requests or f in results or count > total:
                print(f"[log] inconsistent or repeated forward {f}, skips positional matching")
                return {}
            results[f] = (requests, count)
    return results


def bind_counts(rounds, totals, miss_files, bounds):
    details = []
    for path in miss_files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                d = json.loads(line)
                if bounds[0] <= d["submit_ns"] <= bounds[1] and len(d["layers"]) == LAYERS:
                    details.append(d)
    if details:
        details.sort(key=lambda d: d["submit_ns"])
        if len(details) != len(rounds) or any(d["submit_ns"] > rep.start + SKEW_NS for rep, d in zip(rounds, details)):
            print(f"[miss] {len(details)} JSONL records vs {len(rounds)} replays, alignment skipped")
        else:
            for rep, d in zip(rounds, details):
                rep.forward, rep.requests = d["forward"], len(d["request_ids"])
                rep.misses = sum(t["miss_topk"] for t in d["layers"])
                for item in d["layers"]:
                    rep.layers[int(item["layer"])].payload(item["kv_bytes"], "jsonl")
    if totals and sorted(totals) == list(range(1, len(rounds) + 1)):
        for f, rep in enumerate(rounds, 1):
            n, count = totals[f]
            if rep.forward is not None and (rep.forward, rep.requests, rep.misses) != (f, n, count):
                raise ValueError(f"Log and per-layer JSONL disagree at forward {f}")
            rep.forward, rep.requests, rep.misses = f, n, count
    elif totals:
        print(f"[log] {len(totals)} forwards vs {len(rounds)} device replays, per-forward log alignment skipped")


def share_payload(rep):
    # The producer and A/B/C use the same miss IDs but read different layer tensors.
    rows = rep.layers
    for i in GROUPS:
        group = rows[i : i + 4]
        known = next((r.size for r in group if r.size is not None), None)
        if known is not None:
            for r in group:
                r.payload(known, "shared")
    if rep.misses is not None:
        known = sum(r.size or 0 for r in rows) // ROW_BYTES
        unknown = sum(r.size is None for r in rows)
        if not known <= rep.misses <= known + unknown * TOPK_PER_REQUEST * rep.requests:
            raise ValueError(f"Check worker log/trace pairing: payload disagrees with forward {rep.forward}")


def avg(values, scale=MS):
    values = [v for v in values if v is not None]
    return f"{mean(values) / scale:.3f}" if values else "-"


def rate(rows, field="span"):
    # 1 byte/ns = 1 decimal GB/s. Never average instantaneous rates.
    pairs = [(r.size, getattr(r, field)) for r in rows if r.size and getattr(r, field)]
    return f"{sum(v for v, _ in pairs) / sum(t for _, t in pairs):.2f}" if pairs else "-"


def stats(label, rows):
    timed = [r for r in rows if r.span]
    known = [r for r in timed if r.size]
    durations = sorted(r.span for r in timed)
    p95 = pack.ms(durations[ceil(len(durations) * 0.95) - 1]) if timed else "-"
    misses = f"{mean(r.size // ROW_BYTES for r in known):.0f}" if known else "-"
    print(
        f"{label:>6} {len(timed):>4} {len(known):>4} {avg(r.wall for r in rows):>8} "
        f"{misses:>6} {avg((r.size for r in known), 1e6):>7} {avg(r.cpu for r in timed):>7} "
        f"{avg(r.span for r in timed):>8} {p95:>7} {avg(r.active for r in timed):>8} "
        f"{avg(r.span - r.active for r in timed):>7} {rate(known):>7} {rate(known, 'active'):>8} "
        f"{avg(r.wait for r in rows):>7} {sum(r.span >= 3 * MS for r in timed):>4}"
    )


def limits(rounds):
    # Two unshared indexers contribute at most N * 4096 each. The remaining
    # misses are in groups of four, with three of every four on the DMA FIFO.
    lo = hi = span = n = 0
    for rep in rounds:
        dma = [r for r in rep.layers if r.role != "idx"]
        if rep.misses is None or not rep.misses or any(not r.span for r in dma):
            continue
        free = 2 * rep.requests * TOPK_PER_REQUEST
        lo += 3 * max(0, ceil((rep.misses - free) / 4)) * ROW_BYTES
        hi += 3 * (rep.misses // 4) * ROW_BYTES
        span += sum(r.span for r in dma)
        n += 1
    if span:
        print(
            f"[log bounds] {n} complete replays, total DMA bytes / sum of layer spans = "
            f"{lo / span:.2f}..{hi / span:.2f} GB/s (all background layers combined)"
        )


def report_fifo(batches, totals, active_totals):
    """Use every complete KV burst, independent of device graph reconstruction."""
    spans = busy = 0
    for tasks, _ in batches:
        intervals = pack.union((t.start, t.end) for t in tasks)
        if intervals:
            spans += intervals[-1][1] - intervals[0][0]
            busy += pack.duration(intervals)
    if not spans:
        return
    print(
        f"[FIFO] complete={len(batches)} sum_move_ms={pack.ms(spans)} busy_ms={pack.ms(busy)} "
        f"gap_ms={pack.ms(spans - busy)} (entire capture)"
    )
    if all(t.nbytes for tasks, _ in batches for t in tasks):
        size = sum(t.nbytes for tasks, _ in batches for t in tasks)
        print(f"[FIFO] measured={size} bytes, GB/s={size / spans:.3f} busyGB/s={size / busy:.3f}")
        return
    active = [(n, m) for n, m in totals.values() if m]
    if active and sorted(totals) == list(range(1, len(totals) + 1)):
        observed = (
            len(active),
            sum(m for _, m in active),
            sum(n for n, _ in active) * LAYERS * TOPK_PER_REQUEST,
            max(n for n, _ in active),
        )
        if active_totals and tuple(active_totals) != observed:
            print("[FIFO] server log differs from supplied totals, skipping bounds")
            return
        active_totals = observed
    if not active_totals:
        return
    forwards, misses, topk, peak = active_totals
    missing = forwards * len(GROUPS) * 3 - len(batches)
    if missing < 0 or not 0 < misses <= topk or not forwards <= topk / (LAYERS * TOPK_PER_REQUEST) <= peak * forwards:
        print("[FIFO] inconsistent capture totals, skipping bounds")
        return
    # L0 and L1 have private plans. Each subsequent 4-layer plan
    # contributes three DMA layers. Allow the maximum payload for every
    # unmatched layer, including empty groups that issue no DMA at all.
    minimum = max(0, 3 * ceil((misses - 2 * topk / LAYERS) / 4) - missing * peak * TOPK_PER_REQUEST) * ROW_BYTES
    maximum = min(3 * (misses // 4), len(batches) * peak * TOPK_PER_REQUEST) * ROW_BYTES
    if maximum < minimum:
        return
    print(
        f"[FIFO bounds] nonempty_forwards={forwards} empty_or_unmatched={missing} "
        f"GB={minimum / 1e9:.3f}..{maximum / 1e9:.3f} GB/s={minimum / spans:.3f}..{maximum / spans:.3f} "
        f"busyGB/s={minimum / busy:.3f}..{maximum / busy:.3f}"
    )


def report_pairs(rounds):
    """Compare A/B/C against their own indexer on the same forward, with identical miss IDs."""
    groups = [rep.layers[i : i + 4] for rep in rounds for i in GROUPS]
    paired = [g for g in groups if all(r.span for r in g)]
    if not paired:
        return
    idx = sum(g[0].span for g in paired)
    dma = sum(sum(r.span for r in g[1:]) for g in paired)
    print(
        f"[paired] {len(paired)} same-miss groups, per-layer sfa_copy={pack.ms(idx / len(paired))} ms "
        f"DMA={pack.ms(dma / (3 * len(paired)))} ms DMA/sfa_copy={dma / (3 * idx):.2f}x"
    )
    waited = [g for g in paired if all(r.wait is not None for r in g[1:])]
    if waited:
        print(
            f"[paired wait] n={len(waited)} ABC main wait={avg(sum(r.wait for r in g[1:]) for g in waited)} "
            f"ms/group, 3x same-group indexer kernel={avg(3 * g[0].span for g in waited)} ms/group (reference)"
        )


def report(rounds, origin):
    print(
        f"[selection] {len(rounds)} replays; layer=norm to next norm, move=idx sfa_copy kernel or A/B/C "
        "first-to-last DMA, busy=union of device tasks, wait=main KV wait"
    )
    print(
        "Means in ms over available samples. n=timed transfers, nB=with bytes, GB/s=bytes/move, "
        "busyGB/s=bytes/busy, >=3=move >=3ms. A dash means unavailable."
    )
    print(
        " layer    n   nB layer_ms   miss      MB    pack     move     p95"
        "     busy     gap    GB/s busyGB/s    wait  >=3"
    )
    for i, rows in enumerate(zip(*(rep.layers for rep in rounds))):
        stats(f"{i}:{rows[0].role}", rows)
    dma = [r for rep in rounds for r in rep.layers if r.role != "idx"]
    stats("DMA", dma)
    for role in ("A", "B", "C"):
        stats(role, [r for r in dma if r.role == role])
    if any(r.span and not r.size for r in dma):
        limits(rounds)
    report_pairs(rounds)
    loads = {r.requests for r in rounds if r.requests}
    if len(loads) > 1:
        peak = [rep for rep in rounds if rep.requests == max(loads)]
        background = [r for rep in peak for r in rep.layers if r.role != "idx"]
        print(f"[peak] {max(loads)} requests, {len(peak)} replays")
        stats("DMA", background)
        report_pairs(peak)
        if any(r.span and not r.size for r in background):
            limits(peak)
    groups = [rep.layers[i + 1 : i + 4] for rep in rounds for i in GROUPS]
    full = [g for g in groups if all(r.span for r in g)]
    if full:
        print(
            f"[ABC] complete groups={len(full)}/{len(groups)}, "
            f"mean sum of three DMA spans={avg(sum(r.span for r in g) for g in full)} ms, "
            f"first A to last C={avg(g[-1].start + g[-1].span - g[0].start for g in full)} ms, "
            f"sum>=3ms={sum(sum(r.span for r in g) >= 3 * MS for g in full)}"
        )
    waits = [
        sum(r.wait for r in rep.layers if r.wait is not None)
        for rep in rounds
        if sum(r.wait is not None for r in rep.layers) == 3 * len(GROUPS)
    ]
    inline = [
        sum(rep.layers[i].span for i in PRODUCERS) for rep in rounds if all(rep.layers[i].span for i in PRODUCERS)
    ]
    print(
        f"[main] indexer sfa_copy={avg(inline)} ms/replay (n={len(inline)}), "
        f"consumer KV wait={avg(waits)} ms/replay, all 57 waits found={len(waits)}/{len(rounds)}"
    )
    print("[slow DMA] viewer_s forward reqs layer MB pack_ms move_ms busy_ms gap_ms GB/s wait_ms")
    timed = [(rep, r) for rep in rounds for r in rep.layers if r.role != "idx" and r.span]
    for rep, r in sorted(timed, key=lambda x: -x[1].span)[:8]:
        print(
            f"  {(r.start - origin) / 1e9:.6f} {rep.forward or '-'} {rep.requests or '-'} {r.index}:{r.role} "
            f"{avg([r.size], 1e6)} {pack.ms(r.cpu)} {pack.ms(r.span)} {pack.ms(r.active)} "
            f"{pack.ms(r.span - r.active)} {rate([r])} {pack.ms(r.wait)}"
        )


def analyze(args):
    path = pack.trace_path(args.trace.resolve())
    bounds, origin, pid, hw, hosts = pack.read_window(path)
    worker = next((p for p in path.parents if p.name.endswith("_ascend_pt")), None)
    directory = worker.parent if worker else path.parent
    if worker:
        pid = pack.worker_pid(worker, pid)
    rounds = replays(hw)
    batches = device_batches(hw, hosts)
    linked = bind_dma(rounds, batches)
    partial = sum(any(r.sfa is None for r in rep.layers) for rep in rounds)
    print(
        f"[trace] pid={pid} replays={len(rounds)} partial={partial} layer-matched DMA batches={linked}/{len(batches)}"
    )
    del hw, hosts
    if args.pack:
        files = pack.pack_files(args.pack, pid)
    else:
        files = sorted(directory.glob(f"sfa-pack-tp*-{pid}-*.bin"))
    native = bind_packs(rounds, files, bounds)
    miss = args.miss or directory
    miss_files = [miss] if miss.is_file() else sorted(miss.glob(f"miss-dp*-tp*-*-{pid}-*.jsonl"))
    if not args.log and worker:
        dp = worker.name.split("_")[0]
        logs = sorted((directory.parent.parent / "tp4_dp4_logs").glob(f"D_{dp}_port*.log"))
        if len(logs) == 1:
            args.log = logs[0]
    totals = read_totals(args.log, pid)
    print(f"[log] worker forwards={len(totals)}")
    report_fifo(batches, totals, args.active_totals)
    if not rounds:
        raise ValueError("No complete 78-layer GLM-5.3 type-3 replays. Pass the full worker trace.")
    bind_counts(rounds, totals, miss_files, bounds)
    for rep in rounds:
        share_payload(rep)
    sources = Counter(r.source or "unknown" for rep in rounds for r in rep.layers if r.span and r.role != "idx")
    print(
        f"[payload] pack files={len(files)} matched={native}, JSONL files={len(miss_files)}, "
        f"DMA size sources={dict(sources)}, log={args.log or '-'}"
    )
    if not linked and any(rep.misses != 0 for rep in rounds):
        raise ValueError("No complete A/B/C DMA groups found. Check the full rank trace and transfer type.")
    if args.requests or args.forward:
        rounds = [
            r
            for r in rounds
            if (not args.requests or r.requests == args.requests) and (not args.forward or r.forward == args.forward)
        ]
        if not rounds:
            raise ValueError("No matching forwards. Check --log / --miss for this worker.")
    report(rounds, origin)
    if sources["unknown"]:
        print(f"[bytes] For missing per-layer sizes use --pack sfa-pack-tp*-{pid}-*.bin or --miss <worker JSONL>.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="Worker directory or full trace_view.json[.gz]")
    parser.add_argument("--pack", type=Path, help="Worker SFP1 file or directory")
    parser.add_argument("--miss", type=Path, help="Worker per-layer miss JSONL or directory")
    parser.add_argument("--log", type=Path, help="D server log with SFA_MISS lines")
    parser.add_argument(
        "--active-totals",
        nargs=4,
        type=int,
        metavar=("N", "MISSES", "TOPK", "MAX_REQUESTS"),
        help="Capture bandwidth bounds if logs rotated. Use totals for all nonzero-miss forwards of this rank.",
    )
    parser.add_argument("--requests", type=int, help="Only replays with this many live requests")
    parser.add_argument("--forward", type=int, help="Only this SFA_MISS forward")
    try:
        analyze(parser.parse_args())
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f"[error] {exc}\n")


if __name__ == "__main__":
    main()
