#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure type-3 decode KV transfers offline. All output goes to stdout.

  python analyze_sfa_pack.py D_dp0 --trace window.zip
  python analyze_sfa_pack.py /path/to/ASCEND_PROFILER_OUTPUT/trace_view.json --start 00:14.190 --end 00:14.237
  python analyze_sfa_pack.py D_dp0 --pid 77382

Pass the original trace directly to discover its worker's pack logs, or supply their location.
Full MindStudio traces and cut_decode_trace.py windows are both accepted.
Viewer times are relative to the first timestamp, regardless of event order.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from struct import Struct
from zipfile import BadZipFile, ZipFile

HEADER, THREAD = Struct("<16q"), Struct("<5q")
PACK_NAME = re.compile(r"sfa-pack-tp(\d+)-(\d+)-\d+\.bin$")
ANSI_COLOR = re.compile(r"\x1b\[[\d;]*m")
DMA = {"PCIE_DMA_SQE", "SDMA_SQE", "MEMCPY_ASYNC", "MEMCPY_SQE", "MEMCPY_BATCH_ASYNC"}
MS = 1_000_000  # times below are integer nanoseconds


@dataclass
class Pack:
    layer: int
    rows: int
    size: int
    workers: int
    group: int
    first: bool
    wake: int
    prep: int
    pack: int
    after_pack: int
    lock: int
    last_wall: int
    last_cpu: int
    tid: int
    api0: int
    api1: int


def read_packs(paths, bounds):
    for path in paths:
        with path.open("rb") as stream:
            while raw := stream.read(HEADER.size):
                if len(raw) != HEADER.size:
                    raise ValueError(f"{path}: truncated pack header at byte {stream.tell() - len(raw)}")
                magic, layer, rows, size, n, notify, run, begin, pack, attempt, locked, _, packed, submit, a, b = (
                    HEADER.unpack(raw)
                )
                if magic != 0x53465031 or not 0 <= n <= 65536 or min(rows, size) < 0 or (rows and not n):
                    raise ValueError(f"{path}: invalid SFP1 header at byte {stream.tell() - HEADER.size}")
                raw = stream.read(n * THREAD.size)
                if len(raw) != n * THREAD.size:
                    raise ValueError(f"{path}: truncated worker timings")
                if not rows or (bounds and (a >= bounds[1] or b < bounds[0])):
                    continue
                if b < a or not run <= begin <= pack <= packed <= submit:
                    raise ValueError(f"{path}: unordered timestamps for layer {layer}")
                # Slice zero runs on the native DMA submitter, even when a helper finishes last.
                tid = THREAD.unpack_from(raw)[3]
                start, end, cpu, _, _ = max(THREAD.iter_unpack(raw), key=lambda t: t[1])
                yield Pack(
                    layer,
                    rows,
                    size,
                    n,
                    run,
                    begin == run,
                    run - notify,
                    submit - begin,
                    packed - pack,
                    submit - packed,
                    locked - attempt,
                    end - start,
                    cpu,
                    tid,
                    a,
                    b,
                )


def worker_pid(path, pid):
    worker = re.search(r"_rank\d+_(\d+)_\d+_ascend_pt$", path.name)
    if worker:
        if pid is not None and pid != int(worker[1]):
            raise ValueError("The worker directory and trace/requested PID differ")
        return int(worker[1])
    return pid


def pack_files(path, pid):
    if path.is_file():
        match = PACK_NAME.fullmatch(path.name)
        if match and pid is not None and int(match[2]) != pid:
            raise ValueError(f"Pack PID {match[2]} differs from trace/requested PID {pid}")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Pack path does not exist: {path}")
    if path.name.endswith("_ascend_pt"):
        pid = worker_pid(path, pid)
        path = path.parent
    paths = sorted(path.glob(f"sfa-pack-tp*-{pid if pid is not None else '*'}-*.bin"))
    ranks = {m.groups() for f in paths if (m := PACK_NAME.fullmatch(f.name))}
    if len(ranks) > 1:
        raise ValueError("Multiple workers in this directory; pass --pid or a single .bin")
    return paths


def ns(value):
    if isinstance(value, int):
        return value * 1000
    return int(Decimal(str(value)) * 1000)


def viewer_ns(value):
    match = re.fullmatch(r"(?:(\d+):([0-5]\d)|(\d+))(?:\.(\d{3}\.\d{3}|\d{1,9}))?", value)
    if not match:
        raise argparse.ArgumentTypeError("Use seconds or MM:SS.mmm (also MM:SS.mmm.uuu)")
    minutes, seconds, plain, fraction = match.groups()
    whole = int(minutes or 0) * 60 + int(seconds or plain)
    return whole * 10**9 + int((fraction or "").replace(".", "").ljust(9, "0"))


@dataclass
class Task:
    __slots__ = ("start", "end", "name", "kind", "lane", "ident", "conn", "partial", "event_id", "nbytes", "model")
    start: int
    end: int
    name: str
    kind: str
    lane: tuple
    ident: object
    conn: str
    partial: bool
    event_id: object
    nbytes: int | None
    model: object


def dma_bytes(args):
    """Only accept explicit byte counts. A task count or a duration is not a size."""
    for key in ("Size(Bytes)", "size(Byte)", "Size(Byte)", "Bytes", "bytes", "Copy Size", "copy_size"):
        value = args.get(key)
        if value is not None and str(value).isdigit() and int(value) > 0:
            return int(value)
    return None


class JsonReader:
    """Decode one object at a time. Preserve epoch timestamps with fractional microseconds."""

    def __init__(self, stream):
        self.stream, self.buf, self.pos = stream, "", 0
        self.decode = json.JSONDecoder(parse_float=str).raw_decode

    def refill(self):
        more = self.stream.read(1 << 20)
        self.buf, self.pos = self.buf[self.pos :] + more, 0
        return bool(more)

    def peek(self):
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos] in " \t\n\r":
                self.pos += 1
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.refill():
                return ""

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"Malformed trace: expected {char!r}")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                item, end = self.decode(self.buf, self.pos)
            except json.JSONDecodeError as exc:
                if (not exc.msg.startswith("Unterminated string") and exc.pos + 8 < len(self.buf)) or not self.refill():
                    raise ValueError(f"Malformed or truncated trace: {exc.msg}") from exc
                continue
            # A number in top-level metadata can cross a read boundary even after raw_decode succeeds.
            if self.buf[self.pos] in "-0123456789" and (end == len(self.buf) or self.buf[end] in ".eE"):
                if self.refill():
                    continue
                item, end = self.decode(self.buf, self.pos)
            self.pos = end
            return item

    def events(self):
        self.take("[")
        if self.peek() != "]":
            while True:
                item = self.value()
                if isinstance(item, dict):
                    yield item
                if self.peek() == "]":
                    break
                self.take(",")
        self.take("]")


@contextmanager
def event_stream(path):
    with ExitStack() as stack:
        if path.suffix.lower() == ".zip":
            archive = stack.enter_context(ZipFile(path))
            members = [n for n in archive.namelist() if n.split("/")[-1] == "trace_view.json"]
            if len(members) != 1:
                raise ValueError(f"Expected one trace_view.json in {path}, found {len(members)}")
            raw = stack.enter_context(archive.open(members[0]))
        elif path.suffix.lower() == ".gz":
            raw = stack.enter_context(gzip.open(path, "rb"))
        else:
            raw = stack.enter_context(path.open("rb"))
        reader = JsonReader(stack.enter_context(io.TextIOWrapper(raw, encoding="utf-8-sig")))
        info = {}
        if reader.peek() != "[":
            reader.take("{")
            while True:
                key = reader.value()
                reader.take(":")
                if key == "traceEvents":
                    break
                value = reader.value()
                if key == "otherData" and isinstance(value, dict):
                    info = value.get("slice", {})
                reader.take(",")
        yield info, reader.events()


def scan_events(events, bounds, offset, *, clock_only=False):
    hw, hosts, pids = defaultdict(list), defaultdict(list), set()
    stacks, lane_ids = defaultdict(list), {}
    minimum, maximum = None, None
    for e in events:
        ph = e.get("ph")
        if ph == "M":
            if e.get("name") == "process_name" and (e.get("args") or {}).get("name") == "Python":
                pids.add(int(e["pid"]))
            continue
        if e.get("ts") is None:
            continue
        a = b = None
        if bounds is None:  # The viewer origin is the minimum across all timed tracks, including flow events.
            a = ns(e["ts"])
            b = a + ns(e.get("dur") or 0)
            minimum = a if minimum is None else min(minimum, a)
            high = max(a + 1, b)
            maximum = high if maximum is None else max(maximum, high)
        if clock_only:
            continue
        if ph == "B":
            stacks[e.get("pid"), e.get("tid")].append(e)
            continue
        if ph == "E":
            stack = stacks[e.get("pid"), e.get("tid")]
            if not stack:
                continue
            finish = e
            e = stack.pop()
            a, b = ns(e["ts"]), ns(finish["ts"])
            if b < a:
                continue
            if finish.get("args"):
                e["args"] = {**(e.get("args") or {}), **finish["args"]}
        elif ph != "X":
            continue
        args, name = e.get("args") or {}, str(e.get("name", ""))
        kind = args.get("Task Type")
        api = "" if kind else name.rsplit("@", 1)[-1].lower()
        if not kind and api not in ("aclrtmemcpybatchasync", "aclrtmemcpybatchasyncv2", "aclrtvaluewrite"):
            continue
        if a is None:
            a = ns(e["ts"])
            b = a + ns(e.get("dur") or 0)
        a, b = a + offset, b + offset
        if original := e.get("slice_original"):
            a = ns(original["ts_us"])
            b = a + ns(original["dur_us"])
        if bounds and (a >= bounds[1] or (b <= bounds[0] and a < bounds[0])):
            continue
        tid = args.get("Physic Stream Id") if kind else args.get("Thread Id")
        lane = (e["pid"], e.get("tid") if tid is None else tid)
        lane = lane_ids.setdefault(lane, lane)
        track = (hw if kind else hosts)[lane]
        ident, conn = args.get("Task Id"), str(args.get("connection_id", ""))
        partial = bool(bounds and (a < bounds[0] or b > bounds[1]))
        if kind in ("CAPTURE_WAIT", "MEM_WAIT_VALUE") and track and ident is not None:
            prev = track[-1]
            if prev.kind == kind and prev.ident == ident and prev.conn == conn and prev.start <= a <= prev.end + 1000:
                prev.end, prev.partial = max(b, prev.end), prev.partial or partial
                continue
        event_id = args.get("Event Id")
        if event_id in (-1, "-1", 4294967295, "4294967295"):
            event_id = None
        nbytes = dma_bytes(args) if kind in DMA else None
        track.append(
            Task(
                a,
                b,
                sys.intern(name),
                sys.intern(kind or api),
                lane,
                ident,
                conn,
                partial,
                event_id,
                nbytes,
                args.get("Model Id"),
            )
        )
    if len(pids) > 1:
        raise ValueError("Expected a single-rank trace")
    return (minimum, maximum), next(iter(pids), None), hw, hosts


def read_window(path, start=None, end=None):
    with event_stream(path) as (info, events):
        cut = info.get("timestamps_relative_to_window_start")
        if cut:
            origin = ns(info["trace_origin_us"])
            left, right = ns(info["window_start_absolute_us"]), ns(info["window_end_absolute_us"])
        elif start is None and end is None:
            print(f"[read] streaming full trace {path}", file=sys.stderr, flush=True)
            bounds, pid, hw, hosts = scan_events(events, None, 0)
            if bounds[0] is None:
                raise ValueError("Trace has no timed events")
            return bounds, bounds[0], pid, hw, hosts
        else:
            print(f"[read 1/2] finding viewer time zero in {path}", file=sys.stderr, flush=True)
            (left, right), _, _, _ = scan_events(events, None, 0, clock_only=True)
            if left is None:
                raise ValueError("Trace has no timed events")
            origin = left
        bounds = (max(left, origin + (start or 0)), min(right, origin + end) if end is not None else right)
        if bounds[0] >= bounds[1]:
            raise ValueError("The requested viewer interval is outside the trace")
        if cut:
            _, pid, hw, hosts = scan_events(events, bounds, left)
    if not cut:
        print(f"[read 2/2] extracting {(bounds[1] - bounds[0]) / MS:.3f} ms in memory", file=sys.stderr, flush=True)
        with event_stream(path) as (_, events):
            _, pid, hw, hosts = scan_events(events, bounds, 0)
    return bounds, origin, pid, hw, hosts


def merge_polls(track):
    out = []
    for t in sorted(track, key=lambda x: x.start):
        if (
            out
            and t.kind in ("CAPTURE_WAIT", "MEM_WAIT_VALUE")
            and t.ident is not None
            and (t.kind, t.ident) == (out[-1].kind, out[-1].ident)
            and t.conn == out[-1].conn
        ):
            out[-1].end = max(out[-1].end, t.end)
            out[-1].partial |= t.partial
        else:
            out.append(t)
    return out


def wait_tracks(hw, bounds):
    """Use the no-DCP consumer's input norm -> optional copy -> wait -> quant signature."""
    left, right = bounds
    waits, acks, main_lanes = [], [], set()
    for lane, track in hw.items():
        track = merge_polls(track)
        sfas = [t.name.lower() for t in track if "sparseflashattention" in t.name.lower()]
        if sfas:
            main_lanes.add(lane)
            if any("dcp" in name for name in sfas):
                continue
            for i, t in enumerate(track):
                if t.kind != "CAPTURE_WAIT":
                    continue
                prev = i - 1
                while prev >= 0 and track[prev].kind in DMA:
                    prev -= 1
                if prev < 0 or "addrmsnorm" not in track[prev].name.lower():
                    continue
                if i + 1 < len(track):
                    if not track[i + 1].name.lower().startswith("dynamicquant"):
                        continue
                elif t.end < right - 3000:
                    continue
                else:
                    t.partial = True
                t.start, t.end = max(left, t.start), min(right, t.end)
                waits.append(t)
        else:
            for prev, t in zip(track, track[1:]):
                if prev.kind == "MEM_WAIT_VALUE" and t.kind == "CAPTURE_RECORD" and not t.partial:
                    acks.append((prev.end, t))
    return sorted(waits, key=lambda t: t.start), acks, main_lanes


@dataclass
class Batch:
    api: Task
    tasks: list
    ready: object
    pack: object = None
    wait: object = None

    @property
    def complete(self):
        return self.ready is not None and not self.api.partial and not any(t.partial for t in self.tasks)


def link_batches(hw, hosts, packs):
    host_ids = Counter(t.conn for host in hosts.values() for t in host if t.conn not in ("", "-1", "None"))
    device = defaultdict(list)
    for track in hw.values():
        for t in track:
            if (t.kind in DMA or t.kind == "MEM_WRITE_VALUE") and host_ids.get(t.conn) == 1:
                device[t.conn].append(t)
    batches, ring_lanes = [], set()
    for host in hosts.values():
        host.sort(key=lambda x: x.start)
        for i, api in enumerate(host):
            if not api.kind.startswith("aclrtmemcpybatchasync"):
                continue
            tasks = sorted((t for t in device[api.conn] if t.kind in DMA), key=lambda t: t.start)
            if not tasks or len({t.lane for t in tasks}) != 1:
                continue
            write = host[i + 1] if i + 1 < len(host) else None
            if write is not None and write.kind != "aclrtvaluewrite":
                continue
            marks = (
                [
                    t
                    for t in device[write.conn]
                    if t.kind == "MEM_WRITE_VALUE"
                    and t.lane == tasks[0].lane
                    and t.start >= tasks[-1].end
                    and not t.partial
                ]
                if write
                else []
            )
            if len(marks) == 1:
                ring_lanes.add((api.lane, tasks[0].lane))
            batches.append(Batch(api, tasks, marks[0] if len(marks) == 1 else None))
    batches.sort(key=lambda b: b.api.start)
    times = [b.api.start for b in batches]
    matches = defaultdict(list)
    for p in packs:
        lo, hi = bisect_left(times, p.api0 - 1000), bisect_right(times, p.api1 + 1000)
        choices = [
            i
            for i in range(lo, hi)
            if batches[i].api.end <= p.api1 + 1000 and (p.tid <= 0 or str(batches[i].api.lane[1]) == str(p.tid))
        ]
        for i in choices:
            matches[i].append(p if len(choices) == 1 else None)
    for i, choices in matches.items():
        if len(choices) == 1:
            batches[i].pack = choices[0]
    return [b for b in batches if b.pack or (b.api.lane, b.tasks[0].lane) in ring_lanes]


def link_waits(batches, waits, acks, main_lanes):
    if not main_lanes or not acks or not waits:
        return
    acks.sort(key=lambda entry: entry[0])
    checks = [check for check, _ in acks]
    by_end = sorted(range(len(waits)), key=lambda j: waits[j].end)
    ends = [waits[j].end for j in by_end]
    by_id, reuse = defaultdict(list), defaultdict(list)
    for j in by_end:
        w = waits[j]
        if w.event_id is not None and not w.partial:
            by_id[w.lane[0], str(w.event_id)].append((w.end, j))
    for _, rec in acks:
        if rec.event_id is not None:
            reuse[rec.lane[0], str(rec.event_id)].append(rec.end)
    for times in reuse.values():
        times.sort()
    proposals = defaultdict(list)
    for i, b in enumerate(batches):
        if not b.complete:
            continue
        released = b.ready.end
        lo, hi = bisect_left(checks, released - 1000), bisect_right(checks, released + 10000)
        recs = [r for _, r in acks[lo:hi] if r.lane[0] == b.ready.lane[0]]
        if len(recs) != 1:
            continue
        rec = recs[0]
        lo, hi = bisect_left(ends, rec.end - 1000), bisect_right(ends, rec.end + 10000)
        choices = {
            j
            for j in by_end[lo:hi]
            if not waits[j].partial
            and waits[j].lane[0] == rec.lane[0]
            and waits[j].start <= rec.end + 1000
            and (waits[j].event_id is None or rec.event_id is None)
        }
        if rec.event_id is not None:
            key = rec.lane[0], str(rec.event_id)
            named = by_id[key]
            next_use = bisect_right(reuse[key], rec.end)
            lo = bisect_left(named, (rec.end - 1000, -1))
            hi = bisect_left(named, (reuse[key][next_use], -1)) if next_use < len(reuse[key]) else len(named)
            choices.update(j for _, j in named[lo:hi])
        if len(choices) == 1:
            proposals[choices.pop()].append((i, rec.lane))
    # A full capture interleaves replays on different graph streams, and reuses event IDs.
    # Only infer an early-ready join between two anchors from the same queues and graph submission.
    ordered = defaultdict(list)
    for j, sources in proposals.items():
        if len(sources) == 1:
            i, feeder = sources[0]
            w = waits[j]
            ordered[batches[i].ready.lane, feeder, w.lane, w.conn].append((i, j))
    for (worker, _, main, conn), anchors in ordered.items():
        anchors.sort()
        if any(j2 <= j for (_, j), (_, j2) in zip(anchors, anchors[1:])):
            continue
        for i, j in anchors:
            batches[i].wait = waits[j]
        for (i, j), (ii, jj) in zip(anchors, anchors[1:]):
            if ii - i != jj - j:
                continue
            middle = list(zip(batches[i + 1 : ii], waits[j + 1 : jj]))
            if all(
                b.complete
                and b.ready.lane == worker
                and not w.partial
                and w.lane == main
                and w.conn == conn
                and b.ready.end <= w.end + 1000
                for b, w in middle
            ):
                for b, w in middle:
                    b.wait = w


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def duration(intervals):
    return sum(b - a for a, b in intervals)


def intersect(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def overlap_duration(copies, stalls):
    i = j = total = 0
    while i < len(copies) and j < len(stalls):
        a, b = copies[i]
        c, d = stalls[j]
        total += intersect(a, b, c, d)
        if b <= d:
            i += 1
        if d <= b:
            j += 1
    return total


def ms(value):
    return "-" if value is None else f"{value / MS:.3f}"


def report_window(batches, waits, bounds, origin, compact=False):
    display = None
    if compact:
        ranked = sorted(
            batches,
            key=lambda b: (b.wait.end - b.wait.start if b.wait else 0, b.tasks[-1].end - b.tasks[0].start),
            reverse=True,
        )
        display = {id(b) for b in ranked[:10]}
        print(f"[detail] 10 longest waits out of {len(batches)} batches; totals below cover the full capture")
    print("viewer_s  layer  miss_rows  layer_bytes  pack_ms  ACL_ms  SQEs  DMA_span_ms  active_ms  GB/s  KV_wait_ms")
    seen, units = [], defaultdict(list)
    for b in batches:
        p, w = b.pack, b.wait
        spans = [(max(t.start, bounds[0]), min(t.end, bounds[1])) for t in b.tasks]
        seen.extend(spans)
        start, end = spans[0][0], spans[-1][1]
        elapsed = end - start
        speed = f"{p.size / elapsed:.3f}" if b.complete and p and elapsed > 0 else "-"
        if display is None or id(b) in display:
            print(
                f"{(start - origin) / 1e9:.8f}  {p.layer if p else '-':>5}  {p.rows if p else '-':>9}  "
                f"{p.size if p else '-':>8}  {ms(p.pack if p else None):>7}  {ms(b.api.end - b.api.start):>6}  "
                f"{len(spans):>4}  {('' if b.complete else '>=') + ms(elapsed):>11}  {ms(duration(union(spans))):>9}  "
                f"{speed:>6}  {ms(w.end - w.start if w else None):>10}"
            )
        if b.complete and p:
            units[p.group].append((p, elapsed))
    copies = union(seen)
    stalls = union((w.start, w.end) for w in waits)
    overlap = overlap_duration(copies, stalls) if waits else None
    print(
        f"[window] linked_DMA_active={ms(duration(copies))} ms  "
        f"identified_KV_wait={ms(duration(stalls) if waits else None)} ms "
        f"(of which DMA active={ms(overlap)} ms)  visible_KV_waits={len(waits)} partial={sum(w.partial for w in waits)}"
    )
    linked = [b for b in batches if b.wait and b.complete]
    if linked:
        b = max(linked, key=lambda x: x.wait.end - x.wait.start)
        a, z, first, last = b.wait.start, b.wait.end, b.tasks[0].start, b.tasks[-1].end
        print(
            f"[longest matched KV wait] layer={b.pack.layer if b.pack else '-'} connection={b.api.conn} "
            f"wait={ms(z - a)} ms: before_ACL={ms(max(0, min(z, b.api.start) - a))}, "
            f"ACL_before_DMA={ms(intersect(a, z, b.api.start, min(b.api.end, first)))}, "
            f"after_ACL_before_DMA={ms(intersect(a, z, b.api.end, first))}, "
            f"DMA_span_in_wait={ms(intersect(a, z, first, last))}, after_DMA={ms(max(0, z - max(a, last)))} ms"
        )
        if b.pack:
            p = b.pack
            # The C++ worker samples the monotonic and epoch clocks back to back at submission.
            pack_end = p.api0 - p.after_pack
            pack_in_wait = intersect(a, min(z, b.api.start), pack_end - p.pack, pack_end)
            print(
                f"[CPU same layer] workers={p.workers} wake_to_run={ms(p.wake if p.first else None)} "
                f"layer_prep={ms(p.prep)} pack={ms(p.pack)} "
                f"pack_in_pre_ACL_wait~{ms(pack_in_wait)} lock_wait={ms(p.lock)} "
                f"last_worker_wall={ms(p.last_wall)} last_worker_CPU={ms(p.last_cpu if p.last_cpu >= 0 else None)} ms"
            )
    abc_totals = [0, 0, 0]
    equal = unequal = 0
    for group in units.values():
        group.sort(key=lambda item: item[0].layer)
        if len(group) != 3 or not group[0][0].first or not all(t > 0 for _, t in group):
            continue
        if len({(p.rows, p.size) for p, _ in group}) == 1:
            equal += 1
            for i, (_, elapsed) in enumerate(group):
                abc_totals[i] += elapsed
            if not compact:
                print(
                    "[same payload A/B/C] layers="
                    + "/".join(str(p.layer) for p, _ in group)
                    + f" bytes/layer={group[0][0].size} DMA_ms="
                    + "/".join(ms(t) for _, t in group)
                    + f" A/C={group[0][1] / group[2][1]:.2f}x"
                )
        else:
            unequal += 1
            if not compact:
                print(
                    "[different payload A/B/C] layer:rows:bytes "
                    + " ".join(f"{p.layer}:{p.rows}:{p.size}" for p, _ in group)
                )
    if compact and (equal or unequal):
        means = "/".join(ms(t / equal) for t in abc_totals) if equal else "-"
        print(f"[A/B/C] equal_payload_groups={equal} mean_DMA_ms_A/B/C={means} different_payload_groups={unequal}")
    if compact and units:
        elapsed = sum(t for group in units.values() for _, t in group)
        size = sum(p.size for group in units.values() for p, _ in group)
        if elapsed:
            print(
                f"[complete matched transfers] bytes={size} summed_batch_span_ms={ms(elapsed)} "
                f"GB/s_weighted_by_batch_span={size / elapsed:.3f}"
            )


def trace_path(path):
    if path.is_dir():
        dirs = (path / "ASCEND_PROFILER_OUTPUT", path)
        for directory in dirs:
            for name in ("trace_view.json", "trace_view.json.gz"):
                candidate = directory / name
                if candidate.is_file():
                    return candidate
        raise ValueError(f"Exported trace_view.json not found under {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "pack", type=Path, help="Original trace (auto-find logs), pack directory, worker directory, or .bin"
    )
    ap.add_argument("--trace", type=Path, help="Original exported trace, worker directory, or sliced trace")
    ap.add_argument("--start", type=viewer_ns, help="Viewer-relative start, e.g. 00:14.190")
    ap.add_argument("--end", type=viewer_ns, help="Viewer-relative end (exclusive), e.g. 00:14.237")
    ap.add_argument("--all-batches", action="store_true", help="Print every batch in a full capture")
    ap.add_argument("--pid", type=int, help="Worker PID; inferred from the window or worker directory")
    args = ap.parse_args()
    if args.trace is None and args.pack.suffix.lower() in (".json", ".gz", ".zip"):
        args.trace = args.pack
        directory = args.pack.parent
        args.pack = directory.parent if directory.name == "ASCEND_PROFILER_OUTPUT" else directory
    if args.start is not None or args.end is not None:
        if args.trace is None:
            ap.error("--start and --end use viewer time and require a trace")
        if args.end is not None and args.end <= (args.start or 0):
            ap.error("--end must follow --start")
    bounds = None
    pid = args.pid
    if args.trace:
        bounds, origin, trace_pid, hw, hosts = read_window(trace_path(args.trace), args.start, args.end)
        if pid is not None and trace_pid is not None and pid != trace_pid:
            raise ValueError(f"Trace PID {trace_pid} differs from --pid {pid}")
        pid = trace_pid if pid is None else pid
    files = pack_files(args.pack, pid)
    packs = list(read_packs(files, bounds))
    print(f"[pack] files={len(files)} samples={len(packs)}" + (f" pid={pid}" if pid is not None else ""))
    if args.trace:
        waits, acks, main = wait_tracks(hw, bounds)
        batches = link_batches(hw, hosts, packs)
        link_waits(batches, waits, acks, main)
        print(
            f"[links] native_payload={sum(b.pack is not None for b in batches)}/{len(batches)} "
            f"complete_DMA={sum(b.complete for b in batches)} consumer_wait={sum(b.wait is not None for b in batches)}"
        )
        if not batches:
            raise ValueError("No linked host batch submissions and device DMA tasks in the selected trace interval")
        compact = len(batches) > 80 and args.start is None and args.end is None and not args.all_batches
        report_window(batches, waits, bounds, origin, compact)
        if not files or not all(b.pack for b in batches if b.complete):
            print("[pack] Missing or ambiguous native matches show '-' for bytes and bandwidth.")
    else:
        if not packs:
            raise ValueError("No nonempty SFP1 records. Check the worker PID and pack log directory.")
        layers = defaultdict(list)
        for p in packs:
            layers[p.layer].append(p)
        print("layer samples mean_miss_rows mean_bytes mean_pack_ms max_pack_ms mean_host_API_ms")
        for layer, items in sorted(layers.items()):
            n = len(items)
            print(
                f"{layer:5} {n:7} {sum(p.rows for p in items) / n:14.1f} {sum(p.size for p in items) / n:10.0f} "
                f"{ms(sum(p.pack for p in items) / n):>12} {ms(max(p.pack for p in items)):>11} "
                f"{ms(sum(p.api1 - p.api0 for p in items) / n):>16}"
            )
        print("[pack only] Add --trace /path/to/trace_view.json for device bandwidth and KV wait.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        sys.exit(f"[error] {error}")
