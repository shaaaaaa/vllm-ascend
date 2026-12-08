#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the 24K/128-token GLM decode baseline with circular host DMA.

Run from the vllm-ascend checkout or its vllm_profile/D_dp0 directory.
The default captures are the December 1 baseline and December 6 type 3, rank 0.
Use --after latest for the newest rank-0 capture in the profile directory.
Two optional arguments override these directories, baseline first. Additional TP ranks
can be selected with --ranks. Exported traces need only Python's standard library.
Results go to stdout. --details prints the individual operator and DMA tables.
--between-only reads each trace once and breaks down the gaps between complete target replays.
Both views report recorded host DMA work inside target replays and in adjacent replay gaps.
--dma-gaps STREAM reads one candidate capture and reports gaps between device copies linked to a host batch.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

BEFORE = "dp0_pp0_tp0_dcp0_ep0_rank0_40731_20261201140435652_ascend_pt"
AFTER = "dp0_pp0_tp0_dcp0_ep0_rank0_191659_20261206141845924_ascend_pt"
WORKER_SUFFIX = re.compile(r"^(?P<prefix>.+)_rank(?P<rank>\d+)_(?P<pid>\d+)_(?P<stamp>\d{14,20})_ascend_pt$")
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
DMA = {"PCIE_DMA_SQE", "SDMA_SQE", "MEMCPY_ASYNC", "MEMCPY", "MEMCPY_SQE", "MEMCPY_BATCH_ASYNC"}
CONTROLS = {
    "CAPTURE_WAIT": "wait",
    "EVENT_WAIT": "wait",
    "CAPTURE_RECORD": "record",
    "EVENT_RECORD": "record",
    "MEM_WRITE_VALUE": "write",
    "MEM_WAIT_VALUE": "check",
    "NOTIFY_WAIT": "take",
    "NOTIFY_RECORD": "give",
}
COPY = {"copy", "copy_piece", "scatter"}
RING_END_KERNELS = {"ring_plan", "ring_finish", "ring_offset_op"}
RING_PLANNERS = RING_END_KERNELS | {"ring_union"}
RESIDENT_KERNELS = {"resident_union", "resident_finalize", "resident_update"}
RING_ROUTES = {"ring_plan", "ring_offset", "resident_ring_dma", "direct_DMA_signature"}
BAD_ID = {-1, 0xFFFFFFFF}
SKEW_NS = 1000


# Streaming parser, graph discovery and consumer-event pairing from tools/analyze_decode_moe_copy.py.
def event_array_position(buf):
    """Locate a traceEvents array and retain a partial header across read boundaries."""
    key = '"traceEvents"'
    cursor = 0
    while (start := buf.find(key, cursor)) != -1:
        cursor = start + len(key)
        for expected in ":[":
            while cursor < len(buf) and buf[cursor].isspace():
                cursor += 1
            if cursor == len(buf):
                return None, buf[start:]
            if buf[cursor] != expected:
                break
            cursor += 1
        else:
            return cursor, ""
    return None, buf[-(len(key) - 1) :]


def events(path):
    # Incremental Chrome/MindStudio event reader adapted from analyze_decode_trace.py.
    # Keep the original decimal spelling of JSON numbers with epoch-sized timestamps.
    decoder = json.JSONDecoder(parse_float=str)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        buf = ""
        wrapped = False
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                raise ValueError("Missing trace event array")
            buf += chunk
            if not wrapped:
                beginning = buf.lstrip()
                if not beginning:
                    buf = ""
                    continue
                if beginning.startswith("["):
                    pos = buf.index("[") + 1
                    break
                if not beginning.startswith("{"):
                    raise ValueError("Expected a MindStudio JSON array or a Chrome traceEvents object")
                wrapped = True
            pos, tail = event_array_position(buf)
            if pos is not None:
                break
            buf = tail
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                item, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError as error:
                if not error.msg.startswith("Unterminated string") and error.pos + 8 < len(buf):
                    raise ValueError(f"Malformed JSON inside trace event: {error.msg}") from error
                chunk = f.read(1 << 20)
                if not chunk:
                    raise ValueError("Incomplete or invalid trace event") from error
                buf, pos = buf[pos:] + chunk, 0
                continue
            pos = end
            if isinstance(item, dict):
                yield item


def ns(value):
    whole, _, fraction = str(value).partition(".")
    if whole.isdigit() and (not fraction or fraction.isdigit()):
        return int(whole) * 1000 + int((fraction + "000")[:3])
    return int(Decimal(str(value)) * 1000)


def device_id(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def device_events(path, wanted, hardware, lanes=None, *, source=None):
    """Yield X or matched B/E hardware intervals. Ignore host launches and derived tracks."""
    stacks = defaultdict(list)
    for e in events(path) if source is None else source:
        phase = e.get("ph")
        if phase not in ("X", "B", "E", "M"):
            continue
        a = e.get("args") or {}
        pid = e.get("pid")
        if phase == "M":
            if e.get("name") == "process_name" and a.get("name") == "Ascend Hardware":
                hardware.add(pid)
            continue
        if phase == "E":
            stack = stacks.get((pid, e.get("tid")))
            if stack:
                begin = stack.pop()
                if begin is not None:
                    yield (*begin, ns(e["ts"]))
            continue
        kind = a.get("Task Type") or e.get("name")
        physical = a.get("Physic Stream Id")
        # On the kernel pass also accept explicit device-task candidates. Some
        # exports put process metadata after the timed events; load_kernels
        # confirms their PID after this pass when no physical stream was given.
        selected = kind in wanted and (physical is not None or pid in hardware or (lanes is None and "Task Type" in a))
        if selected:
            stream = device_id(physical if physical is not None else e.get("tid"))
            selected = stream not in BAD_ID
            if lanes is not None:
                selected = selected and kind in lanes.get((pid, stream), ())
        if phase == "B":
            stack = stacks[pid, e.get("tid")]
            if selected:
                stack.append((pid, stream, kind, e.get("name", ""), a, ns(e["ts"])))
            else:
                stack.append(None)
            continue
        if selected:
            start = ns(e["ts"])
            yield pid, stream, kind, e.get("name", ""), a, start, start + ns(e.get("dur", 0))


def base_operator(name):
    n = name.lower().replace("_", "")
    if "sfacopy" in n:
        return "copy_piece" if "piece" in n else "copy"
    if "dispatchgmmcombine" in n or "megamoe" in n:
        return "fused_moe"
    if "moedistributedispatch" in n:
        return "dispatch"
    if "moedistributecombine" in n:
        return "combine"
    if "groupedmatmul" in n or "groupedgemm" in n:
        return "expert_gemm"
    if "sparseflashattention" in n:
        return "sfa"
    if n.startswith("kvrmsnormropecache"):
        return "kv_norm"
    if n.startswith("addrmsnormbias"):
        return "input_add_norm"
    if n.startswith("rmsnorm"):
        return "rms_norm"
    if n.startswith(("transposebatchmatmul", "batchmatmultranspose")):
        return "v_up"
    if n.startswith("matmulv2") and "fp32" in n:
        return "fp32_matmul"
    if n.startswith("batchmatmulv2"):
        return "batch_matmul"
    if n.startswith("swiglu") and "quant" not in n:
        return "swiglu"
    if n.startswith("mulsadd"):
        return "muls_add"
    if "quantbatchmatmul" in n:
        return "quant_matmul"
    if "dynamicquant" in n:
        return "dynamic_quant"
    return "other_compute"


class Intervals:
    """Union of half-open nanosecond intervals with O(log n) intersection queries."""

    def __init__(self, pairs):
        self.starts, self.ends, self.prefix = [], [], [0]
        for start, end in sorted(pairs):
            if end <= start:
                continue
            if self.ends and start <= self.ends[-1]:
                self.ends[-1] = max(self.ends[-1], end)
            else:
                self.starts.append(start)
                self.ends.append(end)
        for a, b in zip(self.starts, self.ends):
            self.prefix.append(self.prefix[-1] + b - a)

    def before(self, t):
        i = bisect.bisect_right(self.ends, t)
        tail = max(0, t - self.starts[i]) if i < len(self.starts) else 0
        return self.prefix[i] + tail

    def overlap(self, start, end):
        return self.before(end) - self.before(start)

    def includes(self, t):
        i = bisect.bisect_right(self.starts, t) - 1
        return i >= 0 and t < self.ends[i]

    def intersect(self, other):
        return sum(other.overlap(a, b) for a, b in zip(self.starts, self.ends))

    def subtract(self, other):
        """Keep the pieces of this union that do not intersect the other union."""
        pieces = []
        for start, end in zip(self.starts, self.ends):
            i = bisect.bisect_right(other.ends, start)
            cursor = start
            while i < len(other.starts) and other.starts[i] < end:
                if cursor < other.starts[i]:
                    pieces.append((cursor, other.starts[i]))
                cursor = max(cursor, other.ends[i])
                if cursor >= end:
                    break
                i += 1
            if cursor < end:
                pieces.append((cursor, end))
        return Intervals(pieces)


def span(rows):
    return Intervals((r.start, r.end) for r in rows)


class Replay:
    def __init__(self, stream, model, rows, layer_ids, expected, side):
        self.stream, self.model = stream, model
        self.main = rows
        self.start, self.end = rows[0].start, max(r.end for r in rows)
        self.side = side
        self.controls = {}
        self.event_ids = {}
        self.dma_lanes = set()
        self.direct_probe = False
        self.sfas = [r for r in rows if r.op == "sfa"]
        self.sfa_times = [r.start for r in self.sfas]
        self.layer_ids = layer_ids
        self.expected = expected
        self.vups = [r for r in rows if r.op == "v_up"]
        self.complete = len(self.sfas) == expected and [layer_ids.get(r.task) for r in self.sfas] == list(
            range(expected)
        )
        self.parallel = False
        self.crossing_copy = False


def discover(streams, layers):
    """Find target SFA graphs. Captured instruction IDs repeat on each replay."""
    plans = defaultdict(lambda: defaultdict(set))
    for stream, rows in streams.items():
        for r in rows:
            if r.model not in BAD_ID and r.task not in BAD_ID:
                plans[stream, r.model][r.op].add(r.task)
    target = {key for key, roles in plans.items() if len(roles.get("sfa", ())) > 1}
    if not target:
        return []
    expected = layers
    copies = sorted((r for rows in streams.values() for r in rows if r.op in COPY), key=lambda r: r.start)
    copy_times = [r.start for r in copies]
    max_copy_ends = []
    for r in copies:
        max_copy_ends.append(max(max_copy_ends[-1], r.end) if max_copy_ends else r.end)
    first_task = {key: min(t for tasks in roles.values() for t in tasks) for key, roles in plans.items()}
    replays = []
    for stream in {key[0] for key in target}:
        rows = streams[stream]
        anchors = [
            (i, r.model)
            for i, r in enumerate(rows)
            if first_task.get((stream, r.model)) == r.task and r.model not in BAD_ID
        ]
        for number, (i, model) in enumerate(anchors):
            key = stream, model
            if key not in target:
                continue
            j = anchors[number + 1][0] if number + 1 < len(anchors) else len(rows)
            own = [r for r in rows[i:j] if r.model == model or r.model in BAD_ID]
            # Cut off unrelated work between graph launches after its last known model kernel.
            tail = next(pos for pos in range(len(own) - 1, -1, -1) if own[pos].model == model)
            own = own[: tail + 1]
            lo, hi = own[0].start, max(r.end for r in own)
            left = bisect.bisect_right(max_copy_ends, lo)
            right = bisect.bisect_left(copy_times, hi)
            sides = [r for r in copies[left:right] if r.stream != stream and r.end > lo]
            ids = {t: layer for layer, t in enumerate(sorted(plans[key].get("sfa", ())))}
            rep = Replay(stream, model, own, ids, expected, sides)
            rep.crossing_copy = any(r.start < lo or r.end > hi for r in sides)
            replays.append(rep)
    replays.sort(key=lambda rep: rep.start)
    # Physical lanes may run independent graphs concurrently. Without a model ID on
    # custom copy kernels, a shared interval is insufficient to assign one to a replay.
    active = []
    for rep in replays:
        active = [old for old in active if old.end > rep.start]
        if active:
            for old in active:
                old.parallel = True
            rep.parallel = True
        active.append(rep)
    return replays


def load_controls(path, by_device, source=None):
    # Coalesce polling samples by instruction inside a replay, never across replays.
    schedules = defaultdict(list)
    lanes = defaultdict(set)
    for pid, replays in by_device.items():
        for rep in replays:
            if rep.parallel or rep.crossing_copy or not rep.complete:
                continue
            for stream in {rep.stream} | {k.stream for k in rep.side} | rep.dma_lanes:
                schedules[pid, stream].append(rep)
                side_kinds = ("CAPTURE_RECORD", "EVENT_RECORD", "NOTIFY_RECORD", "MEM_WAIT_VALUE")
                kinds = CONTROLS if stream == rep.stream else side_kinds
                lanes[pid, stream].update(kinds)
    starts = {key: [rep.start for rep in val] for key, val in schedules.items()}
    if not schedules:
        return
    for pid, stream, kind, _, a, begin, end in device_events(path, CONTROLS, set(by_device), lanes, source=source):
        key = pid, stream
        if key not in starts:
            continue
        idx = bisect.bisect_right(starts[key], begin) - 1
        if idx < 0:
            continue
        rep = schedules[key][idx]
        code = CONTROLS[kind]
        if begin >= rep.end or (stream != rep.stream and code not in {"record", "give", "check"}):
            continue
        task_id = device_id(a.get("Task Id"))
        if task_id in BAD_ID or end < begin:
            continue
        address = stream, task_id, code
        if code in {"record", "wait"}:
            # connection_id links a launch to hardware and can cover many event IDs.
            for field in ("Event Id", "Event ID", "event_id", "event id"):
                eid = a.get(field)
                if eid is not None and device_id(eid) not in BAD_ID:
                    val = str(eid)
                    if rep.event_ids.setdefault(address, val) != val:
                        rep.event_ids[address] = None
                    break
        previous = rep.controls.get(address)
        if previous is None:
            rep.controls[address] = (begin, end)
        else:
            rep.controls[address] = (min(previous[0], begin), max(previous[1], end))


def layer_scoped_drains(rep):
    """Match write(limit), wait(done), write(0) on the root of a value-gated copy FIFO."""
    if any(t.op == "scatter" for t in rep.side):
        # Host DMA uses a readiness word on the scatter lane, not the AIV window gate.
        return {}
    fifo = {p.stream for p in rep.side}
    controls = rep.controls
    if not any(s in fifo and k == "check" for s, _, k in controls):
        return {}
    if any((p.stream, p.task + 1, "give") in controls for p in rep.side):
        return {}  # Legacy per-piece Notify handshake.
    return {
        tid: when
        for (s, tid, k), when in controls.items()
        if s == rep.stream and k == "wait" and (s, tid - 1, "write") in controls and (s, tid + 1, "write") in controls
    }


def joins(rep):
    """Locate only copy-consumer waits, using the emitted GLM or test graph instructions."""
    main = rep.stream
    controls = rep.controls
    drains = layer_scoped_drains(rep)
    result = []
    low = 0
    wait_tasks = sorted(t for (s, t, code) in controls if s == main and code == "wait")
    gated = not any(t.op == "scatter" for t in rep.side) and any(
        s != main and code == "give" for s, _, code in controls
    )
    for layer, sfa in enumerate(rep.sfas):
        before = []
        while low < len(rep.main) and rep.main[low].start < sfa.start:
            before.append(rep.main[low])
            low += 1
        low += 1
        if layer == 0:
            continue
        kv = [i for i, r in enumerate(before) if r.op == "kv_norm"]
        if len(kv) != 1:
            return None, "KV_RoPE_anchor_missing"
        norm = next((r for r in reversed(before[: kv[0]]) if r.op == "input_add_norm"), None)
        if norm is None:
            return None, "input_norm_anchor_missing"
        if any(r.op in COPY and r.start >= norm.end for r in before):
            continue  # This layer loads its KV directly on the main stream.
        # DCP query-first issues the query gather after Q RoPE, then joins
        # retrieval before exec_kv. The gather's own wait is after exec_kv.
        # Use this order only when both DCP and the reordered Q are visible.
        kv_op = before[kv[0]]
        first_projection = next(
            (
                t
                for t in before
                if norm.end <= t.start < kv_op.start and t.op in {"dynamic_quant", "quant_matmul", "batch_matmul"}
            ),
            None,
        )
        left, right = norm, first_projection
        if "dcp" in getattr(sfa, "name", "").lower():
            rope = next(
                (
                    r
                    for r in reversed(before[: kv[0]])
                    if r.task > norm.task and "interleaverope" in getattr(r, "name", "").lower().replace("_", "")
                ),
                None,
            )
            if rope is not None:
                left, right = rope, kv_op
        if right is not None:
            # The ordinary serving graph can insert MEMCPY_ASYNC between the input norm
            # and the KV wait. Q-first joins after Q RoPE instead. Match the whole interval
            # bounded by these production kernels, independent of intervening task IDs.
            ids = wait_tasks[bisect.bisect_right(wait_tasks, left.task) : bisect.bisect_left(wait_tasks, right.task)]
            candidates = [
                tid
                for tid in ids
                if controls[main, tid, "wait"][0] >= left.end - SKEW_NS
                and controls[main, tid, "wait"][1] <= right.start + SKEW_NS
            ]
            if len(candidates) > 1:
                if drains:
                    candidates = [tid for tid in candidates if tid in drains]
                elif gated:
                    candidates = [
                        tid
                        for tid in candidates
                        if (main, tid - 1, "give") in controls and (main, tid - 2, "write") in controls
                    ]
            if len(candidates) == 1:
                result.append((layer, controls[main, candidates[0], "wait"]))
                continue
            if ids:
                return None, f"ambiguous_KV_join_L{layer}: {left.name}->{right.name}, wait_tasks={ids[:8]}"
            if left is not norm and rep.side:
                return None, f"missing_Q_first_join_L{layer}: {left.name}->{right.name}"
            continue
        t = norm.task
        # A small input AddRmsNorm has its own grant, which closes before
        # opening the independent FIFO drain for this consumer.
        if (main, t + 1, "write") in controls and (main, t + 2, "take") in controls:
            t += 2
        wait = None
        if (main, t + 1, "write") in controls and (main, t + 2, "give") in controls:
            wait = controls.get((main, t + 3, "wait"))
        elif (main, t + 1, "record") in controls:
            wait = controls.get((main, t + 2, "wait"))
        else:
            wait = controls.get((main, t + 1, "wait"))
        if wait:
            if wait[0] < norm.end - SKEW_NS or wait[1] > sfa.start + SKEW_NS:
                return None, "wait_outside_consumer_precompute"
            result.append((layer, wait))
    return result, None


def pair_copies(rep):
    found, issue = joins(rep)
    if issue:
        return [], issue
    if not rep.side and not found:
        return [], None
    if len({r.stream for r in rep.side}) != 1:
        return [], "missing_or_ambiguous_side_FIFO"
    # A gated piece returns its Notify before the done event. Only the last
    # piece of this consumer emits a completion record on the side FIFO.
    trains, batch = [], []
    fifo = rep.side[0].stream
    record_tasks = sorted(t for s, t, k in rep.controls if s == fifo and k == "record")
    for pos, piece in enumerate(rep.side):
        batch.append(piece)
        s, tid = piece.stream, piece.task
        delta = 2 if piece.op != "scatter" and (s, tid + 1, "give") in rep.controls else 1
        record = rep.controls.get((s, tid + delta, "record"))
        if record is None:
            # Some exports include an intervening hardware instruction, so
            # the layer completion record need not be copy_task + 1 or + 2.
            left = bisect.bisect_right(record_tasks, tid + delta - 1)
            right = (
                bisect.bisect_left(record_tasks, rep.side[pos + 1].task)
                if pos + 1 < len(rep.side)
                else len(record_tasks)
            )
            if right == left + 1:
                record = rep.controls[s, record_tasks[left], "record"]
            elif right > left + 1:
                return [], f"ambiguous_side_completion_after_task_{tid}: {record_tasks[left:right][:8]}"
        if record:
            if record[0] + SKEW_NS < piece.end:
                return [], "done_record_precedes_copy"
            if delta == 2:
                give = rep.controls[s, tid + 1, "give"]
                if give[0] < piece.end - SKEW_NS or give[1] > record[0] + SKEW_NS:
                    return [], "gate_return_and_done_out_of_order"
            trains.append((batch, record))
            batch = []
    if batch or len(trains) != len(found):
        return [], (
            f"side_completions_and_consumer_waits_disagree: pieces={len(rep.side)}, "
            f"records={len(record_tasks)}, trains={len(trains)}, consumers={len(found)}, "
            f"trailing_pieces={len(batch)}"
        )
    pairs = []
    for (layer, wait), (pieces, done) in zip(found, trains):
        last = pieces[-1].end
        if done[1] > wait[1] + SKEW_NS or last > wait[1] + SKEW_NS:
            return [], "consumer_wait_ends_before_its_copy"
        pending = max(0, min(last, wait[1]) - wait[0])
        pairs.append((layer, wait, pieces, pending))
    return pairs, None


def fraction(values, p):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    a, b = math.floor(pos), math.ceil(pos)
    return ordered[a] + (ordered[b] - ordered[a]) * (pos - a)


def summary(values):
    data = [v for v in values if v is not None]
    return {
        "n": len(data),
        "mean": statistics.mean(data) if data else None,
        "p50": fraction(data, 0.5),
        "p95": fraction(data, 0.95),
        "max": max(data, default=None),
    }


class Task(NamedTuple):
    start: int
    end: int
    stream: int
    model: int
    task: int
    op: str
    name: str
    shape: str = ""
    size: int = -1
    direction: str = ""
    connection: int = -1


@lru_cache(maxsize=8192)
def classify(name):
    word = name.lower().replace("_", "")
    if "dsaresidentshardedunionring" in word:
        return "ring_union"
    if "dsaringfinishmisses" in word:
        return "ring_finish"
    if "dsaringplan" in word:
        return "ring_offset_op" if "offset" in word else "ring_plan"
    if "kernel" in word:
        if "dsaresidentshardedunion" in word:
            return "resident_union"
        if "dsaresidentsortedfinalize" in word:
            return "resident_finalize"
        if "dsaresidentsortedmembershipupdate" in word or "dsaresidentsortedupdate" in word:
            return "resident_update"
    if "dsaresident" in word and ("plan" in word or "union" in word):
        return "resident_plan"
    if "sfadmascatter" in word:
        return "scatter"
    if "publishsliceplan" in word:
        return "copy_plan"
    if "dummy" in word and "sfacopy" in word:
        return "dummy"
    return base_operator(name)


@lru_cache(maxsize=4096)
def collective(name):
    word = name.lower().replace("_", "").replace("-", "")
    return next((k for k in ("allreduce", "allgather", "alltoall", "reducescatter", "broadcast") if k in word), "")


def copy_dir(name, args):
    word = re.sub(
        r"[^a-z0-9]",
        "",
        " ".join(
            str(v)
            for v in (
                name,
                args.get("Memcpy Kind", ""),
                args.get("Direction", ""),
                args.get("Copy Kind", ""),
                args.get("copy_kind", ""),
            )
        ).lower(),
    )
    for direction, markers in (
        ("H2D", ("hosttodevice", "htod", "h2d")),
        ("D2H", ("devicetohost", "dtoh", "d2h")),
        ("D2D", ("devicetodevice", "dtod", "d2d")),
    ):
        if any(s in word for s in markers):
            return direction
    return ""


def input_shape(args):
    for key in ("Input Shapes", "Input Dims", "Input Shape", "input_shapes"):
        value = args.get(key)
        if value and value not in ("N/A", "[]", "None"):
            return sys.intern(value.strip() if isinstance(value, str) else json.dumps(value, separators=(",", ":")))
    return ""


@lru_cache(maxsize=8192)
def first_operand(shape):
    """Q or QKV activation only. The capacity of a separate KV-cache operand can change."""
    if not shape:
        return None
    try:
        decoded = json.loads(shape)
    except ValueError:
        decoded = None
    if isinstance(decoded, list) and decoded:
        dims = decoded[0] if isinstance(decoded[0], (list, str)) else decoded
        if isinstance(dims, list) and all(str(d).strip().isdigit() for d in dims):
            return "x".join(str(d).strip() for d in dims)
        if isinstance(dims, str):
            shape = dims
    first = re.split(r"[;|]|\]\s*,\s*\[|\)\s*,\s*\(", shape, maxsplit=1)[0].strip(" \"'[]()")
    return "x".join(re.findall(r"\d+", first)) if re.fullmatch(r"[\d, xX]+", first) else None


def sidecar_shapes(path):
    """Use only CSVs from this worker. Reject conflicting values for a captured instruction."""
    shape_file = path.parent / "kernel_details.csv"
    worker = next((p for p in path.parents if p.name.endswith("_ascend_pt")), None)
    files = [shape_file] if shape_file.is_file() else []
    if not files and worker:
        files = sorted(worker.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    shapes = {}
    for file in files:
        with file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                shape = input_shape(row)
                if not shape:
                    continue
                key = tuple(device_id(row.get(k, row.get(k.title()))) for k in ("Model ID", "Stream ID", "Task ID"))
                if any(x in BAD_ID for x in key):
                    continue
                previous = shapes.setdefault(key, shape)
                if previous != shape:
                    shapes[key] = ""
    return shapes


HOST_TARGET = "sfa_full_graph::target_replay"
HOST_SCOPES = {HOST_TARGET, "forward", "sample_token"}


class WorkerSync(NamedTuple):
    id_submit: int
    sync_return: int
    kv_submit: int
    publish_call: int
    next_layers: tuple
    stream: int | None


class RingWorkerCalls:
    """Find the ID copy, blocking sync, A copy and A publication on one host thread."""

    names = {
        "aclrtmemcpyasync": "copy",
        "aclrtmemcpybatchasync": "copy",
        "aclrtsynchronizestream": "sync",
        "aclrtvaluewrite": "write",
    }

    def __init__(self):
        self.calls = defaultdict(set)
        self.open_calls = {}
        self.windows = []
        self.starts = []

    def observe(self, event, name, args):
        phase = event.get("ph")
        if phase not in ("X", "B", "E") or "Task Type" in args:
            return
        kind = self.names.get(name.lower())
        lane = (event.get("pid"), event.get("tid"))
        stream = device_id(args.get("Physic Stream Id")) if kind else -1
        if phase == "X":
            if kind and "dur" in event:
                start = ns(event["ts"])
                self.calls[lane].add((start, start + ns(event["dur"]), kind, stream))
        elif phase == "B":
            if kind or lane in self.open_calls:
                self.open_calls.setdefault(lane, []).append((ns(event["ts"]), kind, stream))
        elif lane in self.open_calls:
            stack = self.open_calls[lane]
            start, kind, stream = stack.pop()
            if kind:
                self.calls[lane].add((start, ns(event["ts"]), kind, stream))
            if not stack:
                del self.open_calls[lane]

    def index(self):
        for calls in self.calls.values():
            outer = []
            for call in sorted(calls, key=lambda c: (c[0], -c[1], c[3] in BAD_ID)):
                if not outer or call[0] >= outer[-1][1]:
                    outer.append(call)
            for i, (_, end, kind, _) in enumerate(outer):
                if kind != "sync" or i == 0 or i + 1 == len(outer):
                    continue
                first = i
                while first > 0 and outer[first - 1][2] == "copy":
                    first -= 1
                layer_calls, pos = [], i + 1
                while pos < len(outer) and outer[pos][2] == "copy":
                    submit = pos
                    while pos < len(outer) and outer[pos][2] == "copy":
                        pos += 1
                    if pos == len(outer) or outer[pos][2] != "write":
                        break
                    layer_calls.append((outer[submit][0], outer[pos][0]))
                    pos += 1
                if first < i and layer_calls:
                    streams = {c[3] for c in outer[first : i + 2] if c[3] not in BAD_ID}
                    if len(streams) <= 1:
                        self.windows.append(
                            WorkerSync(
                                outer[first][0], end, *layer_calls[0], tuple(layer_calls[1:]), next(iter(streams), None)
                            )
                        )
        self.windows.sort(key=lambda w: w.id_submit)
        self.starts = [w.id_submit for w in self.windows]
        self.calls.clear()
        self.open_calls.clear()

    def inside(self, metadata_end, a_ready):
        lo = bisect.bisect_left(self.starts, metadata_end - SKEW_NS)
        hi = bisect.bisect_right(self.starts, a_ready + SKEW_NS)
        return [w for w in self.windows[lo:hi] if w.publish_call <= a_ready + SKEW_NS]


def host_replay_counts(spans):
    forwards = defaultdict(list)
    for pid, tid, begin, end in spans["forward"]:
        forwards[pid, tid].append((begin, end))
    for lane in forwards.values():
        lane.sort()
    tagged = 0
    for pid, tid, begin, end in spans[HOST_TARGET]:
        lane = forwards.get((pid, tid), ())
        # These worker forward() calls execute serially on the host thread.
        pos = bisect.bisect_right(lane, (begin, math.inf)) - 1
        if pos >= 0 and end <= lane[pos][1]:
            tagged += 1
    scoped = bool(spans[HOST_TARGET] and spans["forward"])
    return {
        "target_launches": len(spans[HOST_TARGET]) or None,
        "forward_scopes": len(spans["forward"]) or None,
        "sampling_scopes": len(spans["sample_token"]) or None,
        "target_inside_forward": tagged if scoped else None,
        "target_outside_labeled_forward": len(spans[HOST_TARGET]) - tagged if scoped else None,
    }


def read_hardware(path, host_spans=None, *, between=False, worker_calls=None, host_cpu=None, observe_event=None):
    annotations = {}
    shapes = sidecar_shapes(path)

    def annotated_events():
        for event in events(path):
            args = event.get("args") or {}
            name = event.get("name", "")
            if observe_event is not None:
                observe_event(event, name, args)
            if host_cpu is not None and "Task Type" not in args:
                host_cpu.observe(event, name, args)
            if worker_calls is not None:
                worker_calls.observe(event, name, args)
            if host_spans is not None and event.get("ph") == "X" and "Task Type" not in args and "dur" in event:
                scope = name if name in HOST_SCOPES else None
                if between and scope is None and name.lower().startswith("aclrtsynchronize"):
                    scope = "aclrt_sync"
                if scope is not None:
                    lo = ns(event["ts"])
                    host_spans[scope].add((event.get("pid"), event.get("tid"), lo, lo + ns(event["dur"])))
            if event.get("ph") == "X" and "stream id" in args and "kernel" in name.lower():
                family = collective(name)
                if family:
                    begin = ns(event["ts"])
                    key = (
                        device_id(args["stream id"]),
                        device_id(args.get("task id")),
                        begin,
                        begin + ns(event.get("dur", 0)),
                    )
                    value = (family, device_id(args.get("size(Byte)")))
                    if annotations.setdefault(key, value) != value:
                        annotations[key] = None
            yield event

    tasks, hardware, physical = defaultdict(list), set(), set()
    wanted = CORE | DMA | {"MEM_WRITE_VALUE", "COMMUNICATION"}
    for pid, stream, kind, name, args, lo, hi in device_events(path, wanted, hardware, source=annotated_events()):
        if "Physic Stream Id" in args:
            physical.add(pid)
        if hi < lo or (hi == lo and kind != "MEM_WRITE_VALUE"):
            continue
        model = device_id(args.get("Model Id"))
        task = device_id(args.get("Task Id"))
        shape, size, direction = "", -1, ""
        if kind in CORE:
            op = classify(name)
            shape = input_shape(args) or shapes.get((model, stream, task), "")
        elif kind in DMA:
            op = "dma"
            direction = copy_dir(name, args)
            for key in ("size(Byte)", "Size(Bytes)", "Bytes", "bytes", "Copy Size", "copy_size"):
                size = device_id(args.get(key))
                if size >= 0:
                    break
        elif kind == "MEM_WRITE_VALUE":
            op = "write"
        else:
            op, size = "hccl", device_id(args.get("size(Byte)"))
        connection = dma_connection(args) if host_cpu is not None and op in ("dma", "write") else -1
        tasks[pid].append(Task(lo, hi, stream, model, task, op, sys.intern(name), shape, size, direction, connection))
    devices = {}
    for pid in tasks.keys() & (hardware | physical):
        core, comm, transfers = defaultdict(list), [], defaultdict(list)
        for t in tasks[pid]:
            if t.op == "hccl":
                name, size = annotations.get((t.stream, t.task, t.start, t.end)) or (
                    collective(t.name) or "hccl",
                    t.size,
                )
                comm.append(t._replace(op=name, size=size))
            elif t.op in {"dma", "write"}:
                transfers[t.stream].append(t)
            else:
                core[t.stream].append(t)
        for track in core.values():
            track.sort(key=lambda t: (t.start, t.task))
        devices[pid] = core, TimeIndex(comm), {s: TimeIndex(rows) for s, rows in transfers.items()}
    return devices


class TimeIndex:
    def __init__(self, rows):
        self.rows = sorted(rows)
        self.starts = [t.start for t in self.rows]

    def inside(self, start, end):
        left, right = bisect.bisect_left(self.starts, start), bisect.bisect_right(self.starts, end)
        return [t for t in self.rows[left:right] if t.end <= end]


def dma_packets(track, scatters, metadata_end):
    """One H2D burst then a ready-word write per consumer. An empty layer emits two writes."""
    packets, burst = [], []
    empty_mark = False
    for t in track:
        if t.op == "dma":
            if empty_mark or t.direction not in ("", "H2D"):
                return None
            burst.append(t)
        elif burst or empty_mark:
            i = len(packets)
            if (
                i >= len(scatters)
                or t.end > scatters[i].start + SKEW_NS
                or (burst and (burst[0].start < metadata_end - SKEW_NS or burst[-1].end > t.start + SKEW_NS))
            ):
                return None
            packets.append((burst, t))
            burst, empty_mark = [], False
        else:
            empty_mark = True
    return packets if len(packets) == len(scatters) and not burst and not empty_mark else None


def dma_stages(rep, tracks, native_by_scatter=None):
    """The captured scatter stream downloads metadata. Each CPU submission arena has a separate DMA stream."""
    scatters = [t for t in rep.side if t.op == "scatter"]
    if not scatters:
        return [], [], [], {}, "no_scatter"
    lanes = {s.stream for s in scatters}
    if len(lanes) != 1 or next(iter(lanes)) not in tracks:
        return [], [], [], {}, "scatter_stream_metadata_missing"
    side = scatters[0].stream
    groups, begin = [], rep.start
    for scatter in scatters:
        between = tracks[side].inside(begin, scatter.start)
        downloads = [t for t in between if t.op == "dma"]
        if downloads:
            reset = any(t.op == "write" and t.end <= downloads[0].start + SKEW_NS for t in between)
            if any(t.direction not in ("", "D2H") for t in downloads) or not (
                reset or all(t.direction == "D2H" for t in downloads)
            ):
                return [], [], [], {}, "metadata_reset_or_direction_mismatch"
            groups.append((downloads, []))
        if not groups:
            return [], [], [], {}, "metadata_download_missing"
        groups[-1][1].append(scatter)
        begin = scatter.end
    h2d, gaps, packet_map = [], [], {}
    d2h = [t for downloads, _ in groups for t in downloads]
    candidates = []
    proven_lanes = set()
    for downloads, kernels in groups:
        early, late = downloads[-1].end, kernels[-1].start
        # Inside a captured graph all these scatter instructions consume the same
        # HostDmaJob. A non-empty packet in another replay identifies its persistent
        # arena stream. An all-hit replay still has to emit BOTH writes for each layer.
        known = set()
        if native_by_scatter:
            for k in kernels:
                known.update(native_by_scatter.get((rep.model, rep.stream, k.stream, k.task), ()))
        matches = []
        for lane, track in tracks.items():
            if lane in (rep.stream, side):
                continue
            if len(known) == 1 and lane not in known:
                continue
            packets = dma_packets(track.inside(early - SKEW_NS, late + SKEW_NS), kernels, early)
            if packets is not None:
                matches.append((lane, packets))
        if len(matches) == 1:
            lane, assembled = matches[0]
            if any(burst for burst, _ in assembled) or known == {lane}:
                proven_lanes.add(lane)
            candidates.append((early, kernels, lane, assembled))
    for early, kernels, lane, assembled in candidates:
        if lane in proven_lanes:
            for scatter, (burst, _) in zip(kernels, assembled):
                packet_map[scatter] = burst
                h2d.extend(burst)
            first_burst = assembled[0][0]
            if first_burst:
                gaps.append(max(0, first_burst[0].start - early))
    status = "verified" if len(packet_map) == len(scatters) else f"verified_{len(packet_map)}_of_{len(scatters)}"
    return d2h, h2d, gaps, packet_map, status


def layer_layout(rep):
    """Input norm before the layer's own KV prolog separates it from the previous layer's MLP."""
    begins, qkv_shapes, routed = [], [], []
    cursor = 0
    for layer, sfa in enumerate(rep.sfas):
        block = []
        while cursor < len(rep.main) and rep.main[cursor].start < sfa.start:
            block.append(rep.main[cursor])
            cursor += 1
        cursor += 1
        kv = next((i for i, t in enumerate(block) if t.op == "kv_norm"), len(block))
        norms = [i for i, t in enumerate(block[:kv]) if t.op == ("input_add_norm" if layer else "rms_norm")]
        if not norms:
            return [], [], []
        norm = norms[-1] if layer else norms[0]
        begins.append(block[norm].start)
        qkv = next((t for t in block[norm:] if t.op == "quant_matmul"), None)
        if qkv and first_operand(qkv.shape):
            qkv_shapes.append(first_operand(qkv.shape))
    for t in rep.main:
        if t.op in {"dispatch", "fused_moe"}:
            routed.append(bisect.bisect_right(begins, t.start) - 1)
    return begins, qkv_shapes, sorted(set(routed))


def stable_anchor(items, n):
    return items[0] if len(items) * 2 >= n and len(set(items)) == 1 else None


def group_role(layer, inline_layers):
    i = bisect.bisect_right(inline_layers, layer) - 1
    distance = layer - inline_layers[i] if i >= 0 else -1
    return {0: "inline", 1: "A", 2: "B", 3: "C"}.get(distance, "unmapped")


def inline_layer_ids(rep):
    return sorted(
        {bisect.bisect_left(rep.sfa_times, t.start) for t in rep.main if t.op in COPY and t.start <= rep.sfa_times[-1]}
    )


class RingTransfers:
    def __init__(self, consumers, status):
        self.consumers = consumers
        self.status = status
        self.metadata = []
        self.records = {}
        self.packets = {}
        self.published = {}
        self.worker_groups = []
        self.host_submissions = {}
        self.metadata_end = {}
        self.lanes_by_first_layer = {}
        self.to_first = []
        self.group_count = 0
        self.id_batches = {}
        self.worker_tasks = []
        self.worker_ids = []
        self.worker_ids_resolved = 0
        self.id_protocols = set()
        self.submit_to_id_ready = []
        self.header_to_id_ready = []
        self.plan_to_a_ready = []
        self.example = None


def feeder_id_payload(downloads, layers, marker):
    """Separate full IDs from the header and layer handles only at a verified boundary."""
    if marker is not None:
        return "full", [t for t in downloads if t.task < marker]
    if any(t.size <= 0 for t in downloads):
        return None, None
    ends = {0: 0}
    total = 0
    for i, t in enumerate(downloads, 1):
        total += t.size
        ends[total] = i
    # The CPU-resident source table leaves only full IDs and the 16-word
    # header. Earlier captures also downloaded one handle per lane/layer.
    matches = []
    for handles in (layers, 0):
        widths = (0, 2048, 4096) if handles else (2048, 4096)
        for width in widths:
            lanes, remainder = divmod(total, width * 4 + 64 + handles * 8)
            ids = lanes * width * 4
            if (
                lanes
                and not remainder
                and ids in ends
                and all(ids + lanes * (64 + layer * 8) in ends for layer in range(handles + 1))
            ):
                protocol = "full" if width else "prefix"
                matches.append((protocol if handles else "full_cpu_sources", downloads[: ends[ids]]))
    return matches[0] if len(matches) == 1 else (None, None)


def ring_feeder(rep, rows, lane, layer_groups):
    """Match reset, metadata downloads, then one ready-word wait and done record per layer."""
    checks = sorted((tid, times) for (s, tid, kind), times in rep.controls.items() if s == lane and kind == "check")
    if len(checks) != sum(map(len, layer_groups)):
        return None
    records = sorted(tid for s, tid, kind in rep.controls if s == lane and kind == "record")
    # These are captured instructions on one FIFO. Task IDs also distinguish
    # zero-duration instructions sharing the same device timestamp.
    ordered = sorted(rows, key=lambda t: t.task)
    tids = [t.task for t in ordered]
    if not tids or tids[0] in BAD_ID or len(set(tids)) != len(tids):
        return None
    groups = []
    i, previous = 0, -1
    for layers in layer_groups:
        downloads, acks = [], []
        id_marker = None
        for pos, layer in enumerate(layers):
            tid, (lo, hi) = checks[i]
            block = ordered[bisect.bisect_right(tids, previous) : bisect.bisect_left(tids, tid)]
            if pos == 0:
                downloads = [t for t in block if t.op == "dma"]
                if not downloads or any(t.direction not in ("", "D2H") for t in downloads):
                    return None
                if not any(t.op == "write" and t.task < downloads[0].task for t in block):
                    return None
                markers = [t.task for t in block if t.op == "write" and downloads[0].task < t.task < downloads[-1].task]
                if len(markers) == 1:
                    id_marker = markers[0]
                if max(t.end for t in downloads) > lo + SKEW_NS:
                    return None
            elif block:
                return None
            limit = checks[i + 1][0] if i + 1 < len(checks) else math.inf
            choices = records[bisect.bisect_right(records, tid) : bisect.bisect_left(records, limit)]
            if not choices or (len(choices) != 1 and choices[0] != tid + 1):
                return None
            address = lane, choices[0], "record"
            if rep.controls[address][0] + SKEW_NS < hi:
                return None
            acks.append((layer, hi, address))
            previous = choices[0]
            i += 1
        groups.append((downloads, acks, *feeder_id_payload(downloads, len(layers), id_marker)))
    return groups


def ring_packets(rows, acks, metadata_end, *, known_worker=False):
    """Identify layer publications independently of the mixed ID/KV burst before A."""
    packets, burst = [], []
    for task in rows:
        if task.op == "dma":
            if (
                task.direction not in ("", "H2D", "D2H")
                or (packets and task.direction == "D2H")
                or task.start + SKEW_NS < metadata_end
            ):
                return None
            burst.append(task)
        elif task.op == "write":
            if (
                len(packets) >= len(acks)
                or task.end > acks[len(packets)][1] + SKEW_NS
                or (burst and burst[-1].end > task.start + SKEW_NS)
            ):
                return None
            packets.append((burst, task))
            burst = []
    if known_worker and len(packets) == 1 and not packets[0][0] and not burst:
        # A single final ready value releases all GE waits in an empty group.
        return packets * len(acks)
    return packets if len(packets) == len(acks) and not burst else None


def split_worker_ids(packets, windows, feeder_mode, known_id_mode):
    """The first burst can be ID D2H followed by A KV H2D. B/C contain KV only."""
    first = packets[0][0]
    if not first:
        return (0, None) if all(not burst for burst, _ in packets) else (None, None)
    lo = max((i + 1 for i, t in enumerate(first) if t.direction == "D2H"), default=0)
    hi = min((i for i, t in enumerate(first) if t.direction == "H2D"), default=len(first) - 1)
    cuts = set(range(lo, hi + 1))
    if feeder_mode == "full":
        cuts &= {0}
    elif feeder_mode == "prefix":
        cuts.discard(0)

    # The same rows and plane widths go to every layer. Hardware may split
    # them differently. Compare byte totals, never task counts or durations.
    if len(packets) > 1 and all(burst and all(t.size > 0 for t in burst) for burst, _ in packets):
        payloads = {sum(t.size for t in burst) for burst, _ in packets[1:]}
        remaining = sum(t.size for t in first)
        by_size = set()
        for i, task in enumerate(first):
            if len(payloads) == 1 and remaining in payloads:
                by_size.add(i)
            remaining -= task.size
        cuts &= by_size

    # A worker waits for the ID copy to complete before submitting A. A sync
    # on an unrelated host thread does not establish this boundary.
    prefix_end = []
    for t in first:
        prefix_end.append(max(prefix_end[-1], t.end) if prefix_end else t.end)
    windows = [
        w
        for w in windows
        if w.stream in (None, first[0].stream)
        and len(w.next_layers) >= len(packets) - 1
        and all(
            burst and submit <= burst[0].start + SKEW_NS and publish <= mark.end + SKEW_NS
            for (burst, mark), (submit, publish) in zip(packets[1:], w.next_layers)
        )
    ]
    matches = [
        (cut, w)
        for w in windows
        for cut in cuts
        if cut > 0
        and w.id_submit <= first[0].start + SKEW_NS
        and prefix_end[cut - 1] <= w.sync_return + SKEW_NS
        and first[cut].start + SKEW_NS >= w.kv_submit
    ]
    if matches:
        cuts &= {cut for cut, _ in matches}
    elif feeder_mode is None and known_id_mode == "prefix":
        cuts.discard(0)
    elif feeder_mode is None and known_id_mode == "full" and lo == 0 and 0 in cuts:
        cuts = {0}
    if len(cuts) != 1:
        return None, None
    return cuts.pop(), (matches[0][1] if len(matches) == 1 else None)


def ring_stages(rep, tracks, known, worker_calls=None, known_id_mode=None, *, host_groups=False):
    inline = inline_layer_ids(rep)
    groups = [list(range(i + 1, end)) for i, end in zip(inline, [*inline[1:], rep.expected]) if end > i + 1]
    planners = {bisect.bisect_left(rep.sfa_times, t.start): t for t in rep.main if t.op in RING_END_KERNELS}
    marked = bool(planners) or any(t.op == "ring_union" for t in rep.main)
    rings = RingTransfers(sum(map(len, groups)), "ring_plan_only")
    if not groups or inline[0] != 0:
        return rings if marked else None
    feeders = []
    for lane in rep.dma_lanes:
        match = ring_feeder(rep, tracks[lane].inside(rep.start, rep.end), lane, groups)
        if match:
            feeders.append((lane, match))
    if len(feeders) != 1:
        rings.status = f"ring_feeder_candidates={len(feeders)}"
        return rings if marked else None
    side, jobs = feeders[0]
    if not marked:
        # This feeder publishes A/B/C independently. The reused finalize publishes miss IDs
        # before membership update, so the finalize end is the DMA-ready anchor.
        planners = {bisect.bisect_left(rep.sfa_times, t.start): t for t in rep.main if t.op == "resident_finalize"}
    rings.group_count = len(jobs)
    for downloads, acks, protocol, full_ids in jobs:
        cpu_sources = protocol == "full_cpu_sources"
        feeder_mode = "full" if cpu_sources else protocol
        rings.metadata.extend(downloads)
        rings.records.update((layer, addr) for layer, _, addr in acks)
        early = max(t.end for t in downloads)
        late = acks[-1][1]
        first = acks[0][0]
        planner = planners.get(first - 1)
        if feeder_mode:
            rings.id_protocols.add(feeder_mode)
        if feeder_mode == "full":
            rings.id_batches[first] = full_ids
        established = known.get((rep.stream, rep.model, first), set())
        candidates = []
        for lane, track in tracks.items():
            if lane in (side, rep.stream) or (len(established) == 1 and lane not in established):
                continue
            packets = ring_packets(
                track.inside(early - SKEW_NS, late + SKEW_NS),
                acks,
                early,
                known_worker=cpu_sources and established == {lane},
            )
            if packets is not None:
                candidates.append((lane, packets))
        if len(candidates) != 1:
            continue
        lane, packets = candidates[0]
        nonempty = [burst for burst, _ in packets if burst]
        if nonempty:
            rings.lanes_by_first_layer[first] = lane
        elif established != {lane}:
            continue  # An unidentified stream of writes is insufficient to establish an all-hit replay.
        rings.worker_tasks.extend(t for burst, _ in packets for t in burst)
        a_burst, a_mark = packets[0]
        if planner and planner.end <= a_mark.end:
            rings.plan_to_a_ready.append(a_mark.end - planner.end)
        windows = worker_calls.inside(early, a_mark.end) if worker_calls is not None else ()
        cut, sync = split_worker_ids(packets, windows, feeder_mode, known_id_mode)
        if cut is not None:
            rings.worker_ids_resolved += 1
            ids = a_burst[:cut]
            rings.worker_ids.extend(ids)
            if a_burst:
                rings.id_protocols.add("prefix" if cut else "full")
            if cut or (not a_burst and (feeder_mode or known_id_mode) == "prefix"):
                rings.id_batches[first] = ids
            if a_burst:
                rings.to_first.append(max(0, a_burst[cut].start - early))
        if sync is not None:
            rings.submit_to_id_ready.append(sync.sync_return - sync.id_submit)
            rings.header_to_id_ready.append(max(0, sync.sync_return - early))
        if host_groups:
            # Older workers could submit both ID D2H and A KV H2D with the
            # batch API. Inspect both endpoints before using this host anchor.
            probe = a_burst if cut is None and all(t.direction in ("", "H2D") for t in a_burst) else ()
            rings.worker_groups.append((tuple(layer for layer, _, _ in acks), probe))
        if rings.example is None or (a_burst and rings.example["first_kv_task"] is None):
            id_tasks = rings.id_batches.get(first)
            first_id = id_tasks[0] if id_tasks else None
            if first_id is None and cut == 0 and (a_burst or (feeder_mode or known_id_mode) == "full"):
                first_id = downloads[0]
            rings.example = dict(
                layer=first,
                graph_stream=side,
                first_metadata_task=downloads[0].task,
                worker_stream=lane,
                id_stream=first_id.stream if first_id else None,
                first_id_task=first_id.task if first_id else None,
                first_kv_task=a_burst[cut].task if cut is not None and a_burst else None,
            )
        for (layer, _, _), (burst, mark) in zip(acks, packets):
            rings.published[layer] = mark
            rings.metadata_end[layer] = early
            if layer != first:
                rings.packets[layer] = burst
            elif cut is not None:
                rings.packets[layer] = burst[cut:]
    rings.status = f"direct_publications={len(rings.published)}/{rings.consumers}"
    if len(rings.packets) != len(rings.published):
        rings.status += f", KV_direction_resolved={len(rings.packets)}/{rings.consumers}"
    return rings


def ring_consumer_waits(rep, ring):
    if not ring.records:
        return {}, "ring_side_ready_events_unresolved"
    anchored, _ = joins(rep)
    anchored = dict(anchored or ())
    matched = {}
    by_id = defaultdict(list)
    for address, eid in rep.event_ids.items():
        if eid is not None and address[0] == rep.stream and address[2] == "wait":
            by_id[eid].append(rep.controls[address])
    for layer, record in ring.records.items():
        done = rep.controls[record][1]
        low = rep.sfas[layer - 1].end
        high = rep.sfas[layer].start
        candidates = [
            w
            for w in by_id.get(rep.event_ids.get(record), ())
            if low <= w[0] and done <= w[1] + SKEW_NS and w[1] <= high + SKEW_NS
        ]
        wait = candidates[0] if len(candidates) == 1 else anchored.get(layer)
        if wait and not candidates and rep.event_ids.get(record) is not None:
            # If the anchor's wait exports an event ID, it must refer to this producer.
            anchor_ids = [
                eid
                for addr, eid in rep.event_ids.items()
                if addr[0] == rep.stream and addr[2] == "wait" and rep.controls[addr] == wait and eid is not None
            ]
            if anchor_ids and rep.event_ids[record] not in anchor_ids:
                wait = None
        if wait is not None and done <= wait[1] + SKEW_NS:
            matched[layer] = wait
    issue = None if len(matched) == ring.consumers else f"ring_consumer_joins={len(matched)}/{ring.consumers}"
    return matched, issue


def root_ledger(rep, main_core, comm, pending, joins, all_waits):
    """Partition wall time once. Simultaneous different root kernels get a separate bucket."""

    def family(task):
        return "kernel/" + task.name if task.op == "other_compute" else task.op

    by_family = Counter()
    last = rep.start
    for t in rep.main:
        if t.start < last:
            break
        by_family[family(t)] += t.end - t.start
        last = t.end
    else:
        last = None
    if last is not None:
        by_family.clear()
        points = defaultdict(Counter)
        for t in rep.main:
            name = family(t)
            points[t.start][name] += 1
            points[t.end][name] -= 1
        active = Counter()
        previous = rep.start
        for tick in sorted(points):
            if active:
                key = next(iter(active)) if len(active) == 1 else "concurrent_root_kernels"
                by_family[key] += tick - previous
            active.update(points[tick])
            active = +active
            previous = tick
    # Attribute only the uncovered part of a main-stream gap, in priority order.
    # A collective can run while this rank waits for KV. Its overlapping time may
    # appear in the activity table but must have only one owner in this ledger.
    covered = main_core
    for label, window in (
        ("gap/KV_data_pending", pending),
        ("gap/KV_join_remainder", joins),
        ("gap/with_collective", span(comm)),
        ("gap/other_control_wait", all_waits),
    ):
        if not window.starts:
            continue
        clipped = Intervals((max(rep.start, a), min(rep.end, b)) for a, b in zip(window.starts, window.ends))
        by_family[label] = clipped.prefix[-1] - clipped.intersect(covered)
        covered = Intervals([*zip(covered.starts, covered.ends), *zip(clipped.starts, clipped.ends)])
    by_family["gap/other"] = rep.end - rep.start - covered.prefix[-1]
    return {k: v / 1e6 for k, v in by_family.items()}


def ring_delivery(wait, publish, burst, metadata_end):
    """Partition only the verified consumer stall; stage times use this rank's graph metadata completion."""
    lo = wait[0]
    hi = max(lo, min(wait[1], publish.end))
    row = {
        "need_us": (lo - metadata_end) / 1000,
        "ready_us": (publish.end - metadata_end) / 1000,
        "wait_before_us": 0,
        "wait_active_us": 0,
        "wait_gaps_us": 0,
        "wait_tail_us": 0,
        "wait_empty_us": 0,
        "wait_unknown_us": 0,
    }
    if not burst:
        row["wait_empty_us" if burst == [] else "wait_unknown_us"] = (hi - lo) / 1000
        if burst == []:
            row["bytes"] = 0
        return row
    active = span(burst)
    first = min(burst, key=lambda task: (task.start, task.task))
    last = max(task.end for task in burst)
    start_clip = min(hi, max(lo, first.start))
    end_clip = min(hi, max(lo, last))
    busy = active.overlap(lo, hi)
    row.update(
        first_us=(first.start - metadata_end) / 1000,
        h2d_us=active.prefix[-1] / 1000,
        gaps_us=(last - first.start - active.prefix[-1]) / 1000,
        tail_us=(publish.end - last) / 1000,
        wait_before_us=(start_clip - lo) / 1000,
        wait_active_us=busy / 1000,
        wait_gaps_us=(end_clip - start_clip - busy) / 1000,
        wait_tail_us=(hi - end_clip) / 1000,
    )
    if all(t.size > 0 for t in burst):
        row["bytes"] = sum(t.size for t in burst)
    return row


def link_group_submissions(ring, cpu, submissions):
    def owner(task):
        return submissions.get((task.stream, task.start, task.end, task.task))

    for layers, probe in ring.worker_groups:
        meta = ring.metadata_end[layers[0]]
        head = owner(probe[0]) if probe else None
        recovered = (
            head is not None
            and head in cpu.apis["batch"]
            and head == owner(probe[-1])
            and meta <= head.begin <= probe[0].start
        )
        points = {"meta": 0}
        threads = set()
        separate_marks = len({ring.published[layer] for layer in layers}) == len(layers)
        for index, layer in enumerate(layers):
            role = "ABC"[index] if index < 3 else f"L{layer}"
            info = ring.host_submissions[layer] = {}
            # ID download and KV would require two separate host calls. A
            # single batch owning both endpoints provides an extra CPU anchor,
            # while preserving the original packet-resolved comparison cohort.
            extra_head = index == 0 and recovered
            burst = probe if extra_head else ring.packets.get(layer)
            submit_end = meta
            if burst:
                first = min(burst, key=lambda t: (t.start, t.task))
                call = owner(first)
                if call and meta <= call.begin <= first.start:
                    points[role] = call.begin - meta
                    info["host_api_ns"] = call.begin
                    submit_end = call.end
                    threads.add((call.pid, cpu.thread_ids.get(call, str(call.tid))))
                    if not extra_head:
                        info.update(
                            to_submit_us=(call.begin - meta) / 1000,
                            submitting_us=(min(call.end, first.start) - call.begin) / 1000,
                            after_submit_us=max(0, first.start - call.end) / 1000,
                        )
            ready = owner(ring.published[layer])
            if ready and submit_end <= ready.begin:
                # This marks the host return from aclrtValueWrite. The device
                # need not have completed the previous layer's DMA yet.
                points[role + ".return"] = ready.end - meta
                threads.add((ready.pid, cpu.thread_ids.get(ready, str(ready.tid))))
            if index < 3:
                ordered = list(points.values()) == sorted(points.values())
                path = points.copy() if separate_marks and len(threads) <= 1 and ordered else {"meta": 0}
                info["host_path"] = (layers[0], role, path)


def measured_replay(rep, comm, stages, aux, ring=None, dma_observed=(), *, kv_delivery=False):
    main_core = span(rep.main)
    inline = [t for t in rep.main if t.op in COPY]
    front = [t for t in rep.main if t.op not in COPY]
    foreground = span(front)
    originals = [t for t in rep.side if t.op in {"copy", "copy_piece"}]
    scatters = [t for t in rep.side if t.op == "scatter"]
    d2h, h2d, first_packet_gaps, packets, dma_status = stages
    if ring is not None:
        d2h, packets, first_packet_gaps, dma_status = (
            [*ring.metadata, *ring.worker_ids],
            ring.packets,
            ring.to_first,
            ring.status,
        )
        h2d = [t for burst in packets.values() for t in burst]
        h2d_verified = bool(ring.records) and len(packets) == ring.consumers
    else:
        h2d_verified = (len(packets) == len(scatters)) if scatters else not rep.direct_probe
    meta_verified = bool(d2h) or (not scatters and ring is None and not rep.direct_probe)
    if ring is not None:
        meta_verified = bool(ring.group_count) and ring.worker_ids_resolved == ring.group_count
    side = span([*rep.side, *d2h, *(ring.worker_tasks if ring is not None else h2d)])
    ring_waits = {}
    if ring is not None:
        pairs = []
        ring_waits, join_issue = ring_consumer_waits(rep, ring)
    elif rep.direct_probe:
        pairs, join_issue = [], "direct_transfer_unresolved"
    else:
        pairs, join_issue = pair_copies(rep)
    waits = Intervals([*(wait for _, wait, _, _ in pairs), *ring_waits.values()])
    all_waits = Intervals(
        (max(rep.start, lo), min(rep.end, hi))
        for (s, _, k), (lo, hi) in rep.controls.items()
        if s == rep.stream and k in ("wait", "check", "take")
    )
    total = rep.end - rep.start
    inline_ns = span(inline).prefix[-1]
    gap_ns = total - main_core.prefix[-1]
    join_ns = waits.prefix[-1] - waits.intersect(main_core)
    starts, shapes, routed = layer_layout(rep)
    inline_layers = inline_layer_ids(rep)
    reduce_sizes = []
    if starts:
        reduces = TimeIndex(t for t in comm if t.op == "allreduce")
        for i, sfa in enumerate(rep.sfas):
            bounds = reduces.inside(sfa.end, starts[i + 1] if i + 1 < len(starts) else rep.end)
            if bounds and bounds[0].size > 0:
                reduce_sizes.append(bounds[0].size)
    sfa_types = {"DCP" if "dcp" in t.name.lower() else "ordinary" for t in rep.sfas}
    attn = "/".join(sorted(sfa_types))
    shape = stable_anchor(shapes, len(rep.sfas))
    sfa_shape = stable_anchor([first_operand(t.shape) for t in rep.sfas if first_operand(t.shape)], len(rep.sfas))
    size = stable_anchor(reduce_sizes, len(rep.sfas))
    reused_ring = (
        ring is not None
        and ring.group_count > 0
        and RESIDENT_KERNELS.issubset({t.op for t in rep.main})
        and not any(t.op in RING_PLANNERS for t in rep.main)
    )
    if ring is not None:
        if reused_ring:
            route = "resident_ring_dma"
        elif any(t.op in ("ring_union", "ring_finish", "ring_offset_op") for t in rep.main):
            route = "ring_offset"
        else:
            route = "ring_plan" if any(t.op == "ring_plan" for t in rep.main) else "direct_DMA_signature"
        if originals or scatters:
            route += "_with_side_kernel"
    elif originals and scatters:
        route = "mixed_copy_scatter"
    elif scatters:
        route = "host_DMA_scatter"
    elif originals:
        route = "background_sfa_copy"
    elif rep.direct_probe:
        route = "inline_copy_external_transfer_unresolved"
    elif inline:
        route = "inline_only"
    else:
        route = "no_retrieval_kernel_observed"
    pending_by_layer = {
        layer: max(0, min(ring.published[layer].end, hi) - lo)
        for layer, (lo, hi) in ring_waits.items()
        if layer in ring.published
    }
    pending = sum(pending_by_layer.values()) if ring is not None else sum(p[3] for p in pairs)
    pending_verified = not join_issue and (ring is None or len(pending_by_layer) == ring.consumers)
    if ring is not None:
        pending_starts = ((ring_waits[layer][0], duration) for layer, duration in pending_by_layer.items())
    else:
        pending_starts = ((wait[0], duration) for _, wait, _, duration in pairs)
    pending_spans = Intervals((start, start + duration) for start, duration in pending_starts)
    metrics = {
        "device_ms": total / 1e6,
        "root_front_ms": (main_core.prefix[-1] - inline_ns) / 1e6,
        "root_inline_ms": inline_ns / 1e6,
        "root_gap_ms": gap_ns / 1e6,
        "consumer_join_ms": None if join_issue else join_ns / 1e6,
        "kv_pending_ms": pending / 1e6 if pending_verified else None,
        "root_wait_in_gap_ms": (all_waits.prefix[-1] - all_waits.intersect(main_core)) / 1e6,
        "other_root_gap_ms": None if join_issue else (gap_ns - join_ns) / 1e6,
        "side_aiv_copy_ms": span(originals).prefix[-1] / 1e6,
        "side_scatter_ms": span(scatters).prefix[-1] / 1e6,
        "metadata_d2h_ms": span(d2h).prefix[-1] / 1e6 if meta_verified else None,
        "kv_h2d_ms": span(h2d).prefix[-1] / 1e6 if h2d_verified else None,
        "kv_h2d_mib": sum(t.size for t in h2d) / 1048576 if h2d_verified and all(t.size > 0 for t in h2d) else None,
        "h2d_x_root_ms": span(h2d).intersect(foreground) / 1e6 if h2d_verified else None,
        "scatter_x_root_ms": span(scatters).intersect(foreground) / 1e6,
        "old_copy_x_root_ms": span(originals).intersect(foreground) / 1e6,
        "metadata_to_first_h2d_us": statistics.mean(first_packet_gaps) / 1000 if first_packet_gaps else None,
        "side_x_hccl_ms": side.intersect(span(comm)) / 1e6 if h2d_verified else None,
        "graph_aux_compute_ms": span(aux).prefix[-1] / 1e6,
        "side_x_graph_aux_ms": side.intersect(span(aux)) / 1e6 if h2d_verified else None,
        "inline_calls": len(inline),
        "side_copy_calls": len(originals),
        "scatter_calls": len(scatters),
        "ring_plan_calls": len(
            {
                bisect.bisect_left(rep.sfa_times, t.start)
                for t in rep.main
                if t.op in RING_END_KERNELS or (reused_ring and t.op == "resident_finalize")
            }
        ),
        "resident_planner_ms": span(t for t in rep.main if t.op in RESIDENT_KERNELS).prefix[-1] / 1e6,
        "ring_planner_ms": span(
            t for t in rep.main if t.op in RING_PLANNERS or (reused_ring and t.op in RESIDENT_KERNELS)
        ).prefix[-1]
        / 1e6,
        "h2d_hw_tasks": len(h2d) if h2d_verified else None,
        "all_lanes_explicit_h2d_ms": span(t for t in dma_observed if t.direction == "H2D").prefix[-1] / 1e6,
        "dma_unknown_direction_tasks": sum(not t.direction for t in dma_observed),
        "verified_h2d_layers": len(packets),
        "expected_dma_layers": ring.consumers if ring is not None else (None if rep.direct_probe else len(scatters)),
        "identified_h2d_active_ms": span(h2d).prefix[-1] / 1e6 if packets or h2d_verified else None,
        "nonempty_h2d_layers": sum(bool(burst) for burst in packets.values()) if h2d_verified else None,
        "verified_join_layers": len(ring_waits) if ring is not None else (len(pairs) if not join_issue else None),
    }
    groups = ring.group_count if ring else 0
    ids_known = bool(groups and len(ring.id_batches) == groups)
    id_tasks = [t for group in ring.id_batches.values() for t in group] if ring else []
    metrics.update(
        ring_groups=groups,
        id_dma_resolved_groups=len(ring.id_batches) if ring else 0,
        worker_sync_observed_groups=len(ring.submit_to_id_ready) if ring else 0,
        graph_metadata_d2h_us_per_group=span(ring.metadata).prefix[-1] / groups / 1000 if groups else None,
        miss_id_d2h_us_per_group=span(id_tasks).prefix[-1] / groups / 1000 if ids_known else None,
        miss_id_kib_per_group=sum(t.size for t in id_tasks) / groups / 1024
        if ids_known and all(t.size > 0 for t in id_tasks)
        else None,
        worker_id_submit_to_return_us=statistics.mean(ring.submit_to_id_ready) / 1000
        if ring and ring.submit_to_id_ready
        else None,
        graph_metadata_end_to_ids_cpu_ready_us=statistics.mean(ring.header_to_id_ready) / 1000
        if ring and ring.header_to_id_ready
        else None,
        planner_end_to_A_ready_us=statistics.mean(ring.plan_to_a_ready) / 1000
        if groups and len(ring.plan_to_a_ready) == groups
        else None,
        worker_dma_active_ms=span(ring.worker_tasks).prefix[-1] / 1e6
        if ring and ring.records and len(ring.published) == ring.consumers
        else None,
    )
    layers = {}
    for i in inline_layers:
        local = [t for t in inline if bisect.bisect_left(rep.sfa_times, t.start) == i]
        layers[i] = {"role": "inline", "inline_us": span(local).prefix[-1] / 1000}
    for i, (lo, hi), batch, pending in pairs:
        burst = packets.get(batch[-1])
        layers[i] = {
            "role": group_role(i, inline_layers),
            "join_us": (hi - lo) / 1000,
            "pending_us": pending / 1000,
            "ready_early_us": max(0, lo - batch[-1].end) / 1000,
            "side_aiv_copy_us": span(t for t in batch if t.op in {"copy", "copy_piece"}).prefix[-1] / 1000,
            "scatter_us": span(t for t in batch if t.op == "scatter").prefix[-1] / 1000,
            "kv_h2d_us": None if burst is None else span(burst).prefix[-1] / 1000,
        }
    if ring is not None:
        for i in ring.records:
            wait, publish, burst = ring_waits.get(i), ring.published.get(i), ring.packets.get(i)
            layers[i] = dict(
                role=group_role(i, inline_layers),
                join_us=(wait[1] - wait[0]) / 1000 if wait else None,
                pending_us=pending_by_layer[i] / 1000 if i in pending_by_layer else None,
                ready_early_us=max(0, wait[0] - publish.end) / 1000 if wait and publish else None,
                kv_h2d_us=span(burst).prefix[-1] / 1000 if burst is not None else None,
            )
            if kv_delivery and wait and publish:
                layers[i]["delivery"] = ring_delivery(wait, publish, burst, ring.metadata_end[i])
                layers[i]["delivery"].update(ring.host_submissions.get(i, {}))
    families = defaultdict(list)
    for t in [*front, *comm]:
        families[t.op].append(t)
    for t in aux:
        families["aux/" + t.op].append(t)
    ops = {}
    for kind, rows in families.items():
        active = span(rows)
        ops[kind] = {
            "ms": active.prefix[-1] / 1e6,
            "calls": len(rows),
            "mean_call_us": statistics.mean(t.end - t.start for t in rows) / 1000,
            "max_call_us": max(t.end - t.start for t in rows) / 1000,
            "side_overlap_ms": active.intersect(side) / 1e6 if h2d_verified else None,
        }
    return {
        "id": rep.model,
        "stream": rep.stream,
        "start": rep.start,
        "end": rep.end,
        "layers": rep.expected,
        "routed": tuple(routed),
        "layout_observed": bool(starts),
        "dcp": attn,
        "qkv_shape": shape,
        "sfa_shape": sfa_shape,
        "tp_bytes": size,
        "route": route,
        "ring_example": ring.example if ring else None,
        "dma_status": dma_status,
        "join_status": join_issue or "verified",
        "metrics": metrics,
        "ledger": root_ledger(rep, main_core, comm, pending_spans, waits, all_waits),
        "ops": ops,
        "layer_stats": layers,
    }


def complete_targets(reps):
    tail = defaultdict(lambda: -1)
    for rep in reps:
        key = rep.stream, rep.model
        tail[key] = max(tail[key], max(t.task for t in rep.main if t.model == rep.model))
    kept, skipped = [], Counter()
    for rep in reps:
        if not rep.complete or rep.parallel or rep.crossing_copy:
            skipped["incomplete_or_ambiguous"] += 1
        elif not any(t.task == tail[rep.stream, rep.model] and t.model == rep.model for t in rep.main) or (
            rep.vups and rep.vups[-1].start < rep.sfas[-1].end - SKEW_NS
        ):
            skipped["incomplete_graph_tail"] += 1
        else:
            kept.append(rep)
    return kept, skipped


def capture(
    path, layers, host_spans=None, *, full_table_reference=False, cpu_report=None, inspector=None, kv_delivery=False
):
    print(f"[READ] {path}  device kernels, collective sizes and DMA", file=sys.stderr, flush=True)
    worker_calls = RingWorkerCalls()
    cpu = HostDmaCpu(apis_only=cpu_report is None) if cpu_report is not None or kv_delivery else None
    devices = read_hardware(
        path,
        host_spans,
        worker_calls=worker_calls,
        host_cpu=cpu,
        observe_event=inspector.observe_event if inspector is not None else None,
    )
    worker_calls.index()
    found = {pid: discover(core, layers) for pid, (core, _, _) in devices.items()}
    pids = [pid for pid, replays in found.items() if replays]
    if len(pids) != 1:
        totals = Counter(t.op for core, _, _ in devices.values() for lane in core.values() for t in lane)
        return [], {
            "device_candidates": len(pids),
            "sfa_kernels_seen": totals["sfa"],
            "side_or_inline_copy_kernels_seen": totals["copy"] + totals["copy_piece"],
            "scatter_kernels_seen": totals["scatter"],
        }
    pid = pids[0]
    reps = found[pid]
    print(
        f"[READ] {len(reps)} candidate target replays; matching consumer event instructions",
        file=sys.stderr,
        flush=True,
    )
    core, comm, transfers = devices[pid]
    feeder_lanes = {
        s
        for s, track in transfers.items()
        if any(t.op == "write" for t in track.rows) and any(t.op == "dma" for t in track.rows)
    }
    for rep in reps:
        rep.direct_probe = any(t.op in RING_PLANNERS for t in rep.main) or (
            bool(rep.sfas) and not rep.side and len(inline_layer_ids(rep)) < rep.expected
        )
        if rep.direct_probe:
            rep.dma_lanes = feeder_lanes - {rep.stream}
    source = None
    if cpu is not None and any(rep.dma_lanes for rep in reps):
        source = cpu.capture_flows(events(path), pid, feeder_lanes)
    load_controls(path, {pid: reps}, source)
    aux_index = {
        lane: TimeIndex(t for t in tasks if t.op not in COPY and t.model not in BAD_ID) for lane, tasks in core.items()
    }
    kept, skipped = complete_targets(reps)
    if inspector is not None:
        inspector.inspect_device(core, comm, transfers, reps, kept)
    stages_by_replay, native_by_scatter = {}, defaultdict(set)
    rings, native_by_group, id_protocols = {}, defaultdict(set), defaultdict(set)
    archived_worker = worker_directory(path)
    full_table_reference = full_table_reference or bool(archived_worker and archived_worker.name == AFTER)
    for rep in kept:
        stages = dma_stages(rep, transfers)
        stages_by_replay[rep] = stages
        if rep.direct_probe:
            # The named Dec 6 capture predates worker-side ID DMA. For other
            # captures the vllm-ascend planner alone cannot identify the installed
            # LMCache-Ascend transfer ABI. Establish it on the transfer streams.
            archived_mode = "full" if full_table_reference and any(t.op == "ring_plan" for t in rep.main) else None
            ring = ring_stages(rep, transfers, {}, worker_calls, archived_mode, host_groups=kv_delivery)
            rings[rep] = ring
            if ring:
                id_protocols[rep.stream, rep.model].update(ring.id_protocols)
                for layer, lane in ring.lanes_by_first_layer.items():
                    native_by_group[rep.stream, rep.model, layer].add(lane)
        for scatter, burst in stages[3].items():
            if burst:
                native_by_scatter[rep.model, rep.stream, scatter.stream, scatter.task].add(burst[0].stream)
    probes = set()
    for rep, ring in rings.items():
        modes = id_protocols.get((rep.stream, rep.model), set())
        if (
            ring
            and ring.records
            and (
                (len(ring.published) < ring.consumers and native_by_group)
                or (
                    len(modes) == 1
                    and (
                        ring.worker_ids_resolved < ring.group_count
                        or (modes == {"prefix"} and len(ring.id_batches) < ring.group_count)
                    )
                )
            )
        ):
            rings[rep] = ring = ring_stages(
                rep,
                transfers,
                native_by_group,
                worker_calls,
                next(iter(modes)) if len(modes) == 1 else None,
                host_groups=kv_delivery,
            )
        if cpu is not None and ring is not None:
            cpu.ready_tasks.update(ring.published.values())
            for burst in ring.packets.values():
                if cpu_report is not None:
                    cpu.kv_tasks.update(burst)
                elif burst:
                    cpu.kv_tasks.add(min(burst, key=lambda t: (t.start, t.task)))
            if kv_delivery:
                for _, probe in ring.worker_groups:
                    if probe:
                        probes.update((probe[0], probe[-1]))
    if cpu is not None:
        submits = {} if kv_delivery else None
        links = cpu.link_ring(pid, submits, probes)
        if submits is not None:
            for ring in rings.values():
                if ring is not None:
                    link_group_submissions(ring, cpu, submits)
        if cpu_report is not None:
            cpu_report.update(cpu.summary(reps, kept))
            cpu_report["links"] = links
    out = []
    for rep, stages in stages_by_replay.items():
        if native_by_scatter and stages[-1].startswith("verified_"):
            stages = dma_stages(rep, transfers, native_by_scatter)
        track = [t for t in comm.inside(rep.start, rep.end) if t.model in BAD_ID or t.model == rep.model]
        aux = [
            t
            for lane, index in aux_index.items()
            if lane != rep.stream
            for t in index.inside(rep.start, rep.end)
            if t.model == rep.model
        ]
        moves = [t for index in transfers.values() for t in index.inside(rep.start, rep.end) if t.op == "dma"]
        out.append(measured_replay(rep, track, stages, aux, rings.get(rep), moves, kv_delivery=kv_delivery))
    return out, dict(skipped)


def worker_directory(path):
    return next((p for p in (path, *path.parents) if p.name.endswith("_ascend_pt")), None)


def exported_trace(directory):
    for folder in (directory / "ASCEND_PROFILER_OUTPUT", directory):
        for name in ("trace_view.json", "trace_view.json.gz"):
            trace = folder / name
            if trace.is_file():
                return trace
    return None


def resolve_input(selector, root, *, require_rank0=True):
    source = Path(selector)
    if selector == "latest":
        folder = Path.cwd() if root == Path("vllm_profile/D_dp0") and not root.is_dir() else root
        captures = [
            (w.started, p.resolve())
            for p in folder.glob("*_rank0_*_ascend_pt")
            if p.is_dir() and (w := worker_id(p.name)) and w.rank == 0
        ]
        newest = max((started for started, _ in captures), default=None)
        latest = [p for started, p in captures if started == newest]
        if len(latest) != 1:
            raise ValueError(
                f"{folder}: latest matched {len(latest)} rank-0 directories. Specify the capture directory."
            )
        source = latest[0]
    bases = [Path.cwd(), root, Path.cwd() / "vllm_profile" / "D_dp0"]
    hits = set()
    for base in bases:
        p = (base / source).resolve()
        if p.is_file() and p.name.endswith((".json", ".json.gz")):
            hits.add(p)
        elif p.is_dir():
            trace = exported_trace(p)
            if trace:
                hits.add(trace)
            elif p.name.endswith("_ascend_pt"):
                hits.add(p)
    if len(hits) != 1:
        raise ValueError(
            f"{selector}: found {len(hits)} input captures; give a rank-0 worker directory or trace under {root}"
        )
    trace = hits.pop()
    worker = worker_directory(trace)
    rank = re.search(r"(?:^|_)rank(\d+)(?:_|$)", worker.name) if worker else None
    if require_rank0 and rank and int(rank[1]) != 0:
        raise ValueError(f"Expected rank 0, got rank {rank[1]}: {trace}")
    return trace


def manifest_for(path, explicit):
    folder = worker_directory(path)
    worker = folder.name if folder else None

    def references(data):
        refs = [*data.get("raw_profiles", []), *data.get("traces", [])]
        return bool(refs), worker is not None and any(worker in re.split(r"[/\\]", str(p)) for p in refs)

    if explicit:
        data = json.loads(explicit.read_text(encoding="utf-8-sig"))
        listed, matches = references(data)
        if listed and worker and not matches:
            raise ValueError(f"{explicit} references a different capture than {worker}")
        return data, str(explicit)
    files = {
        p.resolve()
        for base in {Path.cwd(), *list(path.parents)[:5]}
        if base != base.parent
        for p in base.glob("decode-profile-*/result.json")
    }
    matches = []
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if references(data)[1]:
            matches.append((data, str(p)))
    return matches[0] if len(matches) == 1 else ({}, None)


class WorkerId(NamedTuple):
    rank: int
    instance: tuple
    started: datetime


def worker_id(name):
    match = WORKER_SUFFIX.fullmatch(name)
    if match is None:
        return None
    stamp = match["stamp"]
    try:
        started = datetime.strptime(stamp[:14], "%Y%m%d%H%M%S").replace(microsecond=int(stamp[14:].ljust(6, "0")))
    except ValueError:
        return None
    # DP, PP and any host prefix identify the instance. TP, DCP and EP coordinates can vary across its workers.
    instance = tuple(x for x in match["prefix"].split("_") if not re.fullmatch(r"(?:tp|dcp|ep)\d+", x))
    return WorkerId(int(match["rank"]), instance, started)


class Worker(NamedTuple):
    directory: Path | None
    trace: Path | None
    status: str
    source: str
    candidates: tuple = ()


def locate_worker(directory, source):
    if not directory.is_dir():
        return Worker(directory, None, "directory_missing", source)
    trace = exported_trace(directory)
    if trace is not None:
        return Worker(directory, trace, "exported", source)
    if (directory / "FRAMEWORK").is_dir() or any(p.is_dir() for p in directory.glob("PROF_*")):
        return Worker(directory, None, "raw_only", source)
    return Worker(directory, None, "no_trace_or_raw_data", source)


def discover_workers(seed, manifest, ranks, skew):
    anchor = worker_directory(seed)
    identity = worker_id(anchor.name) if anchor else None
    if not anchor or not identity:
        result = {r: Worker(None, None, "unknown_worker_name", "input") for r in ranks}
        if 0 in ranks and seed.is_file():
            result[0] = Worker(anchor, seed, "exported", "input")
        return result
    names = {}
    for ref in [*manifest.get("raw_profiles", []), *manifest.get("traces", [])]:
        for component in re.split(r"[/\\]", str(ref)):
            tag = worker_id(component)
            if tag and tag.instance == identity.instance:
                names[component] = tag
    # Only a manifest that names this exact rank-0 worker provides capture membership.
    if anchor.name not in names or sum(tag.rank == 0 for tag in names.values()) != 1:
        names = {}
    siblings = {}
    for directory in anchor.parent.glob("*_ascend_pt"):
        tag = worker_id(directory.name)
        if directory.is_dir() and tag and tag.instance == identity.instance:
            siblings[directory] = tag
    anchors = [(directory, tag.started) for directory, tag in siblings.items() if tag.rank == 0]
    out = {}
    for rank in ranks:
        if rank == 0:
            out[rank] = Worker(anchor, seed, "exported", "input") if seed.is_file() else locate_worker(anchor, "input")
            continue
        listed = sorted(anchor.parent / n for n, tag in names.items() if tag.rank == rank)
        if listed:
            candidates = listed
            source = "manifest"
        else:
            source = "capture_time"
            candidates = sorted(
                p for p, t in siblings.items() if t.rank == rank and abs(t.started - identity.started) <= skew
            )
            # A candidate also falling in a different rank-0 capture's window is ambiguous.
            # This is deliberate even if its trace is the only one already exported.
            if len(candidates) == 1:
                nearby = [p for p, start in anchors if abs(siblings[candidates[0]].started - start) <= skew]
                if len(nearby) != 1 or nearby[0] != anchor:
                    out[rank] = Worker(
                        None, None, "ambiguous_rank0", source, tuple(p.name for p in [candidates[0], *nearby])
                    )
                    continue
        if len(candidates) == 1:
            out[rank] = locate_worker(candidates[0], source)
        else:
            out[rank] = Worker(
                None, None, "ambiguous" if candidates else "missing", source, tuple(p.name for p in candidates)
            )
    return out


def export_missing_workers(cohorts, ranks):
    directories = set()
    for rank in ranks:
        pair = [cohort[rank] for cohort in cohorts]
        if all(w.status in {"raw_only", "exported"} for w in pair):
            directories.update(w.directory for w in pair if w.status == "raw_only")
    if not directories:
        return
    print(f"[EXPORT] {len(directories)} matched raw workers, using {sys.executable}", flush=True)
    code = """import sys
from torch_npu.profiler.profiler import analyse
for directory in sys.argv[1:]:
    print('[EXPORT] ' + directory, flush=True)
    try:
        analyse(directory, max_process_number=2)
    except Exception as error:
        print('[EXPORT ERROR] ' + directory + ' ' + str(error), file=sys.stderr, flush=True)
"""
    job = subprocess.run([sys.executable, "-c", code, *(str(p) for p in sorted(directories))])
    if job.returncode:
        print(
            f"[EXPORT ERROR] torch_npu exporter exit={job.returncode}; checking which workers have traces",
            file=sys.stderr,
        )
    for cohort in cohorts:
        for rank, worker in cohort.items():
            if worker.directory in directories:
                cohort[rank] = locate_worker(worker.directory, worker.source)


def show_workers(cohorts, ranks):
    for rank in ranks:
        for label, cohort in zip(("BEFORE", "AFTER"), cohorts):
            worker = cohort[rank]
            path = worker.directory or worker.trace
            details = ", ".join(worker.candidates) if worker.candidates else str(path or "-")
            print(f"[WORKERS] rank={rank} {label} {worker.status} ({worker.source}) {details}", flush=True)


def serving(meta, source):
    reqs = meta.get("measurements") or ([meta["measurement"]] if meta.get("measurement") else [])
    e2e, tpot, actual_tokens = [], [], []
    for req in reqs:
        elapsed, ttft, tokens = req.get("request_seconds"), req.get("ttft_seconds"), req.get("completion_tokens")
        if isinstance(tokens, int) and tokens >= 0:
            actual_tokens.append(tokens)
        if isinstance(elapsed, (float, int)) and elapsed >= 0:
            e2e.append(elapsed * 1000)
            if isinstance(tokens, int) and tokens > 1 and isinstance(ttft, (float, int)) and 0 <= ttft <= elapsed:
                tpot.append((elapsed - ttft) * 1000 / (tokens - 1))
    return {
        "manifest": source,
        "requests": len(reqs),
        "actual_tokens_total": sum(actual_tokens) if reqs and len(actual_tokens) == len(reqs) else None,
        "uniform_output": actual_tokens[0]
        if reqs and len(actual_tokens) == len(reqs) and len(set(actual_tokens)) == 1
        else None,
        "e2e_ms": summary(e2e),
        "tpot_ms_per_output_token": summary(tpot),
        "workload": {
            k: meta[k] for k in ("model", "concurrency", "prefix_tokens", "output_tokens", "prompt_sha256") if k in meta
        },
    }


def workload_status(left, right):
    a, b = left["workload"], right["workload"]
    diffs = [k for k in a.keys() & b.keys() if a[k] != b[k]]
    if diffs:
        return "different_" + "_".join(sorted(diffs))
    required = {"model", "concurrency", "prefix_tokens", "output_tokens", "prompt_sha256"}
    return "same_inputs" if required <= a.keys() & b.keys() else "request_inputs_unverified"


def grouped(replays):
    # A graph has a fixed padded input. Some replays have no symbol/shape
    # annotation on an otherwise identical captured instruction.
    observed = defaultdict(lambda: defaultdict(set))
    anchors = ("qkv_shape", "sfa_shape", "tp_bytes")
    for row in replays:
        known = observed[row["id"], row["stream"]]
        for name in anchors:
            if row[name]:
                known[name].add(row[name])
    groups = defaultdict(list)
    for row in replays:
        known = observed[row["id"], row["stream"]]
        for name in anchors:
            if not row[name] and len(known[name]) == 1:
                row[name] = next(iter(known[name]))
        key = tuple(row[k] for k in ("layers", "dcp", "routed", "layout_observed", *anchors))
        if not any(row[name] for name in anchors):
            key += (row["id"], row["stream"])
        groups[key].append(row)
    return list(groups.values())


def evidence(a, b):
    if a["layers"] != b["layers"] or a["dcp"] != b["dcp"]:
        return None
    if a["layout_observed"] and b["layout_observed"] and a["routed"] != b["routed"]:
        return None
    matched = []
    for k in ("qkv_shape", "sfa_shape", "tp_bytes"):
        if a[k] and b[k]:
            if a[k] != b[k]:
                return None
            matched.append(k)
    return "+".join(matched)


def comparisons(off, on):
    """Match both directions. Graph IDs and capture order are local to each worker."""
    choices = {}
    for i, left in enumerate(off):
        for j, right in enumerate(on):
            match = evidence(left[0], right[0])
            if match:
                choices[i, j] = match
    pairs = [
        (i, j, basis)
        for (i, j), basis in choices.items()
        if sum(x == i for x, _ in choices) == sum(y == j for _, y in choices) == 1
    ]
    if not pairs and len(off) == len(on) == 1 and evidence(off[0][0], on[0][0]) == "":
        pairs = [(0, 0, "structure_only_unverified_batch")]
    return pairs


def describe(group):
    first = group[0]
    metrics = [r["metrics"] for r in group]
    names = sorted({name for r in group for name in r["ops"]})
    layers = sorted({i for r in group for i in r["layer_stats"]})
    info = {k: first[k] for k in ("id", "stream", "dcp", "route", "layers", "tp_bytes", "qkv_shape", "sfa_shape")}
    graph_ids = sorted({r["id"] for r in group})
    streams = sorted({r["stream"] for r in group})
    routes = Counter(r["route"] for r in group)
    info["id"] = "/".join(map(str, graph_ids))
    info["stream"] = "/".join(map(str, streams))
    info["route"] = next(iter(routes)) if len(routes) == 1 else "mixed"
    info["route_counts"] = dict(routes)
    ledger_totals = Counter()
    for r in group:
        ledger_totals.update(r["ledger"])
    info["ledger"] = {k: v / len(group) for k, v in ledger_totals.items()}
    info.update(
        replays=len(group),
        dma_status=dict(Counter(r["dma_status"] for r in group)),
        join_status=dict(Counter(r["join_status"] for r in group)),
        metrics={k: summary(m[k] for m in metrics) for k in metrics[0]},
        ops={},
        per_layer={},
    )
    examples = [r["ring_example"] for r in group if r["ring_example"]]
    if examples:
        info["ring_example"] = next(
            (e for e in examples if e["first_id_task"] is not None),
            next((e for e in examples if e["first_kv_task"] is not None), examples[0]),
        )
    rings = [m for m in metrics if m["ring_groups"]]
    if rings:
        observed = sum(m["worker_sync_observed_groups"] for m in rings)
        info["ring_coverage"] = dict(
            groups=sum(m["ring_groups"] for m in rings),
            id_groups=sum(m["id_dma_resolved_groups"] for m in rings),
            sync_groups=observed,
        )
        for key in ("worker_id_submit_to_return_us", "graph_metadata_end_to_ids_cpu_ready_us"):
            info["ring_coverage"][key] = (
                sum(m[key] * m["worker_sync_observed_groups"] for m in rings if m["worker_sync_observed_groups"])
                / observed
                if observed
                else None
            )
    for name in names:
        rows = [r["ops"][name] for r in group if name in r["ops"]]
        info["ops"][name] = {k: summary(row[k] for row in rows) for k in rows[0]}
    if any(r == "host_DMA_scatter" or r in RING_ROUTES for r in routes):
        payloads = defaultdict(list)
        for m in metrics:
            nonempty = m["nonempty_h2d_layers"]
            kind = "unresolved" if nonempty is None else ("has_payload" if nonempty else "all_empty")
            payloads[kind].append(m)
        info["dma_payload_replays"] = {
            kind: {
                k: summary(row[k] for row in rows)
                for k in ("device_ms", "kv_h2d_ms", "kv_h2d_mib", "kv_pending_ms", "metadata_to_first_h2d_us")
            }
            for kind, rows in payloads.items()
        }
    for i in layers:
        rows = [r["layer_stats"][i] for r in group if i in r["layer_stats"]]
        info["per_layer"][i] = {
            "role": rows[0]["role"],
            **{k: summary(row.get(k) for row in rows) for k in sorted(set().union(*rows) - {"role"})},
        }
    return info


def batch_times(replays):
    if not replays:
        return {"target_sum_ms": None, "first_to_last_target_ms": None, "complete_replays": 0}
    return {
        "target_sum_ms": sum(r["metrics"]["device_ms"] for r in replays),
        "first_to_last_target_ms": (max(r["end"] for r in replays) - min(r["start"] for r in replays)) / 1e6,
        "complete_replays": len(replays),
    }


def between_target_activity(path, layers):
    print(f"[READ] {path}  device and host activity between target replays (one pass)", flush=True)
    host = defaultdict(set)
    cpu = HostDmaCpu()
    found = []
    for core, comm, moves in read_hardware(path, host, between=True, host_cpu=cpu).values():
        candidates = discover(core, layers)
        kept, _ = complete_targets(candidates)
        if len(kept) >= 2:
            found.append((core, comm, moves, candidates, kept))
    if len(found) != 1:
        raise ValueError(f"{path}: expected one device with two or more complete targets, found {len(found)}")
    core, comm, moves, candidates, kept = found[0]
    gap_pairs = [(a.end, b.start) for a, b in zip(kept, kept[1:])]
    if any(b < a for a, b in gap_pairs):
        raise ValueError(f"{path}: retained target replay spans overlap")
    gaps = Intervals(gap_pairs)
    pending = gaps
    totals = {}

    def take(name, activity):
        nonlocal pending
        rest = pending.subtract(activity)
        totals[name] = (pending.prefix[-1] - rest.prefix[-1]) / 1e6
        pending = rest

    retained = set(kept)
    excluded = [r for r in candidates if r not in retained and gaps.overlap(r.start, r.end)]
    take("excluded graph candidate span", Intervals((r.start, r.end) for r in excluded))
    # A one-SFA graph is a device signature. Only model metadata can name it as an MTP draft.
    target_models = {r.model for r in kept}
    sfa_ids = defaultdict(set)
    between_kernels = []
    for track in core.values():
        for t in track:
            if t.op == "sfa" and t.model not in BAD_ID and t.task not in BAD_ID:
                sfa_ids[t.model].add((t.stream, t.task))
            if gaps.overlap(t.start, t.end):
                between_kernels.append(t)
    one_sfa = {model for model, ids in sfa_ids.items() if model not in target_models and len(ids) == 1}
    take("other graph with one SFA: AIC/AIV", span(t for t in between_kernels if t.model in one_sfa))
    take("remaining AIC/AIV kernels", span(between_kernels))
    take("HCCL with no counted compute", span(t for t in comm.rows if gaps.overlap(t.start, t.end)))
    take(
        "DMA with no counted compute/HCCL",
        span(t for tr in moves.values() for t in tr.rows if t.op == "dma" and gaps.overlap(t.start, t.end)),
    )
    for name in ("aclrt_sync", "sample_token", HOST_TARGET, "forward"):
        take("host/" + name, Intervals((lo, hi) for _, _, lo, hi in host[name]))
    totals["no tracked activity or named host scope"] = pending.prefix[-1] / 1e6
    total = gaps.prefix[-1] / 1e6
    if abs(total - sum(totals.values())) > 1e-6:
        raise ValueError(f"{path}: between-target wall time did not reconcile")
    lengths = sorted((hi - lo) / 1e6 for lo, hi in gap_pairs)
    return {
        "ms": total,
        "buckets": totals,
        "complete": len(kept),
        "gaps": len(lengths),
        "p50_ms": statistics.median(lengths),
        "p95_ms": fraction(lengths, 0.95),
        "max_ms": lengths[-1],
        "excluded_inside": len(excluded),
        "one_sfa_graph_ids": sorted({t.model for t in between_kernels if t.model in one_sfa}),
        "host_scope_counts": {k: len(v) for k, v in host.items()},
        "host_dma_cpu": cpu.summary(candidates, kept),
    }


def compare_between(rank, paths, layers):
    old, new = [between_target_activity(path, layers) for path in paths]
    print(
        f"[BETWEEN] rank={rank} {old['ms']:.3f} -> {new['ms']:.3f} ms/batch; "
        f"growth={new['ms'] - old['ms']:+.3f} ms/batch (positive = slower)"
    )
    for tag, row in (("baseline", old), ("type3", new)):
        print(
            f"  {tag}: complete={row['complete']} gaps={row['gaps']} p50/p95/max="
            f"{row['p50_ms']:.3f}/{row['p95_ms']:.3f}/{row['max_ms']:.3f} ms, "
            f"excluded candidates inside={row['excluded_inside']}, "
            f"other one-SFA graph IDs={row['one_sfa_graph_ids']}, host scopes={row['host_scope_counts']}"
        )
    print("  observed time between target replays             baseline_ms     type3_ms    growth_ms")
    for key in sorted(old["buckets"], key=lambda k: -abs(new["buckets"][k] - old["buckets"][k])):
        a, b = old["buckets"][key], new["buckets"][key]
        if a or b:
            print(f"  {key:<45} {a:12.3f} {b:12.3f} {b - a:+12.3f}")
    print(
        "  Each interval counts once. Precedence: excluded graph spans, compute, HCCL, DMA, named host scopes. "
        "Host rows show elapsed scope time and may include waits."
    )
    print_host_cpu(old["host_dma_cpu"], new["host_dma_cpu"])
    return {"baseline": old, "candidate": new}


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def metric(group, key):
    data = group["metrics"][key]
    return data["mean"] if data["n"] == group["replays"] else None


def diff(before, after):
    return None if before is None or after is None else before - after


def print_capture(rank, label, graphs, skipped, batch, host):
    print(
        f"[{label}] rank={rank} complete_target_replays={batch['complete_replays']} "
        f"target_sum_ms={fmt(batch['target_sum_ms'])} first_to_last_target_ms={fmt(batch['first_to_last_target_ms'])} "
        f"excluded={skipped}"
    )
    print("  host CPU scopes " + " ".join(f"{k}={fmt(v, 0)}" for k, v in host.items()))
    for g in graphs:
        device = g["metrics"]["device_ms"]
        print(
            f"  graph={g['id']} stream={g['stream']} n={g['replays']} SFA={g['dcp']} path={g['route']} "
            f"tp_reduce_bytes={g['tp_bytes']} device_mean/p50/p95_ms="
            f"{fmt(device['mean'])}/{fmt(device['p50'])}/{fmt(device['p95'])} "
            f"calls_per_replay(inline/side_copy/scatter)="
            f"{fmt(metric(g, 'inline_calls'), 1)}/{fmt(metric(g, 'side_copy_calls'), 1)}/"
            f"{fmt(metric(g, 'scatter_calls'), 1)}"
        )
        print(f"    DMA_layer_publication={g['dma_status']} KV_join={g['join_status']}")
        wait = g["metrics"]["kv_pending_ms"]
        print(f"    verified KV waits: pending_mean_ms={fmt(wait['mean'])} replays={wait['n']}/{g['replays']}")
        for kind, fields in g.get("dma_payload_replays", {}).items():
            count = fields["device_ms"]["n"]
            values = " ".join(f"{k}={fmt(s['mean'])}({s['n']}/{count})" for k, s in fields.items())
            print(f"    H2D {kind} replays={count}/{g['replays']} means with observed sample counts: {values}")


def compare(rank, left, right, basis, details):
    def emit(line):
        if details:
            print(line)

    before, after = metric(left, "device_ms"), metric(right, "device_ms")
    saved = before - after
    delta = {k: diff(metric(left, k), metric(right, k)) for k in left["metrics"]}
    check = saved - sum(delta[k] for k in ("root_front_ms", "root_inline_ms", "root_gap_ms"))
    emit(
        f"[COMPARE] rank={rank} before graph {left['id']}, after graph {right['id']}, basis={basis}, "
        f"n={left['replays']}/{right['replays']} (independent samples)"
    )
    emit(
        f"  rank {rank} target device {before:.3f} -> {after:.3f} ms/replay; saved {saved:+.3f} ms/replay "
        f"({100 * saved / before:+.2f}%)"
    )
    n_before, n_after = left["replays"], right["replays"]
    speed_effect = n_before * (after - before)
    count_effect = (n_after - n_before) * after
    emit(
        f"  observed target sum (on-off): {speed_effect + count_effect:+.3f} ms = "
        f"{speed_effect:+.3f} ms at the original {n_before} replays "
        f"+ ({count_effect:+.3f} ms for count change {n_after - n_before:+d} at the new mean)"
    )
    emit("  per replay                              before       after       saved (off-on)")
    for name in (
        "root_front_ms",
        "root_inline_ms",
        "root_gap_ms",
        "consumer_join_ms",
        "kv_pending_ms",
        "other_root_gap_ms",
        "root_wait_in_gap_ms",
        "side_aiv_copy_ms",
        "metadata_d2h_ms",
        "resident_planner_ms",
        "ring_planner_ms",
        "graph_metadata_d2h_us_per_group",
        "miss_id_d2h_us_per_group",
        "miss_id_kib_per_group",
        "worker_dma_active_ms",
        "planner_end_to_A_ready_us",
        "kv_h2d_ms",
        "kv_h2d_mib",
        "side_scatter_ms",
        "old_copy_x_root_ms",
        "h2d_x_root_ms",
        "scatter_x_root_ms",
        "side_x_hccl_ms",
        "graph_aux_compute_ms",
        "side_x_graph_aux_ms",
        "metadata_to_first_h2d_us",
        "h2d_hw_tasks",
        "ring_plan_calls",
        "all_lanes_explicit_h2d_ms",
        "dma_unknown_direction_tasks",
    ):
        d = delta[name]
        emit(
            f"    {name:<34} {fmt(metric(left, name)):>9} {fmt(metric(right, name)):>11} "
            f"{('n/a' if d is None else f'{d:+.3f}'):>11}"
        )
    emit(f"  root_front + root_inline + root_gap reconciliation error={check:+.6f} ms/replay")
    roles = {}
    role_counts = {}
    for role in ("A", "B", "C"):
        # Compare the same physical layers whose producer/consumer pairing was verified in every replay.
        ids = [
            i
            for i, a in left["per_layer"].items()
            if a["role"] == role
            and i in right["per_layer"]
            and right["per_layer"][i]["role"] == role
            and a.get("pending_us", {}).get("n") == left["replays"]
            and right["per_layer"][i].get("pending_us", {}).get("n") == right["replays"]
        ]
        if ids:

            def per_layer(g, k, layers):
                rows = [g["per_layer"][i][k] for i in layers]
                if all(row["n"] == g["replays"] for row in rows):
                    return statistics.mean(row["mean"] for row in rows)
                return None

            roles[role] = [per_layer(left, "pending_us", ids), per_layer(right, "pending_us", ids)]
            role_counts[role] = len(ids)
            emit(
                f"  {role} matched_layers={len(ids)} pending before/after={fmt(roles[role][0], 2)}/"
                f"{fmt(roles[role][1], 2)} us/layer; join={fmt(per_layer(left, 'join_us', ids), 2)}/"
                f"{fmt(per_layer(right, 'join_us', ids), 2)} us/layer"
            )
    if roles and not details:
        cells = [f"{role} {old:.2f}->{new:.2f} ({role_counts[role]} layers)" for role, (old, new) in roles.items()]
        print(f"[KV WAIT] graph {left['id']} -> {right['id']} consumer waiting for data, us/layer: " + ", ".join(cells))
    op_deltas = {}
    for name in left["ops"].keys() & right["ops"].keys():
        old, new = left["ops"][name], right["ops"][name]
        if (
            old["calls"]["n"] != left["replays"]
            or new["calls"]["n"] != right["replays"]
            or old["calls"]["mean"] != new["calls"]["mean"]
            or old["calls"]["mean"] != old["calls"]["max"]
            or new["calls"]["mean"] != new["calls"]["max"]
        ):
            continue
        op_deltas[name] = new["ms"]["mean"] - old["ms"]["mean"]
    emit("  foreground changes; positive growth means slower (same family and call count)")
    preferred = {
        "dispatch",
        "combine",
        "expert_gemm",
        "fused_moe",
        "dynamic_quant",
        "sfa",
        "alltoall",
        "allgather",
        "allreduce",
    }
    ordered = sorted(op_deltas, key=lambda k: -abs(op_deltas[k]))
    for name in ordered:
        if name.rsplit("/", 1)[-1] not in preferred and name not in ordered[:4]:
            continue
        old, new = left["ops"][name], right["ops"][name]
        emit(
            f"    {name:16} {old['ms']['mean']:.3f}->{new['ms']['mean']:.3f} ms/replay "
            f"growth={op_deltas[name]:+.3f} mean_us/call={old['mean_call_us']['mean']:.2f}/"
            f"{new['mean_call_us']['mean']:.2f} side_coactive_ms="
            f"{fmt(old['side_overlap_ms']['mean'])}/{fmt(new['side_overlap_ms']['mean'])} "
            f"observed_replays={old['side_overlap_ms']['n']}/{left['replays']},"
            f"{new['side_overlap_ms']['n']}/{right['replays']}"
        )
    return {
        "rank": rank,
        "before_graph": left["id"],
        "after_graph": right["id"],
        "basis": basis,
        "device_saved_ms_per_replay": saved,
        "before_minus_after_by_field": delta,
        "ledger_error_ms": check,
        "pending_us_per_layer_off_on": roles,
        "foreground_growth_ms": op_deltas,
    }


def direction(before, after, unit):
    if before is None or after is None:
        return "unavailable"
    saved = before - after
    if abs(saved) < 1e-9:
        saved = 0
    how = "faster" if saved > 0 else "slower" if saved < 0 else "equal"
    pct = f" ({100 * abs(saved) / before:.2f}%)" if before > 0 else ""
    return f"{how} by {abs(saved):.3f} {unit}{pct}"


def print_observed_ledger(reports):
    """Account for the observed unadjusted target-time change when shape pairing is unavailable."""
    totals = []
    for report in reports:
        summed = Counter()
        for graph in report["graphs"]:
            summed.update({k: v * graph["replays"] for k, v in graph["ledger"].items()})
        totals.append(summed)
    left, right = totals
    diffs = {k: left[k] - right[k] for k in left.keys() | right.keys()}
    ordered = sorted(diffs, key=lambda k: -abs(diffs[k]))
    print("[BATCH WHY] Observed complete targets, ms/batch including batch mix and replay counts.")
    for k in ordered[:8]:
        print(f"  {k:<26} {left[k]:9.3f} -> {right[k]:9.3f}  saved {diffs[k]:+9.3f}")
    if len(ordered) > 8:
        print(f"  remaining {len(ordered) - 8} buckets saved {sum(diffs[k] for k in ordered[8:]):+.3f} ms/batch")


def explain(rank, matched, reports, services, status, details):
    """Use baseline shape frequencies and keep concurrent activity out of the exclusive ledger."""
    a, b = (r["batch"] for r in reports)
    old_span, new_span = a["first_to_last_target_ms"], b["first_to_last_target_ms"]
    old_sum, new_sum = a["target_sum_ms"], b["target_sum_ms"]
    if old_span is not None and new_span is not None:
        gaps = old_span - old_sum, new_span - new_sum
        print(
            f"[BATCH] rank={rank} observed first-to-last target {old_span:.3f} -> {new_span:.3f} ms; "
            f"{direction(old_span, new_span, 'ms/batch')}; "
            f"complete targets {a['complete_replays']} -> {b['complete_replays']}"
        )
        print(
            f"  target execution saved={old_sum - new_sum:+.3f} ms/batch; time between retained targets "
            f"saved={gaps[0] - gaps[1]:+.3f} ms/batch (draft, sampling, scheduling and any excluded replay)"
        )
        length = services[0]["uniform_output"]
        if (
            status == "same_inputs"
            and length
            and length > 1
            and all(
                s["requests"] == s["workload"].get("concurrency")
                and s["uniform_output"] == s["workload"].get("output_tokens") == length
                for s in services
            )
        ):
            print(
                f"  D batch device span / {length - 1} output intervals = "
                f"{old_span / (length - 1):.3f} -> {new_span / (length - 1):.3f} ms/interval"
            )
    if not matched:
        print("[RESULT] Comparable target-replay mean unavailable; see workload, shapes and measured batch spans.")
        print_observed_ledger(reports)
        return
    weight = sum(a["replays"] for a, _ in matched)

    def weighted(get):
        return sum(a["replays"] * get(a, b) for a, b in matched) / weight

    old = weighted(lambda a, b: metric(a, "device_ms"))
    new = weighted(lambda a, b: metric(b, "device_ms"))
    print(
        f"[RESULT] rank={rank} baseline-weighted target execution {old:.3f} -> {new:.3f} ms/replay; "
        f"{direction(old, new, 'ms/replay')}; matched replays baseline={weight}/{a['complete_replays']} "
        f"candidate={sum(y['replays'] for _, y in matched)}/{b['complete_replays']}; inputs={status}"
    )
    speed = weight * (old - new)
    counts = sum((x["replays"] - y["replays"]) * metric(y, "device_ms") for x, y in matched)
    print(
        f"  target sum saved in observed batch = same-shape execution {speed:+.3f} "
        f"+ replay count/mix {counts:+.3f} + unmatched shapes {old_sum - new_sum - speed - counts:+.3f} ms/batch"
    )
    buckets = {k for pair in matched for g in pair for k in g["ledger"]}
    times = {
        k: (
            weighted(lambda a, b, key=k: a["ledger"].get(key, 0)),
            weighted(lambda a, b, key=k: b["ledger"].get(key, 0)),
        )
        for k in sorted(buckets)
    }
    residual = old - new - sum(x - y for x, y in times.values())
    print(
        f"[WHY] Exclusive root-kernel and root-gap ledger. Saved is baseline minus candidate in ms/replay. "
        f"Reconciliation residual={residual:+.6f}."
    )
    for tag, sign in (("GAIN", 1), ("LOSS", -1)):
        ordered = sorted(
            (k for k, (x, y) in times.items() if sign * (x - y) > 1e-9),
            key=lambda k: -sign * (times[k][0] - times[k][1]),
        )
        shown = ordered if details else ordered[:5]
        for k in shown:
            x, y = times[k]
            print(f"  {tag:<4} {k:<26} {x:8.3f} -> {y:8.3f}  {x - y:+8.3f}")
        if len(ordered) > len(shown):
            print(
                f"  {tag:<4} remaining {len(ordered) - len(shown)} buckets "
                f"{sum(times[k][0] - times[k][1] for k in ordered[len(shown) :]):+.3f}"
            )
    print(
        "[TRANSFER] Baseline -> candidate, common-shape means. Background activity and intersections are non-additive."
    )
    for key in (
        "root_inline_ms",
        "inline_calls",
        "side_aiv_copy_ms",
        "side_scatter_ms",
        "ring_plan_calls",
        "resident_planner_ms",
        "ring_planner_ms",
        "metadata_d2h_ms",
        "graph_metadata_d2h_us_per_group",
        "miss_id_d2h_us_per_group",
        "miss_id_kib_per_group",
        "worker_dma_active_ms",
        "planner_end_to_A_ready_us",
        "kv_h2d_ms",
        "kv_h2d_mib",
        "h2d_hw_tasks",
        "h2d_x_root_ms",
        "old_copy_x_root_ms",
        "consumer_join_ms",
        "kv_pending_ms",
        "root_wait_in_gap_ms",
        "metadata_to_first_h2d_us",
        "expected_dma_layers",
        "verified_h2d_layers",
        "identified_h2d_active_ms",
        "all_lanes_explicit_h2d_ms",
        "dma_unknown_direction_tasks",
    ):
        mean = []
        coverage = []
        for i in (0, 1):
            vals = [(x["replays"], metric((x, y)[i], key)) for x, y in matched]
            mean.append(sum(w * v for w, v in vals) / weight if all(v is not None for _, v in vals) else None)
            group_stats = [pair[i]["metrics"][key] for pair in matched]
            observed = sum(s["n"] for s in group_stats)
            total = sum(pair[i]["replays"] for pair in matched)
            partial = sum(s["mean"] * s["n"] for s in group_stats if s["n"]) / observed if observed else None
            coverage.append(f"{observed}/{total}, observed mean={fmt(partial)}")
        note = "" if None not in mean else f"  observed baseline({coverage[0]}) candidate({coverage[1]})"
        print(f"  {key:<29} {fmt(mean[0]):>9} -> {fmt(mean[1]):>9}{note}")
    print(
        "  metadata_d2h_ms includes graph metadata and worker ID downloads. kv_h2d_ms counts KV uploads. "
        "planner_end_to_A_ready_us ends at A's device publication. A/B/C share one ID list per indexer group."
    )
    print(
        "  For the full-table path, graph_metadata_d2h_us_per_group bounds the ID copy "
        "when its byte boundary is unavailable."
    )
    print("[OPERATORS] Baseline -> candidate observed activity, ms/replay (can overlap the exclusive ledger).")
    for kind in (
        "resident_union",
        "resident_finalize",
        "resident_update",
        "ring_plan",
        "ring_union",
        "ring_finish",
        "dispatch",
        "expert_gemm",
        "combine",
        "fused_moe",
        "dynamic_quant",
        "sfa",
        "v_up",
        "allreduce",
        "allgather",
        "alltoall",
    ):
        cells = []
        for idx in (0, 1):
            total_ms = total_calls = 0.0
            for pair in matched:
                group = pair[idx]
                ops = group["ops"].get(kind)
                if ops:
                    # A family present in only a subset contributes zero calls in the remaining replays.
                    freq = pair[0]["replays"] * ops["ms"]["n"] / (weight * group["replays"])
                    total_ms += freq * ops["ms"]["mean"]
                    total_calls += freq * ops["calls"]["mean"]
            cells.append((total_ms, total_calls))
        (left_ms, lc), (right_ms, rc) = cells
        if lc or rc:
            print(
                f"  {kind:<16} {left_ms:8.3f} -> {right_ms:8.3f}  saved {left_ms - right_ms:+7.3f}  "
                f"calls/replay={lc:.1f}/{rc:.1f}"
            )


def compare_rank(rank, paths, layers, services, status, details=False, full_table_references=(False, False)):
    groups, reports = [], []
    for label, path, service, legacy in zip(("BEFORE", "AFTER"), paths, services, full_table_references):
        host_spans = defaultdict(set)
        cpu = {}
        rows, skipped = capture(path, layers, host_spans, full_table_reference=legacy, cpu_report=cpu)
        host = host_replay_counts(host_spans)
        gs = grouped(rows)
        desc = [describe(g) for g in gs]
        groups.append(gs)
        batch = batch_times(rows)
        report = {
            "path": str(path),
            "graphs": desc,
            "skipped": skipped,
            "batch": batch,
            "host_scopes": host,
            "host_dma_cpu": cpu,
        }
        if rank == 0:
            report["serving"] = service
        reports.append(report)
        if details:
            print_capture(rank, label, desc, skipped, batch, host)
        else:
            print(f"[{label}] rank={rank} target replays={len(rows)}, excluded={skipped}")
            for g in desc:
                print(
                    f"  graph={g['id']} stream={g['stream']} n={g['replays']} routes={g['route_counts']} "
                    f"DMA={g['dma_status']} KV_join={g['join_status']}"
                )
        for g in desc:
            coverage = g.get("ring_coverage")
            if not coverage:
                continue
            print(
                f"[RING] graph={g['id']} ID DMA identified in {coverage['id_groups']}/{coverage['groups']} groups, "
                f"worker ID submit to sync return={fmt(coverage['worker_id_submit_to_return_us'], 2)} us, "
                "graph metadata end to IDs ready on CPU="
                f"{fmt(coverage['graph_metadata_end_to_ids_cpu_ready_us'], 2)} us "
                f"({coverage['sync_groups']}/{coverage['groups']} groups with a matched worker sync)"
            )
            sample = g.get("ring_example")
            if sample:
                print(
                    f"  example A=L{sample['layer']} graph metadata stream/task="
                    f"{sample['graph_stream']}/{sample['first_metadata_task']}, "
                    f"first miss ID stream/task={fmt(sample['id_stream'], 0)}/{fmt(sample['first_id_task'], 0)}, "
                    f"worker stream/first KV task={sample['worker_stream']}/{fmt(sample['first_kv_task'], 0)}"
                )
    if not all(groups):
        raise ValueError(
            f"rank {rank}: complete target SFA replay missing; "
            f"baseline={reports[0]['skipped']}, candidate={reports[1]['skipped']}"
        )
    print_host_cpu(*(report["host_dma_cpu"] for report in reports))
    matches = comparisons(*groups)
    results = []
    weighted = []
    dma_weighted = []
    pending_pairs = []
    matched = []
    for i, j, basis in matches:
        a, b = reports[0]["graphs"][i], reports[1]["graphs"][j]
        result = compare(rank, a, b, basis, details)
        results.append(result)
        print(
            f"[SHAPE] rank={rank} graph {a['id']} -> {b['id']}, n={a['replays']}/{b['replays']}, "
            f"{basis}, qkv={a['qkv_shape'] or b['qkv_shape']}, TP bytes={a['tp_bytes'] or b['tp_bytes']}; "
            f"{direction(metric(a, 'device_ms'), metric(b, 'device_ms'), 'ms/replay')}; "
            f"p50 {fmt(a['metrics']['device_ms']['p50'])}->{fmt(b['metrics']['device_ms']['p50'])}, "
            f"p95 {fmt(a['metrics']['device_ms']['p95'])}->{fmt(b['metrics']['device_ms']['p95'])} ms"
        )
        if basis != "structure_only_unverified_batch" and not status.startswith("different_"):
            matched.append((a, b))
            item = (a["replays"], result["device_saved_ms_per_replay"])
            weighted.append(item)
            pending = metric(a, "kv_pending_ms"), metric(b, "kv_pending_ms")
            if None not in pending:
                pending_pairs.append((item[0], *pending))
            if a["route"] == "background_sfa_copy" and (b["route"] == "host_DMA_scatter" or b["route"] in RING_ROUTES):
                dma_weighted.append(item)
    weight = sum(w for w, _ in weighted)
    common = sum(w * x for w, x in weighted) / weight if weight else None
    dma_weight = sum(w for w, _ in dma_weighted)
    dma_common = sum(w * x for w, x in dma_weighted) / dma_weight if dma_weight else None
    explain(rank, matched, reports, services, status, details)
    if not matches:
        print(
            "  No unique compatible pair. Inspect per-capture graph, DCP path, batch evidence and replay counts above."
        )
        old_dcp, new_dcp = ({g["dcp"] for g in r["graphs"]} for r in reports)
        if old_dcp and new_dcp and old_dcp.isdisjoint(new_dcp):
            print(
                f"  Attention backend also changed: {sorted(old_dcp)} -> {sorted(new_dcp)}. "
                "Batch measurements include both the DCP and retrieval changes."
            )
    elif any(m[2] == "structure_only_unverified_batch" for m in matches):
        print("  Structure-only delta is descriptive. Padded batch size is missing from both matching anchors.")
    pending_weight = sum(p[0] for p in pending_pairs)
    before_pending = sum(w * old for w, old, _ in pending_pairs) / pending_weight if pending_weight else None
    after_pending = sum(w * new for w, _, new in pending_pairs) / pending_weight if pending_weight else None
    return {
        "rank": rank,
        "before": reports[0],
        "after": reports[1],
        "comparisons": results,
        "common_shape_saved_ms_per_target_replay": common,
        "matched_weight": weight,
        "dma_contrast_saved_ms_per_target_replay": dma_common,
        "dma_contrast_weight": dma_weight,
        "pending_before_ms_per_replay": before_pending,
        "pending_after_ms_per_replay": after_pending,
        "pending_matched_weight": pending_weight,
    }


class DmaBatchCall(NamedTuple):
    pid: object
    tid: object
    begin: int
    end: int
    connection: int


class DmaLaneTask(NamedTuple):
    begin: int
    end: int
    task: int
    kind: str
    connection: int
    size: int
    direction: str


def dma_connection(args):
    for key in ("connection_id", "Connection Id", "Connection ID", "connectionId"):
        value = device_id(args.get(key))
        if value >= 0 and value not in BAD_ID:
            return value
    return -1


def host_device_flow_key(event):
    if event.get("cat") != "HostToDevice":
        return None
    key = event.get("id", event.get("id2"))
    return (str(event.get("scope", "")), str(key)) if key is not None else None


CPU_FRAME = re.compile(
    r"((?:lmcache_ascend/v1/npu_connector/(?:host_dma|sparse_graph)|lmcache/v1/rpc/storage_import|"
    r"vllm_ascend/(?:compilation/sfa_full_graph|worker/block_table)))"
    r"\.py(?:\(\d+\):\s*|:\d+\s*\(|[\x22\x27],\s*line \d+,\s*in\s+)(?:\w+\.)*(\w+)"
)
CPU_PHASES = {
    ("host_dma", "prepare_ring_source"): "producer: prepare ring source",
    ("host_dma", "_descriptor_words"): "build K/PE chunk address rows",
    ("host_dma", "source_descriptor"): "per-layer source descriptor",
    ("host_dma", "source_addresses"): "look up/build source addresses",
    ("host_dma", "_addresses"): "look up/build source addresses",
    ("storage_import", "load_host_rows"): "load CPU chunk base addresses",
    ("host_dma", "prepare_upload"): "prepare batch address table",
    ("host_dma", "upload"): "publish/upload batch address table",
    ("sfa_full_graph", "bind_sources"): "graph source binding (shared)",
    ("sparse_graph", "bind_batch"): "layer source binding (shared)",
    ("block_table", "ring_scratch_signature"): "check ring scratch layout",
}
CPU_APIS = {
    "aclrtmemcpybatchasync": "batch",
    "aclrtmemcpybatchasyncv2": "batch",
    "aclrtmemcpyasync": "copy",
    "aclrtvaluewrite": "write",
    "aclrtlaunchhostfunc": "callback",
}


class HostDmaCpu:
    def __init__(self, *, apis_only=False):
        self.apis_only = apis_only
        self.scopes = defaultdict(set)
        self.apis = defaultdict(set)
        self.open_calls = {}
        self.thread_ids = {}
        self.flow_starts = []
        self.flow_ends = defaultdict(lambda: defaultdict(set))
        self.kv_tasks, self.ready_tasks = set(), set()

    def observe(self, event, name, args):
        phase = event.get("ph")
        if phase not in ("B", "E", "X"):
            return
        track = event.get("pid"), event.get("tid")
        if phase == "E":
            if track not in self.open_calls:
                return
            frame = self.open_calls[track].pop()
            if not self.open_calls[track]:
                del self.open_calls[track]
            if frame is None:
                return
            labels, api, lo, conn, thread_id = frame
            hi = ns(event["ts"])
            if api and conn < 0:
                conn = dma_connection(args)
        else:
            api = None
            if name.startswith(("AscendCL@aclrt", "aclrt")):
                api = CPU_APIS.get(name.rsplit("@", 1)[-1].lower())
            stack = None
            if not self.apis_only and event.get("cat") == "cpu_op":
                stack = args.get("Call stack") or args.get("Call Stack")
            labels = set()
            if not self.apis_only and (".py" in name or stack):
                sample = str(stack) if stack else name
                if isinstance(stack, list):
                    sample = "\n".join(str(entry) for entry in stack)
                for module, fn in CPU_FRAME.findall(sample.replace("\\", "/")):
                    tag = CPU_PHASES.get((module.rsplit("/", 1)[-1], fn))
                    if tag:
                        labels.add(tag + " [stack-linked CPU ops]" if stack else tag)
            if not api and not labels:
                if phase == "B" and track in self.open_calls:
                    self.open_calls[track].append(None)
                return
            lo = ns(event["ts"])
            conn = dma_connection(args) if api else -1
            thread_id = args.get("Thread Id", track[1])
            if phase == "B":
                self.open_calls.setdefault(track, []).append((labels, api, lo, conn, thread_id))
                return
            if "dur" not in event:
                return
            hi = lo + ns(event["dur"])
        if hi < lo:
            return
        call = DmaBatchCall(*track, lo, hi, conn)
        if str(thread_id) != str(track[1]):
            self.thread_ids[call] = str(thread_id)
        for label in labels:
            self.scopes[label].add(call)
        if api:
            self.apis[api].add(call)

    def capture_flows(self, source, pid, lanes):
        # Piggyback on the existing control pass. Keep just flow starts inside relevant host calls.
        by_thread = defaultdict(list)
        for api in ("batch", "copy", "write"):
            for c in self.apis[api]:
                by_thread[c.pid, c.tid].append((c.begin, c.end + 1))
        active = {k: Intervals(v) for k, v in by_thread.items()}
        for event in source:
            if event.get("cat") == "HostToDevice":
                track = event.get("pid"), event.get("tid")
                if event.get("ph") == "s" and track in active and active[track].includes(ns(event["ts"])):
                    self.flow_starts.append(event)
                elif event.get("ph") == "f" and track[0] == pid:
                    lane = device_id((event.get("args") or {}).get("Physic Stream Id", track[1]))
                    key = host_device_flow_key(event)
                    if lane in lanes and key is not None:
                        self.flow_ends[lane][pid, ns(event["ts"])].add(key)
            yield event

    def link_ring(self, pid, submissions=None, probes=()):
        coverage = {}
        probe_keys = {(t.stream, t.start, t.end, t.task) for t in probes}
        for tasks, kind, calls in (
            (
                self.kv_tasks.union(probes) if probes else self.kv_tasks,
                "MEMCPY_ASYNC",
                self.apis["batch"] | self.apis["copy"],
            ),
            (self.ready_tasks, "MEM_WRITE_VALUE", self.apis["write"]),
        ):
            by_stream = defaultdict(list)
            for t in tasks:
                by_stream[t.stream].append(DmaLaneTask(t.start, t.end, t.task, kind, t.connection, t.size, t.direction))
            matched = 0
            for lane, rows in by_stream.items():
                owners = match_dma_batches(
                    (), pid, rows, calls, self.flow_ends[lane], host_flows=self.flow_starts, kinds={kind}
                )
                if submissions is not None:
                    submissions.update(((lane, t.begin, t.end, t.task), c) for t, c in owners.items())
                if probe_keys and kind == "MEMCPY_ASYNC":
                    owners = {t: c for t, c in owners.items() if (lane, t.begin, t.end, t.task) not in probe_keys}
                matched += len(owners)
                for call in set(owners.values()):
                    if kind == "MEM_WRITE_VALUE":
                        label = "ring KV ready publish (linked)"
                    elif call in self.apis["batch"]:
                        label = "ring KV H2D batch submit (linked)"
                    else:
                        label = "ring KV H2D scalar submit (linked)"
                    self.scopes[label].add(call)
            coverage["KV DMA tasks" if kind in DMA else "ready writes"] = [
                matched,
                len(self.kv_tasks) if kind in DMA else len(self.ready_tasks),
            ]
        return coverage

    def summary(self, candidates, kept, caller_before=None):
        targets, retained = span(kept), set(kept)
        pairs = [
            (a.end, b.start)
            for a, b in zip(candidates, candidates[1:])
            if a in retained and b in retained and a.end <= b.start
        ]
        gaps = Intervals(pairs)
        report = {"targets": len(kept), "gaps": len(pairs), "stages": {}}
        scopes = {
            **self.scopes,
            "ACL batch submit (rank-wide)": self.apis["batch"],
            "ACL host callback submit (rank-wide)": self.apis["callback"],
        }
        for tag, calls in scopes.items():
            if not calls:
                continue
            wall = Intervals((c.begin, c.end) for c in calls)
            durations = sorted((c.end - c.begin) / 1000 for c in calls)
            row = dict(
                calls=len(calls),
                p50_us=statistics.median(durations),
                p95_us=fraction(durations, 0.95),
                wall_ms=wall.prefix[-1] / 1e6,
                target_ms=wall.intersect(targets) / 1e6,
                gap_ms=wall.intersect(gaps) / 1e6,
            )
            if caller_before is not None:
                before = defaultdict(list)
                for c in calls:
                    tid = self.thread_ids.get(c, str(c.tid))
                    if tid in caller_before:
                        before[tid].append((c.begin, c.end))
                row["caller_before_submit_ms"] = (
                    sum(Intervals(v).intersect(caller_before[tid]) for tid, v in before.items()) / 1e6
                )
            report["stages"][tag] = row
        return report


def print_host_cpu(old, new):
    def per(value, n):
        return fmt(value / n) if value is not None and n else "n/a"

    print("[HOST CPU] baseline/type3, each column is measured on its own capture")
    caller = "caller_before_submit_ms" if any("linked_gaps" in cap for cap in (old, new)) else None
    print(
        "  phase                                      calls    p50/p95 us per call    wall ms/capture"
        "    in target ms/replay    in gap ms/gap" + ("    submit thread before launch ms/linked gap" if caller else "")
    )
    for tag in sorted(old["stages"].keys() | new["stages"].keys()):
        cells = []
        for cap in (old, new):
            row = cap["stages"].get(tag, {})
            cells.append(
                (
                    str(row.get("calls", "n/a")),
                    f"{fmt(row.get('p50_us'), 2)},{fmt(row.get('p95_us'), 2)}",
                    fmt(row.get("wall_ms")),
                    per(row.get("target_ms"), cap["targets"]),
                    per(row.get("gap_ms"), cap["gaps"]),
                    per(row.get(caller), cap.get("linked_gaps")) if caller else "",
                )
            )
        print(f"  {tag:<42} " + "   ".join(f"{a}/{b}" for a, b in zip(*cells) if a or b))
    for label, cap in (("baseline", old), ("type3", new)):
        if "links" in cap and any(n for _, n in cap["links"].values()):
            print(
                f"  {label} host links to identified ring device tasks (matched/identified): "
                + ", ".join(f"{kind} {a}/{b}" for kind, (a, b) in cap["links"].items())
            )
        seen = {tag.split(" [", 1)[0] for tag in cap["stages"]}
        missing = [
            tag
            for tag in (
                "producer: prepare ring source",
                "build K/PE chunk address rows",
                "graph source binding (shared)",
            )
            if tag not in seen
        ]
        if missing:
            print(f"  {label} unattributed (n/a): " + ", ".join(missing))
    print(
        "  Native KV pack time=n/a (unmarked CPU worker). Rows can nest. "
        "Intersections count observed wall time. Service TPOT uses request timing."
    )


def dma_gap_events(paths):
    for path in paths:
        yield from events(path)


def dma_gap_observations(paths, lane):
    wanted = set(DMA) | set(CONTROLS) | CORE | {"COMMUNICATION"}
    hardware, physical = set(), set()
    endpoints, rows = defaultdict(set), defaultdict(set)
    other_dma, other_h2d = defaultdict(list), defaultdict(list)
    batches, open_batches = set(), defaultdict(list)

    def observe():
        for event in dma_gap_events(paths):
            args = event.get("args") or {}
            pid, tid, phase = event.get("pid"), event.get("tid"), event.get("ph")
            api_lane = (pid, tid)
            stream = device_id(args.get("Physic Stream Id", tid))
            if stream == lane and args.get("Task Type"):
                wanted.add(args["Task Type"])
            if phase == "f" and stream == lane:
                key = host_device_flow_key(event)
                if key is not None:
                    endpoints[pid, ns(event["ts"])].add(key)
            name = event.get("name", "").lower().rsplit("@", 1)[-1]
            is_batch = name in ("aclrtmemcpybatchasync", "aclrtmemcpybatchasyncv2") and "Task Type" not in args
            if is_batch and phase == "X" and "dur" in event:
                lo = ns(event["ts"])
                batches.add(DmaBatchCall(pid, tid, lo, lo + ns(event["dur"]), dma_connection(args)))
            elif phase == "B" and (is_batch or api_lane in open_batches):
                open_batches[api_lane].append((ns(event["ts"]), dma_connection(args)) if is_batch else None)
            elif phase == "E" and api_lane in open_batches:
                begin = open_batches[api_lane].pop()
                if begin:
                    conn = begin[1] if begin[1] >= 0 else dma_connection(args)
                    batches.add(DmaBatchCall(pid, tid, begin[0], ns(event["ts"]), conn))
                if not open_batches[api_lane]:
                    del open_batches[api_lane]
            yield event

    print(f"[DMA GAPS] reading stream {lane} device tasks and host batch calls", file=sys.stderr, flush=True)
    for pid, stream, kind, name, args, begin, end in device_events(paths[0], wanted, hardware, source=observe()):
        if end < begin:
            continue
        if stream != lane:
            if kind in DMA:
                other_dma[pid].append((begin, end))
                if copy_dir(name, args) == "H2D":
                    other_h2d[pid].append((begin, end))
            continue
        if "Physic Stream Id" in args:
            physical.add(pid)
        size = (
            next(
                (
                    n
                    for k in ("Size(Bytes)", "size(Byte)", "Bytes", "bytes", "Copy Size", "copy_size")
                    if (n := device_id(args.get(k))) >= 0
                ),
                -1,
            )
            if kind in DMA
            else -1
        )
        rows[pid].add(
            DmaLaneTask(
                begin,
                end,
                device_id(args.get("Task Id")),
                kind,
                dma_connection(args),
                size,
                copy_dir(name, args) if kind in DMA else "",
            )
        )
    devices = [p for p in rows.keys() & (physical | hardware) if any(t.kind in DMA for t in rows[p])]
    if len(devices) != 1:
        raise ValueError(
            f"stream {lane}: found DMA tasks on {len(devices)} device tracks; "
            "select a single rank and physical DMA stream"
        )
    pid = devices[0]
    return pid, sorted(rows[pid]), batches, endpoints, Intervals(other_dma[pid]), Intervals(other_h2d[pid])


def match_dma_batches(paths, pid, rows, batches, endpoints, *, host_flows=None, kinds=DMA):
    by_connection, by_thread = defaultdict(set), defaultdict(list)
    for b in batches:
        if b.connection >= 0:
            by_connection[b.connection].add(b)
        by_thread[b.pid, b.tid].append(b)
    starts, latest_end = {}, {}
    for thread, calls in by_thread.items():
        calls.sort(key=lambda b: (b.begin, b.end))
        starts[thread] = [b.begin for b in calls]
        latest_end[thread] = list(accumulate((call.end for call in calls), max))
    owners = {}
    need = set()
    for t in rows:
        if t.kind not in kinds:
            continue
        candidates = by_connection.get(t.connection, ())
        if len(candidates) == 1:
            b = next(iter(candidates))
            if b.begin <= t.begin + SKEW_NS:
                owners[t] = b
        if t not in owners:
            need.update(endpoints.get((pid, t.begin), ()))
    if not need or not batches:
        return owners
    if host_flows is None:
        print(
            "[DMA GAPS] matching remaining device tasks through explicit HostToDevice flows",
            file=sys.stderr,
            flush=True,
        )
        host_flows = dma_gap_events(paths)
    host_anchors = defaultdict(set)
    for event in host_flows:
        if event.get("ph") != "s":
            continue
        key = host_device_flow_key(event)
        if key not in need:
            continue
        thread = (event.get("pid"), event.get("tid"))
        if thread not in starts:
            continue
        instant = ns(event["ts"])
        calls = by_thread[thread]
        right = bisect.bisect_right(starts[thread], instant)
        left = bisect.bisect_left(latest_end[thread], instant, hi=right)
        # Retain every enclosing call so nested scopes and shared boundaries stay ambiguous.
        host_anchors[key].update(call for call in calls[left:right] if instant <= call.end)
    for t in rows:
        if t.kind not in kinds or t in owners:
            continue
        candidates = set().union(*(host_anchors.get(k, ()) for k in endpoints.get((pid, t.begin), ())))
        if len(candidates) == 1:
            b = candidates.pop()
            if b.begin <= t.begin + SKEW_NS:
                owners[t] = b
    return owners


def report_dma_gap_timeline(paths, lane):
    pid, rows, batches, endpoints, other_dma, other_h2d = dma_gap_observations(paths, lane)
    owners = match_dma_batches(paths, pid, rows, batches, endpoints)
    copies = [t for t in rows if t.kind in DMA]
    by_batch = defaultdict(list)
    for t, b in owners.items():
        by_batch[b].append(t)
    matched_gaps, in_call, after_call = [], 0, 0
    other_dma_in_gap = other_h2d_in_gap = 0
    other_batch = unlinked = across_control = same_connection = 0
    other_pairs = unknown_pairs = control_pairs = 0
    previous, covered_until, intervening = None, 0, False
    for t in rows:
        if t.kind not in DMA:
            intervening = True
            continue
        if previous is not None:
            gap = max(0, t.begin - covered_until)
            b, last = owners.get(t), owners.get(previous)
            if intervening:
                across_control += gap
                control_pairs += 1
            elif b is not None and b == last:
                matched_gaps.append(gap)
                past = max(0, t.begin - max(covered_until, b.end))
                after_call += past
                in_call += gap - past
                if gap:
                    other_dma_in_gap += other_dma.overlap(covered_until, t.begin)
                    other_h2d_in_gap += other_h2d.overlap(covered_until, t.begin)
            elif b is not None and last is not None:
                other_batch += gap
                other_pairs += 1
            else:
                unlinked += gap
                unknown_pairs += 1
                if previous.connection >= 0 and previous.connection == t.connection:
                    same_connection += gap
        previous, covered_until, intervening = t, max(covered_until, t.end), False

    def percentile_us(values, percent):
        if not values:
            return "n/a"
        data = sorted(values)
        return f"{data[math.ceil(len(data) * percent / 100) - 1] / 1000:.3f}"

    print(
        f"[DMA GAPS] stream={lane} copies={len(copies)} linked_copies={len(owners)} "
        f"linked_batches={len(by_batch)} host_batch_scopes_in_trace={len(batches)}"
    )
    total_gap = sum(matched_gaps)
    print(
        f"  within linked batch: adjacent_pairs={len(matched_gaps)} "
        f"total_ms={fmt(total_gap / 1e6 if matched_gaps else None)} "
        f"gap_p50/p95_us={percentile_us(matched_gaps, 50)}/{percentile_us(matched_gaps, 95)}"
    )
    if matched_gaps:
        print(
            f"    while batch API still open={in_call / 1e6:.3f} ms; "
            f"after batch API returned={after_call / 1e6:.3f} ms "
            f"({fmt(100 * after_call / total_gap if total_gap else None, 1)}% of linked gap time)"
        )
        print(
            f"    other streams on the same device show DMA during {other_dma_in_gap / 1e6:.3f} ms of linked gaps "
            f"(explicitly tagged H2D overlaps {other_h2d_in_gap / 1e6:.3f} ms)"
        )
    print(
        "  between distinct linked batches (no intervening device task): "
        f"{other_batch / 1e6:.3f} ms ({other_pairs} pairs)"
    )
    print(
        "  across a device control/other task (includes layer or replay boundaries): "
        f"{across_control / 1e6:.3f} ms ({control_pairs} pairs)"
    )
    print(
        f"  adjacent device copies with unverified batch ownership: {unlinked / 1e6:.3f} ms ({unknown_pairs} pairs); "
        f"of which same device connection_id: {same_connection / 1e6:.3f} ms"
    )
    if by_batch:
        host_durations = [b.end - b.begin for b in by_batch]
        spans = [max(t.end for t in children) - min(t.begin for t in children) for children in by_batch.values()]
        print(
            f"  linked batches: median copies/batch={statistics.median(map(len, by_batch.values())):g} "
            f"host API p50/p95_us={percentile_us(host_durations, 50)}/{percentile_us(host_durations, 95)} "
            f"observed first-to-last device copy p50/p95_us={percentile_us(spans, 50)}/{percentile_us(spans, 95)}"
        )
        rates = []
        for children in by_batch.values():
            elapsed = max(t.end for t in children) - min(t.begin for t in children)
            if elapsed > 0 and all(t.direction == "H2D" and t.size > 0 for t in children):
                rates.append(sum(t.size for t in children) / elapsed)
        print(
            "  linked H2D payload / observed device span: "
            f"median_GB/s={fmt(statistics.median(rates) if rates else None)} "
            f"sized_H2D_batches={len(rates)}"
        )
    print(
        "  Times cover the selected capture. A gap before API return can include device wait. "
        "A gap after return is downstream of that host call. Missing links stay unassigned."
    )
    return bool(matched_gaps)


def report_dma_gaps(path, lane):
    if report_dma_gap_timeline([path], lane):
        return
    worker = worker_directory(path)
    if worker is None or path.name not in ("trace_view.json", "trace_view.json.gz"):
        return
    sources = {
        p.parent
        for p in worker.glob("PROF_*/mindstudio_profiler_output/msprof_*.json*")
        if p.is_file() and p.name.endswith((".json", ".json.gz"))
    }
    if len(sources) == 1:
        folder = sources.pop()
        files = sorted(
            p for p in folder.glob("msprof_*.json*") if p.is_file() and p.name.endswith((".json", ".json.gz"))
        )
        print(
            f"[DMA GAPS] checking the native MindStudio export ({len(files)} timeline files from {folder})", flush=True
        )
        try:
            report_dma_gap_timeline(files, lane)
        except ValueError as error:
            print(f"[DMA GAPS] native timeline unavailable: {error}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", nargs="?", help="rank-0 capture with the feature OFF")
    parser.add_argument("after", nargs="?", help="rank-0 capture with the feature ON")
    parser.add_argument("--before", dest="before_named", metavar="RANK0_DIR", help="explicit feature-OFF capture")
    parser.add_argument(
        "--after", dest="after_named", metavar="RANK0_DIR", help="rank-0 candidate directory, or latest"
    )
    parser.add_argument("--profile-root", type=Path, default=Path("vllm_profile/D_dp0"))
    parser.add_argument("--ranks", type=int, nargs="+", default=[0], help="worker ranks to compare (default: 0)")
    parser.add_argument(
        "--details", action="store_true", help="print full device, per-shape DMA and operator breakdowns"
    )
    parser.add_argument(
        "--between-only",
        action="store_true",
        help="attribute the time between complete target replays in one pass per trace",
    )
    parser.add_argument(
        "--dma-gaps", type=int, metavar="STREAM", help="inspect gaps on one physical DMA stream of --after"
    )
    parser.add_argument(
        "--list-ranks", action="store_true", help="print capture membership and export status, then exit"
    )
    parser.add_argument(
        "--rank-skew-seconds",
        type=float,
        default=5,
        help="maximum filename timestamp skew for discovery without a manifest (default: 5)",
    )
    parser.add_argument(
        "--export-missing",
        action="store_true",
        help="use torch_npu to export only matched raw workers that have no trace yet",
    )
    parser.add_argument("--off-result", type=Path, help="matching decode client result.json")
    parser.add_argument("--on-result", type=Path, help="matching decode client result.json")
    parser.add_argument("--layers", type=int, default=78, help="target SFA layers, default GLM-5.3 78")
    parser.add_argument("--json", type=Path, help="also save per-rank, per-graph and per-layer statistics")
    args = parser.parse_args(argv)
    if args.dma_gaps is not None:
        if args.dma_gaps < 0 or args.between_only or args.before or args.after or args.before_named:
            parser.error("Use --dma-gaps STREAM --after CAPTURE for one exported rank trace.")
        trace = resolve_input(args.after_named or AFTER, args.profile_root, require_rank0=False)
        if not trace.is_file():
            raise ValueError(f"{trace}: expected an exported trace_view.json")
        report_dma_gaps(trace, args.dma_gaps)
        return
    if args.layers < 2 or any(r < 0 for r in args.ranks):
        parser.error("--layers must be at least 2 and --ranks must be nonnegative")
    if not math.isfinite(args.rank_skew_seconds) or args.rank_skew_seconds < 0:
        parser.error("--rank-skew-seconds must be finite and nonnegative")
    ranks = sorted(set(args.ranks))
    if (args.before or args.after) and (args.before_named or args.after_named):
        parser.error("Use --before and --after together, or pass the two worker paths positionally.")
    selectors = (args.before_named or args.before or BEFORE, args.after_named or args.after or AFTER)
    seeds = [resolve_input(s, args.profile_root) for s in selectors]
    full_table_references = [bool(worker_directory(s) and worker_directory(s).name == AFTER) for s in seeds]
    if seeds[0] == seeds[1] or (
        worker_directory(seeds[0]) and worker_directory(seeds[0]) == worker_directory(seeds[1])
    ):
        parser.error("before and after resolve to the same capture")
    manifests = [manifest_for(path, explicit) for path, explicit in zip(seeds, (args.off_result, args.on_result))]
    skew = timedelta(seconds=args.rank_skew_seconds)
    cohorts = [discover_workers(path, meta, ranks, skew) for path, (meta, _) in zip(seeds, manifests)]
    for rank in ranks:
        left, right = (c[rank] for c in cohorts)
        if left.directory and left.directory == right.directory:
            for cohort in cohorts:
                w = cohort[rank]
                cohort[rank] = Worker(w.directory, None, "same_worker_in_both_runs", w.source)
    show_workers(cohorts, ranks)
    if args.list_ranks:
        return
    if args.export_missing:
        export_missing_workers(cohorts, ranks)
    if args.between_only:
        gap_reports = {}
        for rank in ranks:
            pair = [c[rank] for c in cohorts]
            if not all(w.trace for w in pair):
                raise ValueError(f"rank {rank}: missing exported trace for between-target analysis")
            gap_reports[rank] = compare_between(rank, [w.trace for w in pair], args.layers)
        if args.json:
            args.json.write_text(json.dumps(gap_reports, indent=2) + "\n", encoding="utf-8")
        return
    services = [serving(meta, file) for meta, file in manifests]
    status = workload_status(*services)
    print(f"[WORKLOAD] {status}. Graph IDs are process-local. Device time is ms/target replay.")
    by_rank, issues = {}, {}
    for rank in ranks:
        before, after = (c[rank] for c in cohorts)
        if not (before.trace and after.trace):
            issues[rank] = f"before={before.status}, after={after.status}"
            print(f"[SKIP] rank={rank} {issues[rank]}", flush=True)
            continue
        try:
            by_rank[rank] = compare_rank(
                rank, (before.trace, after.trace), args.layers, services, status, args.details, full_table_references
            )
        except (OSError, ValueError) as error:
            issues[rank] = str(error)
            print(f"[SKIP] rank={rank} {error}", file=sys.stderr, flush=True)
    if any(w.status == "raw_only" for c in cohorts for w in c.values()):
        print("[RAW] Reuse the raw workers with --export-missing in the torch_npu environment.")
    print(
        f"[RANK SUMMARY] read rank pairs={len(by_rank)}/{len(ranks)}; "
        "each row is ms/target replay, saved = before - after"
    )
    print("  rank   device_saved   DMA_contrast_saved   KV_pending_before   KV_pending_after   matched_weight")
    for rank, report in by_rank.items():
        print(
            f"  {rank:>4} {fmt(report['common_shape_saved_ms_per_target_replay']):>14} "
            f"{fmt(report['dma_contrast_saved_ms_per_target_replay']):>20} "
            f"{fmt(report['pending_before_ms_per_replay']):>19} {fmt(report['pending_after_ms_per_replay']):>18} "
            f"{report['matched_weight']:>16}"
        )
    for label, service in zip(("BEFORE", "AFTER"), services):
        workload = service["workload"]
        print(
            f"[SERVICE] {label} request_E2E_ms={fmt(service['e2e_ms']['mean'])} "
            f"TPOT_ms/output_token={fmt(service['tpot_ms_per_output_token']['mean'])} "
            f"observed_TPOT_requests={service['tpot_ms_per_output_token']['n']}/{service['requests']} "
            f"prefix_tokens={workload.get('prefix_tokens', 'n/a')} requested_output_per_request="
            f"{workload.get('output_tokens', 'n/a')} actual_output_total={fmt(service['actual_tokens_total'], 0)}"
        )
    same_batch = status == "same_inputs" and all(
        s["requests"] == s["workload"].get("concurrency")
        and s["uniform_output"] == s["workload"].get("output_tokens")
        and s["requests"] > 0
        and s["uniform_output"]
        for s in services
    )
    if same_batch and all(s["e2e_ms"]["n"] == s["requests"] for s in services):
        old, new = (s["e2e_ms"]["mean"] for s in services)
        print(
            f"[REQUEST E2E] Same input batch, mean request including P and D: "
            f"{old:.3f} -> {new:.3f} ms/request; {direction(old, new, 'ms/request')}"
        )
    verified_tpot = same_batch and all(s["tpot_ms_per_output_token"]["n"] == s["requests"] for s in services)
    service_saved = diff(*(s["tpot_ms_per_output_token"]["mean"] for s in services)) if verified_tpot else None
    print(
        f"[TPOT] same-input service saved={fmt(service_saved)} ms/output token; "
        + (
            f"10 ms target met={service_saved >= 10}"
            if verified_tpot
            else "pending request first-token/finish timestamps and matched workload"
        )
    )
    print(
        "  Coactive time is timeline intersection. Net device gain uses the complete target replay span. "
        "Metadata-to-first-H2D includes worker wake-up, pack, submission and DMA queueing."
    )
    if args.json:
        output = {
            **by_rank.get(0, {}),
            "other_ranks": {rank: report for rank, report in by_rank.items() if rank != 0},
            "requested_ranks": ranks,
            "analyzed_ranks": sorted(by_rank),
            "rank_issues": issues,
            "workers": {
                label: {
                    r: {
                        **w._asdict(),
                        "directory": str(w.directory) if w.directory else None,
                        "trace": str(w.trace) if w.trace else None,
                    }
                    for r, w in cohort.items()
                }
                for label, cohort in zip(("before", "after"), cohorts)
            },
            "workload": status,
            "service_saved_ms_per_output_token": service_saved,
        }
        args.json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[JSON] {args.json.resolve()}")
    if not by_rank:
        raise ValueError("No requested rank yielded two usable target captures; see [WORKERS] and [SKIP].")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, UnicodeError) as error:
        sys.exit(f"[ERROR] {error}")
