#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-NPU GLM K/PE copy benchmark. No model, cluster, or installed build changes.

python -u tools/bench_sfa_transfer.py --device 0
Rows are the total useful misses for one layer and rank, not the padded ID capacity.
All raw methods consume prepared addresses. Type 2 starts at the device IDs and
ends at the final slots, including the host round trip. D2D_local uses an HBM mirror.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

WIDTH, CHUNK, PAGE = 4096, 1024, 128
PLANES = (1024, 128)  # bytes per BF16 K / PE row
ROW = sum(PLANES)
LAYOUTS = ("contiguous", "per_request", "gather", "scattered")
H2D, D2D = 1, 3  # aclrtMemcpyKind
PTR, SIZE, INT = C.c_void_p, C.c_size_t, C.c_int32


@dataclass
class Plan:
    ids: np.ndarray
    counts: np.ndarray
    slots: np.ndarray
    bases: np.ndarray
    src: np.ndarray
    dst: np.ndarray

    def chunks(self, ptr, history):
        """Chunk pointers for the serving kernel and CPU packer, [lane, chunk, plane]."""
        start = self.bases[:, None] + np.arange(0, history, CHUNK, dtype=np.int64)
        return np.stack((ptr + start * PLANES[0], ptr + len(self.ids) * history * PLANES[0] + start * PLANES[1]), -1)

    def ranges(self, src, dest, history):
        """Fuse a run iff both endpoints advance by one row, independently for each plane."""
        split = np.flatnonzero((np.diff(self.src) != 1) | (np.diff(self.dst) != 1)) + 1
        first = np.r_[0, split]
        lengths = np.diff(np.r_[first, len(self.src)])
        sources = (src, src + len(self.ids) * history * PLANES[0])
        parts = []
        for base, target, width in zip(sources, dest, PLANES):
            parts.append((target + width * self.dst[first], base + width * self.src[first], lengths * width))
        # Keep each pointer vector contiguous for aclrtMemcpyBatchAsync.
        return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.uintp)


def make_plan(layout, rows, requests, history, seed, turn=0):
    if layout not in LAYOUTS or requests <= 0 or history <= 0 or history % CHUNK:
        raise ValueError("invalid layout or history (must be a positive multiple of 1024)")
    if not 1 <= rows <= requests * min(WIDTH, history):
        raise ValueError("rows must fit the combined source and scratch capacities")
    counts = (rows // requests + (np.arange(requests) < rows % requests)).astype(np.int32)
    starts = np.cumsum(counts, dtype=np.int64) - counts
    # Vary the source working set between samples, keeping identical addresses
    # across methods within a sample. No table building goes into the raw timers.
    if layout == "contiguous":
        bases = starts + (turn * rows) % (requests * history - history - int(starts[-1]) + 1)
    else:
        bases = np.arange(requests, dtype=np.int64) * history
    ids = np.full((requests, WIDTH), -1, dtype=np.int32)
    slots = np.full((requests, WIDTH), -1, dtype=np.int64)
    rng, dst_rng = np.random.default_rng([seed, turn]), np.random.default_rng(seed + 1)
    for lane, n in enumerate(counts):
        if layout in ("contiguous", "per_request"):
            shift = (turn * int(n)) % (history - int(n) + 1) if layout == "per_request" or requests == 1 else 0
            ids[lane, :n] = shift + np.arange(n)
        else:
            ids[lane, :n] = np.sort(rng.choice(history, n, replace=False))
        if layout == "scattered":
            slots[lane, :n] = lane * WIDTH + dst_rng.choice(WIDTH, n, replace=False)
        elif layout == "per_request":
            slots[lane, :n] = lane * WIDTH + np.arange(n)
        else:
            slots[lane, :n] = starts[lane] + np.arange(n)
    valid = ids >= 0
    return Plan(ids, counts, slots, bases, (bases[:, None] + ids)[valid], slots[valid])


# Native submission for both comparison arms. A Python call per K/PE segment
# would mostly benchmark ctypes. No CANN headers, link flags or pip install.
SUBMIT = r"""
#include <stddef.h>
typedef int (*Copy)(void *, size_t, const void *, size_t, int, void *);
extern "C" int submit(Copy copy, void **dst, const void **src, const size_t *sizes,
                      size_t count, int kind, void *stream) {
    for (size_t i = 0; i < count; ++i) {
        int rc = copy(dst[i], sizes[i], src[i], sizes[i], kind, stream);
        if (rc) return rc;
    }
    return 0;
}
"""


def compile_submitter(folder):
    path = Path(folder) / "submit.so"
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("a C++ compiler is required for the native ACL submission loop")
    subprocess.run(
        [compiler, "-O3", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(path)], input=SUBMIT, text=True, check=True
    )
    return C.CDLL(str(path)).submit


class BatchAttr(C.Structure):
    # aclrtMemcpyBatchAttr from acl_rt.h. Each location is {uint32_t id, enum type}.
    _fields_ = [
        ("dst_id", C.c_uint32),
        ("dst_type", INT),
        ("src_id", C.c_uint32),
        ("src_type", INT),
        ("reserved", C.c_uint8 * 16),
    ]


def checked(rc, fn, args):
    if rc:
        raise RuntimeError(f"{fn.__name__} rc={rc}")
    return rc


class Runtime:
    def __init__(self, stack, folder):
        self.libs = [C.CDLL("libascendcl.so")]
        with suppress(OSError):
            self.libs.append(C.CDLL("libacl_rt.so"))
        for name, types in {
            "MallocHost": [PTR, SIZE],
            "FreeHost": [PTR],
            "HostRegister": [PTR, C.c_uint64, INT, PTR],
            "HostUnregister": [PTR],
            "StreamGetId": [PTR, PTR],
            "SynchronizeStream": [PTR],
            "CreateEventWithFlag": [PTR, C.c_uint32],
            "DestroyEvent": [PTR],
            "RecordEvent": [PTR, PTR],
            "EventElapsedTime": [PTR, PTR, PTR],
            "MemcpyAsync": [PTR, SIZE, PTR, SIZE, INT, PTR],
            "MemcpyBatchAsync": [PTR, PTR, PTR, PTR, SIZE, PTR, PTR, SIZE, PTR, PTR],
        }.items():
            symbol = "aclrt" + name
            fn = next((getattr(lib, symbol) for lib in self.libs if hasattr(lib, symbol)), None)
            if fn is None:
                if name == "MemcpyBatchAsync":
                    continue
                raise RuntimeError(f"missing {symbol}")
            fn.argtypes, fn.restype, fn.errcheck = types, INT, checked
            setattr(self, name, fn)
        self.submit = compile_submitter(folder)
        self.submit.argtypes = [PTR, PTR, PTR, PTR, SIZE, INT, PTR]
        self.submit.restype, self.submit.errcheck = INT, checked
        self.start, self.end = PTR(), PTR()
        for event in (self.start, self.end):
            self.CreateEventWithFlag(C.byref(event), 8)  # ACL_EVENT_TIME_LINE
            stack.callback(self.DestroyEvent, event)

    def host(self, stack, size):
        addr, mapped = PTR(), PTR()
        alignment = max(4096, os.sysconf("SC_PAGE_SIZE"))
        self.MallocHost(C.byref(addr), size + alignment)
        stack.callback(self.FreeHost, addr)
        host = (addr.value + alignment - 1) // alignment * alignment
        self.HostRegister(host, size, 0, C.byref(mapped))
        stack.callback(self.HostUnregister, host)
        if not mapped.value:
            raise RuntimeError("missing registered host alias")
        return host, mapped.value

    def stream_id(self, stream):
        result = INT()
        self.StreamGetId(stream, C.byref(result))
        return result.value

    def dma(self, ranges, kind, device, stream):
        dst, src, sizes = (plane.ctypes.data_as(PTR) for plane in ranges)
        n = ranges.shape[1]
        if kind == "batch":
            attr = BatchAttr(device, 1, 0, 0)
            first, failed = SIZE(0), SIZE()
            return partial(
                self.MemcpyBatchAsync,
                dst,
                sizes,
                src,
                sizes,
                n,
                C.byref(attr),
                C.byref(first),
                1,
                C.byref(failed),
                stream,
            )
        return partial(self.submit, self.MemcpyAsync, dst, src, sizes, n, kind, stream)

    def time(self, call, stream):
        elapsed = C.c_float()
        self.RecordEvent(self.start, stream)
        begin = time.perf_counter_ns()
        call()
        submitted = time.perf_counter_ns()
        self.RecordEvent(self.end, stream)
        self.SynchronizeStream(stream)
        done = time.perf_counter_ns()
        self.EventElapsedTime(C.byref(elapsed), self.start, self.end)
        if elapsed.value <= 0:
            raise RuntimeError("empty ACL event interval")
        return elapsed.value * 1000, (submitted - begin) / 1000, (done - begin) / 1000


def packet_size(n):
    return ((n + 2) * 4 + 63) // 64 * 64 + n * ROW


def source_table(plan, host, history):
    lanes = len(plan.ids)
    desc = np.empty((lanes, 2 + history // CHUNK * 2), dtype=np.int64)
    desc[:, :2] = history, CHUNK
    desc[:, 2:] = plan.chunks(host, history).reshape(lanes, -1)
    handles = desc.ctypes.data + np.arange(lanes, dtype=np.int64) * desc.strides[0]
    return desc, handles[None, :]


class Packed:
    """One real type-2 job. Stream and staging space are reused only after completion."""

    def __init__(self, torch, ops, args, dev):
        lanes = args.requests
        stage = torch.empty((1, packet_size(lanes * WIDTH)), dtype=torch.uint8, device=dev)
        ready = torch.zeros(1, dtype=torch.int64, device=dev)
        self.arena = ops.HostDmaArena(lanes, WIDTH, 1, *PLANES, stage, ready)
        threads = min(args.threads, len(os.sched_getaffinity(0))) if hasattr(ops, "HostDmaPackTeam") else 1
        job_args = (self.arena, lanes, WIDTH, 1, True)
        if threads > 1:
            try:
                team = ops.HostDmaPackTeam(threads, False)
            except TypeError:
                # Initial parallel pack binding always chose the active team size.
                team = ops.HostDmaPackTeam(threads)
            self.job = ops.HostDmaJob(*job_args, team)
        else:
            self.job = ops.HostDmaJob(*job_args)
        self.pointers = []
        self.table = None
        if hasattr(ops, "HostDmaSourceTable") and hasattr(self.job, "set_source_table"):
            self.table = ops.HostDmaSourceTable(1, lanes)
            self.job.set_source_table(self.table, [0])
            print(f"[type2] source_table=host pack_threads={threads}")
        else:
            # Older jobs download one device array of host descriptor pointers
            # per layer. Update it outside the timed region and retain its storage.
            self.handles = torch.empty((1, lanes), dtype=torch.int64, device=dev)
            self.pointers = [self.handles.data_ptr()]
            print(f"[type2] source_table=device extra_D2H_bytes={8 * lanes} pack_threads={threads}")
        self.stage = stage[0]
        self.args = args

    def bind(self, torch, plan, host, ids, counts, slots, dest):
        self.desc, handles = source_table(plan, host, self.args.history)
        if self.table is None:
            self.handles.copy_(torch.from_numpy(handles))
        else:
            self.table.publish(torch.from_numpy(handles))
        self.inputs = (ids, counts, slots, dest)

    def __call__(self):
        ids, counts, slots, dest = self.inputs
        self.job.begin(ids.data_ptr(), 4, counts.data_ptr(), self.pointers)
        self.job.scatter(0, self.args.cores, self.stage, slots, *dest)

    def breakdown(self, *, synchronize_device):
        sample = self.job.last_sample()
        # The original single-worker implementation reports six fields.
        wake, select, pack, submit, rows, wire, workers = (*sample, 1) if len(sample) == 6 else sample
        if rows != self.args.rows or wire != packet_size(self.args.rows):
            raise RuntimeError(f"wrong type2 packet: rows={rows}, bytes={wire}")
        # Runtime.time has already stopped the consumer timer. The worker's
        # ACL events belong to a different stream, even after scatter saw ready.
        synchronize_device()
        try:
            (wire_us,) = self.job.h2d_time_us()
        except RuntimeError as exc:
            if str(exc) != "SFA host DMA read H2D device events rc=107006":
                raise
            # ACL_ERROR_RT_EVENT_TIMESTAMP_INVALID affects only this optional
            # breakdown. Keep the independent whole-job sample and profiler.
            wire_us = None
        return wake, select, pack, submit, wire_us, workers


def report_packed(parts, rows):
    wake, select, pack, submit, times, workers = zip(*parts)
    valid = [us for us in times if us is not None and np.isfinite(us) and us > 0]
    size = packet_size(rows)
    timing = "H2D_event_us=N/A wire_GB/s=N/A"
    if valid:
        us = median(valid)
        timing = f"H2D_event_us={us:.2f} wire_GB/s={size / us / 1000:.3f}"
    print(
        f"  [type2] workers={median(workers):g} wire_bytes={size} wake_us={median(wake):.2f}"
        f" select_us={median(select):.2f} pack_us={median(pack):.2f} H2D_submit_us={median(submit):.2f}"
        f" {timing} valid_H2D_events={len(valid)}/{len(parts)}"
    )


def validate(raw, plan, dest, torch):
    """Check all bytes including unused slots. Run outside the timing loop."""
    offset = 0
    for width, tensor in zip(PLANES, dest):
        n = len(raw) // ROW * width
        source = raw[offset : offset + n].reshape(-1, width)
        offset += n
        got = tensor.cpu().view(torch.uint8).numpy().reshape(-1, width)
        expected = np.zeros_like(got)
        expected[plan.dst] = source[plan.src]
        if not np.array_equal(got, expected):
            raise RuntimeError(f"{width} B plane differs from host reference")


def torch_timer(torch):
    # OpCommand may defer sfa_copy into torch_npu's task queue. Queue timing
    # events the same way. The other methods call ACL directly on this stream.
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))

    def measure(call):
        start.record()
        before = time.perf_counter_ns()
        call()
        submitted = time.perf_counter_ns()
        end.record()
        end.synchronize()
        done = time.perf_counter_ns()
        return start.elapsed_time(end) * 1000, (submitted - before) / 1000, (done - before) / 1000

    return measure


def device_tasks(events, streams):
    """One extra profiling pass, independent of timed samples. Use actual SQE names."""
    tasks = {}
    for e in events:
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        a = e.get("args") or {}
        sid = str(a.get("Physic Stream Id", a.get("Stream Id", e.get("tid"))))
        name, kind = str(e.get("name")), str(a.get("Task Type", ""))
        method = streams.get(sid)
        if method == "sfa_copy":
            keep = "sfa_copy" in name
        elif method == "type2":
            keep = "sfa_dma_scatter" in name
        else:
            keep = method and ("DMA" in kind.upper() or ("MEMCPY" in name.upper() and kind))
        if keep and float(e["dur"]) > 0:
            tasks.setdefault(method, []).append((kind or "unknown", float(e["ts"]), float(e["dur"])))
    for method, items in tasks.items():
        active = sum(d for _, _, d in items)
        span = max(t + d for _, t, d in items) - min(t for _, t, _ in items)
        yield method, "+".join(sorted({k for k, _, _ in items})), len(items), active, max(0, span - active)


def probe(torch, torch_npu, rt, calls, streams, path, rows):
    p = torch_npu.profiler
    config = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1, export_type=p.ExportType.Text)
    ids = {str(rt.stream_id(streams[k].npu_stream)): k for k in calls}
    if "type2" in calls:
        ids[str(calls["type2"].arena.stream_id())] = "type2_wire"
    if len(ids) != len(calls) + int("type2" in calls):
        raise RuntimeError("profiler stream IDs overlap")
    with p.profile(activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU], experimental_config=config) as prof:
        for name, call in calls.items():
            with torch.npu.stream(streams[name]):
                call()
                torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    found = set()
    for method, kind, count, active, gap in device_tasks(data if isinstance(data, list) else data["traceEvents"], ids):
        found.add(method)
        label = "type2_scatter" if method == "type2" else method
        size = packet_size(rows) if method == "type2_wire" else rows * ROW
        print(
            f"  [probe] {label} task={kind} n={count} active_us={active:.2f} gap_us={gap:.2f}"
            f" active_GB/s={size / active / 1000:.3f}"
        )
    if missing := set(ids.values()) - found:
        print(f"  [probe] unresolved task types: {sorted(missing)}")


def run_layout(torch, torch_npu, rt, args, folder, raw, host, mapped, mirror, dest, packed, layout):
    from lmcache_ascend.v1.npu_connector.sparse_graph import SparseGraphTransfer

    plan = make_plan(layout, args.rows, args.requests, args.history, args.seed)
    ids, counts, slots = (torch.from_numpy(a).to(mirror.device) for a in (plan.ids, plan.counts, plan.slots))
    transfer = SparseGraphTransfer(dest, slots, CHUNK, args.history, request_capacity=args.requests)
    transfer.valid_tokens.fill_(args.history)
    ptrs = [a.data_ptr() for a in dest]
    calls = {"sfa_copy": partial(transfer.load, ids, counts, slots, max_aiv_cores=args.cores)}
    streams = {"sfa_copy": torch.npu.Stream()}
    methods = {"H2D": H2D, "H2D_batch": "batch", "D2D_local": D2D}
    if not hasattr(rt, "MemcpyBatchAsync"):
        print("[skip] aclrtMemcpyBatchAsync unavailable")
        del methods["H2D_batch"]
    for name in methods:
        streams[name] = torch.npu.Stream()
    if packed:
        streams["type2"] = torch.npu.Stream()

    def bind(current):
        ids.copy_(torch.from_numpy(current.ids))
        transfer.ptrs.copy_(torch.from_numpy(current.chunks(mapped, args.history).reshape(-1, 2).T.copy()))
        h2d = current.ranges(host, ptrs, args.history)
        d2d = current.ranges(mirror.data_ptr(), ptrs, args.history)
        for name, kind in methods.items():
            ranges = d2d if kind == D2D else h2d
            calls[name] = rt.dma(ranges, kind, args.device, streams[name].npu_stream)
        if packed:
            packed.bind(torch, current, host, ids, counts, slots, dest)
            calls["type2"] = packed
        torch.npu.synchronize()
        return h2d.shape[1]

    print(f"[{layout}] check_ranges={bind(plan)} useful_bytes={args.rows * ROW}", flush=True)
    timer = torch_timer(torch)

    def once(name):
        with torch.npu.stream(streams[name]):
            if name == "sfa_copy":
                sample = timer(calls[name])
            else:
                sample = rt.time(calls[name], streams[name].npu_stream)
            if sample[0] <= 0:
                raise RuntimeError(f"{name} has no timed work")
            return sample

    for name in list(calls):
        for plane in dest:
            plane.zero_()
        torch.npu.synchronize()
        try:
            once(name)
        except RuntimeError as exc:
            if name != "H2D_batch" or "aclrtMemcpyBatchAsync rc=" not in str(exc):
                raise
            torch.npu.synchronize()
            print(f"[skip] {name}: {exc}")
            del calls[name]
            del methods[name]
            continue
        torch.npu.synchronize()
        validate(raw, plan, dest, torch)
        for _ in range(args.warmup):
            once(name)

    samples, parts = {k: [] for k in calls}, []
    names = list(calls)
    ranges = []
    for i in range(args.repeats):
        ranges.append(bind(make_plan(layout, args.rows, args.requests, args.history, args.seed, i + 1)))
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            samples[name].append(once(name))
            if name == "type2":
                parts.append(packed.breakdown(synchronize_device=torch.npu.synchronize))
    print(f"  DMA ranges={min(ranges)}..{max(ranges)}   last/probe={ranges[-1]}")
    print("  method        span_p50_us     p95_us  useful_GB/s  submit_us   wall_us   check")
    for name, values in samples.items():
        spans, submits, walls = zip(*values)
        us = median(spans)
        print(
            f"  {name:12} {us:12.2f} {np.percentile(spans, 95):10.2f} {args.rows * ROW / us / 1000:12.3f}"
            f" {median(submits):10.2f} {median(walls):9.2f}    PASS"
        )
    if parts:
        report_packed(parts, args.rows)
    if not args.no_profile:
        try:
            probe(torch, torch_npu, rt, calls, streams, Path(folder) / f"{layout}.json", args.rows)
        except (RuntimeError, OSError, AttributeError, KeyError, ValueError, TypeError) as exc:
            torch.npu.synchronize()
            print(f"[probe] engine unverified: {exc}")
    torch.npu.synchronize()


def run(args):
    import torch
    import torch_npu
    from lmcache_ascend import c_ops

    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    dev = f"npu:{args.device}"
    torch.zeros(1, device=dev)
    torch.npu.synchronize()
    size = args.requests * args.history * ROW
    print(
        f"[setup] NPU={args.device} requests={args.requests} rows/layer={args.rows} history/request={args.history}"
        f" cores={args.cores} repeats={args.repeats} K/PE={PLANES} bytes/row={ROW}"
    )
    print("[scope] sfa_copy and H2D read host RAM. D2D_local reads HBM. Type2 includes ID D2H, pack, H2D and scatter.")
    print("[scope] span includes queue gaps. Probe is a separate sample. Confirm SDMA via SDMA_SQE only.")
    with tempfile.TemporaryDirectory(prefix="sfa-transfer-") as folder, ExitStack() as stack:
        rt = Runtime(stack, folder)
        host, mapped = rt.host(stack, size)
        stack.callback(torch.npu.synchronize)
        raw = np.ctypeslib.as_array((C.c_uint8 * size).from_address(host))
        rng = np.random.default_rng(args.seed)
        for start in range(0, size, 1 << 20):
            part = raw[start : start + (1 << 20)]
            part[:] = np.frombuffer(rng.bytes(len(part)), dtype=np.uint8)
        mirror = torch.from_numpy(raw).to(dev)
        dest = tuple(
            torch.empty((args.requests * WIDTH // PAGE, PAGE, 1, w // 2), dtype=torch.bfloat16, device=dev)
            for w in PLANES
        )
        packed = None
        if not args.no_type2:
            missing = [name for name in ("HostDmaArena", "HostDmaJob") if not hasattr(c_ops, name)]
            if missing:
                print(f"[skip] type2: missing {', '.join(missing)} in {getattr(c_ops, '__file__', 'LMCache-Ascend')}")
            else:
                packed = Packed(torch, c_ops, args, dev)
        for layout in LAYOUTS:
            run_layout(torch, torch_npu, rt, args, folder, raw, host, mapped, mirror, dest, packed, layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=3423, help="total useful rows across all requests per layer")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--history", type=int, default=8192, help="source rows per request, multiple of 1024")
    parser.add_argument("--cores", type=int, default=20, help="sfa_copy and scatter AIV cap (0=auto)")
    parser.add_argument("--threads", type=int, default=16, help="type2 CPU packing threads")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--no-profile", action="store_true", help="skip the independent MindStudio engine probe")
    parser.add_argument("--no-type2", action="store_true", help="skip the production pack and scatter comparison")
    args = parser.parse_args()
    if min(args.repeats, args.threads) < 1 or min(args.cores, args.device, args.seed, args.warmup) < 0:
        parser.error("invalid count, device, or seed")
    try:
        make_plan(LAYOUTS[0], args.rows, args.requests, args.history, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
