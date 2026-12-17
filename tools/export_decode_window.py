#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recover a short Ascend 910B device trace from a raw single-rank capture.

Example: python tools/export_decode_window.py ..._ascend_pt --start 14:43:49 --end 14:43:52

Select a steady batch interval from the service log. Clock times are local to
the worker folder name. Numeric times are seconds from the device start.
Only the STARS task log is time-sliced. Keep graph definitions, host records
and TS task/flip metadata for CANN correlation. Omit optional PMU counters.
"""

import argparse
import itertools
import json
import math
import shutil
import struct
import subprocess
import tempfile
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import compare_decode_host_dma as trace
import cut_decode_trace as cut

# Ascend/msprof, StarsIterRecCalculator and StarsLogCalCulator (A2).
RECORD_BYTES = 64
MAGIC = 0x6BD3
SLICE_BYTES = 32 << 20
COUNTERS = ("ffts_profile.", "stars_block.", "stars_soc_profile.")


def seconds(value, worker):
    if ":" not in value:
        return float(value)
    stamp = worker.name.removesuffix("_ascend_pt").rsplit("_", 1)[-1]
    if not stamp.isdigit() or len(stamp) < 14:
        raise ValueError("Clock times need a timestamped *_ascend_pt folder. Alternatively pass seconds.")
    origin = datetime.strptime(stamp[:14], "%Y%m%d%H%M%S")
    clock = datetime.strptime(value, "%H:%M:%S").time()
    delta = (datetime.combine(origin.date(), clock) - origin).total_seconds() - float("0." + stamp[14:])
    return delta + 86400 if delta < -43200 else delta


def device_clock(device):
    def config(name):
        for p in device.glob(name + "*"):
            if p.name == name or p.suffix[1:].isdigit():
                return p
        raise ValueError(f"Missing {name} in {device}")

    metadata = config("info.json")
    info = json.loads(metadata.read_text(encoding="utf-8"))
    hz = round(float(info["DeviceInfo"][0]["hwts_frequency"]) * 1_000_000)
    start = config("dev_start.log")
    fields = (line.partition(":") for line in start.read_text(encoding="utf-8").splitlines())
    base = next((int(value) for key, _, value in fields if key.strip() == "cntvct"), 0)
    if base <= 0 or hz <= 0:
        raise ValueError(f"Invalid device clock in {metadata} or {start}")
    return base, hz


class StarsLog:
    """Address all slices as one byte stream. Records can straddle files."""

    def __init__(self, data):
        files = {}
        for path in data.glob("stars_soc.data.*.slice_*"):
            number = path.name.rsplit("_", 1)[1]
            if number.isdigit():
                if int(number) in files:
                    raise ValueError(f"Multiple STARS streams in {data}")
                files[int(number)] = path
        if not files:
            families = sorted({p.name.split(".slice_")[0] for p in data.iterdir()})
            raise ValueError(f"No A2 stars_soc task slices in {data}. Found {families[:24]}")
        self.paths = [files[i] for i in sorted(files)]
        self.prefix = self.paths[0].name.rsplit("_", 1)[0] + "_"
        if max(files) - min(files) + 1 != len(files) or any(not p.name.startswith(self.prefix) for p in self.paths):
            raise ValueError("Missing or mixed STARS slices")
        self.ends = list(itertools.accumulate(p.stat().st_size for p in self.paths))
        self.count, self.skip = divmod(self.ends[-1], RECORD_BYTES)
        if not self.count:
            raise ValueError(f"No complete STARS records in {data}")
        # If the first slice is present, a truncated final record is outside
        # the usable stream. With aged-out slices the prefix can be partial.
        if min(files) == 0:
            self.skip = 0

    def read(self, offset, size):
        chunks = []
        while size:
            index = bisect_right(self.ends, offset)
            take = min(size, self.ends[index] - offset)
            with self.paths[index].open("rb") as source:
                source.seek(offset - (self.ends[index - 1] if index else 0))
                block = source.read(take)
            if len(block) != take:
                raise ValueError(f"Short read in {self.paths[index]}")
            chunks.append(block)
            offset += take
            size -= take
        return b"".join(chunks)

    def tick(self, index):
        header = self.read(self.skip + index * RECORD_BYTES, 16)
        magic, tick = struct.unpack_from("<H4xQ", header, 2)
        if magic != MAGIC:
            raise ValueError(f"Unsupported STARS layout at record {index} (magic={magic:#x})")
        return tick

    def lower_bound(self, tick):
        lo, hi = 0, self.count
        while lo < hi:
            mid = (lo + hi) // 2
            if self.tick(mid) < tick:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def extract(self, dest, clock, start, end):
        base, hz = clock
        left, right = (self.lower_bound(base + round(s * hz)) for s in (start, end))
        if right <= left:
            bounds = [(self.tick(i) - base) / hz for i in (0, self.count - 1)]
            raise ValueError(f"No tasks in {start:.3f}..{end:.3f}s. Recorded STARS range in seconds: {bounds}")
        size = (right - left) * RECORD_BYTES
        print(f"[window] STARS {right - left:,}/{self.count:,} records, {size / (1 << 20):.1f} MiB")
        for i, pos in enumerate(range(0, size, SLICE_BYTES)):
            payload = self.read(self.skip + left * RECORD_BYTES + pos, min(SLICE_BYTES, size - pos))
            (dest / f"{self.prefix}{i}").write_bytes(payload)


def stage(raw, work, start, end):
    devices = [p for p in raw.glob("device_*") if (p / "data").is_dir()]
    if len(devices) != 1 or not (raw / "host/data").is_dir():
        raise ValueError(f"Expected one device and host/data in {raw}")
    device = devices[0]
    staged = work / raw.name
    dest = staged / device.name / "data"
    dest.mkdir(parents=True)
    StarsLog(device / "data").extract(dest, device_clock(device), start, end)
    # Private copies: msprof creates completion markers and may rewrite files.
    for folder in (raw, raw / "host", device, raw / "host/data", device / "data"):
        target = staged / folder.relative_to(raw)
        target.mkdir(parents=True, exist_ok=True)
        for src in folder.iterdir():
            if not src.is_file() or src.name.endswith((".complete", ".done", ".db", ".zip")):
                continue
            if folder == device / "data" and src.name.startswith(("stars_soc.", *COUNTERS)):
                continue
            if src.name.startswith("msprof_analysis_"):
                continue
            shutil.copyfile(src, target / src.name)
    return staged


def select_window(files, count, layers, *, fastest=False):
    tracks = defaultdict(lambda: defaultdict(list))
    hardware = set()
    source = itertools.chain.from_iterable(map(trace.events, files))
    for pid, stream, _, name, args, lo, hi in trace.device_events(None, trace.CORE, hardware, source=source):
        if "Physic Stream Id" not in args and pid not in hardware:
            continue
        model, task = (trace.device_id(args.get(field)) for field in ("Model Id", "Task Id"))
        tracks[pid][stream].append(trace.Task(lo, hi, stream, model, task, trace.classify(name), name))
    candidates = []
    stats = []
    for streams in tracks.values():
        for rows in streams.values():
            rows.sort(key=lambda task: (task.start, task.task))
        reps = trace.discover(streams, layers)
        stats.append((len(reps), sum(rep.complete for rep in reps)))
        # A cut through a graph can leave all attention layers but lose its
        # beginning or tail. Require the full kernel sequence and both neighbors.
        widths = defaultdict(int)
        for rep in reps:
            widths[rep.stream, rep.model] = max(widths[rep.stream, rep.model], len(rep.main))
        for i in range(1, len(reps) - count):
            selected = reps[i : i + count]
            key = selected[0].stream, selected[0].model
            if all(
                r.complete and not r.parallel and (r.stream, r.model) == key and len(r.main) == widths[key]
                for r in selected
            ):
                end = reps[i + count].start
                if fastest and (end < selected[-1].end or end <= selected[0].start):
                    continue
                # Measure full decode cadence, including the gap after the last
                # selected replay, without splicing together unrelated forwards.
                score = end - selected[0].start if fastest else abs(2 * i + count - len(reps))
                candidates.append((score, selected, end))
    if not candidates:
        raise ValueError(f"No {count} consecutive complete {layers}-layer replays. Candidate/complete counts: {stats}")
    _, selected, end = min(candidates, key=lambda x: x[0])
    start = selected[0].start
    print(
        f"[window] graph={selected[0].model} forwards={count} layers/forward={layers} "
        f"start-to-start={(end - start) / count / 1e6:.3f} ms/forward"
    )
    return Decimal(start) / 1000, Decimal(end) / 1000


def export(raw, work, start, end, count, layers, *, fastest=False):
    staged = stage(raw, work, start, end)
    print(f"[window] exporting {staged}", flush=True)
    subprocess.run(["msprof", "--export=on", f"--output={staged}"], check=True)
    files = sorted(staged.rglob("msprof_*.json"))
    if not files:
        raise ValueError(f"No msprof timeline exported under {staged}")
    left, right = select_window(files, count, layers, fastest=fastest)
    out = work / "trace_view.json"
    with out.with_suffix(".part").open("w", encoding="utf-8") as fp:
        fp.write("[")
        separator = ""
        for path in files:
            for event in cut.intervals(path):
                item = cut.cut_event(event, left, right)
                if item is not None:
                    fp.write(separator + json.dumps(item, separators=(",", ":"), default=float))
                    separator = ","
        fp.write("]")
    out.with_suffix(".part").replace(out)
    print(f"[window] {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--forwards", type=int, default=10)
    parser.add_argument("--fastest", action="store_true",
                        help="Select consecutive complete forwards with minimum start-to-start time in this interval.")
    parser.add_argument("--layers", type=int, default=78)
    args = parser.parse_args()
    worker = args.worker.resolve()
    raw = [p for p in worker.glob("PROF_*") if p.is_dir()]
    if len(raw) != 1:
        parser.error(f"Pass one *_ascend_pt directory containing a single PROF_* (found {len(raw)})")
    try:
        start, end = (seconds(t, worker) for t in (args.start, args.end))
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= start < end or not math.isfinite(end) or min(args.forwards, args.layers) < 1:
        parser.error("Use an increasing time interval and positive forward/layer counts")
    work = Path(tempfile.mkdtemp(prefix="decode-window-", dir=worker.parent))
    print(f"[window] {start:.3f}..{end:.3f}s, original capture preserved, work={work}", flush=True)
    try:
        export(raw[0], work, start, end, args.forwards, args.layers, fastest=args.fastest)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        for path in work.rglob("*.log"):
            with path.open(errors="replace") as fp:
                for line in fp:
                    if "ERROR" in line or "CRITICAL" in line:
                        print(f"[window] {path.name} {line.strip()[:300]}")
                        break
        parser.exit(1, f"[window] {exc or type(exc).__name__}. Inspect {work}\n")


if __name__ == "__main__":
    main()
