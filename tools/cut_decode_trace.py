#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cut a viewer-relative interval from all tracks into a ZIP containing trace_view.json.

Example: python cut_decode_trace.py trace_view.json 00:14.022 00:14.237 -o window.zip
"""

import argparse
import json
import re
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def iter_events(path, chunk_size=1024 * 1024):
    """Read the event array with the same incremental decoder as the profile tools."""
    decoder = json.JSONDecoder(parse_float=Decimal)
    with path.open(encoding="utf-8-sig") as stream:
        buffer = ""
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ValueError("Input must contain a traceEvents array or be an event array")
            buffer += chunk
            if buffer.lstrip().startswith("["):
                position = buffer.index("[") + 1
                break
            match = re.search(r'"traceEvents"\s*:\s*\[', buffer)
            if match:
                position = match.end()
                break
            if len(buffer) > 16 * 1024 * 1024:
                raise ValueError("Trace header exceeds 16 MiB before the event array")
        while True:
            while position < len(buffer) and buffer[position] in " \r\n\t,":
                position += 1
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                event, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as error:
                chunk = stream.read(chunk_size)
                if not chunk:
                    raise ValueError("Input contains an incomplete trace event") from error
                buffer = buffer[position:] + chunk
                position = 0
                continue
            position = end
            if isinstance(event, dict):
                yield event


def microseconds(value):
    """Accept MM:SS, MM:SS.mmm, MM:SS.mmm.uuu, or decimal seconds."""
    match = re.fullmatch(r"(\d+):([0-5]\d)(?:\.(\d{1,6}|\d{3}\.\d{3}))?", value)
    if match:
        minutes, seconds, fraction = match.groups()
        us = (fraction or "").replace(".", "").ljust(6, "0")
        return Decimal((int(minutes) * 60 + int(seconds)) * 1_000_000 + int(us))
    try:
        seconds = Decimal(value)
        if seconds.is_finite() and seconds >= 0:
            return seconds * 1_000_000
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError("Use MM:SS.mmm, MM:SS.mmm.uuu or nonnegative decimal seconds")


def origin(path):
    earliest = None
    for event in iter_events(path):
        if event.get("ph") != "M" and event.get("ts") is not None:
            t = Decimal(event["ts"])
            if earliest is None or t < earliest:
                earliest = t
    if earliest is None:
        raise ValueError("No timed events in source")
    return earliest


def intervals(path):
    stacks = {}
    for event in iter_events(path):
        phase = event.get("ph")
        if phase not in ("B", "E"):
            yield event
            continue
        stack = stacks.setdefault((event.get("pid"), event.get("tid")), [])
        if phase == "B":
            stack.append(event)
        elif stack:
            begin = stack.pop()
            duration = Decimal(event["ts"]) - Decimal(begin["ts"])
            if duration >= 0:
                args = {**(begin.get("args") or {}), **(event.get("args") or {})}
                yield {**begin, "ph": "X", "dur": duration, "args": args}


def cut_event(event, left, right):
    if event.get("ph") == "M":
        return event
    if event.get("ts") is None:
        return None
    start = Decimal(event["ts"])
    duration = Decimal(event.get("dur") or 0) if event.get("ph") == "X" else 0
    if duration <= 0:
        return {**event, "ts": start - left} if left <= start < right else None
    end = start + duration
    if end <= left or start >= right:
        return None
    clipped = {**event, "ts": max(left, start) - left, "dur": min(right, end) - max(left, start)}
    if start < left or end > right:
        clipped["slice_original"] = {"ts_us": str(start), "dur_us": str(duration)}
    return clipped


def run(path, out, start, end, zero):
    if path.is_dir():
        path = path / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
    if path.resolve() == out.resolve():
        raise ValueError("Input and output must differ")
    initial = path.stat()
    if zero is None:
        print("1/2  Reading trace time origin", flush=True)
        zero = origin(path)
    left, right = zero + start, zero + end
    print(f"2/2  Extracting {end - start} us across all tracks", flush=True)
    timed = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / "window.zip"
        with (
            ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive,
            archive.open("trace_view.json", "w", force_zip64=True) as stream,
        ):
            info = {
                "trace_origin_us": str(zero),
                "window_start_absolute_us": str(left),
                "window_end_absolute_us": str(right),
                "window_start_relative_us": str(start),
                "window_end_relative_us": str(end),
                "timestamps_relative_to_window_start": True,
            }
            stream.write(b'{"displayTimeUnit":"ms","otherData":')
            stream.write(json.dumps({"slice": info}).encode())
            stream.write(b',"traceEvents":[')
            first = True
            for event in intervals(path):
                selected = cut_event(event, left, right)
                if selected is None:
                    continue
                if not first:
                    stream.write(b",")
                first = False
                stream.write(json.dumps(selected, ensure_ascii=False, separators=(",", ":"), default=float).encode())
                if selected.get("ph") != "M":
                    timed += 1
            stream.write(b"]}")
        if timed == 0:
            raise ValueError("No timed events in this window. Check the trace or the viewer's --origin-us.")
        final = path.stat()
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise ValueError("Source changed during extraction")
        tmp.replace(out)
    print(f"{out.resolve()}  ({out.stat().st_size:,} bytes, {timed:,} timed events)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="Worker directory or trace_view.json")
    p.add_argument("times", nargs="*", type=microseconds, metavar="TIME", help="Start and end in viewer time")
    p.add_argument("--start", type=microseconds, help="Named alternative to the positional start")
    p.add_argument("--end", type=microseconds, help="Named alternative to the positional end")
    p.add_argument("--origin-us", type=Decimal, help="Absolute viewer time zero, if overridden")
    p.add_argument("-o", "--output", type=Path, help="Destination ZIP")
    args = p.parse_args(argv)
    if args.times:
        if len(args.times) != 2 or args.start is not None or args.end is not None:
            p.error("Supply two positional times, or use --start and --end")
        start, end = args.times
        out = args.output or Path(f"trace_{start:f}-{end:f}us.zip")
    else:
        # Keep the original named-argument CLI and its default output.
        start = args.start if args.start is not None else microseconds("00:09.791.852")
        end = args.end if args.end is not None else microseconds("00:09.801.815")
        out = args.output or Path("decode-off-window.zip")
    if end <= start:
        p.error("End time must follow start time")
    if args.origin_us is not None and not args.origin_us.is_finite():
        p.error("--origin-us must be finite")
    try:
        run(args.trace, out, start, end, args.origin_us)
    except (ValueError, ArithmeticError, OSError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
