# SPDX-License-Identifier: Apache-2.0
"""Read CPU timings written by LMCache-Ascend's ring KV worker."""

import sys
from bisect import bisect_right
from statistics import mean
from struct import Struct
from typing import NamedTuple

from compare_decode_host_dma import WORKER_SUFFIX


class Header(NamedTuple):
    magic: int
    layer: int
    rows: int
    payload: int
    workers: int
    notified: int
    running: int
    layer_begin: int
    pack_begin: int
    lock_attempt: int
    locked: int
    released: int
    packed: int
    submit: int
    api_begin: int
    api_end: int


HEADER = Struct("<16q")
SLICE = Struct("<5q")  # monotonic begin/end, thread CPU duration, native TID, initial CPU ID


def read_samples(path):
    with path.open("rb") as stream:
        while raw := stream.read(HEADER.size):
            if len(raw) != HEADER.size:
                raise ValueError(f"incomplete final header at byte {stream.tell() - len(raw)}")
            h = Header(*HEADER.unpack(raw))
            if h.magic != 0x53465031 or not 0 < h.workers <= 65536:
                raise ValueError(f"invalid SFP1 header at byte {stream.tell() - HEADER.size}")
            raw = stream.read(h.workers * SLICE.size)
            if len(raw) != h.workers * SLICE.size:
                raise ValueError("incomplete final slice record")
            yield h, SLICE.iter_unpack(raw)


def phases(h, slices):
    slices = list(slices)
    start, end, cpu, _, _ = max(slices, key=lambda s: s[1])
    if not (
        h.notified
        <= h.running
        <= h.layer_begin
        <= h.pack_begin
        <= h.lock_attempt
        <= h.locked
        <= h.released
        <= start
        <= end
        <= h.packed
        <= h.submit
        and all(h.released <= s[0] <= s[1] <= h.packed for s in slices)
    ):
        raise ValueError("out-of-order pack timestamps")
    # Only the last-finishing slice belongs to this decomposition. Adding the
    # CPU time of all concurrent helpers would count the same wall time repeatedly.
    return {
        "rows": h.rows,
        "bytes": h.payload,
        "workers": h.workers,
        "preparation": h.submit - h.layer_begin,
        "before_lock": h.lock_attempt - h.layer_begin,
        "dispatch_lock": h.locked - h.lock_attempt,
        "dispatch_setup": h.released - h.locked,
        "last_finisher_start_delay": start - h.released,
        "last_finisher_copy_wall": end - start,
        "last_finisher_copy_cpu": cpu if cpu >= 0 else None,
        "last_finisher_copy_off_cpu": end - start - cpu if cpu >= 0 else None,
        "join_and_finish": h.packed - end,
        "prepare_dma_ranges": h.submit - h.packed,
        "latest_helper_start": max((s[0] - h.released for s in slices[1:]), default=None),
        "notify_to_group_start": h.running - h.notified if h.layer_begin == h.running else None,
    }


def attach_pack_samples(rows, worker_dir, trace_dir):
    if worker_dir is None:
        return False
    worker = WORKER_SUFFIX.fullmatch(worker_dir.name)
    if not worker:
        return False
    tp = next((p[2:] for p in worker["prefix"].split("_") if p.startswith("tp") and p[2:].isdigit()), None)
    if tp is None:
        return False
    pid = worker["pid"]
    directory = trace_dir or worker_dir.parent
    files = sorted(directory.glob(f"sfa-pack-tp{tp}-{pid}-*.bin"))
    if not files:
        if trace_dir is not None:
            print(f"[KV PACK] tp{tp} pid={pid}: no timing file in {directory}")
        return False
    rounds = sorted(rows, key=lambda r: r["start"])
    starts = [r["start"] for r in rounds]
    seen, samples = set(), {}
    conflicts = 0
    for path in files:
        try:
            for h, slices in read_samples(path):
                i = bisect_right(starts, h.api_begin) - 1
                if i < 0 or not (h.api_begin <= h.api_end <= rounds[i]["end"]) or not h.rows:
                    continue
                if (i and rounds[i - 1]["end"] > h.api_begin) or (i + 1 < len(starts) and starts[i + 1] <= h.api_end):
                    continue
                replay = rounds[i]
                if not 0 <= h.layer < replay["layers"]:
                    continue
                key = i, h.layer
                stats = replay["layer_stats"].get(h.layer, {})
                entry = stats.get("delivery", {}).get("host_api_ns")
                # Native system_clock brackets the same host ACL call. Allow
                # one microsecond for the exported timestamp's precision.
                if key in seen or (entry is not None and not h.api_begin - 1000 <= entry <= h.api_end + 1000):
                    conflicts += 1
                    samples.pop(key, None)
                else:
                    samples[key] = phases(h, slices), entry is not None
                seen.add(key)
        except (OSError, ValueError) as error:
            print(f"[KV PACK] {path}: {error}", file=sys.stderr)
    for (i, layer), (sample, _) in samples.items():
        rounds[i]["layer_stats"].setdefault(layer, {})["host_pack"] = sample
    verified = sum(anchored for _, anchored in samples.values())
    print(
        f"[KV PACK] tp{tp} pid={pid} matched={len(samples)} by ACL={verified} "
        f"by unique replay/layer={len(samples) - verified} conflicts={conflicts}"
    )
    return bool(samples)


def report_pack_pairs(pairs, rank, label):
    if not pairs:
        return
    matched = [(a, b) for a, b in pairs if (a["rows"], a["bytes"]) == (b["rows"], b["bytes"])]
    print(
        f"[KV PACK] {label}: equal rows/bytes={len(matched)}/{len(pairs)}; rank0/rank{rank} mean us per layer (delta)"
    )
    if not matched:
        return
    # The on/off CPU rows split copy_wall. The helper and group-start rows are independent observations.
    a_workers, b_workers = (mean(s["workers"] for s in side) for side in zip(*matched))
    print(f"  active workers (including submitter) {a_workers:.1f}/{b_workers:.1f}")
    for key in matched[0][0]:
        if key in ("rows", "bytes", "workers"):
            continue
        vals = [(a[key], b[key]) for a, b in matched if a[key] is not None and b[key] is not None]
        if vals:
            a, b = (mean(side) / 1000 for side in zip(*vals))
            print(f"  {key:26} {a:9.2f}/{b:9.2f} ({b - a:+.2f}, n={len(vals)})")
