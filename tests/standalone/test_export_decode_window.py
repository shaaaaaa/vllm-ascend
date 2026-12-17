# SPDX-License-Identifier: Apache-2.0
"""CPU checks for partial raw STARS export, independent of the Ascend runtime."""

import importlib
import json
import struct
from pathlib import Path

import pytest


@pytest.fixture
def window(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    return importlib.import_module("export_decode_window")


@pytest.fixture
def capture(tmp_path):
    worker = tmp_path / "dp0_rank0_30810_20261216144257925_ascend_pt"
    raw = worker / "PROF_000001_20261216144257969_ABC"
    device = raw / "device_0"
    data = device / "data"
    data.mkdir(parents=True)
    (raw / "host/data").mkdir(parents=True)
    (raw / "host/data/graph.slice_0").write_bytes(b"graph definitions")
    (device / "info.json.0").write_text('{"DeviceInfo":[{"hwts_frequency":"50"}]}')
    (device / "dev_start.log.0").write_text("[Device]\nclock_monotonic_raw:1234\ncntvct:17000000001\n")
    (data / "ffts_profile.data.0.slice_0").write_bytes(b"counters")
    (data / "ts_track.data.0.slice_0").write_bytes(b"task flips")
    (device / "sqlite").mkdir()
    (device / "sqlite/old.db").write_bytes(b"stale")
    events = b"".join(struct.pack("<HHHHQ48x", i % 2, 0x6BD3, 7, i, 17000000001 + 5_000_000 * i) for i in range(1100))
    # Split a timestamp, then a payload, in the selected interval.
    cuts = [0, 511 * 64 + 10, 519 * 64 + 20, len(events)]
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        (data / f"stars_soc.data.0.slice_{i}").write_bytes(events[start:end])
    return raw, events


def replay_events(n, broken=()):
    yield {"name": "process_name", "ph": "M", "pid": 8, "args": {"name": "Ascend Hardware"}}
    for step in range(n):
        for task in range(80):
            if step in broken and task == 27:
                continue
            name = "SparseFlashAttention_abc" if 0 < task < 79 else "RmsNorm"
            yield {
                "pid": 8,
                "tid": 4,
                "ph": "X",
                "name": name,
                "dur": "1.02",
                "ts": f"{1797390000000000 + 100000 * step + task * 12}.180",
                "args": {"Task Type": "MIX_AIC", "Task Id": task, "Model Id": 38, "Physic Stream Id": 4},
            }


def test_records_and_complete_replays(window, tmp_path, monkeypatch, capture):
    raw, events = capture
    original = {p: p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    monkeypatch.setattr(window, "SLICE_BYTES", 8 * 64)
    work = tmp_path / "separate"

    def msprof(cmd, check):
        staged = work / raw.name
        assert cmd == ["msprof", "--export=on", f"--output={staged}"] and check
        data = staged / "device_0/data"
        assert b"".join(p.read_bytes() for p in sorted(data.glob("stars_soc*"))) == events[511 * 64 : 541 * 64]
        assert not list(data.glob("ffts*"))
        assert not (data.parent / "sqlite").exists()
        assert (staged / "host/data/graph.slice_0").read_bytes() == b"graph definitions"
        assert (data / "ts_track.data.0.slice_0").read_bytes() == b"task flips"
        (staged / "host/data/graph.slice_0").write_bytes(b"rewritten")
        out = staged / "mindstudio_profiler_output"
        out.mkdir()
        rows = list(replay_events(16, broken=(2,)))
        (out / "msprof_slice_1.json").write_text(json.dumps(rows[400:]))
        (out / "msprof_slice_0.json").write_text(json.dumps(rows[:400]))

    monkeypatch.setattr(window.subprocess, "run", msprof)
    start, end = (window.seconds(t, raw.parent) for t in ("14:43:49", "14:43:52"))
    assert (start, end) == pytest.approx((51.075, 54.075))
    window.export(raw, work, start, end, 10, 78)
    out = work / "trace_view.json"
    tasks = json.loads(out.read_text())
    assert sum(row["name"].startswith("SparseFlash") for row in tasks) == 780
    core = window.trace.read_hardware(out)[8][0]
    replays = window.trace.discover(core, 78)
    assert len(replays) == 10 and all(r.complete for r in replays)
    assert {p: p.read_bytes() for p in raw.rglob("*") if p.is_file()} == original


def test_fastest_counts_inter_replay_gaps_and_keeps_full_group(window, tmp_path):
    file = tmp_path / "msprof.json"
    events = list(replay_events(26, broken=(4,)))
    for event in events[1:]:
        t, fraction = event["ts"].split(".")
        step, offset = divmod(int(t) - 1797390000000000, 100000)
        # Fastest complete ten begin at step 14. Faster isolated steps before
        # the broken replay must never be spliced into the selected range.
        start = 10000 * min(step, 5) + 100000 * min(max(0, step - 5), 9) + 50000 * max(0, step - 14)
        event["ts"] = f"{1797390000000000 + start + offset}.{fraction}"
    file.write_text(json.dumps(events))
    left, right = window.select_window([file], 10, 78, fastest=True)
    assert left == window.Decimal("1797390000950000.180")
    assert right - left == 500000
    assert window.select_window([file], 10, 78)[0] < left


def test_no_consecutive_run(window, tmp_path):
    file = tmp_path / "msprof.json"
    file.write_text(json.dumps(list(replay_events(14, broken=(6,)))))
    with pytest.raises(ValueError, match="No 10 consecutive"):
        window.select_window([file], 10, 78)


def test_clock_and_record_errors(window, capture, tmp_path):
    raw, _ = capture
    folder = raw / "device_0/data"
    log = window.StarsLog(folder)
    assert log.tick(511) == 17000000001 + 511 * 5000000
    with pytest.raises(ValueError, match="No tasks"):
        log.extract(tmp_path, window.device_clock(folder.parent), 116, 118)
    file = folder / "stars_soc.data.0.slice_1"
    file.rename(folder / "stars_soc.data.0.slice_4")
    with pytest.raises(ValueError, match="Missing"):
        window.StarsLog(folder)


def test_wrong_format_rejected(window, tmp_path):
    (tmp_path / "stars_soc.data.0.slice_0").write_bytes(bytes(128))
    with pytest.raises(ValueError, match="Unsupported STARS"):
        window.StarsLog(tmp_path).tick(0)


@pytest.mark.parametrize(("slice_id", "prefix", "tail"), [(0, b"", b"partial"), (3, b"partial", b"")])
def test_partial_records_at_capture_edges(window, tmp_path, slice_id, prefix, tail):
    frames = b"".join(struct.pack("<HHHHQ48x", 0, 0x6BD3, 7, i, 15 + i) for i in range(20))
    (tmp_path / f"stars_soc.data.0.slice_{slice_id}").write_bytes(prefix + frames + tail)
    log = window.StarsLog(tmp_path)
    assert log.tick(0) == 15 and log.tick(19) == 34
    assert log.lower_bound(26) == 11
