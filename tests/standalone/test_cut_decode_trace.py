# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("wrapped", [True, False])
def test_cut_dma_window(tmp_path, wrapped):
    script = Path(__file__).resolve().parents[2] / "tools" / "cut_decode_trace.py"
    source = tmp_path / "trace_view.json"
    output = tmp_path / "window.zip"
    base = 1796791234567890
    left = base + 14_022_000
    right = base + 14_237_000
    meta = {"name": "thread_name", "ph": "M", "pid": 1, "tid": 89, "args": {"name": "Stream 89"}}
    args = {"Stream Id": 89, "Task Id": 127, "size": 16384}
    events = [
        meta,
        {"name": "MemcpyAsync", "ph": "X", "pid": 1, "tid": 89, "ts": left - 1000, "dur": 3000, "args": args},
        {"name": "origin", "ph": "i", "ts": base},
        {"name": "host submit", "ph": "B", "pid": 2, "tid": 1, "ts": left + 100},
        {"ph": "E", "pid": 2, "tid": 1, "ts": left + 120},
        {"name": "at end", "ph": "i", "ts": right},
    ]
    source.write_text(json.dumps({"traceEvents": events} if wrapped else events), encoding="utf-8")
    subprocess.run([sys.executable, str(script), str(source), "00:14.022", "00:14.237", "-o", str(output)], check=True)
    with ZipFile(output) as archive:
        assert archive.namelist() == ["trace_view.json"]
        data = json.loads(archive.read("trace_view.json"))
    metadata, dma, host = data["traceEvents"]
    assert data["otherData"]["slice"]["window_start_absolute_us"] == str(left)
    assert metadata == meta
    assert (dma["name"], dma["ts"], dma["dur"], dma["args"]) == ("MemcpyAsync", 0, 2000, args)
    assert dma["slice_original"] == {"ts_us": str(left - 1000), "dur_us": "3000"}
    assert (host["name"], host["ph"], host["ts"], host["dur"]) == ("host submit", "X", 100, 20)
