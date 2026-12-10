# SPDX-License-Identifier: Apache-2.0
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def run_tool(name, *args, check=True):
    return subprocess.run(
        [sys.executable, str(TOOLS / name), *map(str, args)], capture_output=True, text=True, check=check
    )


@pytest.mark.parametrize("wrapped", [True, False])
def test_full_trace_matches_cut_window_and_finds_worker_log(tmp_path, wrapped):
    worker = tmp_path / "dp0_pp0_tp0_dcp0_ep0_rank0_321_20260101000000000_ascend_pt"
    exported = worker / "ASCEND_PROFILER_OUTPUT"
    exported.mkdir(parents=True)
    source = exported / "trace_view.json"
    origin_us = 1_790_000_000_000_000
    start = origin_us + 14_190_000

    def event(name, stream, offset, duration, connection, kind=None):
        args = {"connection_id": connection}
        if kind:
            args.update({"Task Type": kind, "Physic Stream Id": stream})
        return dict(ph="X", pid=900 if kind else 321, tid=stream, ts=start + offset, dur=duration, name=name, args=args)

    events = [
        dict(ph="M", name="process_name", pid=321, args={"name": "Python"}),
        event("AscendCL@aclrtMemcpyBatchAsync", 701, 100, 40, 10),
        event("AscendCL@aclrtValueWrite", 701, 141, 1, 11),
        event("memcpy_async", 92, 150, 2000, 10, "PCIE_DMA_SQE"),
        event("memcpy_async", 92, 2250, 3000, 10, "PCIE_DMA_SQE"),
        event("write", 92, 5250, 1, 11, "MEM_WRITE_VALUE"),
        event("poll", 93, 80, 5171, 101, "MEM_WAIT_VALUE"),
        event("record", 93, 5252, 1, 101, "CAPTURE_RECORD"),
        event("AddRmsNorm", 95, 20, 10, 102, "AI_VECTOR_CORE"),
        event("wait", 95, 50, 5204, 102, "CAPTURE_WAIT"),
        event("DynamicQuant", 95, 5255, 20, 102, "AI_VECTOR_CORE"),
        event("SparseFlashAttention", 95, 5290, 30, 102, "AI_CORE"),
        dict(ph="i", ts=start + 47_000),
        dict(ph="i", ts=origin_us),  # MindStudio tracks can appear out of time order.
    ]
    source.write_text(json.dumps({"traceEvents": events} if wrapped else events), encoding="utf-8")
    log = tmp_path / "sfa-pack-tp0-321-1.bin"
    header = (0x53465031, 53, 5100, 5_875_200, 1, 990, 1000, 1000, 1100, 1200, 1300, 1400, 41_100, 42_000)
    log.write_bytes(
        struct.pack("<16q", *header, (start + 100) * 1000 - 100, (start + 140) * 1000 + 100)
        + struct.pack("<5q", 1500, 41_000, 39_000, 701, 0)
    )
    (tmp_path / "sfa-pack-tp1-654-1.bin").write_bytes(b"other worker")
    analyzer = "analyze_sfa_pack.py"
    full = run_tool(analyzer, source).stdout
    selected = run_tool(analyzer, source, "--start", "00:14.190", "--end", "00:14.237").stdout
    window = tmp_path / "window.zip"
    run_tool("cut_decode_trace.py", source, "00:14.190", "00:14.237", "-o", window)
    assert full == selected == run_tool(analyzer, tmp_path, "--trace", window).stdout
    assert "native_payload=1/1 complete_DMA=1 consumer_wait=1" in full
    row = next(line.split() for line in full.splitlines() if line.startswith("14.19015000"))
    assert row[1:] == ["53", "5100", "5875200", "0.040", "0.040", "2", "5.100", "5.000", "1.152", "5.204"]
    assert "identified_KV_wait=5.204 ms (of which DMA active=5.000 ms)" in full

    log.unlink()
    trace_only = run_tool(analyzer, source).stdout
    assert "native_payload=0/1 complete_DMA=1 consumer_wait=1" in trace_only
    row = next(line.split() for line in trace_only.splitlines() if line.startswith("14.19015000"))
    assert row[3] == row[9] == "-"


def test_truncated_pack_file_reports_offset(tmp_path):
    log = tmp_path / "sfa-pack-tp0-321-2.bin"
    log.write_bytes(b"incomplete")
    result = run_tool("analyze_sfa_pack.py", log, check=False)
    assert result.returncode != 0
    assert "truncated pack header at byte 0" in result.stderr
