# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_decode_host_dma as full  # noqa: E402
import decode_lite as lite  # noqa: E402
import replay_gap  # noqa: E402


def event(name, pid, lane, start, duration, **args):
    return {"ph": "X", "pid": pid, "tid": lane, "name": name, "ts": start, "dur": duration, "args": args}


@pytest.mark.parametrize("dispatch_id, linked", [(42, True), (43, False)])
def test_replay_submitted_before_previous_target_finishes(tmp_path, dispatch_id, linked):
    rows = []
    for start in (100, 400):
        for layer in range(78):
            args = {"Task Type": "AI_VECTOR_CORE", "Physic Stream Id": 93, "Model Id": 47, "Task Id": layer + 1}
            rows.append(event("SparseFlashAttentionDCP", 9, 93, start + 2 * layer, 1, **args))
    rows.append(event("sfa_full_graph::target_replay", 1, 12, 200, 10))
    rows.append(event("AscendCL@aclmdlRIExecuteAsync", 2, 12, 201, 2, connection_id=42))
    dispatch = {"Task Type": "MODEL_EXECUTE", "Physic Stream Id": 7, "connection_id": dispatch_id}
    rows.append(event("MODEL_EXECUTE", 9, 7, 398, 2, **dispatch))
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    result = replay_gap.scan(path)
    assert result["wall"] == 145_000
    assert result["eligible"] == 1
    if linked:
        assert result["pairs"] == result["early"] == 1
        assert result["stages"][replay_gap.LATE] == 0
        assert result["stages"][replay_gap.QUEUED] == 143_000
        assert result["stages"][replay_gap.START] == 2_000
    else:
        assert result["pairs"] == result["early"] == 0
        assert result["unresolved"] == result["wall"]


def test_dma_gaps_crossing_host_api_return(tmp_path, capsys):
    lane = 89
    rows = [event("aclrtMemcpyBatchAsync", 2, 12, 0, 20, connection_id=42)]
    for task, start in enumerate((10, 16, 30), start=1):
        args = {"Task Type": "MEMCPY_ASYNC", "Physic Stream Id": lane, "Task Id": task, "connection_id": 42}
        rows.append(event("MEMCPY_ASYNC", 9, lane, start, 2, **args))
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps({"traceEvents": rows}), encoding="utf-8")
    full.report_dma_gap_timeline([path], lane)
    report = capsys.readouterr().out
    assert "adjacent_pairs=2 total_ms=0.016" in report
    assert "while batch API still open=0.006 ms; after batch API returned=0.010 ms" in report
    assert lite.gaps([path], lite.scan([path], lane), lane)
    report = capsys.readouterr().out
    assert "within-batch gaps=0.016 ms | before API return=0.006 ms | after return=0.010 ms" in report
