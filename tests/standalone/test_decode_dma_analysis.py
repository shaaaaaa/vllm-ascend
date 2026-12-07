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


@pytest.mark.parametrize("handles", [0, 3])
def test_ring_metadata_with_cpu_or_downloaded_source_table(handles):
    sizes = [131072, 131072, 1024] + [128] * handles
    tasks = [full.Task(i, i + 1, 89, 47, i, "dma", "", size=size, direction="D2H") for i, size in enumerate(sizes)]
    assert full.feeder_id_payload(tasks, 3, None) == ("full" if handles else "full_cpu_sources", tasks[:2])
    assert full.feeder_id_payload(tasks + [tasks[0]], 3, None) == (None, None)


def test_one_empty_ring_publication_covers_three_consumers_on_identified_worker():
    ready = full.Task(11000, 12000, 89, 47, 2, "write", "")
    acks = [(layer, 14000 + layer * 100, None) for layer in range(3)]
    assert full.ring_packets([ready], acks, 10000) is None
    assert full.ring_packets([ready], acks, 10000, known_worker=True) == [([], ready)] * 3
    late = ready._replace(start=15500, end=16000)
    assert full.ring_packets([late], acks, 10000, known_worker=True) is None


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


def test_before_submit_counts_latency_and_unmarked_device_time(tmp_path, capsys):
    rows = []
    for start in (100, 400):
        for layer in range(78):
            args = {"Task Type": "AI_VECTOR_CORE", "Physic Stream Id": 93, "Model Id": 47, "Task Id": layer + 1}
            rows.append(
                event(
                    "SparseFlashAttentionDCP", 9, 93, start + 2 * layer, 1, **args, **{"Input Shapes": [[32, 1, 512]]}
                )
            )
    rows.extend(
        [
            event("sfa_full_graph::target_replay", 1, 12, 349, 10),
            event("AscendCL@aclmdlRIExecuteAsync", 2, 12, 350, 2, connection_id=42),
            event(
                "MODEL_EXECUTE",
                9,
                7,
                398,
                2,
                **{"Task Type": "MODEL_EXECUTE", "Physic Stream Id": 7, "connection_id": 42},
            ),
            event("AscendCL@aclGetTensorDesc", 2, 12, 283, 14),
            event("SomeKernel", 9, 5, 295, 13, **{"Task Type": "AI_CORE", "Physic Stream Id": 5}),
        ]
    )
    for op, tid, start, length in (
        ("select", 12, 245, 15),
        ("zero_", 12, 260, 20),
        ("fill_", 12, 262, 10),
        ("select", 13, 290, 30),
        ("copy_", 12, 335, 20),
    ):
        rows.append({**event("aten::" + op, 1, tid, start, length), "cat": "cpu_op"})
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    capture = replay_gap.scan(path, submit_detail=True)
    (stats,) = capture["submit_detail"].values()
    assert stats["target start to next target start"] == 300_000
    assert stats["previous target duration"] == 155_000
    assert stats["previous target start to next host submit"] == 250_000
    assert stats["aten::zero_", "calls"] == stats["aten::fill_", "calls"] == 1
    assert stats["aten::zero_", "ns"] == 20_000
    assert stats["aten::fill_", "ns"] == 10_000
    assert stats["aten::select", "partial"] == stats["aten::copy_", "partial"] == 1
    assert stats["aten::select", "calls"] == stats["aten::copy_", "calls"] == 0
    assert capture["reasons"]["before submit, outside named caller ops"] == 55_000
    assert stats["caller in AscendCL API"] == 14_000
    assert stats["rank active in compute, collective or DMA"] == 11_000
    assert stats["no caller ACL API or tracked rank activity"] == 30_000
    # Move the previous target's end by 5 us without changing either start or the CPU submit.
    rows[77]["dur"] += 5
    rows.append({**event("aten::fill_", 1, 12, 317, 30), "cat": "cpu_op"})
    path.write_text(json.dumps(rows), encoding="utf-8")
    replay_gap.compare(capture, replay_gap.scan(path, submit_detail=True))
    output = capsys.readouterr().out
    assert "0.155 -> 0.160  +0.005" in output
    assert "0.300 -> 0.300  +0.000" in output
    assert "1.00/2.00   10.00/20.00   0.010/0.040" in output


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
