# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path
from typing import NamedTuple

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
    rows.append(event("lmcache_ascend/v1/npu_connector/host_dma.py(274): prepare_ring_source", 1, 13, 275, 20))
    path.write_text(json.dumps(rows), encoding="utf-8")
    capture = replay_gap.scan(path, submit_detail=True)
    producer = capture["host_dma_cpu"]["stages"]["producer: prepare ring source"]
    assert producer["gap_ms"] == 0.020 and producer["caller_before_submit_ms"] == 0
    assert (
        full.between_target_activity(path, 78)["host_dma_cpu"]["stages"]["producer: prepare ring source"]["gap_ms"]
        == 0.020
    )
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


class Window(NamedTuple):
    start: int
    end: int


def test_host_cpu_source_frames_and_submit_thread():
    cpu = full.HostDmaCpu()
    source = "lmcache_ascend/v1/npu_connector/host_dma.py"
    build = f"{source}(25): _descriptor_words"
    cpu_op = {**event("aten::fill_", 1, 23, 14, 4, **{"Call stack": [build]}), "cat": "cpu_op"}
    for record in (
        {**event(build, 1, 23, 6, 14), "cat": "python_function"},
        cpu_op,
        cpu_op,
        {**event("unrelated/host_dma.py(25): _descriptor_words", 1, 12, 22, 5), "cat": "python_function"},
        {**event("aten::fill_", 1, 12, 27, 7), "cat": "cpu_op"},
        {
            "ph": "B",
            "name": rf"C:\repo\{source}(175): HostDmaSourceTable.prepare_upload",
            "pid": 1,
            "tid": 12,
            "ts": 20,
        },
        {"ph": "B", "name": "child", "pid": 1, "tid": 12, "ts": 21},
        {"ph": "E", "pid": 1, "tid": 12, "ts": 22},
        {"ph": "E", "pid": 1, "tid": 12, "ts": 23},
        event("AscendCL@aclrtMemcpyBatchAsync", 501, 700, 18, 3, **{"Thread Id": 12}),
    ):
        cpu.observe(record, record.get("name", ""), record.get("args", {}))
    a, b, excluded, c = Window(0, 10_000), Window(25_000, 30_000), Window(33_000, 34_000), Window(38_000, 40_000)
    result = cpu.summary([a, b, excluded, c], [a, b, c], {"12": full.Intervals([(10_000, 22_000)])})
    assert result["gaps"] == 1
    rows = result["stages"]
    assert set(rows) == {
        "build K/PE chunk address rows",
        "build K/PE chunk address rows [stack-linked CPU ops]",
        "prepare batch address table",
        "ACL batch submit (rank-wide)",
    }
    build_row = rows["build K/PE chunk address rows"]
    assert (build_row["calls"], build_row["target_ms"], build_row["gap_ms"]) == (1, 0.004, 0.010)
    assert build_row["caller_before_submit_ms"] == 0  # This producer runs on another thread during the gap.
    assert rows["build K/PE chunk address rows [stack-linked CPU ops]"]["wall_ms"] == 0.004
    assert rows["prepare batch address table"]["caller_before_submit_ms"] == 0.002
    assert rows["ACL batch submit (rank-wide)"]["caller_before_submit_ms"] == 0.003


def test_ring_cpu_submissions_use_verified_device_tasks_and_unique_links(tmp_path):
    cpu = full.HostDmaCpu()
    records = [
        event("AscendCL@aclrtMemcpyBatchAsync", 2, 21, 1, 2, connection_id=7),
        event("AscendCL@aclrtValueWrite", 2, 21, 5, 1, connection_id=8),
        event("AscendCL@aclrtMemcpyAsync", 2, 21, 12, 2),
        event("AscendCL@aclrtMemcpyBatchAsync", 2, 99, 10, 1, connection_id=9),
        event("AscendCL@aclrtMemcpyBatchAsync", 2, 99, 15, 1, connection_id=9),
    ]
    for i, (start, cid) in enumerate(((7, 7), (8, 7), (16, -1), (17, 9), (18, -1))):
        records.append(
            event(
                "Memcpy",
                9,
                89,
                start,
                0.5,
                **{"Task Type": "MEMCPY_ASYNC", "Physic Stream Id": 89, "Task Id": i, "connection_id": cid},
            )
        )
    records.append(
        event(
            "MEM_WRITE_VALUE",
            9,
            89,
            9,
            1,
            **{"Task Type": "MEM_WRITE_VALUE", "Physic Stream Id": 89, "Task Id": 10, "connection_id": 8},
        )
    )
    for phase, pid, tid, ts, key in (
        ("s", 2, 21, 13, "linked"),
        ("f", 9, 89, 16, "linked"),
        ("s", 2, 21, 13.5, "other_stream"),
        ("f", 9, 88, 18, "other_stream"),
    ):
        records.append({"ph": phase, "cat": "HostToDevice", "pid": pid, "tid": tid, "ts": ts, "id": key})
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    _, _, moves = full.read_hardware(path, host_cpu=cpu)[9]
    list(cpu.capture_flows(full.events(path), 9, {89}))
    cpu.kv_tasks.update(t for t in moves[89].rows if t.op == "dma")
    cpu.ready_tasks.update(t for t in moves[89].rows if t.op == "write")
    submits = {}
    assert cpu.link_ring(9, submits) == {"KV DMA tasks": [3, 5], "ready writes": [1, 1]}
    assert submits[89, 7000, 7500, 0].begin == 1000
    assert submits[89, 16000, 16500, 2].begin == 12000
    assert (89, 17000, 17500, 3) not in submits
    stages = cpu.summary([], [])["stages"]
    assert stages["ring KV H2D batch submit (linked)"]["calls"] == 1
    assert stages["ring KV H2D scalar submit (linked)"]["calls"] == 1
    assert stages["ring KV ready publish (linked)"]["calls"] == 1
    assert stages["ACL batch submit (rank-wide)"]["calls"] == 3


def test_nested_host_api_flow_finds_all_enclosing_calls():
    calls = {
        full.DmaBatchCall(1, 12, start, end, -1) for start, end in [(0, 90_000), (10_000, 20_000), (30_000, 40_000)]
    }
    rows = [full.DmaLaneTask(t, t + 1000, i, "MEMCPY_ASYNC", -1, 128, "H2D") for i, t in enumerate((94_000, 98_000))]
    flows = [{"ph": "s", "cat": "HostToDevice", "id": i, "pid": 1, "tid": 12, "ts": t} for i, t in enumerate((35, 45))]
    endpoints = {(9, t.begin): {("", str(i))} for i, t in enumerate(rows)}
    owners = full.match_dma_batches((), 9, rows, calls, endpoints, host_flows=flows)
    assert owners == {rows[1]: full.DmaBatchCall(1, 12, 0, 90_000, -1)}


def test_comparison_reports_join_for_the_matched_physical_layers(tmp_path, capsys):
    rows = [
        event(
            "SparseFlashAttentionDCP",
            9,
            93,
            start + 2 * layer,
            1,
            **{"Task Type": "AI_VECTOR_CORE", "Physic Stream Id": 93, "Model Id": 47, "Task Id": layer + 1},
        )
        for start in (10, 100)
        for layer in range(4)
    ]
    rows.append(event("lmcache_ascend/v1/npu_connector/host_dma.py(25): _descriptor_words", 1, 12, 25, 3))
    path = tmp_path / "trace_view.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    cpu = {}
    replays, skipped = full.capture(path, 4, cpu_report=cpu)
    assert not skipped and cpu["stages"]["build K/PE chunk address rows"]["gap_ms"] == 0.003
    g = full.describe(full.grouped(replays)[0])

    def layer(pending, join):
        return {"role": "A", "pending_us": full.summary(pending), "join_us": full.summary(join)}

    left = {**g, "per_layer": {1: layer([1, 1], [4, 4]), 3: layer([9, 9], [7, 7])}}
    right = {**g, "per_layer": {1: layer([2, 2], [5, 5])}}
    result = full.compare(0, left, right, "matched_shape", True)
    assert result["pending_us_per_layer_off_on"] == {"A": [1, 2]}
    assert "join=4.00/5.00 us/layer" in capsys.readouterr().out
