# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import analyze_decode_prefetch as a  # noqa: E402


def task(lo, hi, stream=0, name="allreduce", op="hccl"):
    return a.Task(lo * 1000, hi * 1000, stream, 47, 0, op, name, "")


def sample(front, copy, gate):
    key = (0, "allreduce", 1)
    s = a.Sample(
        0,
        200_000,
        {},
        {key: front},
        {1: [copy]},
        {copy: (1, 0, 1)},
        {1: 150_000},
        [gate] if gate else [],
        None,
        (),
        [(0, [1])],
    )
    return s


def test_shared_grant_net_and_tail():
    # Baseline reference: 27 us of front, 40 us isolated copy. Joint grant finishes at 40 us.
    c = task(0, 40, 1, "copy", "copy_piece")
    on = sample(task(0, 27), c, (0, 0, 27000, 27000, 40000))
    off = sample(task(50, 77), c, None)
    out = a.window_report([on], [off])
    row = out["windows"]["allreduce"]
    assert row["net_saved_us"]["mean"] == 27
    assert row["exposed_vs_front_us"]["mean"] == 13
    assert out["percent"]["matched_grants_net_pct"] == 67.5
    # Two neighbours share the same grant; their work and tail are accounted for once.
    off.slots[(0, "second", 1)] = task(77, 80)
    on.slots[(0, "second", 1)] = task(27, 30)
    out = a.window_report([on], [off])
    assert out["counts"]["referenced_windows"] == 1
    assert out["windows"]["allreduce+second"]["net_saved_us"]["mean"] == 30
    # An operator stretched through a copy can still hide part of that copy.
    on.slots = {(0, "allreduce", 1): task(0, 67)}
    off.slots.pop((0, "second", 1))
    on.gates = [(0, 0, 67000, 67000, 67000)]
    assert a.window_report([on], [off])["windows"]["allreduce"]["net_saved_us"]["mean"] == 0


def test_fifo_deadlines_and_missing_reference():
    c = task(0, 40, 1, "copy", "copy_piece")
    s = sample(task(0, 27), c, (0, 0, 27000, 27000, 40000))
    s.deadline_groups = [(0, [1, 2, 3])]
    s.waits = {1: 10, 2: 20, 3: 30}
    assert a.replay_budget(s, {1: 10, 2: 10, 3: 10}, [(11, 15, 40)]) == 20
    assert a.replay_budget(s, {1: 10, 2: 10, 3: 10}, [(0, 5, 40)]) == 30
    assert a.replay_budget(s, {1: 10, 2: None, 3: 10}, []) is None
    s.waits = {1: 150_000}
    s.deadline_groups = [(0, [1])]
    assert a.window_report([s], [])["percent"]["matched_grants_net_pct"] is None


def write_trace(path, side, offset=0):
    events = [{"ph": "M", "pid": 9, "name": "process_name", "args": {"name": "Ascend Hardware"}}]

    def add(name, start, dur, tid, sid, kind="AI_CORE"):
        events.append(
            {
                "ph": "X",
                "name": name,
                "pid": 9,
                "tid": sid,
                "ts": offset + start,
                "dur": dur,
                "args": {"Task Type": kind, "Physic Stream Id": sid, "Model Id": 47, "Task Id": tid},
            }
        )

    for i in range(2):
        offset += 1000
        add("RmsNorm", 0, 3, 1, 5)
        add("KvRmsNormRopeCache", 4, 3, 2, 5)
        if side:
            add("CAPTURE_RECORD", 8, 1, 3, 5, "CAPTURE_RECORD")
        add("sfa_copy", 12, 4, 4, 5)
        add("SparseFlashAttentionDcp", 20, 8, 5, 5)
        if side:
            add("MEM_WRITE_VALUE", 30, 0, 7, 5, "MEM_WRITE_VALUE")
            add("NOTIFY_RECORD", 30, 0, 8, 5, "NOTIFY_RECORD")
            add("DynamicQuant", 31, 12, 9, 5)
            add("SfaCopyPiece", 31, 22, 21, 7)
            add("NOTIFY_RECORD", 53, 0, 22, 7, "NOTIFY_RECORD")
            add("CAPTURE_RECORD", 53, 0, 23, 7, "CAPTURE_RECORD")
            add("MEM_WRITE_VALUE", 43, 0, 10, 5, "MEM_WRITE_VALUE")
            add("NOTIFY_WAIT", 43, 10, 11, 5, "NOTIFY_WAIT")
        else:
            add("DynamicQuant", 31, 12, 9, 5)
        add("AddRmsNormBias", 54, 6, 12, 5)
        if side:
            add("MEM_WRITE_VALUE", 60, 0, 13, 5, "MEM_WRITE_VALUE")
            add("NOTIFY_RECORD", 60, 0, 14, 5, "NOTIFY_RECORD")
            add("CAPTURE_WAIT", 61, 1, 15, 5, "CAPTURE_WAIT")
            add("MEM_WRITE_VALUE", 62, 0, 16, 5, "MEM_WRITE_VALUE")
            add("NOTIFY_WAIT", 62, 0, 17, 5, "NOTIFY_WAIT")
        else:
            add("sfa_copy", 61, 22, 14, 5)
        add("KvRmsNormRopeCache", 85, 3, 18, 5)
        add("SparseFlashAttentionDcp", 90, 8, 19, 5)
        add("AddRmsNormBias", 110 if side else 120, 2, 20, 5)
    path.write_text(json.dumps({"traceEvents": events}))


def test_cli_with_client_capture_and_baseline(tmp_path):
    paths = []
    for mode in ("on", "off"):
        client = tmp_path / ("decode-profile-" + mode)
        client.mkdir()
        worker = tmp_path / ("dp0_pp0_tp0_dcp0_ep0_rank0_111_" + mode + "_ascend_pt")
        worker.mkdir()
        p = worker / "trace_view.json"
        write_trace(p, mode == "on")
        (client / "result.json").write_text(
            json.dumps(
                {
                    "traces": [str(p)],
                    "concurrency": 1,
                    "measurements": [{"request_seconds": 2.0, "completion_tokens": 128}],
                }
            )
        )
        paths.append(client)
    report = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "analyze_decode_prefetch.py"),
            str(paths[0]),
            "--baseline",
            str(paths[1]),
            "--layers",
            "2",
            "--output",
            str(report),
        ],
        check=True,
    )
    data = json.loads(report.read_text())
    key = "47/stream5"
    graph = data["enabled"]["graphs"][key]
    assert graph["replays"] == 2
    assert graph["verified_indexer_group_sizes"] == {"1": 2}
    assert graph["ms_per_replay"]["close_wait_ms"]["mean"] == 0.010
    assert graph["ms_per_replay"]["side_x_main_compute_ms"]["mean"] == 0.012
    assert graph["layers"]["1"]["kv_pending_us"]["mean"] == 0
    assert data["enabled"]["serving"]["request_tpot_ms"] is None
    assert data["enabled"]["serving"]["request_e2e_ms"]["mean"] == 2000
    delta = data["analysis"][key]["comparison"]
    assert delta["device_saved_ms_per_replay"] == pytest.approx(0.010)
    assert delta["reconciliation_error_ms"] == pytest.approx(0)
    assert data["analysis"][key]["window_analysis"]["percent"]["isolated_reference_FIFO_pct"] == pytest.approx(54.545)


def test_rank_resolution_and_benchmark(tmp_path):
    for rank in (0, 10):
        p = tmp_path / f"x{rank}_ascend_pt"
        p.mkdir()
        (p / f"profiler_info_{rank}.json").touch()
        (p / "trace_view.json").touch()
    assert a.resolve(tmp_path, 0)[0].parent.name == "x0_ascend_pt"
    bench = tmp_path / "bench.json"
    bench.write_text('{"mean_tpot_ms": 12.25}')
    assert a.serving({}, bench)["request_tpot_ms"]["mean"] == 12.25
    with pytest.raises(ValueError, match="rank 3"):
        a.resolve(tmp_path, 3)


@pytest.mark.parametrize("gated", [True, False])
def test_query_first_pairs_the_post_query_wait(tmp_path, gated):
    path = tmp_path / "trace_view.json"
    write_trace(path, True)
    rows = json.loads(path.read_text())["traceEvents"]
    result = []
    for r in rows:
        if r["ph"] != "X":
            result.append(r)
            continue
        sid, tid = r["tid"], r["args"]["Task Id"]
        base = r["ts"] // 1000 * 1000
        if not gated and (r["name"] in {"MEM_WRITE_VALUE", "NOTIFY_WAIT", "NOTIFY_RECORD"}):
            continue
        if sid == 7 and tid == 23:
            r["args"]["Task Id"] = 25  # Export contains extra side instructions before done.
        if sid == 5 and tid >= 13:
            r["args"]["Task Id"] += 10
            if tid <= 17:
                r["ts"] += 20
        if sid == 5 and tid == 12:
            for name, task_id, ts, dur, kind in (
                ("CAPTURE_WAIT", 13, 60, 1, "CAPTURE_WAIT"),  # unrelated, after the input norm
                ("QuantBatchMatmul", 15, 62, 3, "AI_CORE"),
                ("InterleaveRope_bf16", 18, 68, 3, "AI_VECTOR_CORE"),
                ("pack_sfa_dcp_queries", 19, 72, 1, "AI_VECTOR_CORE"),
                ("CAPTURE_RECORD", 20, 74, 1, "CAPTURE_RECORD"),  # start Q exchange
                ("CAPTURE_WAIT", 28 + 1, 89, 1, "CAPTURE_WAIT"),  # Q HCCL join after KV write
            ):
                result.append(
                    {
                        **r,
                        "name": name,
                        "ts": base + ts,
                        "dur": dur,
                        "args": {**r["args"], "Task Type": kind, "Task Id": task_id},
                    }
                )
            # Move SFA and tail past the HCCL join's task id.
        if sid == 5 and tid >= 19:
            r["args"]["Task Id"] += 1
        result.append(r)
    path.write_text(json.dumps(result))
    graphs, _, _ = a.samples_from(path, 2)
    for sample in graphs[47, 5]:
        assert sample.issue is None
        assert sample.waits[1] - sample.start == 81_000
        assert sample.layers[1]["kv_pending_us"] == 0
        assert sample.layers[1]["ready_early_us"] == 28


@pytest.mark.parametrize("early", [False, True])
def test_value_only_gate_accounts_copy_as_consumer_wait_and_zero_close_wait(tmp_path, early):
    path = tmp_path / "trace_view.json"
    write_trace(path, True)
    rows = []
    for event in json.loads(path.read_text())["traceEvents"]:
        if event["ph"] == "X":
            stream, tid = event["tid"], event["args"]["Task Id"]
            base = event["ts"] // 1000 * 1000
            if early and stream == 5 and tid == 9:
                for kind, task_id, start, dur in (
                    ("MEM_WRITE_VALUE", 6, 29, 1), ("CAPTURE_WAIT", 7, 30, 1),
                    ("MEM_WRITE_VALUE", 8, 31, 0),
                ):
                    rows.append({**event, "name": kind, "ts": base + start, "dur": dur,
                                 "args": {**event["args"], "Task Type": kind, "Task Id": task_id}})
            if (stream == 5 and tid in (7, 8, 10, 11, 14, 17)) or (stream == 7 and tid == 22):
                continue
            if stream == 7 and tid == 21:
                rows.append({**event, "name": "MEM_WAIT_VALUE", "ts": base + 31, "dur": 30,
                             "args": {**event["args"], "Task Type": "MEM_WAIT_VALUE", "Task Id": 20}})
                event["ts"] = base + 61
            if stream == 7 and tid == 23:
                event["ts"] = base + 83
                event["args"]["Task Id"] = 22
            if stream == 5 and tid == 15:
                event["dur"] = 23
                event["args"]["Task Id"] = 14
            if stream == 5 and tid == 16:
                event["ts"] = base + 84
                event["args"]["Task Id"] = 15
        rows.append(event)
    path.write_text(json.dumps(rows))
    graphs, _, _ = a.samples_from(path, 2)
    for sample in graphs[47, 5]:
        assert sample.issue is None and len(sample.gates) == 1 + early
        assert sample.values["close_wait_ms"] == 0
        assert sample.values["side_x_main_compute_ms"] == 0
        assert sample.layers[1]["kv_pending_us"] == 22
        assert sample.values["early_window_body_ms"] == (0.001 if early else 0)
        assert sample.values["side_copy_in_early_windows_ms"] == 0


def test_value_grant_reports_trailing_copy_beyond_close(tmp_path):
    path = tmp_path / "trace_view.json"
    write_trace(path, True)
    rows = json.loads(path.read_text())["traceEvents"]
    for e in rows:
        if e["ph"] != "X":
            continue
        args = e["args"]
        tid, sid, base = args["Task Id"], e["tid"], e["ts"] // 1000 * 1000
        if sid == 7 and tid == 22:
            e["name"] = args["Task Type"] = "MEM_WAIT_VALUE"
            args["Task Id"], e["ts"] = 20, base + 30
        if sid == 5:
            if tid == 15:
                args["Task Id"] = 14
            elif tid == 16:
                args["Task Id"] = 15
            elif tid in (8, 11, 14, 17):
                e["ph"] = "i"
            elif tid == 10:
                e["ts"] = base + 35
    path.write_text(json.dumps(rows))
    graphs, _, _ = a.samples_from(path, 2)
    for s in graphs[47, 5]:
        assert s.issue is None and len(s.gates) == 2
        assert s.values["early_window_body_ms"] == 0.005
        assert s.values["side_copy_in_early_windows_ms"] == 0.004
        assert s.values["side_outside_grant_x_foreground_ms"] == 0.008
        assert s.values["close_wait_ms"] == 0


def test_measured_collective_split_at_fifo_deadline():
    c = task(0, 40, 1, "copy", "copy_piece")
    s = sample(task(0, 27), c, None)
    s.deadline_groups = [(0, [1, 2])]
    s.waits = {1: 10, 2: 30}
    grant = a.trace.Intervals([(5, 25)])
    assert a.replay_budget(s, {1: 10, 2: 10}, (), observed=grant) == 15


def test_worker_directory_matches_only_its_client_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    worker = tmp_path / "rank0_14926_20261201105006003_ascend_pt"
    worker.mkdir()
    path = worker / "trace_view.json"
    path.touch()
    for tag, raw in (("on", worker), ("off", tmp_path / "rank0_other_ascend_pt")):
        root = tmp_path / f"decode-profile-{tag}"
        root.mkdir()
        (root / "result.json").write_text(json.dumps({"run_id": tag, "raw_profiles": [str(raw)]}))
    assert a.resolve(worker, 0)[1]["run_id"] == "on"
    assert a.resolve(path, 0)[1]["run_id"] == "on"
