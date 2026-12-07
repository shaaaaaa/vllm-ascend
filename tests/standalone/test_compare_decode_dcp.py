# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_decode_dcp as dcp  # noqa: E402
import compare_decode_host_dma as tr  # noqa: E402


def event(name, pid, lane, start, duration, args=None, cat=""):
    return dict(name=name, pid=pid, tid=lane, ts=start, dur=duration, ph="X", args=args or {}, cat=cat)


def trace_data(enabled, rank, batch=16, delayed_rank=3):
    clock = [0, -5, 7, 11][rank]
    size = batch * 6144 * 2
    graph = 47 if enabled else 81 + rank
    out = []
    for replay in range(3):
        now = 10_000 + 30_000 * replay + clock
        instruction = 0

        def kernel(name, dur, shape=None):
            nonlocal now, instruction
            instruction += 1
            args = {"Task Type": "AI_VECTOR_CORE", "Physic Stream Id": 93, "Task Id": instruction, "Model Id": graph}
            if shape:
                args["Input Shapes"] = [shape]
            out.append(event(name, 9, 93, now, dur, args))
            now += dur + 1

        def reduce(tid, slow=False):
            nonlocal now
            late = 1970 if slow and rank == delayed_rank else 0
            dur = (2020 if slow else 20) - late
            start = now + late
            out.append(
                event(
                    "AivKernel",
                    9,
                    89,
                    start,
                    dur,
                    {"Task Type": "COMMUNICATION", "Physic Stream Id": 89, "Task Id": tid, "Model Id": 4294967295},
                )
            )
            out.append(
                event("allreduceAivKernel", 29, 1, start, dur, {"stream id": 89, "task id": tid, "size(Byte)": size})
            )
            out.append(event(f"hcom_allReduce__{tid}", 29, 4, start, dur, {"count": size // 2, "data_type": "BFP16"}))
            now += late + dur + 1

        kernel("MaskedFill", 2)
        reduce(155)
        for layer in range(3):
            kernel("RmsNorm" if layer == 0 else "AddRmsNormBias", 6)
            kernel("QuantBatchMatmul", 12, [batch, 6144])
            kernel("KvRmsNormRopeCache", 12)
            kernel(
                "SparseFlashAttentionDCP" if enabled else "SparseFlashAttention",
                50,
                [batch, 128 if enabled else 32, 512],
            )
            kernel("TransposeBatchMatMul", 10)
            kernel("QuantBatchMatmul", 22)
            reduce(2 * layer, not enabled and layer == 1 and replay == 0)
            kernel("AddRmsNormDynamicQuant", 5)
            kernel("Swiglu", 6)
            kernel("QuantBatchMatmul", 18)
            reduce(2 * layer + 1)
        kernel("AddRmsNormBias", 7)
    out.append(event("gloo:all_reduce", 1, 70, 21000, 2430, cat="cpu_op"))
    return out


def worker(tmp, enabled, rank=0, delayed_rank=3):
    name = tr.BEFORE if enabled else dcp.NO_DCP
    if rank:
        name = name.replace("tp0_dcp0_ep0_rank0", f"tp{rank}_dcp0_ep{rank}_rank{rank}")
    folder = tmp / "vllm_profile" / "D_dp0" / name / "ASCEND_PROFILER_OUTPUT"
    folder.mkdir(parents=True)
    path = folder / "trace_view.json"
    path.write_text(json.dumps({"traceEvents": trace_data(enabled, rank, delayed_rank=delayed_rank)}), encoding="utf-8")
    return path


def test_default_captures_compare_different_sfa_shapes_and_find_late_peer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for enabled, elapsed in ((True, 2.0), (False, 3.27)):
        path = worker(tmp_path, enabled)
        folder = tmp_path / f"decode-profile-{enabled}"
        folder.mkdir()
        manifest = dict(
            raw_profiles=[path.parent.parent.name],
            measurements=[dict(request_seconds=elapsed, ttft_seconds=1, completion_tokens=128)],
            model="GLM",
            concurrency=1,
            prefix_tokens=24576,
            output_tokens=128,
            prompt_sha256=["same"],
        )
        (folder / "result.json").write_text(json.dumps(manifest), encoding="utf-8")
    for rank in (1, 2, 3):
        worker(tmp_path, False, rank)
    dcp.main(["--layers", "3"])
    text = capsys.readouterr().out
    assert "[TPOT] DCP-off minus baseline=+10.000" in text
    assert "qkv_shape=16x6144 tp_bytes=196608" in text
    assert "baseline-weighted delta=+0.667 ms/target replay" in text
    assert "long AllReduce outside main kernels: 0.000->0.673" in text
    assert "graph=81 L1 O projection bytes=196608" in text
    assert "baseline same shape/layer/site/bytes n=3 p50/p95/max_us=20.0/20.0/20.0" in text
    assert "host Gloo gloo:all_reduce" in text and "between adjacent targets" in text
    assert "r0:2020.0 r1:2020.0 r2:2020.0 r3:50.0" in text
    limits = text.split("before last TP entry_us=[", 1)[1].split("]", 1)[0]
    lo, hi = map(float, limits.split(","))
    assert 1900 < lo <= 1970 <= hi < 2020
    assert "latest rank=3" in text and "vs_r0=+1970.0" in text
    assert "before the last participant enters" in text
    assert "four-rank bounded 1/1 calls, 2.020/2.020 summed task ms" in text
    assert "majority counts={'before': 1}" in text and "latest rank counts={3: 1}" in text


def test_matching_tp_durations_place_long_tail_after_entry(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    worker(tmp_path, True)
    for rank in range(4):
        path = worker(tmp_path, False, rank, delayed_rank=None)
    peer = dcp.read_peer(path, 3)
    assert all((-1, "embedding") in replay.sites for replay in peer.rounds.values())
    dcp.main(["--layers", "3"])
    text = capsys.readouterr().out
    assert "all four participants already in the collective" in text
    assert "latest rank=unresolved" in text
    assert "majority counts={'after': 1}" in text


def test_kv_delivery_accounts_for_only_unhidden_time():
    def dma(begin, end, task, size):
        return tr.Task(begin * 1000, end * 1000, 89, -1, task, "dma", "Memcpy", size=size)

    mark = tr.Task(119_000, 120_000, 89, -1, 4, "write", "MEM_WRITE_VALUE")
    moves = [dma(30, 50, 1, 1024), dma(45, 65, 2, 2048), dma(85, 110, 3, 1024)]
    wait = (20_000, 125_000)
    stats = tr.ring_delivery(wait, mark, moves, 10_000)
    assert [stats[k] for k in ("need_us", "first_us", "ready_us", "h2d_us", "gaps_us", "bytes")] == [
        10,
        20,
        110,
        60,
        20,
        4096,
    ]
    assert [stats[k] for k in ("wait_before_us", "wait_active_us", "wait_gaps_us", "wait_tail_us")] == [10, 60, 20, 10]
    late = tr.ring_delivery((55_000, 95_000), mark, moves, 10_000)
    assert [late[k] for k in ("wait_before_us", "wait_active_us", "wait_gaps_us", "wait_tail_us")] == [0, 20, 20, 0]
    early = tr.ring_delivery((140_000, 145_000), mark, moves, 10_000)
    assert sum(v for k, v in early.items() if k.startswith("wait_")) == 0
    missing = tr.ring_delivery(wait, mark, None, 10_000)
    assert missing["wait_unknown_us"] == 100 and "bytes" not in missing
    empty = tr.ring_delivery(wait, mark, [], 10_000)
    assert empty["wait_empty_us"] == 100 and empty["bytes"] == 0
    assert "bytes" not in tr.ring_delivery(wait, mark, [moves[0]._replace(size=-1)], 10_000)


def test_kv_rank_reports_the_same_call_and_excludes_unknown_sizes(tmp_path, monkeypatch, capsys):
    peers = {}
    for rank in range(4):
        path = worker(tmp_path, False, rank, delayed_rank=1)
        peers[rank] = dcp.read_peer(path, 3)
        entry = {"wait_active_us": 300 * rank, "h2d_us": 350 + rank}
        if rank == 1:
            entry["bytes"] = 4096
        peers[rank].rows = [
            dict(start=k, layer_stats={1: {"pending_us": 300 * rank, "delivery": entry}}) for k in peers[rank].rounds
        ]
    ref = peers[0]
    long = next(t for t in ref.physical if t.end - t.start >= ref.long_ns)
    dcp.peers_report(peers, [long], kv_rank=1)
    report = capsys.readouterr().out
    assert "[KV DELIVERY] r1 uniquely last at O projection; 1 verified KV wait pairs" in report
    assert "[KV DELIVERY] rank0_ts_us=" in report
    assert "active=0.0/300.0(+300.0,n=1)" in report
    assert "missing_bytes=1/1" in report and "equal_byte_H2D_active=n/a[n=0]" in report
    monkeypatch.chdir(tmp_path)
    dcp.main(["--tp-only", "--kv-rank", "1", "--layers", "3", dcp.NO_DCP])
    report = capsys.readouterr().out
    assert "zero verified pairs" in report and "[EXPORT]" not in report


def test_observed_peers_yield_partial_bounds(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    worker(tmp_path, True)
    worker(tmp_path, False)
    worker(tmp_path, False, 3)
    dcp.main(["--layers", "3", "--ranks", "0", "3"])
    text = capsys.readouterr().out
    assert "before last observed peer entry_us=" in text and "all-four-rank post-entry time=n/a" in text
    assert "vs_r0=+1970.0" in text and "latest rank=3" not in text
    assert "[TP LONG]" not in text


def test_long_tail_population_keeps_unmatched_calls_and_per_replay_clock_bounds(tmp_path, capsys):
    peers = {}
    for rank in range(4):
        path = worker(tmp_path, False, rank)
        if rank == 3:
            data = json.loads(path.read_text(encoding="utf-8"))
            for e in data["traceEvents"]:
                e["ts"] += 40 if 30_000 < e["ts"] < 60_000 else -40
            path.write_text(json.dumps(data), encoding="utf-8")
        peers[rank] = dcp.read_peer(path, 3)
        peers[rank].rows = [
            dict(start=k, layer_stats={1: {"pending_us": 1800 if rank == 3 else 0}}) for k in peers[rank].rounds
        ]
    ref = peers[0]
    long = next(t for t in ref.physical if t.end - t.start >= ref.long_ns)
    ref.physical.append(long._replace(task=999))  # Identified hardware AR, no unique matching TP site.
    dcp.peers_report(peers, [long])
    text = capsys.readouterr().out
    assert "clock scope=per replay, bounded replays=3" in text
    assert "four-rank bounded 1/2 calls, 2.020/4.040 summed task ms" in text
    assert "mean consumer KV_pending_us r0=0.0 r3=1800.0 diff=+1800.0" in text


def test_export_missing_uses_only_this_candidates_raw_peers(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    worker(tmp_path, False)
    worker(tmp_path, False, 2)
    raw = {}
    for enabled, rank in ((False, 1), (False, 3), (True, 1)):
        path = worker(tmp_path, enabled, rank)
        (path.parent.parent / "FRAMEWORK").mkdir()
        if not enabled:
            raw[path.parent.parent] = path, path.read_bytes()
        path.unlink()

    def export(command):
        assert {Path(name) for name in command[3:]} == raw.keys()
        for path, payload in raw.values():
            path.write_bytes(payload)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(tr.subprocess, "run", export)
    dcp.main(["--layers", "3", "--tp-only", "--export-missing", dcp.NO_DCP])
    report = capsys.readouterr().out
    assert "[EXPORT] 2 matched raw workers" in report and "four-rank bounded 1/1 calls" in report
    assert "[SERVICE]" not in report and "[DECODE]" not in report


def test_tp_only_short_collectives_use_the_requested_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    worker(tmp_path, True)
    dcp.main(["--layers", "3", "--tp-only", tr.BEFORE])
    assert "no matched in-target TP site at or above 1800 us" in capsys.readouterr().out


def test_rank0_and_partial_exports_keep_local_evidence(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    worker(tmp_path, True)
    worker(tmp_path, False)
    peer = worker(tmp_path, False, 1)
    peer.write_text("[{", encoding="utf-8")
    dcp.main(["--layers", "3"])
    report = capsys.readouterr().out
    assert "r1 unavailable" in report and "[TP] rank 0 only" in report
    assert "physical AR in same interval_us=2020.0" in report
    assert "kernel_us=22.0" in report
    assert "all-four" not in report and "latest rank=3" not in report


def test_ambiguous_or_conflicting_batch_anchors_are_excluded():
    def row(model, q, size, sfa):
        return dict(
            id=model,
            stream=93,
            layers=78,
            dcp="DCP" if model == 47 else "ordinary",
            routed=(),
            layout_observed=True,
            qkv_shape=q,
            tp_bytes=size,
            sfa_shape=sfa,
        )

    a = row(47, "16x6144", 196608, "16x128x512")
    b = row(81, "16x6144", 196608, "16x32x512")
    assert len(dcp.shape_pairs([a], [b])) == 1
    assert not dcp.shape_pairs([a], [{**b, "qkv_shape": "32x6144"}])
    assert not dcp.shape_pairs([a], [{**b, "tp_bytes": 393216}])
    assert not dcp.shape_pairs([a], [b, {**b, "id": 82, "sfa_shape": "16x64x512"}])


def test_logical_scope_with_short_physical_task_and_other_hccl(capsys):
    a, b = dcp.RankTrace(), dcp.RankTrace()
    for run in (a, b):
        run.rounds[0] = dcp.Round(0, 4 * dcp.MS)
        run.order = [0]
    b.scopes["device hcom envelope"].add(dcp.Scope(1000, 2_001_000, "hcom_allReduce", 4096))
    b.physical = [tr.Task(4000, 24_000, 9, 47, 1, "allreduce", "AivKernel", size=4096)]
    b.other_hccl = tr.Intervals([(14_000, 54_000)])
    dcp.scope_report(a, b, 1_800_000)
    result = capsys.readouterr().out
    assert "physical AR in same interval_us=20.0" in result
    assert "other hardware HCCL outside AR_us=30.0 envelope outside identified HCCL_us=1950.0" in result


def test_invalid_threshold_rejected():
    with pytest.raises(SystemExit):
        dcp.main(["--long-us", "nan"])
