# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_decode_dcp as dcp  # noqa: E402
import compare_decode_host_dma as tr  # noqa: E402
import decode_pack_trace as pack  # noqa: E402


def event(name, pid, lane, start, duration, args=None, cat=""):
    return dict(name=name, pid=pid, tid=lane, ts=start, dur=duration, ph="X", args=args or {}, cat=cat)


def trace_data(enabled, rank, batch=16, delayed_rank=3, layers=3, slow_layer=1):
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
        for layer in range(layers):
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
            reduce(2 * layer, not enabled and layer == slow_layer and replay == 0)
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


def host_group(meta, entries, returns, *, mixed_ids=False, switch_worker=False):
    cpu = tr.HostDmaCpu(apis_only=True)
    ring = tr.RingTransfers(3, "verified")
    layers = (51, 52, 53)
    for i, layer in enumerate(layers):
        conn = 10 * layer
        tid = 8 if switch_worker and i == 1 else 7
        begin = meta + entries[i] * 1000
        ret = meta + returns[i] * 1000
        dev = meta + (2000 + i * 500) * 1000
        cpu.apis["batch"].add(tr.DmaBatchCall(2, tid, begin, begin + 1000, conn))
        cpu.apis["write"].add(tr.DmaBatchCall(2, tid, ret - 1000, ret, conn + 2))
        first = tr.Task(dev, dev + 1000, 89, -1, conn, "dma", "Memcpy", connection=conn)
        mark = tr.Task(dev + 9000, dev + 10000, 89, -1, conn + 2, "write", "ValueWrite", connection=conn + 2)
        ring.published[layer], ring.metadata_end[layer] = mark, meta
        cpu.ready_tasks.add(mark)
        if i == 0:
            # Both a D2H ID batch and an H2D KV batch may have the same name.
            if mixed_ids:
                other = tr.DmaBatchCall(2, tid, dev + 2000, dev + 3000, conn + 1)
                cpu.apis["batch"].add(other)
            last = first._replace(start=dev + 4000, end=dev + 8000, task=conn + 1, connection=conn + int(mixed_ids))
            probe = (first, last)
            ring.worker_groups.append((layers, probe))
        else:
            ring.packets[layer] = [first]
            cpu.kv_tasks.add(first)
    owners = {}
    cpu.link_ring(9, owners, probe)
    tr.link_group_submissions(ring, cpu, owners)
    return ring


def test_cpu_submit_chain_uses_host_returns_and_paired_target_deadlines(capsys):
    a = host_group(400_000, [20, 55, 85], [25, 60, 90])
    b = host_group(7_600_000, [1020, 1155, 1175], [1035, 1160, 1180])
    assert a.host_submissions[51]["host_path"][2]["A"] == 20_000
    assert 51 not in a.packets and "to_submit_us" not in a.host_submissions[51]
    dcp.report_delivery([(a.host_submissions[i], b.host_submissions[i]) for i in (51, 52, 53)], 1, "test")
    report = capsys.readouterr().out
    assert "original linked targets=2 meta->target +1095.0 us/site; complete entry chains=2/2" in report
    assert "meta->A +1000.0(n=2)" in report and "A.return->B +90.0(n=2)" in report
    assert "B.return->C -5.0(n=1)" in report and "sum=+1095.0" in report
    assert "target=C pairs=1 meta->C=85.0/1175.0(+1090.0,n=1)" in report
    assert "A->A.return=5.0/15.0(+10.0,n=1) A.return->B=30.0/120.0(+90.0,n=1)" in report
    assert "B.return->C=25.0/15.0(-10.0,n=1)" in report


def test_missing_a_submit_still_splits_at_its_host_return(capsys):
    a = host_group(0, [20, 55, 85], [25, 60, 90])
    b = host_group(0, [20, 55, 85], [25, 60, 90], mixed_ids=True)
    assert 51 not in b.packets and "to_submit_us" not in b.host_submissions[51]
    dcp.report_host_paths([(a.host_submissions[53], b.host_submissions[53])], 1)
    report = capsys.readouterr().out
    assert "complete entry chains=0/1" in report
    assert "B->C=30.0/30.0(+0.0,n=1)" in report
    assert "ready anchor: meta->A.return=25.0/25.0(+0.0,n=1) A.return->B=30.0/30.0(+0.0,n=1)" in report
    assert "meta->A.return +0.0(n=1)" in report and "sum=+0.0" in report


def test_worker_switch_or_backwards_host_mark_excludes_cross_layer_chain():
    for ring in (
        host_group(0, [20, 55, 85], [25, 60, 90], switch_worker=True),
        host_group(0, [20, 55, 85], [70, 75, 90]),
    ):
        assert ring.host_submissions[53]["to_submit_us"] == 85
        assert ring.host_submissions[53]["host_path"] == (51, "C", {"meta": 0})


def trace_with_ring_worker(rank):
    rows = trace_data(False, rank, delayed_rank=1, layers=4, slow_layer=3)
    sites = [e["ts"] for e in rows if e["name"] == "SparseFlashAttention"]

    def device(name, lane, task, start, duration, **attrs):
        args = {"Task Type": name, "Task Id": task, "Physic Stream Id": lane, "Model Id": 81 + rank, **attrs}
        rows.append(event(name, 9, lane, start, duration, args))

    for replay, base in enumerate(sites[::4]):
        args = {"Task Type": "AI_VECTOR_CORE", "Task Id": 200, "Physic Stream Id": 93, "Model Id": 81 + rank}
        rows.append(event("sfa_copy_i32_s64", 9, 93, base - 0.75, 0.25, args))
        device("MEM_WRITE_VALUE", 30, 1, base + 1, 0.25)
        device("MEMCPY_ASYNC", 30, 2, base + 2, 1)
        for i in range(3):
            first = base + 20 + i * 12
            entry = base + 10 + i * 12 + (i + 1 if rank == 1 else 0)
            conn = 1000 + 100 * replay + i * 10
            rows.append(event("aclrtMemcpyBatchAsync", 1, 20, entry, 1, {"connection_id": conn}))
            rows.append(event("aclrtValueWrite", 1, 20, entry + 2, 1, {"connection_id": conn + 1}))
            # No direction or byte count on the device packets.
            device("MEMCPY_ASYNC", 89, i * 10 + 1, first, 1, connection_id=conn)
            device("MEMCPY_ASYNC", 89, i * 10 + 2, first + 1, 1, connection_id=conn)
            device("MEM_WRITE_VALUE", 89, i * 10 + 3, first + 3, 0.25, connection_id=conn + 1)
            device("MEM_WAIT_VALUE", 30, 10 * (i + 1), first - 2, 6)
            device("CAPTURE_RECORD", 30, 10 * (i + 1) + 1, first + 4, 0.25, **{"Event Id": 300 + i})
            use = sites[4 * replay + i + 1]
            device("CAPTURE_WAIT", 93, 201 + i, use - 0.75, 0.5, **{"Event Id": 300 + i})
    return rows


def test_tp_only_recovers_abc_worker_entries_from_four_exported_traces(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for rank in range(4):
        path = worker(tmp_path, False, rank)
        path.write_text(json.dumps({"traceEvents": trace_with_ring_worker(rank)}), encoding="utf-8")
    dcp.main(["--tp-only", "--kv-rank", "1", "--layers", "4", dcp.NO_DCP])
    report = capsys.readouterr().out
    assert "target=C pairs=1 meta->C=31.0/34.0(+3.0,n=1) complete=1" in report
    assert "meta->A +1.0(n=1)" in report and "sum=+3.0" in report
    assert "B.return->C=9.0/10.0(+1.0,n=1)" in report


def pack_record(layer, stamp, off_cpu=0, rows=20):
    header = pack.HEADER.pack(
        0x53465031,
        layer,
        rows,
        rows * 1152,
        2,
        3,
        10,
        10,
        12,
        15,
        25,
        27,
        67 + off_cpu,
        70 + off_cpu,
        stamp - 1,
        stamp + 1000,
    )
    return header + pack.SLICE.pack(29, 41, 10, 5, 0) + pack.SLICE.pack(35, 65 + off_cpu, 29, 6, 3)


def test_pack_file_links_only_once_and_splits_the_last_finishing_slice(tmp_path, capsys):
    worker_dir = tmp_path / dcp.NO_DCP
    replay = {"start": 0, "end": 10000, "layers": 78, "layer_stats": {53: {"delivery": {"host_api_ns": 5000}}}}
    path = tmp_path / "sfa-pack-tp0-283551-42.bin"
    path.write_bytes(pack_record(53, 5000, 100) + pack_record(54, 6000) * 2 + b"partial")
    assert pack.attach_pack_samples([replay], worker_dir, None)
    sample = replay["layer_stats"][53]["host_pack"]
    assert sample["dispatch_lock"] == 10 and sample["last_finisher_start_delay"] == 8
    assert sample["last_finisher_copy_cpu"] == 29 and sample["last_finisher_copy_off_cpu"] == 101
    phases = (
        "before_lock",
        "dispatch_lock",
        "dispatch_setup",
        "last_finisher_start_delay",
        "last_finisher_copy_wall",
        "join_and_finish",
        "prepare_dma_ranges",
    )
    assert sum(sample[k] for k in phases) == sample["preparation"]
    assert 54 not in replay["layer_stats"] and "incomplete final header" in capsys.readouterr().err


def test_pack_trace_production_report_joins_actual_rank_and_layer(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for rank in range(4):
        path = worker(tmp_path, False, rank)
        rows = trace_with_ring_worker(rank)
        path.write_text(json.dumps({"traceEvents": rows}), encoding="utf-8")
        if rank < 2:
            entries = [tr.ns(e["ts"]) for e in rows if e["name"] == "aclrtMemcpyBatchAsync"]
            output = path.parents[2] / f"sfa-pack-tp{rank}-283551-42.bin"
            output.write_bytes(b"".join(pack_record(i % 3 + 1, t, rank * 2000) for i, t in enumerate(entries)))
    dcp.main(["--tp-only", "--kv-rank", "1", "--layers", "4", dcp.NO_DCP])
    result = capsys.readouterr().out
    assert "[KV PACK] all matched replays and layers: equal rows/bytes=" in result
    assert "[KV PACK] r1 uniquely last at O projection: equal rows/bytes=1/1" in result
    assert any("last_finisher_copy_off_cpu" in line and "+2.00" in line for line in result.splitlines())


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
