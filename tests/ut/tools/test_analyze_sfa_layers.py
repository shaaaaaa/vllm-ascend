# SPDX-License-Identifier: Apache-2.0
"""CPU-only GLM replay fixtures for the layer bandwidth report."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "analyze_sfa_layers.py"
START = 1_796_797_115_624_041
STEP = 2400
ROWS = 10_000
SIZE = ROWS * 1152
PID = 321


def capture(tmp_path, *, nbytes=False, missing=None):
    root = tmp_path / "vllm_profile" / "D_dp0"
    worker = root / f"dp0_pp0_tp0_dcp0_ep0_rank0_{PID}_20261215113043138_ascend_pt"
    exported = worker / "ASCEND_PROFILER_OUTPUT"
    exported.mkdir(parents=True)
    log = tmp_path / "tp4_dp4_logs" / "D_dp0_port7920.log"
    log.parent.mkdir()
    events = [dict(ph="M", name="process_name", pid=PID, args={"name": "Python"}), dict(ph="i", ts=START - 500)]
    counts = []
    binary = bytearray()

    def emit(name, lane, offset, duration, kind=None, conn=None, size=None):
        args = {"connection_id": f if conn is None else conn}
        if kind:
            args.update({"Task Type": kind, "Physic Stream Id": lane, "Task Id": len(events)})
        if size and nbytes:
            args["size(Byte)"] = str(size)
        events.append(
            dict(ph="X", name=name, ts=base + offset, dur=duration, pid=900 if kind else 4300, tid=lane, args=args)
        )

    for f in (1, 2):
        base = START + (f - 1) * 300_000
        counts.append(
            f"(Worker_DP0_TP0_EP0 pid={PID}) [SFA_MISS] dp=0 tp=0 dcp_size=1 forward={f} "
            f"miss_topk={ROWS * 78} total_topk={78 * 4096 * (13 + f)} load_pct=0"
        )
        for layer in range(78):
            start = layer * STEP
            emit("AddRmsNormBias_a" if layer else "RmsNorm_a", 95, start, 5, "AI_VECTOR_CORE")
            if layer < 2 or layer % 4 == 2:
                emit("sfa_copy_i32_s64_155", 95, start + 300, 110, "AI_VECTOR_CORE")
            else:
                emit("MEMCPY_ASYNC", 95, start + 5, 1, "SDMA_SQE")
                emit("CAPTURE_WAIT", 95, start + 6, 1200, "CAPTURE_WAIT")
                emit("DynamicQuant_bf16", 95, start + 1206, 8, "AI_VECTOR_CORE")
                conn = 1000 * f + 2 * layer
                if (f, layer) != missing:
                    emit("AscendCL@aclrtMemcpyBatchAsync", 700, start - 330, 20, conn=conn)
                    emit("AscendCL@aclrtValueWrite", 700, start - 305, 2, conn=conn + 1)
                    emit("MEMCPY_ASYNC", 92, start - 100, 900, "PCIE_DMA_SQE", conn, ROWS * 1024)
                    emit("MEMCPY_ASYNC", 92, start + 1000, 100, "PCIE_DMA_SQE", conn, ROWS * 128)
                    emit("MEM_WRITE_VALUE", 92, start + 1100, 1, "MEM_WRITE_VALUE", conn + 1)
                # 25 us host clock offset deliberately misses the old +/-1 us matcher.
                epoch = (base + start - 355) * 1000
                group = f * 100_000_000 + (layer - 3) // 4 * 1_000_000
                header = (
                    0x53465031,
                    layer,
                    ROWS,
                    SIZE,
                    1,
                    group - 5,
                    group,
                    group,
                    group + 5,
                    group + 9,
                    group + 11,
                    group + 15,
                    group + 40_005,
                    group + 40_010,
                    epoch,
                    epoch + 20_500,
                )
                binary.extend(struct.pack("<16q5q", *header, group + 20, group + 39_999, 30_000, 700, 0))
            emit("SparseFlashAttention_a", 95, start + 1350, 120, "MIX_AIC")
            emit("Muls_1", 95, start + 2220, 20, "AI_VECTOR_CORE")
        emit("AddRmsNormBias_a", 95, 78 * STEP, 8, "AI_VECTOR_CORE")
    log.write_text("\n".join(counts), encoding="utf8")
    (exported / "trace_view.json").write_text(json.dumps({"traceEvents": events}), encoding="utf8")
    return worker, binary


def run(worker, *flags):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(worker), *flags], text=True, capture_output=True, check=True
    ).stdout


def row(report, label):
    return next(line.split() for line in report.splitlines() if line.split() and line.split()[0] == label)


def test_native_layer_bytes_despite_acl_clock_skew(tmp_path):
    worker, binary = capture(tmp_path)
    (worker.parent / "sfa-pack-tp0-321-1.bin").write_bytes(binary)
    (worker.parent / "sfa-pack-tp1-789-1.bin").write_bytes(b"unrelated")
    report = run(worker, "--requests", "15")
    assert "matched=114" in report and "[selection] 1 replays" in report
    assert row(report, "3:A")[1:] == [
        "1",
        "1",
        "2.400",
        "10000",
        "11.520",
        "0.040",
        "1.200",
        "1.200",
        "1.000",
        "0.200",
        "9.60",
        "11.52",
        "1.200",
        "0",
    ]
    assert row(report, "2:idx")[2:6] == ["1", "2.400", "10000", "11.520"]
    assert row(report, "77:C")[3] == "2.400"
    assert "sum of three DMA spans=3.600" in report and "consumer KV wait=68.400" in report


def test_device_size_and_missing_batch_do_not_shift_next_group(tmp_path):
    worker, _ = capture(tmp_path, nbytes=True, missing=(1, 4))
    report = run(worker)
    assert "layer-matched DMA batches=111/113" in report
    assert row(report, "4:B")[1:3] == ["1", "1"]
    assert row(report, "7:A")[1:3] == ["2", "2"]
    assert row(report, "5:C")[11] == "9.60"
    assert row(report, "1:idx")[2] == "0"


def test_total_only_gives_bounds_and_no_fabricated_layer_bytes(tmp_path):
    worker, _ = capture(tmp_path)
    report = run(worker, "--forward", "2")
    assert row(report, "3:A")[4:6] == ["-", "-"]
    assert row(report, "3:A")[11] == "-"
    assert "[log bounds] 1 complete replays" in report
    assert "8.30..9.85 GB/s" in report


def test_rank_jsonl_can_supply_every_layer(tmp_path):
    worker, _ = capture(tmp_path)
    miss = worker.parent / "miss-dp0-tp0-host-321-101.jsonl"
    with miss.open("w", encoding="utf8") as stream:
        for f in (1, 2):
            stream.write(
                json.dumps(
                    dict(
                        forward=f,
                        submit_ns=(START + (f - 1) * 300_000 - 10) * 1000,
                        request_ids=list(range(13 + f)),
                        layers=[dict(layer=i, kv_bytes=SIZE, miss_topk=ROWS) for i in range(78)],
                    )
                )
                + "\n"
            )
    report = run(worker)
    assert row(report, "0:idx")[1:3] == ["2", "2"]
    assert row(report, "DMA")[1:3] == ["114", "114"]
    assert row(report, "77:C")[11] == "9.60"


def test_device_only_ready_writes_and_repeated_polls(tmp_path):
    worker, _ = capture(tmp_path, nbytes=True)
    path = worker / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
    events = json.loads(path.read_text())["traceEvents"]
    device = []
    for e in events:
        if e.get("tid") == 700:
            continue
        if e.get("name") == "CAPTURE_WAIT":
            before = dict(e, dur=500)
            e.update(ts=e["ts"] + 500, dur=700)
            device.append(before)
        device.append(e)
    path.write_text(json.dumps(device), encoding="utf8")
    report = run(worker)
    assert "without host batch links" in report
    assert "layer-matched DMA batches=114/114" in report
    assert row(report, "7:A")[11:14] == ["9.60", "11.52", "1.200"]
    assert "[peak] 15 requests, 1 replays" in report


def test_mixed_or_cut_graph_has_no_spurious_layer_numbers(tmp_path):
    worker, _ = capture(tmp_path)
    path = worker / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
    path.write_text(path.read_text().replace("SparseFlashAttention", "unrelated"), encoding="utf8")
    with pytest.raises(subprocess.CalledProcessError) as error:
        run(worker)
    assert "No complete 78-layer" in error.value.stderr


def test_reused_connection_missing_sfa_does_not_drop_other_replays(tmp_path):
    worker, _ = capture(tmp_path)
    path = worker / "ASCEND_PROFILER_OUTPUT" / "trace_view.json"
    changed = []
    for e in json.loads(path.read_text())["traceEvents"]:
        if e.get("tid") == 95:
            args = e["args"]
            layer = (e["ts"] - START) % 300_000 // STEP
            if args["connection_id"] == 1 and layer == 10 and e["name"].startswith("SparseFlash"):
                continue
            args.update({"connection_id": 1, "Model Id": 46, "Task Id": layer * 100 + 5})
        changed.append(e)
    path.write_text(json.dumps(changed), encoding="utf8")
    report = run(worker)
    assert "replays=2 partial=1" in report
    assert "[FIFO] complete=114" in report
    assert row(report, "10:idx")[1] == "1"
    assert row(report, "14:idx")[1] == "2"
    assert row(report, "77:C")[1] == "2"
    assert "[paired] 37 same-miss groups" in report
    assert "DMA/sfa_copy=10.91x" in report


def test_rotated_log_still_bounds_complete_dma_bytes(tmp_path):
    worker, _ = capture(tmp_path)
    (tmp_path / "tp4_dp4_logs" / "D_dp0_port7920.log").write_text("other capture")
    report = run(worker, "--active-totals", "2", str(2 * 78 * ROWS), str(29 * 4096 * 78), "15")
    assert "[FIFO bounds] nonempty_forwards=2 empty_or_unmatched=0" in report
    assert "GB/s=8.35" in report
    assert row(report, "3:A")[11] == "-"


def test_colored_log_duplicate_lines(tmp_path):
    worker, _ = capture(tmp_path)
    path = tmp_path / "tp4_dp4_logs" / "D_dp0_port7920.log"
    log = path.read_text().replace("pid=321", "pid=\x1b[1;31m321\x1b[0m")
    path.write_text(log + "\n" + log)
    report = run(worker, "--requests", "15")
    assert "[selection] 1 replays" in report
    assert "[log] worker forwards=2" in report
