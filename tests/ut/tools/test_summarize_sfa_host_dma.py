# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import summarize_sfa_host_dma

    return summarize_sfa_host_dma


def test_profile_pairs_each_consumer_and_split_dma(report):
    from analyze_decode_layer_gaps import Task

    rows = []

    def add(stream, start, stop, name, kind=None):
        rows.append(Task(start * 1000, stop * 1000, stream, 47, len(rows), name, kind or name))

    add(1, 1, 2, "MEM_WRITE_VALUE")
    add(1, 3, 6, "sfa_copy_i32_s64", "KERNEL_AIVEC")
    add(1, 17, 24, "QuantBatchMatMul", "KERNEL_AICORE")
    for start, stop in ((25, 39), (42, 48), (61, 63)):
        add(1, start - 1, start, "MEM_WRITE_VALUE")
        add(1, start, stop, "CAPTURE_WAIT")
        add(1, stop, stop + 1, "MEM_WRITE_VALUE")
    add(7, 5, 7, "Memcpy", "PCIE_DMA_SQE")
    add(7, 8, 9, "Memcpy", "PCIE_DMA_SQE")
    add(7, 10, 12, "HOSTFUNC_CALLBACK")
    for start, stop in ((27, 37), (40, 46), (55, 59)):
        add(7, start, stop, "sfa_dma_scatter_s64", "KERNEL_AIVEC")
    for start, stop in ((20, 24), (32, 38), (50, 54)):
        add(81, start, start + 1, "MEMCPY_ASYNC", "PCIE_DMA_SQE")
        add(81, start + 1, stop, "MEMCPY_ASYNC", "PCIE_DMA_SQE")
        add(81, stop, stop + 1, "MEM_WRITE_VALUE")
    host = {
        "stream": 19,
        "metadata_bytes": 352,
        "h2d_event_us": {"0": [4, 6, 4]},
        "samples": {"0": [1, 2] + [3, 0.8, 5, 5824] * 3},
    }
    out = report.stages(rows, "host_dma", host, 0, 5)
    assert out["metadata_d2h_active_us"] == 3 and out["metadata_d2h_span_us"] == 4
    assert out["front_core_total_us"] == 7
    assert out["layers"]["A"]["h2d_intersects_main_core_us"] == 4
    assert out["layers"]["B"]["h2d_intersects_previous_scatter_us"] == 5
    assert [out["layers"][name]["kv_pending_us"] for name in "ABC"] == [12, 4, 0]
    assert [out["layers"][name]["h2d_device_us"] for name in "ABC"] == [4, 6, 4]
    host["single"] = {"samples": {"0": [1, 2] + [9, 1, 5, 5824] * 3 + [1, 1, 1]}, "h2d_event_us": {"0": [6, 7, 8]}}
    host["samples"]["0"].extend([4, 2, 3])
    assert report.stages(rows, "host_dma", host, 0, 5)["layers"]["B"]["pack_threads"] == 2
    single = report.stages(rows, "host_dma_single", host, 0, 5)
    assert single["layers"]["A"]["cpu_pack_us"] == 9 and single["layers"]["C"]["h2d_event_us"] == 8
    with pytest.raises(ValueError, match="expected 6 rows"):
        report.stages(rows, "host_dma", host, 0, 6)


def test_critical_rank_is_selected_separately_per_arm_and_pair(report, tmp_path):
    runs = [
        {"adjacent": [3, 2], "grouped_aiv": [3.5, 2], "host_dma_single": [3, 2], "host_dma": [2, 3]},
        {"adjacent": [2, 4], "grouped_aiv": [2, 4], "host_dma_single": [2, 2.5], "host_dma": [2.5, 2]},
    ]
    report.report_pair(runs, [1, 1], tmp_path)
    data = json.loads((tmp_path / "pair.json").read_text())
    assert data["paired_saved_us"] == [500, 1000]
    assert data["dma_vs_grouped_us"] == [1000, 1000]
    assert data["pack_vs_single_us"] == [500, -500]


def test_native_stages_and_nested_hccl_events(report, capsys):
    from analyze_decode_layer_gaps import Task

    def task(name, start, stop):
        return Task(start * 1000, stop * 1000, 1, 0, 1, name, "")

    comm = {
        "a": [task("hcom_AllReduce", 4, 22), task("hcom_AllGather", 21, 35)],
        "b": [task("hcom_AllReduce", 10, 21), task("hcom_AllReduce", 38, 45)],
    }
    assert report.hccl_active_us(comm) == {"allreduce": 25, "allgather": 14}
    samples = {0: [1.5, 2] + [4, 3, 5, 5824] * 3}
    report.print_native_samples(1, samples, {0: [4.3, 4.8, 4.1]})
    message = capsys.readouterr().out
    assert "callback_to_worker_us=1.50" in message and "layer=C" in message and "h2d_event_us=4.80" in message
