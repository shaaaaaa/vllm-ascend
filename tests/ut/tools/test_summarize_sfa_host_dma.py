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


def test_indexer_dma_counts_id_bytes_and_split_hardware_tasks(report):
    from analyze_decode_layer_gaps import Task

    rows = []

    def add(stream, start, stop, name, kind=None):
        rows.append(Task(start * 1000, stop * 1000, stream, 47, len(rows), name, kind or name))

    add(1, 0, 1, "MEM_WRITE_VALUE")
    add(7, 2, 3, "MEM_WRITE_VALUE")  # reset
    add(7, 3, 5, "Memcpy", "PCIE_DMA_SQE")
    add(7, 6, 9, "Memcpy", "PCIE_DMA_SQE")
    add(7, 9, 10, "MEM_WRITE_VALUE")  # end of miss IDs
    add(7, 11, 13, "Memcpy", "PCIE_DMA_SQE")  # counts / handles
    for i in range(4):
        start = 20 + 10 * i
        add(81, start, start + 2, "Memcpy", "PCIE_DMA_SQE")
        add(81, start + 2, start + 3, "MEM_WRITE_VALUE")
        add(7, start + 3, start + 6, "sfa_dma_scatter_s64", "KERNEL_AIVEC")
        add(1, start + 2, start + 3, "MEM_WRITE_VALUE")
        add(1, start + 3, start + 7, "CAPTURE_WAIT")
        add(1, start + 7, start + 8, "MEM_WRITE_VALUE")
    host = dict(stream=81, metadata_bytes=262720, miss_id_bytes=262144, h2d_event_us={"0": [2]*4},
                samples={"0": [1, 2] + [3, 1, 5, 5824] * 4 + [4, 3, 2, 1]})
    out = report.stages(rows, "host_dma", host, 0, 5)
    assert out["miss_id_d2h_active_us"] == 5 and out["miss_id_d2h_span_us"] == 6
    assert out["metadata_d2h_active_us"] == 7
    assert list(out["layers"]) == ["indexer", "A", "B", "C"]
    assert out["layers"]["indexer"]["kv_pending_us"] == 3
    assert out["layers"]["C"]["pack_threads"] == 1
    direct_rows = [t for t in rows if not report.is_scatter(t)]
    direct_rows.append(Task(13000, 14000, 7, 47, 103, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE"))
    direct_rows.append(Task(15000, 16000, 7, 47, 104, "Memcpy", "PCIE_DMA_SQE"))
    for i in range(4):
        t = 20 + 10*i
        direct_rows.append(Task((t+3)*1000, (t+4)*1000, 7, 47, i, "MEM_WAIT_VALUE", "MEM_WAIT_VALUE"))
    direct_host = dict(host, direct_scratch=True, metadata_bytes=787008, slot_bytes=524288,
                       dma_ranges={"0": [32, 30, 32, 28]}, h2d_api_calls={"0": [1]*4})
    direct = report.stages(direct_rows, "host_dma", direct_host, 0, 5)
    assert direct["miss_id_d2h_active_us"] == 5
    assert direct["slot_map_d2h_active_us"] == 2 and direct["metadata_d2h_active_us"] == 8
    assert direct["layers"]["indexer"]["hbm_scatter_us"] == 0
    assert direct["layers"]["indexer"]["h2d_ranges"] == 32
    assert direct["layers"]["indexer"]["h2d_api_calls"] == 1
    assert direct["layers"]["indexer"]["kv_pending_us"] == 0
    noisy = list(direct_rows)
    noisy.extend([Task(-2000, -1000, 1, 47, 200, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE"),
                  Task(-1000, 0, 1, 47, 201, "dsa_resident_finalize", "KERNEL_AIVEC")])
    for i in range(4):
        start = (28 + 10 * i) * 1000
        noisy.append(Task(start, start + 1000, 1, 47, 210 + i, "SparseFlashAttention", "KERNEL_AIVEC"))
    # These two streams have plausible write counts but no per-boundary DMA payload.
    for stream, markers in ((30, 3), (31, 4)):
        noisy.append(Task(0, 1000, stream, 47, 220, "Memcpy", "PCIE_DMA_SQE"))
        for i in range(markers):
            noisy.append(Task(2000 + 2000*i, 3000 + 2000*i, stream, 47, 221+i, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE"))
    # External DMA splits one packet into two tasks, with a 0.5 us issue gap.
    packet = next(t for t in noisy if t.stream == 81 and t.start == 20000)
    noisy.remove(packet)
    noisy += [packet._replace(stop=20500), packet._replace(start=21000, task=230)]
    noisy_result = report.stages(noisy, "host_dma", direct_host, 0, 5)
    assert noisy_result["unresolved"] == []
    metrics = noisy_result["layers"]["indexer"]
    assert (metrics["h2d_hardware_tasks"], metrics["h2d_active_us"], metrics["h2d_span_us"]) == (2, 1.5, 2)
    assert metrics["plan_to_ready_us"] == 22
    with pytest.raises(ValueError, match="unexpectedly contains"):
        report.stages(rows, "host_dma", direct_host, 0, 5)
    add(1, 14, 18, "sfa_copy_i32_s64", "KERNEL_AIVEC")
    with pytest.raises(ValueError, match="inline AIV host copy"):
        report.stages(rows, "host_dma", host, 0, 5)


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
    for run, timings in zip(runs, ([2.25, 3.5], [2.75, 2.25]), strict=True):
        run["host_dma_abc"] = timings
    report.report_pair(runs, [1, 1], tmp_path)
    assert json.loads((tmp_path / "pair.json").read_text())["indexer_dma_saved_us"] == [250, 500]
    runs[0]["host_dma_indexer_staged"], runs[1]["host_dma_indexer_staged"] = [1.75, 3], [2.875, 2.5]
    report.report_pair(runs, [1, 1], tmp_path)
    data = json.loads((tmp_path / "pair.json").read_text())
    assert data["indexer_dma_saved_us"] == [-125, 500]
    assert data["direct_scratch_saved_us"] == [375, 0]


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


def test_adjacent_with_73_main_writes_and_split_polling(report):
    from analyze_decode_layer_gaps import Task

    rows = []

    def add(start, stop, name, stream=1, task=None):
        kind = "KERNEL_AIVEC" if name in ("sfa_copy_i32_s64", "SparseFlashAttention") else name
        rows.append(Task(start * 1000, stop * 1000, stream, 47, len(rows) if task is None else task, name, kind))

    for i in range(64):
        add(i, i + 1, "MEM_WRITE_VALUE")
    add(100, 101, "MEM_WRITE_VALUE")
    add(101, 105, "sfa_copy_i32_s64")
    add(106, 107, "MEM_WRITE_VALUE")
    add(107, 108, "CAPTURE_WAIT")
    add(108, 109, "MEM_WRITE_VALUE")
    add(110, 112, "SparseFlashAttention")
    for i, start in enumerate((120, 150, 180)):
        add(start + 1, start + 5, "sfa_copy_i32_s64", stream=7)
        add(start, start + 1, "MEM_WRITE_VALUE")
        add(start + 1, start + 3, "CAPTURE_WAIT", task=100 + i)
        add(start + 3, start + 6, "CAPTURE_WAIT", task=100 + i)
        add(start + 6, start + 7, "MEM_WRITE_VALUE")
        add(start + 20, start + 22, "SparseFlashAttention")
    assert sum(report.is_mark(t) for t in rows if t.stream == 1) == 73
    out = report.stages(rows, "adjacent", {}, 0, 0)
    assert out["unresolved"] == []
    assert out["layers"]["A"]["plan_to_ready_us"] == 24
    assert [out["layers"][n]["consumer_wait_us"] for n in "ABC"] == [5, 5, 5]
    assert [out["layers"][n]["kv_pending_us"] for n in "ABC"] == [4, 4, 4]
    # Another bracketed wait in B's interval makes only B's join ambiguous.
    add(161, 162, "MEM_WRITE_VALUE")
    add(162, 163, "CAPTURE_WAIT")
    add(163, 164, "MEM_WRITE_VALUE")
    out = report.stages(rows, "adjacent", {}, 0, 0)
    assert out["unresolved"] == ["B consumer wait"]
    assert "kv_pending_us" not in out["layers"]["B"]
    assert out["layers"]["B"]["aiv_host_copy_us"] == 4
    assert out["layers"]["C"]["consumer_wait_us"] == 5


def test_host_only_reports_measured_ranges_without_raw_profile(report, tmp_path, capsys):
    (tmp_path / "pair.json").write_text(json.dumps({"misses": [1592, 1649], "paired_saved_us": [-147354.34]}))
    saved = {"samples": {"0": [12, 71] + [267, 34794, 1592, 1833984] * 4 + [16]*4},
             "h2d_event_us": {"0": [34568]*4}, "dma_ranges": {"0": [2768]*4}, "h2d_api_calls": {"0": [1]*4}}
    (tmp_path / "rank0.host.json").write_text(json.dumps(saved))
    report.main([str(tmp_path), "--rank", "0", "--host-only"])
    output = capsys.readouterr().out
    assert "paired_saved_ms/group_vs_adjacent=-147.3543" in output
    assert output.count("ranges=2768 bytes_per_range=662.6 acl_h2d_calls=1") == 4
    assert "rank=1" not in output


def test_timing_only_collects_one_native_sample_per_arm(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/ops"))
    import benchmark_sfa_dcp_grouped_prefetch as bench

    events = []
    pipe = SimpleNamespace(reset=lambda: events.append("reset"))
    prime = SimpleNamespace(replay=lambda: events.append("prime"))
    graphs = {name: SimpleNamespace(replay=lambda n=name: events.append(n)) for name in ("host_dma_single", "host_dma")}
    monkeypatch.setattr(bench.torch, "npu", SimpleNamespace(synchronize=lambda: events.append("sync")), raising=False)
    monkeypatch.setattr(bench.dist, "barrier", lambda group: events.append(group))
    monkeypatch.setattr(bench, "agree_on_error", lambda error, control: events.append(error))
    bench.sample_native_dma(pipe, prime, graphs, "barrier", lambda i, m: events.append((i, m)))
    expected = []
    for name in graphs:
        expected.extend(("reset", "prime", "sync", "barrier", name, "sync", (0, name), None))
    assert events == expected
