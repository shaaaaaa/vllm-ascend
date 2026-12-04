# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "benchmarks/ops"))
    monkeypatch.syspath_prepend(str(root / "tools"))
    import benchmark_sfa_abc_transfer

    return benchmark_sfa_abc_transfer


def test_capture_skips_exactly_three_loads_and_restores_originals(bench):
    original = [Mock(return_value=i) for i in range(4)]
    transfers = [SimpleNamespace(load=op) for op in original]
    forwards = []

    def capture(mode, frame):
        for _ in range(2):
            forwards.append((mode, [t.load() for t in transfers]))
        return frame

    pipe = SimpleNamespace(capture_group=capture, transfers=transfers)
    assert list(bench.capture_arms(pipe, object())) == list(bench.MODES)
    assert (
        forwards
        == [(bench.ORIGINAL, [0, 1, 2, 3])] * 2
        + [(bench.ORIGINAL, [0, None, None, None])] * 2
        + [
            (bench.DMA, [0, 1, 2, 3]),
        ]
        * 2
    )
    assert [t.load for t in transfers] == original

    def fail_during_dummy(mode, frame):
        if transfers[1].load is not original[1]:
            raise RuntimeError("capture interrupted")

    pipe.capture_group = fail_during_dummy
    with pytest.raises(RuntimeError, match="interrupted"):
        bench.capture_arms(pipe, object())
    assert [t.load for t in transfers] == original


def test_seed_restores_only_active_scattered_abc_rows_and_keeps_planner(bench):
    layers = [[torch.arange(8 * d).reshape(4, 2, 1, d).bfloat16() + 100 * layer for d in (4, 2)] for layer in range(4)]
    expected = [[p.clone() for p in layer] for layer in layers]
    slots = torch.tensor([[7, 2, -1], [3, -1, -1], [-1, -1, -1]])
    counts = torch.tensor([2, 1, 0])
    prime = Mock()
    prime.replay.side_effect = lambda: [p.fill_(-17) for layer in layers for p in layer]
    setup = bench.SeededPrime(prime, layers[1:], slots, counts)
    for _ in range(2):
        setup.replay()
        for i, (actual, original) in enumerate(zip(layers, expected, strict=True)):
            for dest, saved in zip(actual, original, strict=True):
                expected_plane = torch.full_like(dest.view(8, -1), -17)
                if i:
                    expected_plane[[7, 2, 3]] = saved.view(8, -1)[[7, 2, 3]]
                torch.testing.assert_close(dest.view(8, -1), expected_plane, rtol=0, atol=0)
        for layer in layers:
            for dest in layer:
                dest.zero_()
    assert counts.tolist() == [2, 1, 0] and prime.replay.call_count == 2
    with pytest.raises(ValueError, match="distinct"):
        bench.SeededPrime(prime, layers[1:], torch.tensor([[2, 2]]), torch.tensor([2]))
    with pytest.raises(ValueError, match="outside"):
        bench.SeededPrime(prime, layers[1:], torch.tensor([[8]]), torch.tensor([1]))


def device_tasks(bench, mode):
    from summarize_dcp_group_profile import Task

    timeline = []

    def task(t, dur, name, kind="AI_VECTOR_CORE", stream=5):
        timeline.append(Task(t * 1000, (t + dur) * 1000, stream, 11, len(timeline), name, kind))

    task(0, 8, "sfa_copy_i32_s64")
    task(9, 5, "SparseFlashAttention")
    for start in (20, 50, 80):
        if mode == bench.ORIGINAL:
            task(start - 9, 13, "sfa_copy_i32_s64", stream=9)
        if mode == bench.DMA:
            task(start - 8, 4, "sfa_dma_scatter_s64", stream=9)
        task(start, 1, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE")
        task(start + 1, 5, "CAPTURE_WAIT", "CAPTURE_WAIT")
        task(start + 6, 1, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE")
        task(start + 8, 10, "SparseFlashAttention")
    return timeline


@pytest.mark.parametrize("mode,kernel,pending", [("adjacent", 13, 3), ("adjacent_dummy", 0, 0), ("host_dma_abc", 4, 0)])
def test_graph_has_one_inline_indexer_and_only_the_expected_side_work(bench, mode, kernel, pending):
    from summarize_dcp_group_profile import Task

    timeline = device_tasks(bench, mode)
    data = bench.main_ledger(timeline, mode)
    assert data["abc_us"] == {"A": 30, "B": 30, "C": 17}
    assert all(v == {"join_us": 5, "pending_us": pending, "kernel_us": kernel} for v in data["abc_wait"].values())
    if mode == bench.DUMMY:
        folded = [t for t in timeline if t.kind != "CAPTURE_WAIT"]
        for start in (20, 50, 80):
            folded.append(
                Task((start + 7) * 1000, (start + 8) * 1000, 5, 11, len(folded), "DynamicQuant_bf16", "AI_VECTOR_CORE")
            )
        folded_data = bench.main_ledger(folded, mode)
        assert folded_data["abc_us"] == data["abc_us"]
        assert folded_data["abc_wait"]["A"] == {"join_us": 5, "pending_us": 0, "kernel_us": 0}
        timeline.append(timeline[0]._replace(stream=9))
        assert "unresolved" in bench.main_ledger(timeline, mode)


def test_three_arm_profile_reads_native_timeline_and_host_counters(bench, monkeypatch, tmp_path, capsys):
    rows = 5
    job = SimpleNamespace(last_sample=lambda: [0, 0] + [20, 3, rows, rows * 1152] * 3, h2d_time_us=lambda: [50, 51, 52])
    group = SimpleNamespace(indexer_edge=None, host_dma=SimpleNamespace(direct=False, job=job))
    pipe = SimpleNamespace(args=SimpleNamespace(rank=0), dma_groups={(bench.DMA, True): group})
    monkeypatch.setattr(bench, "capture_arms", lambda *args: {m: (object(),) for m in bench.MODES})
    monkeypatch.setattr(bench, "agree_on_error", lambda error, control: pytest.fail(error) if error else None)
    monkeypatch.setattr(bench.dist, "all_gather_object", lambda out, x, group: out.__setitem__(slice(None), [x] * 4))

    def captured(directory, pipe, primes, graphs, schedule, control, *, on_replay):
        assert set(primes) == set(graphs) == set(bench.MODES)
        events = [dict(ph="M", name="process_name", pid=4, args={"name": "Ascend Hardware"})]
        ranges = []
        for index, (pair, mode) in enumerate(schedule):
            offset = (index + 1) * 1000
            ranges.append([pair, mode, (offset - 1) * 1000, (offset + 101) * 1000])
            for t in device_tasks(bench, mode):
                events.append(
                    dict(
                        ph="X",
                        name=t.name,
                        pid=4,
                        tid=t.stream,
                        ts=offset + t.start / 1000,
                        dur=(t.stop - t.start) / 1000,
                        args={"Task Id": t.task, "Task Type": t.kind},
                    )
                )
            on_replay(pair, mode)
        folder = directory / "raw/rank0/test_ascend_pt/PROF_fixture/mindstudio_profiler_output"
        folder.mkdir(parents=True)
        (folder / "msprof_123.json").write_text(json.dumps(events))
        (directory / "rank0.ranges.json").write_text(json.dumps(ranges))

    monkeypatch.setattr(bench, "profile_breakdown", captured)
    bench.profile_abc(pipe, dict.fromkeys(bench.MODES), None, rows, None, tmp_path)
    saved = json.loads((tmp_path / "rank0.abc.json").read_text())
    assert all(len(saved[m]) == 6 for m in bench.MODES)
    assert saved[bench.DMA][0]["host"]["C"]["h2d_event_us"] == 52
    assert saved[bench.DUMMY][0]["abc_wait"]["B"]["kernel_us"] == 0
    assert "A_join_to_C_end matched=6/6" in capsys.readouterr().out


def test_report_only_uses_complete_pairs_and_one_critical_rank_per_tail(bench, capsys):
    def row(a, b, c):
        stages = {name: {"join_us": 2, "pending_us": 1, "kernel_us": 4} for name in bench.ABC}
        host = {name: {"cpu_pack_us": 27, "cpu_submit_us": 8, "h2d_event_us": 77} for name in bench.ABC}
        return {"abc_us": dict(zip(bench.ABC, (a, b, c), strict=True)), "abc_wait": stages, "host": host}

    ranks = [{m: [row(10, 10, 10), row(1, 1, 1)] for m in bench.MODES} for _ in range(4)]
    ranks[1][bench.ORIGINAL][0] = row(50, 10, 10)
    ranks[2][bench.DUMMY][0] = row(10, 20, 10)
    ranks[3][bench.DMA][0] = row(10, 10, 40)
    ranks[0][bench.DMA][1]["abc_us"] = None
    bench.report_abc(ranks)
    output = capsys.readouterr().out
    assert "matched=1/2" in output
    assert "original=70.0000 dummy=40.0000 dma=60.0000" in output
    assert "original_minus_dummy_us mean=+30.0000" in output
    assert "original_minus_dma_us mean=+10.0000" in output
    assert "dma_minus_dummy_us mean=+20.0000" in output
    assert "C mean_us original=10.00 dummy=10.00 dma=40.00" in output


def test_three_arm_driver_replays_correct_kv_on_cpu(bench, monkeypatch, tmp_path, capsys):
    frames = [(torch.tensor(i), None) for i in range(2)]
    counts = torch.tensor([101, 102, 103, 104])
    slots = torch.arange(416).view(4, 104)
    rows = slots[torch.arange(104) < counts[:, None]]
    caches = [[torch.zeros(416, 1) for _ in range(2)] for _ in range(4)]
    transfers = [SimpleNamespace(load=lambda: True) for _ in range(4)]

    def reset():
        for planes in caches:
            for plane in planes:
                plane.fill_(-1)

    def capture(mode, frame, *, reference_hidden=None):
        if mode == "serial":
            return SimpleNamespace(replay=reset), [], ()
        for _ in range(2):
            loads = [t.load() for t in transfers]

        def replay():
            for i, (load, planes) in enumerate(zip(loads, caches, strict=True)):
                if load:
                    for j, plane in enumerate(planes):
                        plane[rows] = i * 2 + j

        return SimpleNamespace(replay=replay), [], (slots, counts, slots)

    pipe = SimpleNamespace(
        args=SimpleNamespace(rank=0, requests=4),
        layer_caches=caches,
        transfers=transfers,
        capture_group=capture,
        reset=reset,
        frame_inputs={frames[1][0].data_ptr(): (torch.ones(1),)},
        dma_groups={(bench.DMA, False): SimpleNamespace(indexer_edge=None, host_dma=SimpleNamespace(direct=False))},
    )
    checked = []

    def check(pipe, mode, arm, prime, *rest):
        pipe.reset()
        prime.replay()
        for j, plane in enumerate(caches[1]):
            assert (plane[rows] == (2 + j if mode == bench.DUMMY else -1)).all()
        arm[0].replay()
        assert all(
            (plane[rows] == 2 * i + j).all() for i, planes in enumerate(caches) for j, plane in enumerate(planes)
        )
        checked.append(mode)

    def measure(pipe, primes, graphs, control, *, experiments):
        assert experiments == (bench.MODES,)
        for mode, graph in graphs.items():
            pipe.reset()
            primes[mode].replay()
            assert (caches[0][0][rows] == -1).all() and (caches[3][1][rows] == (7 if mode == bench.DUMMY else -1)).all()
            graph.replay()
            assert (caches[3][1][rows] == 7).all()
        return [{m: [v + rank * 0.1] for m, v in zip(bench.MODES, (3.0, 2.0, 2.5), strict=True)} for rank in range(4)]

    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(bench, "check_replay", check)
    monkeypatch.setattr(bench, "measure_graphs", measure)
    monkeypatch.setattr(bench, "agree_on_error", lambda error, control: pytest.fail(error) if error else None)
    monkeypatch.setattr(bench.dist, "all_gather_object", lambda out, x, group: out.__setitem__(slice(None), [x] * 4))
    monkeypatch.setattr(bench.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.chdir(tmp_path)
    bench.compare_abc_transfer(pipe, frames, [set(range(n)) for n in counts.tolist()], None, timing_only=True)
    assert checked == list(bench.MODES)
    assert "original=3.3000 dummy=2.3000 dma=2.8000" in capsys.readouterr().out
    assert len(list(tmp_path.glob("dcp-abc-transfer-*/unprofiled.json"))) == 1
