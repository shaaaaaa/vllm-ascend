# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the benchmark's hardware accounting, on CPU."""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import summarize_dcp_group_profile

    return summarize_dcp_group_profile


def task(mod, start, stop, stream, tid, name, kind=None):
    return mod.Task(start * 1000, stop * 1000, stream, -1, tid, name, kind or name)


def test_fifo_polls_graph_epilogue_and_collective_overlap(report):
    t = lambda *args: task(report, *args)  # noqa: E731
    rows, labels, calls = [], [], []
    for layer in range(4):
        x = 100 * layer
        if not layer:
            rows.append(t(0, 1, 1, 0, "sfa_copy_i32_s64", "KERNEL_AIVEC"))
        if layer:
            labels.append((layer, "drain"))
            rows += [
                t(x, x, 1, x, "MEM_WRITE_VALUE"),
                t(x, x, 1, x + 1, "NOTIFY_RECORD"),
                t(x + 1, x + 2, 1, x + 2, "CAPTURE_WAIT"),
                t(x + 2, x + 4, 1, x + 2, "CAPTURE_WAIT"),
                t(x + 4, x + 4, 1, x + 3, "MEM_WRITE_VALUE"),
                t(x + 4, x + 5, 1, x + 4, "NOTIFY_WAIT"),
            ]
        rows.append(t(x + 6, x + 8, 1, x + 6, "triton_pack_99", "KERNEL_AIVEC"))
        calls.append(t(x + 9, x + 36, 8, x, "hcom_allToAll", "HCCL"))
        if layer < 3:
            labels.append((layer, "dcp_all_to_all"))
            rows += [
                t(x + 9, x + 9, 1, x + 9, "MEM_WRITE_VALUE"),
                t(x + 9, x + 9, 1, x + 10, "NOTIFY_RECORD"),
                t(x + 36, x + 36, 1, x + 11, "MEM_WRITE_VALUE"),
                t(x + 36, x + 40, 1, x + 12, "NOTIFY_WAIT"),
                t(x + 40, x + 49, 1, x + 12, "NOTIFY_WAIT"),
                t(x + 9, x + 49, 2, layer, "sfa_copy_i32_s64", "KERNEL_AIVEC"),
            ]
        rows += [
            t(x + 50, x + 55, 1, x + 50, "triton_combine_42", "KERNEL_AIVEC"),
            t(x + 80, x + 90, 1, x + 80, "MatMulV2_FP32_FP32_123", "KERNEL_AICORE"),
        ]
    rows += [t(390, 391, 1, 391, "MEM_WRITE_VALUE"), t(391, 391, 1, 392, "NOTIFY_RECORD")]
    stats = report.replay_stats(rows, {"HCCL": [*calls, *calls]}, "grouped_gate_1", 1, labels)
    a = stats["layers"]["A"]
    assert (a["consumer_wait_us"], a["kv_pending_us"], a["close_wait_us"]) == (3, 0, 14)
    assert stats["layers"]["indexer"]["alltoall_copy_intersection_us"] == 27
    assert stats["layers"]["indexer"]["pack_to_combine_us"] == 42
    assert stats["ledger_us"]["close_wait"] == 42 and stats["ledger_us"]["consumer_wait"] == 9
    assert sum(stats["ledger_us"].values()) == stats["main_span_us"]
    isolated = report.replay_stats(
        [t(i * 40, (i + 1) * 40, 9, i, "sfa_copy", "KERNEL_AIVEC") for i in range(3)], {}, "copy_1", 1, []
    )
    report.window_net(stats, stats, isolated)
    grant = stats["windows"][0]
    assert (grant["elapsed_us"], grant["net_saved_us"], grant["exposed_vs_front_us"]) == (40, 27, 13)
    assert grant["net_pct_of_copy"] == 67.5
    # Missing communication ranges must not become zero-duration collectives.
    partial = report.replay_stats(rows, {}, "grouped_gate_1", 1, labels)
    assert "alltoall_us" not in partial["layers"]["indexer"]


def test_trace_labels_late_metadata_and_unlabelled_prime_fallback(report, tmp_path):
    trace = []
    for i in range(4):
        x = 100 * i
        trace += [
            dict(ph="X", name="MODEL_EXECUTE", pid=3, tid=1, ts=x, dur=1, args={"Physic Stream Id": 1}),
            dict(ph="X", name="sfa_copy_i32", pid=3, tid=5, ts=x + 2, dur=3, args={"Physic Stream Id": 5}),
            dict(ph="X", name="hcom_allReduce", pid=4, tid=1, ts=x + 2, dur=9),
            dict(ph="X", name="hcom_allReduce", pid=5, tid=1, ts=x + 2, dur=900),
        ]
    trace += [
        dict(ph="X", name="DCP_DETAIL/0/first", pid=5, tid=1, ts=99, dur=15),
        dict(ph="M", name="process_name", pid=3, tid=0, args={"name": "Ascend Hardware"}),
        dict(ph="M", name="process_name", pid=4, tid=0, args={"name": "Communication"}),
        dict(ph="M", name="process_name", pid=5, tid=0, args={"name": "Python"}),
    ]
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": trace}))
    results = list(report.trace_ranges(path, [(0, "first"), (0, "second")]))
    assert ["CPU" in r[2] for r in results] == [True, False]
    assert [r[3][0].start for r in results] == [102000, 302000]
    assert all(len(r[3]) == 1 and list(r[4]) == ["4"] for r in results)


def test_critical_rank_can_change_between_arms(report):
    def sample(span, rank):
        ledger = dict.fromkeys(report.LEDGER, 0)
        ledger["gap"] = span
        return dict(main_span_us=span, ledger_us=ledger, rank=rank)

    ranks = [{(0, "old"): sample(100 + i, i), (0, "new"): sample(80 - i, i)} for i in range(4)]
    timings = [dict(old=[(100 + i) / 1000], new=[(80 - i) / 1000]) for i in range(4)]
    result = report.critical_deltas(ranks, timings, "new", "old")
    assert result["profile_pairs"][0]["before_rank"] == 3
    assert result["profile_pairs"][0]["after_rank"] == 0
    assert result["profile_mean_ledger_saved_us"]["gap"] == 23
    assert result["unprofiled_paired_saved_us"]["median"] == pytest.approx(23)


def test_control_orders_balance_predecessors_and_positions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/ops"))
    from benchmark_sfa_dcp_grouped_prefetch import COPY_MODES, MODES, balanced_orders

    for modes in (MODES, COPY_MODES):
        orders = balanced_orders(modes)
        assert len(orders) == 12
        for column in zip(*orders, strict=True):
            assert set(Counter(column).values()) == {12 // len(modes)}
        pairs = Counter((a, b) for order in orders for a, b in zip(order, order[1:]))
        assert len(pairs) == len(modes) * (len(modes) - 1)
        assert set(pairs.values()) == {12 // len(modes)}


def test_full_report_writes_all_arms_and_reconciles_unprofiled_bridge(report, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/ops"))
    from benchmark_sfa_dcp_grouped_prefetch import COPY_MODES, MODES

    modes = [*MODES, *COPY_MODES]
    schedule = [(0, m) for m in modes]
    sizes = {m: 16 if "16" in m or m in ("grouped_gate", "grouped_no_a2a_window") else 1 for m in modes}
    windows, events = {}, []
    for i, mode in enumerate(modes):
        base = 1000 * i
        events.append(dict(ph="X", name=f"DCP_DETAIL/0/{mode}", pid=1, tid=1, ts=base, dur=490))
        tids = Counter()

        def emit(start, width, stream, name, kind="KERNEL_AIVEC", *, base=base, tids=tids):
            events.append(
                dict(
                    ph="X",
                    name=name,
                    pid=2,
                    tid=stream,
                    ts=base + start,
                    dur=width,
                    args={"Physic Stream Id": stream, "Task Type": kind, "Task Id": tids[stream]},
                )
            )
            tids[stream] += 1

        def control(start, width, name):
            emit(start, width, 1, name, name)

        pieces = sizes[mode]
        windows[mode] = []
        if mode.startswith("copy_"):
            for j in range(3 * pieces):
                emit(j * 2, 1, 2, "sfa_copy")
            continue
        gated = mode.startswith("grouped")
        for j in range(4):
            x = 100 * j
            if j == 0 or mode == "serial":
                emit(x + 5, 2, 1, "sfa_copy")
            if gated and j > 0:
                windows[mode].append((j, "drain"))
                control(x + 1, 0, "MEM_WRITE_VALUE")
                control(x + 1, 0, "NOTIFY_RECORD")
                control(x + 2, 1, "CAPTURE_WAIT")
                control(x + 3, 0, "MEM_WRITE_VALUE")
                control(x + 3, 1, "NOTIFY_WAIT")
            elif j and mode != "serial":
                control(x + 2, 1, "CAPTURE_WAIT")
            name = "dcp_all_to_all" if mode != "grouped_no_a2a_window" else "vup"
            if gated and j < 3:
                windows[mode].append((j, name))
                control(x + 10, 0, "MEM_WRITE_VALUE")
                control(x + 10, 0, "NOTIFY_RECORD")
            emit(x + 10, 27, 4, "hcom_allToAll", "HCCL")
            if mode != "serial" and j < 3:
                for k in range(pieces):
                    emit(x + 12 + 2 * k, 1, 2, "sfa_copy")
            if gated and j < 3:
                control(x + 38, 0, "MEM_WRITE_VALUE")
                control(x + 38, 7, "NOTIFY_WAIT")
            emit(x + 50, 4, 1, "triton_combine")
            emit(x + 80, 8, 1, "MatMulV2_FP32_FP32")
    samples = [{m: [i + rank / 100 + 1] * 12 for i, m in enumerate(modes)} for rank in range(4)]
    manifest = dict(
        modes=modes,
        pieces=sizes,
        windows_by_rank=[windows] * 4,
        schedule=schedule,
        misses_per_rank=[410] * 4,
        row_bytes=1152,
        rank_samples_ms=samples,
        rank_layouts=[{"planned_rows": [40] * 5 + [20] * 10 + [10]}] * 4,
    )
    (tmp_path / "capture.json").write_text(json.dumps(manifest))
    for rank in range(4):
        (tmp_path / f"rank{rank}.trace.json").write_text(json.dumps(events))
    result = report.summarize(tmp_path)
    assert len(result["replays"]) == 40 and (tmp_path / "summary.json").is_file()
    assert result["contrasts"]["adjacent"]["profile_paired_saved_us"]["n"] == 1
    assert len(result["relative_collective_arrival"]) == len(MODES) * 4
    assert sum(v["mean"] for v in result["bridge_unprofiled_added_us"].values()) == pytest.approx(2000)


def test_copy_controls_freeze_target_and_replay_all_three_layers(monkeypatch):
    import sys
    from contextlib import contextmanager, nullcontext
    from types import ModuleType
    from types import SimpleNamespace as NS

    import torch

    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/ops"))
    import benchmark_sfa_dcp_grouped_prefetch as bench

    active = []
    stream = NS(wait_event=lambda _: None)

    class Graph:
        def __init__(self):
            self.calls = []

        def replay(self):
            for call in self.calls:
                call()

    @contextmanager
    def capture(graph):
        active.append(graph)
        try:
            yield
        finally:
            active.pop()

    npu = NS(
        current_stream=lambda: stream,
        Event=lambda **_: NS(record=lambda _: None),
        stream=lambda _: nullcontext(),
        synchronize=lambda: None,
        graph=capture,
        NPUGraph=Graph,
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    gate_module = ModuleType("vllm_ascend.compilation.sfa_retrieval_overlap")
    gate_module.CopyGate = lambda _: NS(window=lambda _: nullcontext(), native=object())
    monkeypatch.setitem(sys.modules, gate_module.__name__, gate_module)
    monkeypatch.setattr(bench, "agree_on_error", lambda error, _: pytest.fail(error) if error else None)
    source = torch.tensor([[0, 0]], dtype=torch.int32)
    count = torch.zeros(1, dtype=torch.int32)
    slot = source.long().clone()

    def target():
        source.fill_(7)
        count.fill_(2)
        slot.fill_(9)

    def reset():
        source.zero_()
        count.zero_()
        slot.zero_()
        observed.clear()

    observed, submissions, bridge = {}, [], (None, None, None, source, count, slot)

    class Transfer:
        def __init__(self, layer):
            self.layer = layer

        def allocate_copy_plan(self, pieces):
            return torch.tensor(pieces)

        def publish_copy_plan(self, counts, dense, *args):
            dense.copy_(counts)

        def load(self, selected, dense, slots, *, pieces, max_aiv_cores, admission, copy_plan):
            def run():
                observed[self.layer] = (selected.tolist(), dense.tolist(), slots.tolist())

            assert max_aiv_cores == 20
            if active:
                submissions.append((self.layer, pieces, admission is not None, copy_plan is not None))
                active[0].calls.append(run)
            else:
                run()

    pipe = NS(
        device="cpu",
        prefetch=NS(edges=[NS(stream=stream)]),
        graphs=[],
        layer_caches=range(4),
        transfers=[Transfer(i) for i in range(4)],
        reset=reset,
    )

    def verify(pipe, *, caches, source_layer):
        assert caches == source_layer and observed[source_layer] == ([[7, 7]], [2], [[9, 9]])
        return [2]

    monkeypatch.setattr(bench.Pipeline, "check_transfer", verify)
    controls = bench.capture_copy_controls(pipe, (NS(replay=target), None, bridge), NS(replay=reset), [2], None)
    assert list(controls) == list(bench.COPY_MODES)
    assert submissions == [
        (layer, pieces, token, plan)
        for pieces, token, plan in [(1, False, False), (16, False, False), (16, True, False), (16, True, True)]
        for layer in (1, 2, 3)
    ]
