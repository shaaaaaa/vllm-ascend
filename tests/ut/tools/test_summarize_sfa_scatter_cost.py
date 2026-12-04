# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def ledger(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools"))
    monkeypatch.syspath_prepend(str(root / "benchmarks/ops"))
    import summarize_sfa_scatter_cost

    return summarize_sfa_scatter_cost


@pytest.mark.parametrize(("start", "parts", "hidden"), [
    (0, [20, 40, 10, 30, 2], False), (40, [0, 20, 10, 30, 2], False),
    (60, [0, 0, 10, 30, 2], True), (85, [0, 0, 0, 15, 2], True), (110, [0, 0, 0, 0, 1], True),
])
def test_join_partitions_actual_device_time(ledger, start, parts, hidden):
    # H2D runs at [20,60], scatter at [70,100]; the join ends at 102 if KV is pending.
    wait = max(1, 102-start)
    sample = dict(consumer_wait_us=wait, kv_pending_us=max(0, 100-start), ready_slack_us=max(0, start-100),
                  hbm_scatter_us=30, h2d_span_us=40, h2d_end_to_scatter_start_us=10)
    result = ledger.wait_parts(sample)
    values = [result[k] for k in ("before_first_h2d_us", "h2d_span_in_wait_us", "after_h2d_before_scatter_us",
                                  "scatter_in_wait_us", "event_tail_us")]
    assert result["h2d_ready_at_join"] is hidden
    assert values == parts and sum(values) == wait
    del sample["h2d_span_us"]
    assert "h2d_ready_at_join" not in ledger.wait_parts(sample)


def test_critical_rank_switch_reconciles_exclusive_ledger(ledger):
    def entry(span, core, join):
        us = {k: 0 for k in ledger.CATEGORIES}
        us.update(front_core=core, kv_join=join, gap=span-core-join)
        return {"main_time": dict(span_us=span, us=us, expected_kv_joins=4, assigned_kv_joins=4)}

    ranks = [dict(adjacent=[entry(100, 80, 10), entry(120, 100, 10)],
                  host_dma=[entry(95, 80, 9), entry(121, 101, 10)]) for _ in range(4)]
    ranks[3]["host_dma"][0] = entry(145, 70, 70)
    ranks[2]["adjacent"][1] = entry(135, 115, 10)
    out = ledger.critical_ledger(ranks)
    assert out["winners"] == [[0, 3], [2, 0]]
    assert out["delta_us"] == (45-14)/2 == sum(out["terms"].values())
    assert out["terms"]["kv_join"] == 30 and out["terms"]["front_core"] == -12
    del ranks[0]["adjacent"][1]["main_time"]
    assert ledger.critical_ledger(ranks) is None


def test_abc_tail_uses_one_rank_per_arm_and_complete_pairs(ledger, capsys):
    def sample(a, b, c):
        return {"main_time": {"abc_us": {"A": a, "B": b, "C": c}}}

    ranks = [{"adjacent": [sample(14, 40, 2), sample(1, 2, 3)],
              "host_dma": [sample(15, 10, 45), sample(1, 2, 3)]} for _ in range(4)]
    ranks[2]["adjacent"][0] = sample(35, 5, 20)
    ranks[3]["host_dma"][1]["main_time"]["abc_us"] = None
    ledger.report_abc(ranks)
    out = capsys.readouterr().out
    assert "mean=60.00->70.00 staged_minus_original_us=+10.00" in out
    assert "faster_pairs=0/1 matched=1/2" in out
    assert "A=35.00/15.00/-20.00 B=5.00/10.00/+5.00 C=20.00/45.00/+25.00" in out


def test_controls_report_signed_net_on_each_pairs_slowest_rank(ledger, capsys):
    ranks = [{"adjacent": [1, 1], "same_fifo_fused": [1.05, 1.05], "preloaded_scatter": [.95, .95],
              "host_dma": [1.3, 1.3]} for _ in range(4)]
    ranks[1]["same_fifo_fused"][0] = 1.15
    ranks[2]["preloaded_scatter"][1] = 1.05
    ledger.report_controls(ranks)
    out = capsys.readouterr().out
    assert "schedule_and_ready_controls paired_added_us/group mean=+100.00" in out
    assert "scatter_vs_fused_same_fifo paired_added_us/group mean=-100.00" in out
    assert "live_vs_preloaded paired_added_us/group mean=+300.00" in out
    assert "sum_us/group=+300.00 observed_staged_minus_original_us/group=+300.00" in out


def test_late_h2d_clock_preserves_scatter_measurement(ledger):
    sample = dict(consumer_wait_us=42, kv_pending_us=40, ready_slack_us=0, hbm_scatter_us=30,
                  h2d_span_us=21, h2d_end_to_scatter_start_us=-5)
    out = ledger.wait_parts(sample)
    assert out["before_scatter_us"] == 10 and out["scatter_in_wait_us"] == 30
    assert out["invalid_clock"] and "h2d_ready_at_join" not in out


def test_profile_main_ledger_excludes_side_and_joins_once(ledger):
    from analyze_decode_layer_gaps import Task

    rows = []

    def task(start, stop, stream, name, kind=None):
        rows.append(Task(start*1000, stop*1000, stream, 47, len(rows), name, kind or name))

    for layer in range(4):
        base = 30*layer
        task(base, base+1, 2, "MEM_WRITE_VALUE")
        task(base+1, base+8, 2, "CAPTURE_WAIT")
        task(base+8, base+9, 2, "MEM_WRITE_VALUE")
        task(base+1, base+7, 3, "sfa_dma_scatter_s64", "AI_VECTOR_CORE")
        task(base+10, base+18, 2, "SparseFlashAttention", "AI_VECTOR_CORE")
        task(base+10, base+16, 4, "hcom_allReduce", "AI_VECTOR_CORE")
    report = ledger.main_ledger(rows, "host_dma")
    assert report["assigned_kv_joins"] == 4 and report["span_us"] == 108
    assert report["abc_us"] == {"A": 30, "B": 30, "C": 17}
    assert report["us"]["kv_join"] == 28 and report["us"]["front_core"] == 32
    assert sum(report["us"].values()) == 108
    later = [t._replace(start=t.start+150_000, stop=t.stop+150_000) if t.start >= 30_000 else t for t in rows]
    delayed = ledger.main_ledger(later, "host_dma")
    assert delayed["span_us"] == report["span_us"] + 150 and delayed["abc_us"] == report["abc_us"]


def test_previous_capture_without_raw_retains_deadlines(ledger, tmp_path, capsys):
    old = {"layers": {n: {"consumer_wait_us": 2, "aiv_host_copy_us": 80} for n in ledger.LAYERS}}
    new = {"layers": {n: dict(consumer_wait_us=62, kv_pending_us=60, ready_slack_us=0,
                              hbm_scatter_us=30, h2d_span_us=40, h2d_end_to_scatter_start_us=10)
                     for n in ledger.LAYERS}}
    for i in range(4):
        (tmp_path/f"rank{i}.scatter.json").write_text(json.dumps({"adjacent": [old], "host_dma": [new]}))
    results = ledger.load_capture(tmp_path)
    ledger.report_attribution(results)
    out = capsys.readouterr().out
    assert "original_main_KV_us=80.00 staged_main_wait_us=62.00 added_main_KV_us=-18.00" in out
    assert "original_main_KV_us=2.00 staged_main_wait_us=62.00 added_main_KV_us=60.00" in out
    assert "H2D_finished_by_join=0/1" in out and "before_scatter=30.00" in out


def test_previous_export_replays_offline_without_msprof(ledger, tmp_path, monkeypatch):
    import subprocess

    def no_export(*args, **kwargs):
        pytest.fail("offline capture recovery started a subprocess")

    monkeypatch.setattr(subprocess, "run", no_export)
    events = [dict(ph="M", name="process_name", pid=9, tid=0, args={"name": "Ascend Hardware"})]

    def add(at, duration, stream, name, kind):
        events.append(dict(ph="X", name=name, pid=9, tid=stream, ts=at, dur=duration,
                           args={"Physic Stream Id": stream, "Task Type": kind, "Task Id": len(events)}))

    for layer in range(4):
        for first, mode in ((100, "adjacent"), (400, "host_dma")):
            t = first + 30*layer
            if mode == "adjacent" and layer == 0:
                add(t, 8, 2, "sfa_copy_i32_s64", "AI_VECTOR_CORE")
            else:
                name = "sfa_copy_i32_s64" if mode == "adjacent" else "sfa_dma_scatter_s64"
                add(t+1, 6, 3, name, "AI_VECTOR_CORE")
                add(t, 1, 2, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE")
                add(t+1, 7, 2, "CAPTURE_WAIT", "CAPTURE_WAIT")
                add(t+8, 1, 2, "MEM_WRITE_VALUE", "MEM_WRITE_VALUE")
            add(t+10, 7, 2, "SparseFlashAttention", "AI_VECTOR_CORE")
    for i in range(4):
        raw = tmp_path / "raw" / f"rank{i}" / "test_ascend_pt" / "PROF_fixture" / "mindstudio_profiler_output"
        raw.mkdir(parents=True)
        (raw / "msprof_123.json").write_text(json.dumps(events))
        # Older summaries may already have the four-layer ledger and no tail boundaries.
        old = {"main_time": {"span_us": 107}} if i % 2 else {}
        (tmp_path/f"rank{i}.scatter.json").write_text(json.dumps({"adjacent": [old], "host_dma": [old]}))
        (tmp_path/f"rank{i}.ranges.json").write_text(json.dumps([[0, "adjacent", 99000, 210000],
                                                                 [0, "host_dma", 399000, 510000]]))
    recovered = ledger.load_capture(tmp_path)
    out = ledger.critical_ledger(recovered)
    assert out["delta_us"] == 0 and out["terms"]["kv_join"] == 7 and out["terms"]["inline_copy"] == -8
    assert all(rank[mode][0]["main_time"]["abc_us"] == {"A": 30, "B": 30, "C": 16}
               for rank in recovered for mode in ledger.MODES)
    monkeypatch.setattr(ledger, "main_ledger", lambda tasks, mode: {"unresolved": "incomplete export"})
    partial = ledger.load_capture(tmp_path)
    assert partial[1]["adjacent"][0]["main_time"] == {"span_us": 107}
    assert "unresolved" in partial[0]["adjacent"][0]["main_time"]


def test_preloaded_controls_share_wait_and_destinations(ledger):
    from benchmark_sfa_scatter_cost import MATCHED_FUSED, PRELOADED, PreloadedKV

    calls = []
    dma = SimpleNamespace(job=SimpleNamespace(wait_layer=lambda i: calls.append(("wait", i))),
                          complete_layer=lambda i, edge: calls.append(("scatter", i, edge)))
    edge = SimpleNamespace(payload=(object(), object(), object()), max_aiv_cores=20)
    edge.transfer = SimpleNamespace(load=lambda *p, **k: calls.append(("fused", p, k)))
    for mode in (MATCHED_FUSED, PRELOADED):
        backend = PreloadedKV(dma, mode)
        backend.begin(edge.payload)
        backend.complete_layer(2, edge)
    assert calls == [("wait", 2), ("fused", edge.payload, {"max_aiv_cores": 20}), ("scatter", 2, edge)]


def test_fixed_control_replay_checks_both_planes_from_ready_packet(ledger, monkeypatch):
    import benchmark_sfa_scatter_cost as s
    import torch
    from benchmark_sfa_target_preparation import source_values

    ids, counts, slots = torch.tensor([[1, 7, -1]]), torch.tensor([2]), torch.tensor([[3, 5, -1]])
    payload = (None, None, None, ids, counts, slots)
    caches = [[torch.zeros(1, 8, 1, width) for width in (32, 8)] for _ in range(4)]
    edges, packet = [], []
    live_begins = []
    for i in range(4):
        kv = [source_values(ids[0, :2], 0, i)[:, None] + j*32 for j in (0, 1)]
        packet.append(kv)

        def transfer(*args, plane_buffers=caches[i], values=kv, **kwargs):
            for cache, val in zip(plane_buffers, values, strict=True):
                cache[0, slots[0, :2], 0] = val.expand(-1, cache.shape[-1])

        edges.append(SimpleNamespace(payload=payload[-3:], max_aiv_cores=20, transfer=SimpleNamespace(load=transfer)))

    def scatter(i, edge):
        assert live_begins == [True]
        for cache, val in zip(caches[i], packet[i], strict=True):
            cache[0, slots[0, :2], 0] = val.expand(-1, cache.shape[-1])

    original = SimpleNamespace(begin=lambda p: live_begins.append(True), complete_layer=scatter,
                               job=SimpleNamespace(wait_layer=lambda i: None))
    group = SimpleNamespace(host_dma=original)
    pipe = SimpleNamespace(args=SimpleNamespace(rank=0, dcp_size=4, history=128), layer_caches=caches,
                           dma_groups={(s.STAGED, False): group}, bridge=payload)
    pipe.reset = lambda: [c.fill_(-1) for layer in caches for c in layer]

    def capture(mode, frame):
        backend = group.host_dma

        def replay():
            backend.begin(payload[-3:])
            for i, edge in enumerate(edges):
                backend.complete_layer(i, edge)

        return SimpleNamespace(replay=replay), None, payload

    def agree(error, control):
        assert error is None, error

    pipe.capture_group = capture
    monkeypatch.setattr(s.torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(s, "agree_on_error", agree)
    prime = SimpleNamespace(replay=lambda: None)
    controls = s.capture_matched_controls(pipe, None, prime, capture(s.STAGED, None), None)
    assert live_begins == [True] and group.host_dma is original
    assert set(controls) == {s.MATCHED_FUSED, s.PRELOADED}
