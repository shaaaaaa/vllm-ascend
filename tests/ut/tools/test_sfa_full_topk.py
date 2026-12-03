# SPDX-License-Identifier: Apache-2.0
"""Host checks for the four-rank persistent/full top-k benchmark."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks/ops"))
    import benchmark_sfa_full_topk

    return benchmark_sfa_full_topk


def test_full_seed_and_changing_decode_inputs(bench):
    workload = bench.RollingTopK(2, 24576)
    zero, first_pos = workload.target(0)
    first, _ = workload.target(1)
    historical = zero[:, :, :-1]
    for rank in range(4):
        seed = workload.seed(rank)
        assert np.all(seed // 128 % 4 == rank)
        for lane in range(2):
            assert len(np.unique(seed[lane])) == 4096
            needed = historical[lane][historical[lane] // 128 % 4 == rank]
            assert np.isin(needed, seed[lane]).all()
    for lane in range(2):
        for row in range(2):
            assert len(set(first[lane, row, :-1]) - set(zero[lane, row, :-1])) == 205
    for step in (64, 10000):
        frame, pos = workload.target(step)
        np.testing.assert_array_equal(frame[:, :, -1].reshape(-1), pos)
        assert torch.equal(pos, first_pos + step * 2)
        assert not np.array_equal(frame[:, :, :-1], historical)
        assert all(len(np.unique(frame[lane, :, :-1])) == 4094 for lane in range(2))


def test_capture_reuses_graph_backend_and_real_request_rows(bench):
    real, negative = torch.arange(4, dtype=torch.int32), torch.full((4,), -1, dtype=torch.int32)
    row_requests = torch.arange(4).repeat_interleave(2)
    pipe = SimpleNamespace(states=real, rows=row_requests, mark_joins=False)
    pipe.capture_group = lambda mode, frame: (mode, pipe.states, pipe.rows, pipe.mark_joins)
    arms = bench.capture_dma_arms(pipe, None, negative, diagnostic=True)
    assert pipe.states is real and pipe.mark_joins is False
    resident, full = arms[bench.MODES[1]], arms[bench.FULL]
    assert arms[bench.STAGED][0] == "host_dma_indexer_staged" and arms[bench.STAGED][1] is real
    assert resident[0] == full[0] == "host_dma" and resident[3] and full[3]
    assert resident[1] is real and full[1] is negative and full[2] is resident[2] is row_requests


def test_same_fragmented_pages_for_plan_attention_and_live_writes(bench):
    def fixture():
        return SimpleNamespace(table=torch.arange(96, dtype=torch.int32).reshape(4, 24),
                               attention_table=torch.full((5, 24), -1, dtype=torch.int32))

    pipe = fixture()
    table = bench.configure_pages(pipe, "permuted")
    assert torch.equal(table.flatten().sort().values, torch.arange(96))
    assert (table.diff(dim=1) != 1).any()
    assert torch.equal(table, pipe.attention_table[:4]) and (pipe.attention_table[4] == -1).all()
    assert torch.equal(table, bench.configure_pages(fixture(), "permuted"))
    assert torch.equal(bench.configure_pages(fixture(), "linear"), torch.arange(96).reshape(4, 24))
    # Position 512 is owned by rank 0. Its local live slot is origin + 128.
    live = bench.current_slots(torch.tensor([512]), torch.tensor([1]), table, 256, 4, 0)
    assert live.item() == table[1, 3].item() * 128


def test_verification_checks_unchanged_hits_live_kv_and_duplicate_mtp_ids(bench):
    raw = np.array([[[1, 3, 130, 512], [3, 7, 5, 10]]], np.int32)
    table = np.array([[4, 6, 7]], np.int32)
    counts = torch.tensor([[[8]], [[5]]], dtype=torch.int32)
    token_ids = torch.tensor([[[7, 5, 3, 1, 10, 11, 12, 13]], [[7, 5, 3, 1, 10, -1, -1, -1]]])
    state = SimpleNamespace(dummy_state_base=1, counts=counts, tokens=token_ids,
                            slots=torch.arange(8).expand_as(token_ids))
    pipe = SimpleNamespace(device="cpu", origin=8, args=SimpleNamespace(rank=0, dcp_size=4, history=512),
                           state=state, counts=torch.tensor([[3], [4]], dtype=torch.int32), layer_caches=[])
    for layer in range(4):
        planes = []
        for plane, width in enumerate((32, 8)):
            cache = torch.zeros(8, 128, 1, width, dtype=torch.bfloat16)
            values = bench.source_values(token_ids[0, 0], 0, layer) + plane * 32
            cache.view(-1, width)[512:520] = values[:, None].expand(-1, width)
            planes.append(cache)
        pipe.layer_caches.append(planes)
    remap = torch.tensor([[[3, 2, 136, -1]], [[2, 0, 1, 4]]])
    slots = torch.arange(512, 520).reshape(1, 8)

    def arm(n):
        return None, None, (None, None, remap, token_ids[0], torch.tensor([n]), slots)

    assert bench.verify_payload(pipe, arm(5), bench.FULL, raw, table) == 2
    assert bench.verify_payload(pipe, arm(0), bench.MODES[1], raw, table) == 0
    with pytest.raises(AssertionError):
        bench.verify_payload(pipe, arm(4), bench.FULL, raw, table)
    pipe.layer_caches[2][1].view(-1, 8)[515, 0] = -9
    with pytest.raises(AssertionError, match="layer=2 plane=1 stale KV"):
        bench.verify_payload(pipe, arm(0), bench.MODES[1], raw, table)


def test_counter_reads_actual_wire_rows_and_critical_rank_per_input(bench):
    wire_rows = 512
    job = SimpleNamespace(last_sample=lambda: [0, 0] + [8, 12, wire_rows, wire_rows * bench.ROW_BYTES]*4 + [16]*4,
                          h2d_api_calls=lambda: [1]*4, h2d_time_us=lambda: [10]*4, dma_ranges=lambda: [32]*4)
    stats = bench.read_native_dma(job, wire_rows, 32)
    assert stats["layers"] == [(8, 12, 10, 1)]*4
    with pytest.raises(AssertionError):
        bench.read_native_dma(job, wire_rows - 1, 32)
    job.dma_ranges = lambda: [1]*4
    job.last_sample = lambda: [0, 0] + [8, 12, 512, 512*1152 + 2112]*4
    assert bench.read_native_dma(job, 512, 700, staged=True)["ranges"] == 1
    job.dma_ranges = lambda: [0]*4
    job.last_sample = lambda: [0]*18
    assert bench.read_native_dma(job, 0, 0, staged=True)["ranges"] == 0
    ranks = [{"mode": {"ms": [[1, 7], [2, 8]], "rows": [[9, 8], [9, 8]]}},
             {"mode": {"ms": [[6, 1], [4, 2]], "rows": [[7, 6], [7, 6]]}}]
    times, rows = bench.arm_summary(ranks, "mode")
    np.testing.assert_array_equal(times, [[6, 7], [4, 8]])
    assert rows.shape == (2, 2, 2)


def test_trajectory_keeps_history_between_measured_steps(bench, monkeypatch, capsys):
    import benchmark_sfa_dcp_grouped_prefetch as grouped

    frame = (torch.zeros(2, 1, 2048, dtype=torch.int32), torch.zeros(2, dtype=torch.int64))
    table = torch.arange(96, dtype=torch.int32).reshape(1, -1)
    pipe = SimpleNamespace(device="cpu", origin=4096, states=torch.tensor([0]), mark_joins=False,
                           rows=torch.tensor([0, 0]),
                           args=SimpleNamespace(requests=1, history=24576, dcp_size=4, rank=0),
                           table=table, attention_table=torch.empty(2, 96, dtype=torch.int32))
    pipe.frame_inputs = {frame[0].data_ptr(): (None, torch.empty(2, 1, 1, 64), torch.empty(2, 1, 1, 64),
                                               torch.empty(2))}
    trajectories = []
    job = SimpleNamespace(dma_ranges=lambda: [2 if job.rows else 0]*4, h2d_api_calls=lambda: [int(job.rows > 0)]*4,
                          h2d_time_us=lambda: [0]*4, last_sample=lambda: [0, 0] + [0, 0, job.rows, job.rows*1152]*4)
    pipe.dma_groups = {("host_dma", True): SimpleNamespace(host_dma=SimpleNamespace(job=job))}
    stage = SimpleNamespace(dma_ranges=lambda: [int(job.rows > 0)]*4, h2d_api_calls=job.h2d_api_calls,
                            h2d_time_us=job.h2d_time_us,
                            last_sample=lambda: [0, 0] + [0, 0, job.rows, (job.rows*1152
                                + (8 + job.rows*4 + 63)//64*64) if job.rows else 0]*4)
    pipe.dma_groups["host_dma_indexer_staged", True] = SimpleNamespace(host_dma=SimpleNamespace(job=stage))

    def seed(_, static, inputs):
        pipe.resident = set(inputs.seed(0).flatten())
        assert len(pipe.resident) == 4096
        trajectories.append([])

    def capture(mode, static):
        full = bool((pipe.states == -1).all())
        counts = torch.zeros(1, dtype=torch.int32)

        def replay():
            ids = static[0].numpy().flatten()
            all_ids = set(ids[(ids < 24576) & (ids // 128 % 4 == 0)])
            missing = all_ids - pipe.resident
            job.rows = len(all_ids) if full else len(missing)
            if not full:
                victims = sorted(pipe.resident - all_ids)[:len(missing)]
                pipe.resident.difference_update(victims)
                pipe.resident.update(missing)
            assert len(pipe.resident) == 4096
            counts.fill_(job.rows)
            trajectories[-1].append((mode, full, job.rows))

        return SimpleNamespace(replay=replay), [SimpleNamespace(attention=torch.tensor([5]))], (None,)*4 + (counts,)

    pipe.capture_group = capture
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda end: 1.)
    monkeypatch.setattr(bench.torch, "npu", SimpleNamespace(synchronize=lambda: None, Event=lambda **kw: event),
                        raising=False)
    monkeypatch.setattr(bench.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(bench.dist, "all_reduce", lambda tensor: None)
    monkeypatch.setattr(bench.dist, "all_gather_object", lambda out, data, **kw: out.__setitem__(slice(None), [data]*4))
    monkeypatch.setattr(bench, "seed_resident", seed)
    monkeypatch.setattr(bench, "verify_payload", lambda *args: job.dma_ranges()[0])

    def agree(error, control):
        assert error is None, error

    monkeypatch.setattr(grouped, "agree_on_error", agree)
    bench.compare_full_topk(pipe, frame, None, 4, "permuted")
    assert [len(t) for t in trajectories] == [2 + 4 + 1]*8  # two hit controls, four timed, one native probe
    for trajectory in trajectories:
        full = trajectory[0][1]
        assert all(item[1] == full for item in trajectory)
        assert (trajectory[0][2] > 0) == full and trajectory[0][2] == trajectory[1][2]
        assert any(rows > 0 for _, _, rows in trajectory[2:])
    assert "faster_replays=0/8" in capsys.readouterr().out


def test_scatter_hardware_time_and_limit(bench, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import benchmark_sfa_scatter_cost as scatter
    from analyze_decode_layer_gaps import Task

    def event(t, us, name, kind="AI_VECTOR_CORE", stream=9):
        return Task(t*1000, (t + us)*1000, stream, 47, t, name, kind)

    # A ready wait lasting 70 us is not an AIV kernel. Two planes are written
    # inside each scatter. Indexer,A,B,C must have exactly one kernel each.
    wait = event(0, 70, "MEM_WAIT_VALUE", "MEM_WAIT_VALUE")
    kernels = [event(80 + i*20, 8 + i, "sfa_dma_scatter_s64") for i in range(4)]
    assert scatter.isolated_durations([wait, *kernels], scatter.SCATTER) == [8, 9, 10, 11]
    host = [event(i*24, 19, "sfa_copy_i32_s64") for i in range(4)]
    assert scatter.isolated_durations(host, scatter.DIRECT) == [19]*4
    with pytest.raises(ValueError, match="hardware DMA"):
        scatter.isolated_durations([event(0, 5, "Memcpy", "PCIE_DMA_SQE"), *kernels], scatter.SCATTER)
    with pytest.raises(ValueError, match="four sequential kernels"):
        scatter.isolated_durations(kernels[:3], scatter.SCATTER)
    with pytest.raises(ValueError, match="invalid device timestamps"):
        scatter.isolated_durations([*kernels[:3], event(121, 8, "sfa_dma_scatter_s64")], scatter.SCATTER)
    times = np.full((4, 12, 4), 10.)
    assert scatter.scatter_verdict(times)[1] is True
    times[3, :, 2] = 14
    p95, ok = scatter.scatter_verdict(times)
    assert p95[3, 2] == 14 and ok is False


def test_group_scatter_survives_missing_profiler_markers(bench, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import benchmark_sfa_scatter_cost as s
    from analyze_decode_layer_gaps import Task

    def kernels(name, streams):
        return [Task(i*10000, i*10000 + 8300, stream, 7, i, name, "KERNEL_AIVEC")
                for i, stream in enumerate(streams)]

    def missing(*args):
        raise ValueError("missing external H2D markers")

    monkeypatch.setattr(s, "stages", missing)
    host = {"samples": {"0": [2, 5] + [100, 3, 1592, 1840384]*4}, "h2d_event_us": {"0": [55]*4}}
    staged = s.group_details(kernels("sfa_dma_scatter_s32", [6]*4), {}, "host_dma", host, 0, 1592)
    fused = s.group_details(kernels("sfa_copy_i32_s64", [4, 6, 6, 6]), {}, "adjacent", host, 0, 1592)
    assert staged["layers"]["indexer"]["hbm_scatter_us"] == 8.3
    assert "h2d_active_us" not in staged["layers"]["indexer"]
    assert staged["layers"]["indexer"]["h2d_event_us"] == 55
    assert fused["layers"]["indexer"]["aiv_host_copy_us"] == 8.3
    tested = {s.DIRECT: [[99]*4]*12, s.SCATTER: [[8.3]*4]*12, "adjacent": [fused]*12, "host_dma": [staged]*12}
    s.report_scatter([(1592, tested)]*4, Path("."))
    output = capsys.readouterr().out
    assert "isolated_all_rank_layer_p95_le_10us=True" in output and "consumer_wait_us=unresolved" in output
    with pytest.raises(ValueError):
        s.group_details(kernels("sfa_dma_scatter_s32", [6]*3), {}, "host_dma", host, 0, 1592)


def test_isolated_graph_uses_existing_packet_and_same_destinations(bench, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import benchmark_sfa_scatter_cost as s
    from benchmark_sfa_dcp_grouped_prefetch import expected_misses, workload_inputs

    frames, _, _ = workload_inputs(16, 24576)
    assert [sum(map(len, expected_misses(frames, rank, 24576))) for rank in range(4)] == [1592, 1649, 1669, 1650]
    ids, counts, slots = (object() for _ in range(3))
    calls, copies = [], []
    stages = [object() for _ in range(4)]
    destinations = [(object(), object()) for _ in range(4)]
    transfers = [SimpleNamespace(load=lambda *p, **kw: copies.append((p, kw))) for _ in destinations]
    pipe = SimpleNamespace(graphs=[], transfers=transfers, layer_caches=destinations)
    dma = SimpleNamespace(storage=(stages,), job=SimpleNamespace(scatter=lambda *p: calls.append(p)))
    npu = SimpleNamespace(synchronize=lambda: None, NPUGraph=object, graph=lambda _: nullcontext())
    monkeypatch.setattr(s.torch, "npu", npu, raising=False)
    s.capture_isolated(pipe, dma, (ids, counts, slots), s.SCATTER)
    assert calls == [(i, 20, stages[i], slots, *destinations[i]) for i in range(4)] * 2 and not copies
    s.capture_isolated(pipe, dma, (ids, counts, slots), s.DIRECT)
    assert copies == [((ids, counts, slots), {"max_aiv_cores": 20})] * 8
