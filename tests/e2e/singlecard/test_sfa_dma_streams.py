# SPDX-License-Identifier: Apache-2.0
"""Compare single-stream and four-stream type-3 delivery without a model."""

import os
import sys
from pathlib import Path
from statistics import median

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from bench_sfa_rank_bandwidth import K_BYTES, PAGE, PE_BYTES, WIDTH, source_tables  # noqa: E402

LANES, SLOTS, HISTORY = 16, 5120, 8192
CASES = {"uniform": [80] * LANES, "skew": [800] + [32] * 15, "wrap": [80] * LANES}


def _inputs(case, trial):
    rng = np.random.default_rng(1977 + trial)
    ids = np.full((LANES, WIDTH), -1, dtype=np.int32)
    header = np.zeros((LANES, 16), dtype=np.int32)
    for lane, count in enumerate(np.roll(CASES[case], trial).tolist()):
        ids[lane, :count] = np.sort(rng.choice(HISTORY, count, replace=False))
        cursor = SLOTS - count // 2 if case == "wrap" else rng.integers(SLOTS - count + 1)
        header[lane, :4] = count, cursor, 1 + lane * (SLOTS // PAGE), PAGE
        header[lane, 5] = SLOTS
    return ids, header


def _check_planes(planes, ids, header):
    # Verify every byte of each transferred row, including both sides of wraps.
    indices, tags = [], []
    for lane, (count, cursor, base, *_) in enumerate(header.tolist()):
        indices.extend(base * PAGE + (cursor + np.arange(count)) % SLOTS)
        tags.extend(1 + lane * HISTORY + ids[lane, :count])
    ix = torch.tensor(indices, dtype=torch.int64, device=planes[0][0].device)
    for sign, group in zip((1, -1), planes):
        for layer, plane in enumerate(group):
            words = plane.view(torch.int32).reshape(-1, plane.shape[-1] // 2)
            got = words.index_select(0, ix).cpu().numpy()
            expected = sign * (np.asarray(tags, dtype=np.int32) + layer * LANES * HISTORY)
            assert np.all(got == expected[:, None]), (sign, layer)


def _capture(ops, arena, team, sources, planes, inputs, layers):
    job = ops.HostDmaJob(arena, LANES, WIDTH, layers, False, team)
    job.set_destinations(*(group[:layers] for group in planes))
    job.set_source_table(sources, list(range(layers)))

    def enqueue():
        job.begin_ring(inputs[0].data_ptr(), inputs[1].data_ptr(), [])
        for layer in range(layers):
            job.wait_layer(layer)

    enqueue()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        enqueue()
    graph.replay()
    torch.npu.synchronize()
    return graph, job  # Captured callbacks reference the native job.


def test_type3_stream_latency():
    pytest.importorskip("torch_npu")
    from lmcache_ascend import c_ops

    assert hasattr(c_ops.HostDmaArena, "stream_ids"), "Rebuild LMCache-Ascend for multi-stream ring DMA"
    device = torch.device("npu", torch.npu.current_device())
    threads = min(16, len(os.sched_getaffinity(0)))
    team = c_ops.HostDmaPackTeam(threads, False)
    storage = source_tables(LANES, HISTORY)  # Retain host KV and its descriptor table through all replays.
    sources = c_ops.HostDmaSourceTable(3, LANES)
    sources.publish(torch.from_numpy(storage[2]))
    inputs = [torch.from_numpy(x).to(device) for x in _inputs("uniform", 0)]
    blocks = 1 + LANES * SLOTS // PAGE
    planes = [
        [torch.empty((blocks, PAGE, 1, width // 2), dtype=torch.bfloat16, device=device) for _ in range(3)]
        for width in (K_BYTES, PE_BYTES)
    ]
    arenas = {}
    for streams in (1, 4):
        stage = torch.empty((3, 0), dtype=torch.uint8, device=device)
        words = torch.empty(8 * streams, dtype=torch.int64, device=device)
        arena = c_ops.HostDmaArena(LANES, WIDTH, 3, K_BYTES, PE_BYTES, stage, words, streams)
        assert len(set(arena.stream_ids())) == streams
        arenas[streams] = arena

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    print(f"[RING_DMA] requests={LANES} slots={SLOTS} threads={threads} rows/layer=1280 independent prefix graphs")
    # Measure consumer readiness with markers outside each graph, without
    # inserting device timings or host synchronizations between layers.
    for depth in (1, 2, 3):
        graphs = {n: _capture(c_ops, a, team, sources, planes, inputs, depth) for n, a in arenas.items()}
        for case in CASES:
            times = {1: [], 4: []}
            for trial in range(24):
                payload = _inputs(case, trial)
                for dst, src in zip(inputs, payload):
                    dst.copy_(torch.from_numpy(src))
                for n in ((1, 4) if trial % 2 == 0 else (4, 1)):
                    if depth == 3 and trial == 0:
                        for group in planes:
                            for plane in group:
                                plane.zero_()
                    start.record()
                    graphs[n][0].replay()
                    end.record()
                    end.synchronize()
                    if trial >= 4:
                        times[n].append(start.elapsed_time(end) * 1000)
                    if depth == 3 and trial == 0:
                        _check_planes(planes, *payload)
            saved = np.subtract(times[1], times[4])
            print(
                f"[RING_DMA] {case} prefix={'ABC'[:depth]} 1->4 streams "
                f"p50_us={median(times[1]):.2f}->{median(times[4]):.2f} "
                f"p95_us={np.percentile(times[1], 95):.2f}->{np.percentile(times[4], 95):.2f} "
                f"paired_saved_us={np.median(saved):+.2f} faster={int((saved > 0).sum())}/{len(saved)}"
            )
