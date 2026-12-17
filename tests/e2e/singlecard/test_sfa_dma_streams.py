# SPDX-License-Identifier: Apache-2.0
"""Compare sfa_copy and type-3 delivery from identical mapped KV to identical ring slots."""

import ctypes
import os
import sys
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from bench_sfa_rank_bandwidth import CHUNK, K_BYTES, PAGE, PE_BYTES, WIDTH, source_tables  # noqa: E402

LANES, SLOTS, HISTORY = 16, 5120, 8192
CASES = {"uniform": [80] * LANES, "skew": [800] + [32] * 15, "wrap": [80] * LANES}
METHODS = ("sfa_copy", "dma1", "dma4")
ORDERS = tuple(permutations(METHODS))
SFA_CORES = 20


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


def _slot_map(header):
    # The resident planner supplies these final int64 slots to sfa_copy.
    # Type 3 instead reads the same base, cursor and count from the header.
    slots = np.full((len(header), WIDTH), -1, dtype=np.int64)
    for lane, (count, cursor, base, page, _, capacity, *_) in enumerate(header.tolist()):
        slots[lane, :count] = base * page + (cursor + np.arange(count)) % capacity
    return slots


def _device_tables(memory, desc, mapped):
    # Host pack uses absolute CPU addresses. The kernel requires the NPU
    # alias of those same chunks in [layer, plane, lane * chunks + chunk].
    offsets = desc[:, :, 2:] - memory.ctypes.data
    pairs = offsets.reshape(len(desc), -1, 2).transpose(0, 2, 1)
    return (np.ascontiguousarray(pairs, dtype=np.uint64) + np.uint64(mapped)).view(np.int64)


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


def _capture(enqueue):
    enqueue()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        enqueue()
    graph.replay()
    torch.npu.synchronize()
    return graph


def _capture_dma(ops, arena, team, sources, planes, inputs, layers):
    job = ops.HostDmaJob(arena, LANES, WIDTH, layers, False, team)
    job.set_destinations(*(group[:layers] for group in planes))
    job.set_source_table(sources, list(range(layers)))

    def enqueue():
        job.begin_ring(inputs[0].data_ptr(), inputs[1].data_ptr(), [])
        for layer in range(layers):
            job.wait_layer(layer)

    return _capture(enqueue), job  # Captured callbacks reference the native job.


def _capture_sfa(transfers, inputs, layers):
    ids, header, slots = inputs
    counts = header[:, 0]

    def enqueue():
        for transfer in transfers[:layers]:
            transfer.load(ids, counts, slots, max_aiv_cores=SFA_CORES)

    return _capture(enqueue), transfers


def _report(case, depth, times):
    def latency(method):
        us = times[method]
        return f"{method}={median(us):.2f}/{np.percentile(us, 95):.2f}"

    def delta(baseline, candidate):
        saved = np.subtract(times[baseline], times[candidate])
        return f"{baseline}-{candidate}={np.median(saved):+.2f} ({int((saved > 0).sum())}/{len(saved)})"

    print(
        f"[RING_DMA] {case} prefix={'ABC'[:depth]} p50/p95_us",
        *(latency(m) for m in METHODS),
        "paired_saved_us (wins)",
        delta("sfa_copy", "dma1"),
        delta("sfa_copy", "dma4"),
        delta("dma1", "dma4"),
        flush=True,
    )


def test_type3_stream_latency():
    pytest.importorskip("torch_npu")
    from lmcache_ascend import c_ops

    assert hasattr(c_ops.HostDmaArena, "stream_ids"), "Rebuild LMCache-Ascend for multi-stream ring DMA"
    device = torch.device("npu", torch.npu.current_device())
    size = 3 * LANES * HISTORY * (K_BYTES + PE_BYTES)
    host = c_ops.alloc_pinned_ptr(size, 0)
    try:
        mapped = c_ops.get_device_ptr(host, size)
        assert mapped, "Expected NPU-visible host KV"
        storage = source_tables(LANES, HISTORY, buffer=(ctypes.c_ubyte * size).from_address(host))
        _compare(c_ops, device, storage, mapped)
    finally:
        torch.npu.synchronize()
        c_ops.free_pinned_ptr(host)


def _compare(c_ops, device, storage, mapped):
    from lmcache_ascend.v1.npu_connector.sparse_graph import SparseGraphTransfer

    threads = min(16, len(os.sched_getaffinity(0)))
    team = c_ops.HostDmaPackTeam(threads, False)
    sources = c_ops.HostDmaSourceTable(3, LANES)
    sources.publish(torch.from_numpy(storage[2]))
    ids, header = _inputs("uniform", 0)
    inputs = [torch.from_numpy(x).to(device) for x in (ids, header, _slot_map(header))]
    blocks = 1 + LANES * SLOTS // PAGE
    planes = [
        [torch.empty((blocks, PAGE, 1, width // 2), dtype=torch.bfloat16, device=device) for _ in range(3)]
        for width in (K_BYTES, PE_BYTES)
    ]
    transfers = []
    tables = _device_tables(storage[0], storage[1], mapped)
    for dest, table in zip(zip(*planes), tables, strict=True):
        transfer = SparseGraphTransfer(dest, inputs[2], CHUNK, HISTORY, request_capacity=LANES)
        transfer.valid_tokens.fill_(HISTORY)
        transfer.ptrs.copy_(torch.from_numpy(table))
        transfers.append(transfer)

    arenas = {}
    for streams in (1, 4):
        stage = torch.empty((3, 0), dtype=torch.uint8, device=device)
        words = torch.empty(8 * streams, dtype=torch.int64, device=device)
        arena = c_ops.HostDmaArena(LANES, WIDTH, 3, K_BYTES, PE_BYTES, stage, words, streams)
        assert len(set(arena.stream_ids())) == streams
        arenas[streams] = arena

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    print(
        f"[RING_DMA] requests={LANES} slots={SLOTS} threads={threads} rows/layer=1280 sfa_aiv={SFA_CORES} "
        "independent prefix graphs, same host KV and slots, positive savings favor the second method"
    )
    # Measure consumer readiness with markers outside each graph, without
    # inserting device timings or host synchronizations between layers.
    for depth in (1, 2, 3):
        graphs = {"sfa_copy": _capture_sfa(transfers, inputs, depth)}
        for n, arena in arenas.items():
            graphs[f"dma{n}"] = _capture_dma(c_ops, arena, team, sources, planes, inputs, depth)
        for case in CASES:
            times = {m: [] for m in METHODS}
            # One warmup and four timed cycles of all six launch orders.
            for trial in range(5 * len(ORDERS)):
                ids, header = _inputs(case, trial)
                for dst, src in zip(inputs, (ids, header, _slot_map(header)), strict=True):
                    dst.copy_(torch.from_numpy(src))
                for method in ORDERS[trial % len(ORDERS)]:
                    if trial == 0:
                        for group in planes:
                            for plane in group[:depth]:
                                plane.zero_()
                    start.record()
                    graphs[method][0].replay()
                    end.record()
                    end.synchronize()
                    if trial >= len(ORDERS):
                        times[method].append(start.elapsed_time(end) * 1000)
                    if trial == 0:
                        _check_planes([group[:depth] for group in planes], ids, header)
            _report(case, depth, times)
