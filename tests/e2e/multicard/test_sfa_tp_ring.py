# SPDX-License-Identifier: Apache-2.0
"""Measure complete KV readiness on the slowest TP rank without starting a model."""

import ctypes
import os
import sys
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "singlecard"))
from test_sfa_dma_streams import (  # noqa: E402
    CHUNK,
    HISTORY,
    K_BYTES,
    LANES,
    PAGE,
    PE_BYTES,
    SFA_CORES,
    SLOTS,
    WIDTH,
    _capture,
    _check_planes,
    _device_tables,
    _inputs,
    _slot_map,
    source_tables,
)

METHODS = ("sfa_copy", "type3", "type4")
ORDERS = tuple(permutations(METHODS))


def _tp_group():
    def broadcast_object(obj, src=0):
        values = [obj]
        dist.broadcast_object_list(values, src=src)
        return values[0]

    return SimpleNamespace(
        rank_in_group=dist.get_rank(),
        world_size=dist.get_world_size(),
        cpu_group=dist.group.WORLD,
        broadcast_object=broadcast_object,
    )


def _capture_method(method, layers, planes, transfers, inputs, pool):
    from vllm_ascend.compilation.sfa_retrieval_overlap import RetrievalEdge, SharedPrefetchGroup

    ids, header, slots = inputs
    counts = header[:, 0]
    group = None
    if method != "sfa_copy" and (method == "type4" or layers > 1):
        side = pool.stream if pool.stream is not None else torch.npu.Stream(device=ids.device)
        edges = tuple(
            RetrievalEdge(side, transfers[i], (planes[0][i], planes[1][i]), max_aiv_cores=SFA_CORES)
            for i in range(layers)
        )
        group = SharedPrefetchGroup(
            edges[1:], WIDTH, dma_pool=pool, ring_dma=True, indexer_edge=edges[0] if method == "type4" else None
        )

    def enqueue():
        if group is not None:
            group.launch_from_plan(ids, counts, slots, ring_header=header)
        for i, transfer in enumerate(transfers[:layers]):
            if method == "sfa_copy" or (method == "type3" and i == 0):
                transfer.load(ids, counts, slots, max_aiv_cores=SFA_CORES)
            elif i == 0:
                group.indexer_edge.join()
            else:
                group.edges[i - 1].join()

    return _capture(enqueue), group  # Keep all graph callbacks alive.


def _payload(case, trial, rank):
    ids, header = _inputs(case if case in ("uniform", "skew", "wrap") else "wrap", trial)
    if case == "whole":
        header[:, 0] = 0
        for lane, rows in enumerate((700, 300, 180, 100)):
            header[lane, 0] = rows
            ids[lane, :rows] = np.arange(rows) + lane
    if case in ("one", "zero"):
        header[:, 0] = 0
        header[1, 0] = int(case == "one")
    if case == "uneven":
        header[0, 0] -= 1
    if case == "divergent" and rank == 1:
        ids[0, 0], ids[0, 1] = ids[0, 1], ids[0, 0]
    # Physical placement is deliberately rank-local, even when IDs agree.
    header[:, 2] = np.roll(header[:, 2], rank)
    return ids, header, _slot_map(header)


def _check_sender(tp, depth, ids, header):
    # Independent reference. Inspect the indexer packet for I and the last
    # CPU-packed packet for IABC, outside timed trials.
    loads = [0] * tp.world
    tags = []
    for lane in sorted(range(len(header)), key=lambda i: -int(header[i, 0])):
        count = int(header[lane, 0])
        if not count:
            break
        owner = loads.index(min(loads))
        loads[owner] += count
        if owner == tp.rank:
            tags.extend(1 + ((depth - 1) * LANES + lane) * HISTORY + ids[lane, :count])
    if tags:
        n = len(tags)
        data = tp.send[: n * (K_BYTES + PE_BYTES)].view(torch.int32).cpu().numpy()
        expected = np.asarray(tags, dtype=np.int32)[:, None]
        split = n * K_BYTES // 4
        assert np.all(data[:split].reshape(n, -1) == expected), (tp.rank, depth, "K")
        assert np.all(data[split:].reshape(n, -1) == -expected), (tp.rank, depth, "PE")
    return loads


def _run(tp, storage, mapped, device):
    from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool
    from lmcache_ascend.v1.npu_connector.sparse_graph import SparseGraphTransfer

    rank = tp.rank_in_group
    inputs = [torch.from_numpy(a).to(device) for a in _payload("wrap", 1, rank)]
    blocks = 1 + LANES * SLOTS // PAGE
    planes = [
        [torch.empty((blocks, PAGE, 1, b // 2), dtype=torch.bfloat16, device=device) for _ in range(4)]
        for b in (K_BYTES, PE_BYTES)
    ]
    transfers = []
    for dest, table in zip(zip(*planes), _device_tables(storage[0], storage[1], mapped), strict=True):
        transfer = SparseGraphTransfer(dest, inputs[2], CHUNK, HISTORY, request_capacity=LANES)
        transfer.valid_tokens.fill_(HISTORY)
        transfer.ptrs.copy_(torch.from_numpy(table))
        transfers.append(transfer)
    pools = {name: HostDmaPool(16, ring=True) for name in METHODS[1:]}
    pools["type4"].enable_tp(tp, LANES, WIDTH, K_BYTES, PE_BYTES, device)
    for name, pool in pools.items():
        first = 1 if name == "type3" else 0
        pool.register_sources(LANES, tuple(enumerate(transfers[first:], start=first)))
        pool.source_tables[LANES].native.publish(torch.from_numpy(storage[2][first:]))
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.synchronize()
    exchange = pools["type4"].tp.native
    if rank == 0:
        print(
            f"[TP_RING] TP={tp.world_size} DCP=1 requests={LANES} rows/layer=1280 "
            "whole requests, DMA_streams=1; timings include the collective and ring writes"
        )

    for depth in (1, 4):
        graphs = {m: _capture_method(m, depth, planes, transfers, inputs, pools.get(m)) for m in METHODS}
        metered_job = graphs["type4"][1].host_dma.job
        metered_job.enable_tp_row_log()
        replay = 0
        for case in ("zero", "one", "uneven", "whole", "uniform", "skew", "wrap", "divergent"):
            measure = case in ("uniform", "skew", "wrap")
            fallbacks = exchange.fallback_groups
            loads = None
            times = []
            for trial in range(1 + 3 * len(ORDERS) if measure else 1):
                arrays = _payload(case, trial, rank)
                for dst, src in zip(inputs, arrays, strict=True):
                    dst.copy_(torch.from_numpy(src))
                elapsed = {}
                for method in ORDERS[trial % len(ORDERS)]:
                    if trial == 0:
                        for plane in planes:
                            for dst in plane[:depth]:
                                dst.zero_()
                    torch.npu.synchronize()
                    dist.barrier()  # Outside event timing. All ranks run the same method.
                    start.record()
                    graphs[method][0].replay()
                    end.record()
                    end.synchronize()
                    elapsed[method] = start.elapsed_time(end) * 1000
                    if method == "type4":
                        replay += 1
                    if trial == 0:
                        if case == "zero":
                            assert all(not dst.cpu().count_nonzero() for plane in planes for dst in plane[:depth])
                        else:
                            _check_planes([group[:depth] for group in planes], *arrays[:2])
                        if method == "type4" and case != "divergent":
                            loads = _check_sender(pools["type4"].tp, depth, *arrays[:2])
                            if case == "whole":
                                assert loads == [700, 300, 180, 100]
                        if method == "type4":
                            logical, local, retry = metered_job.tp_rows(replay)
                            assert logical == int(arrays[1][:, 0].sum()) and retry == (case == "divergent")
                            if not retry:
                                assert local == loads[rank]
                if trial:
                    times.append([elapsed[m] for m in METHODS])
            assert exchange.fallback_groups - fallbacks == int(case == "divergent"), (rank, case)
            if not measure:
                continue
            slowest = torch.tensor(times, dtype=torch.float64, device="cpu")
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            if rank == 0:
                values = slowest.numpy()
                saved = values[:, 1] - values[:, 2]
                print(
                    "[TP_RING]",
                    "IABC" if depth == 4 else "I",
                    case,
                    f"rows_by_rank={loads}",
                    "rank_max_us p50/p95",
                    *(
                        f"{m}={np.median(x):.2f}/{np.percentile(x, 95):.2f}"
                        for m, x in zip(METHODS, values.T, strict=True)
                    ),
                    f"paired_type3_minus_type4_us={np.median(saved):+.2f}",
                    f"wins={int(sum(saved > 0))}/{len(saved)}",
                    flush=True,
                )
        del graphs
    if rank == 0:
        print("[TP_RING] K/PE parity passed, incl. empty shards, wraps, different slots and miss-ID fallback")
    torch.npu.synchronize()


@torch.inference_mode()
def test_tp_ring_delivery(monkeypatch):
    pytest.importorskip("torch_npu")
    if int(os.getenv("WORLD_SIZE", "1")) != 4:
        pytest.skip("launch four local processes with torchrun")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    from lmcache_ascend import c_ops

    assert hasattr(c_ops, "HostDmaTP"), "Rebuild LMCache-Ascend with HCCL and CANN 8.5.1"
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "4")
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    size = 4 * LANES * HISTORY * (K_BYTES + PE_BYTES)
    host = c_ops.alloc_pinned_ptr(size, 0)
    try:
        mapped = c_ops.get_device_ptr(host, size)
        assert mapped
        storage = source_tables(LANES, HISTORY, buffer=(ctypes.c_ubyte * size).from_address(host), layers=4)
        _run(_tp_group(), storage, mapped, torch.device("npu", torch.npu.current_device()))
    finally:
        torch.npu.synchronize()
        c_ops.free_pinned_ptr(host)
        dist.destroy_process_group()
