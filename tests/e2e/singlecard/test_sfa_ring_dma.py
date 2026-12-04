# SPDX-License-Identifier: Apache-2.0
"""Replay the serving planner, indexer copy and three layer-local DMA joins."""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 2)])
def test_ring_graph_kv_parity(world, rank):
    pytest.importorskip("torch_npu")
    from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool

    from vllm_ascend.compilation.sfa_retrieval_overlap import RetrievalEdge, SharedPrefetchGroup
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        ResidentDcpLayout,
        allocate_sorted_resident_state,
        allocate_sorted_resident_workspace,
        prepare_ring_resident_cache_,
    )

    sys.path.insert(0, str(ROOT / "tools"))
    from sfa_retrieval_overlap_benchmark import Workload

    from .test_sfa_retrieval_overlap import _row_signature, _tag_registered_rows

    lanes, mtp, k, block, history = 2, 2, 2048, 128, 8192
    width, cap = mtp * k, 2 * mtp * k
    w = Workload(
        Path(os.getenv("LMCACHE_ASCEND_SOURCE_DIR", str(ROOT.parent / "LMCache-Ascend"))),
        requests=lanes,
        query_rows=mtp,
        width=width,
        history=history,
        circular_scratch=True,
    )
    try:
        _tag_registered_rows(w)
        d = w.device
        state = allocate_sorted_resident_state(lanes, lanes, mtp, device=d, ring=True)
        workspace = allocate_sorted_resident_workspace(lanes, mtp, device=d, ring=True)
        raw = torch.full((lanes * mtp, 1, k), -1, dtype=torch.int32, device=d)
        top = torch.empty_like(raw)
        rows = torch.arange(lanes, dtype=torch.int32, device=d).repeat_interleave(mtp)
        boundaries = torch.full_like(rows, history)
        table = torch.arange(1, 1 + lanes * cap // block, dtype=torch.int32, device=d).reshape(lanes, -1)
        states = torch.arange(lanes, dtype=torch.int32, device=d)
        generations = torch.ones(lanes, dtype=torch.int64, device=d)
        counts = torch.zeros((lanes * mtp, 16), dtype=torch.int32, device=d)
        layout = ResidentDcpLayout(world, rank, torch.full_like(states, cap), counts) if world > 1 else None
        edges = tuple(RetrievalEdge(w.stream, w.transfers[i], w.caches[i]) for i in range(1, 4))
        group = SharedPrefetchGroup(edges, width, dma_pool=HostDmaPool(2), ring_dma=True, diagnostics=True)
        for i, transfer in enumerate(w.transfers):
            transfer.bind_batch(w.sources, i)

        def enqueue():
            top.copy_(raw)
            _, ids, n, slots = prepare_ring_resident_cache_(
                top,
                boundaries,
                rows,
                table,
                states,
                generations,
                state,
                workspace,
                block_size=block,
                dcp=layout,
                on_misses_ready=group.launch_from_plan,
            )
            w.transfers[0].load(ids, n, slots, max_aiv_cores=20)
            for edge in edges:
                edge.join()

        graph = w._capture(enqueue)
        cursor = [0] * lanes
        tags = [[-1] * cap for _ in range(lanes)]
        wraps = 0
        for step, start in enumerate((0, 0, 2900, 6000, 700, 1300, 5900, 5900, 2400, 5300)):
            if step == 8:
                generations[0].add_(1)  # Reuse one scheduler row for a fresh request.
                cursor[0], tags[0] = 0, [-1] * cap
            input_rows = torch.stack(
                [
                    (torch.arange(k, dtype=torch.int32) + start + lane * 79 + q * 1024) % history
                    for lane in range(lanes)
                    for q in range(mtp)
                ]
            )
            raw.copy_(input_rows.unsqueeze(1))
            graph.replay()
            torch.npu.synchronize()
            header = workspace.miss_counts.cpu()
            remapped = top.cpu().view(lanes, mtp, k)
            expected_ranges = 0
            for lane in range(lanes):
                prior = cursor[lane]
                eligible_slots = ((prior + width + j) % cap for j in range(width))
                good = {tags[lane][s]: s for s in eligible_slots if tags[lane][s] >= 0}
                misses = 0
                for q in range(mtp):
                    source = input_rows[lane * mtp + q].long()
                    source = source[source // block % world == rank]
                    slots = []
                    for token in source.tolist():
                        if token not in good:
                            slot = (prior + misses) % cap
                            good[token], tags[lane][slot] = slot, token
                            misses += 1
                        slots.append(good[token])
                    assert remapped[lane, q, : len(slots)].tolist() == slots
                    assert remapped[lane, q, len(slots) :].eq(-1).all()
                    if layout is not None:
                        assert int(counts[lane * mtp + q, 0]) == len(slots)
                    physical = torch.tensor(slots, device=d) + block + lane * cap
                    for layer, planes in enumerate(w.caches):
                        for plane, cache in enumerate(planes):
                            actual = cache.view(-1, cache.shape[-1])[physical, -3:].cpu()
                            expected = _row_signature(w, source, lane, layer, plane)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                assert header[lane, :4].tolist() == [misses, prior, 1 + lane * cap // block, block]
                wraps += prior + misses > cap
                expected_ranges += 2 * (1 + (prior + misses > cap)) if misses else 0
                cursor[lane] = (prior + misses) % cap
            assert group.host_dma.job.dma_ranges() == [expected_ranges] * 3
            if step == 1:
                assert expected_ranges == 0
        if world == 1:
            assert wraps > 0
    finally:
        w.close()
