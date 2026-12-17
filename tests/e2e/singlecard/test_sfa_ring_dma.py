# SPDX-License-Identifier: Apache-2.0
"""Replay the serving planner, indexer copy and three layer-local DMA joins."""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _plan(
    top, boundaries, rows, table, states, generations, state, workspace, *, block_size, dcp=None, on_misses_ready=None,
    membership=False, fixed_prompt=False,
):
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        prepare_resident_sharded_union_,
        prepare_sorted_resident_cache_fused_,
    )

    mtp = top.shape[0] // table.shape[0]
    prepare_resident_sharded_union_(top, boundaries, rows, states, generations, state, workspace,
                                    mtp=mtp, dcp=dcp, query_membership=membership, fixed_prompt=fixed_prompt)
    return top, *prepare_sorted_resident_cache_fused_(
        top,
        table,
        states,
        generations,
        state,
        workspace,
        block_size=block_size,
        dcp=dcp,
        on_misses_ready=on_misses_ready,
        query_membership=membership,
        fixed_prompt=fixed_prompt,
    )


def _shard_order(tokens, shards):
    return sorted(set(tokens), key=lambda token: (token % shards, token))


def _ring_oracle(tags, cursor, tokens, shards):
    """Independently redo lookup for each tier, keeping exactly one mapping per ID."""
    capacity = len(tags)
    tokens = set(tokens)
    for window in (1024, 2048, 4096):
        readable = {
            token: slot
            for slot, token in enumerate(tags)
            if token >= 0 and (slot - cursor) % capacity >= window
        }
        misses = _shard_order(tokens.difference(readable), shards)
        if len(misses) <= window:
            break
    # Retire the entire probed prefix, including the gap after a 2048 -> 4096 jump.
    for offset in range(window):
        tags[(cursor + offset) % capacity] = -1
    for offset, token in enumerate(misses):
        slot = (cursor + offset) % capacity
        tags[slot] = token
        readable[token] = slot
    return readable, misses


@pytest.mark.parametrize("planner", ["sorted", "membership", "fixed", "dcp"])
def test_resident_plan_meta_registration(planner):
    pytest.importorskip("torch_npu")
    from vllm_ascend import vllm_ascend_C  # noqa: F401

    op = getattr(torch.ops._C_ascend, f"npu_dsa_resident_{planner}_plan_").default
    tensors = {
        arg.name: torch.empty(0, device="meta", dtype=torch.int32)
        for arg in op._schema.arguments
        if arg.type.kind() == "TensorType"
    }
    miss_counts = torch.empty((1, 16), device="meta", dtype=torch.int32)
    args = dict(tensors, miss_counts=miss_counts, block_size=128, dummy_state_base=1)
    if planner == "dcp":
        args.update(fused_remap=True, dcp_size=4, dcp_rank=0)
    for options in ({}, {"phase": 1, "circular": True}, {"phase": 2, "circular": True, "ring_slots": 6144}):
        assert op(**args, **options)._cdata == miss_counts._cdata


def test_ring_plan_exact_wide_token_ids():
    pytest.importorskip("torch_npu")
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        allocate_sorted_resident_state,
        allocate_sorted_resident_workspace,
    )
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu:0")
    state = allocate_sorted_resident_state(1, 1, 2, device=device, ring=True)
    work = allocate_sorted_resident_workspace(1, 2, device=device, ring=True)
    tokens = [2**30, 2**30 + 8, 2**30 + 16, 2**30 - 8, 2**24, 2**24 + 1, 2**31 - 2]
    raw = torch.full((2, 1, 2048), -1, dtype=torch.int32)
    raw[0, 0, : len(tokens)] = torch.tensor(tokens)
    raw[1, 0, : len(tokens)] = torch.tensor(tokens[::-1])
    rows = torch.zeros(2, dtype=torch.int32, device=device)
    bounds = torch.full_like(rows, 2**31 - 1)
    table = torch.ones((1, 1), dtype=torch.int32, device=device)
    for expected_count in (len(tokens), 0):
        top, misses, counts, _ = _plan(
            raw.to(device), bounds, rows, table, rows[:1], rows[:1].long(), state, work, block_size=128
        )
        assert int(counts.cpu()[0]) == expected_count
        order = _shard_order(tokens, work.shard_packed.shape[1])
        if expected_count:
            assert misses[0, :expected_count].cpu().tolist() == order
        forward = [order.index(token) for token in tokens]
        assert top[:, 0, : len(tokens)].cpu().tolist() == [forward, forward[::-1]]


@pytest.mark.parametrize("world", [1, 4])
def test_fixed_prompt_hits_survive_ring_wrap_and_request_reuse(world, monkeypatch):
    pytest.importorskip("torch_npu")
    from vllm_ascend.distributed.kv_transfer.sparse_offload import resident_sorted_cache as resident
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", "6144")
    device = torch.device("npu:0")
    block, slots, frontier = 128, 6144, 32896
    fixed_pages = torch.tensor([91, 77], dtype=torch.int32)
    _, _, ranges = resident.fixed_prompt_layout(
        frontier, frontier, 2 * block, block, world, 0, fixed_pages.numpy(), slots
    )
    # All four token IDs belong to rank zero, including the suffix on global page 256.
    tokens = (1024, 2048, 16, 32784)
    raw = torch.full((2, 1, 2048), -1, dtype=torch.int32)
    raw[:, 0, :4] = torch.tensor(tokens)
    source = raw.to(device)
    top = source.clone()
    rows = torch.zeros(2, dtype=torch.int32, device=device)
    boundaries = torch.full_like(rows, frontier)
    generation = torch.full((1,), 17, dtype=torch.int64, device=device)
    table = torch.cat((torch.arange(1, 49, dtype=torch.int32), fixed_pages)).to(device).reshape(1, -1)
    state = resident.allocate_sorted_resident_state(1, 1, 2, device=device, ring=True)
    work = resident.allocate_sorted_resident_workspace(1, 2, device=device, ring=True)
    dcp = None
    if world > 1:
        dcp = resident.ResidentDcpLayout(world, 0, torch.full_like(rows[:1], slots + 2 * block),
                                         torch.zeros((2, 16), dtype=torch.int32, device=device))

    def step():
        _plan(top, boundaries, rows, table, rows[:1], generation, state, work, block_size=block,
              dcp=dcp, fixed_prompt=world == 1, on_misses_ready=lambda *args, **kwargs: None)

    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    state.counts.zero_()
    state.generations.fill_(-1)
    state.generations[0, 0] = 17
    state.generations[0, 7] = slots - 1
    resident.publish_fixed_prompt((state,), 0, 17, ranges)
    for count, prior in ((2, slots - 1), (0, 1)):
        top.copy_(source)
        graph.replay()
        assert work.miss_counts[0, :4].cpu().tolist() == [count, prior, 1, block]
        if count:
            assert set(work.miss_tokens[0, :count].cpu().tolist()) == set(tokens[:2])
        assert state.generations[0].cpu().tolist() == [17, 17, *ranges, 1]
        for remapped in top[:, 0, :4].cpu().tolist():
            assert set(remapped) == {slots - 1, 0, slots + 16, slots + block + 16}

    generation.add_(1)
    top.copy_(source)
    graph.replay()
    assert work.miss_counts[0, :2].cpu().tolist() == [4, 0]
    assert set(work.miss_tokens[0, :4].cpu().tolist()) == set(tokens)


@pytest.mark.parametrize("slots", [4096, 4113, 5120, 6144, 8192, 10003])
def test_variable_ring_scratch_capacity(slots, monkeypatch):
    pytest.importorskip("torch_npu")
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        allocate_sorted_resident_state,
        allocate_sorted_resident_workspace,
    )
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(slots))
    device = torch.device("npu:0")
    width, cutoff = 4096, 32768
    state = allocate_sorted_resident_state(1, 1, 2, device=device, ring=True)
    work = allocate_sorted_resident_workspace(1, 2, device=device, ring=True)
    assert state.tokens.shape[-1] == (slots - 1024 + 31) // 32 * 32
    rows = torch.zeros(2, dtype=torch.int32, device=device)
    bounds = torch.full_like(rows, cutoff)
    table = torch.arange(1, 1 + (slots + 127) // 128, dtype=torch.int32, device=device)[None, :]
    ids_by_slot = [-1] * slots
    p = 0
    for step in range(12):
        selected = [(j * 41 + step * 413) % 15000 for j in range(width - 2)] + [cutoff, 16000 + step]
        raw = torch.tensor(selected, dtype=torch.int32, device=device).reshape(2, 1, 2048)
        top, ids, counts, targets = _plan(raw, bounds, rows, table, rows[:1], rows[:1].long(), state, work,
                                    block_size=128, membership=True)
        old, expected = _ring_oracle(ids_by_slot, p, (t for t in selected if t < cutoff), work.shard_packed.shape[1])
        n = int(counts.cpu()[0])
        assert n == len(expected)
        assert ids[0, :n].cpu().tolist() == expected
        assert targets[0, :n].cpu().tolist() == [128 + (p+j) % slots for j in range(n)]
        remapped = []
        for q in (selected[:2048], selected[2048:]):
            history = sorted((t for t in q if t < cutoff), key=lambda t: (t % work.shard_packed.shape[1], t))
            remapped.extend(old[t] for t in history)
            remapped.extend(t for t in q if t >= cutoff)
        assert top.flatten().cpu().tolist() == remapped
        p = (p+n) % slots


def test_ring_three_tiers_in_one_replay(monkeypatch):
    """Mixed lanes include a second-tier overflow and an all-hit shard promoted at tier three."""
    pytest.importorskip("torch_npu")
    from vllm_ascend.distributed.kv_transfer.sparse_offload import resident_sorted_cache as resident
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    slots, width, block = 5120, 4096, 128
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(slots))
    # Hit positions relative to cursor. 4095 must be reloaded even if its
    # old slot would survive a 2050-row write followed by a 1024-row reservation.
    cases = [
        (0, [1024, 2048], 0),
        (1024, [1024, 2048], 1024),
        (1025, [1024, 2047, 2048, 4095], 1027),
        (2047, [1024, 2048], 2048),
        (2048, [1024, 4095, 4096], 2050),
        (2049, [2048, 4095, 4096], 2051),
        (4096, [], 4096),
    ]
    device = torch.device("npu:0")
    lanes = len(cases)
    state = resident.allocate_sorted_resident_state(lanes, lanes, 2, device=device, ring=True)
    work = resident.allocate_sorted_resident_workspace(lanes, 2, device=device, ring=True)
    shards = work.shard_packed.shape[1]
    states = torch.arange(lanes, dtype=torch.int32, device=device)
    generations = torch.ones_like(states, dtype=torch.int64)
    rows = states.repeat_interleave(2)
    bounds = torch.full_like(rows, 1 << 20)
    table = (1 + states * (slots // block)).reshape(lanes, 1)
    source = torch.arange(width, dtype=torch.int32, device=device).repeat(lanes, 1).view(-1, 1, 2048)
    top = torch.empty_like(source)

    def step():
        top.copy_(source)
        _plan(
            top, bounds, rows, table, states, generations, state, work, block_size=block,
            membership=True, on_misses_ready=lambda *args, **kwargs: None,
        )

    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    generations.add_(1)
    graph.replay()  # Flush old request generations and seed 4096 distinct rows per lane.
    seed = _shard_order(range(width), shards)
    inputs = torch.full((lanes, width), -1, dtype=torch.int32)
    references = []
    for lane, (cold, offsets, expected) in enumerate(cases):
        tags = seed + [-1] * (slots - width)
        selected = [8192 + i * shards for i in range(cold)] + [tags[(width + d) % slots] for d in offsets]
        inputs[lane, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
        mapping, misses = _ring_oracle(tags, width, selected, shards)
        assert len(misses) == expected
        references.append((tags, mapping, misses))
    source.copy_(inputs.view_as(source))
    graph.replay()
    header, ids, targets = work.miss_counts.cpu(), work.miss_tokens.cpu(), work.target_slots.cpu()
    remapped = top.cpu().view(lanes, 2, -1)
    state_ids, state_slots, counts = state.tokens.cpu(), state.slots.cpu(), state.counts.cpu()
    for lane, (tags, mapping, misses) in enumerate(references):
        n = len(misses)
        assert header[lane, :2].tolist() == [n, width]
        assert ids[lane, :n].tolist() == misses
        assert targets[lane, :n].tolist() == [block + lane * slots + (width + j) % slots for j in range(n)]
        for q, query in enumerate(inputs[lane].view(2, -1)):
            ordered = _shard_order((t for t in query.tolist() if t >= 0), shards)
            assert remapped[lane, q, : len(ordered)].tolist() == [mapping[t] for t in ordered]
        cursor = (width + n) % slots
        expected = sorted((t, s) for s, t in enumerate(tags) if t >= 0 and (s - cursor) % slots >= 1024)
        actual = []
        for shard, count in enumerate(counts[lane, :, 0].tolist()):
            actual.extend(
                zip(state_ids[lane, shard, :count].tolist(), state_slots[lane, shard, :count].tolist(), strict=True)
            )
        assert sorted(actual) == expected


def test_ring_merge_skips_expired_slots_across_shards(monkeypatch):
    pytest.importorskip("torch_npu")
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        allocate_sorted_resident_state,
        allocate_sorted_resident_workspace,
    )
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu:0")
    k, mtp, shards = 2048, 2, 2
    width = k * mtp
    capacity = width + 1024
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(capacity))
    cursor = capacity - 67
    state = allocate_sorted_resident_state(1, 1, mtp, device=device, shard_count=shards, ring=True)
    work = allocate_sorted_resident_workspace(1, mtp, device=device, shard_count=shards, ring=True)
    rows = torch.zeros(mtp, dtype=torch.int32, device=device)
    boundaries = torch.full_like(rows, 2 * capacity)
    table = torch.ones((1, 1), dtype=torch.int32, device=device)
    generation = torch.tensor([7], dtype=torch.int64, device=device)
    state.generations[0, 0] = 7
    state.generations[0, 7] = cursor

    # Physical neighbors alternate shards and are far apart in token-ID order.
    resident = {(i * 2053) % width: (cursor + 1024 + i) % capacity for i in range(width)}
    for shard in range(shards):
        ids = sorted(t for t in resident if t % shards == shard)
        state.tokens[0, shard, : len(ids)] = torch.tensor(ids, device=device, dtype=torch.int32)
        state.slots[0, shard, : len(ids)] = torch.tensor([resident[t] for t in ids], device=device, dtype=torch.int16)
        state.counts[0, shard, 0] = len(ids)

    # The first update fits 2048 outputs/shard only after skipping the expired
    # slots. The second has an old-only shard and a shard with over 2048 outputs.
    cases = [
        ([0, 2053, *range(width, width + 128)], 128),
        ([0, width + 1, *range(width + 256, width + 272, 2)], 9),
        ([width + 1, 0], 0),
    ]
    for selected, expected_count in cases:
        raw = torch.full((mtp, 1, k), -1, dtype=torch.int32, device=device)
        raw[0, 0, : len(selected)] = torch.tensor(selected, dtype=torch.int32, device=device)
        raw[1, 0, 0] = selected[0]
        top, misses, counts, _ = _plan(raw, boundaries, rows, table, rows[:1], generation, state, work, block_size=128)
        new = _shard_order((t for t in selected if t not in resident), shards)
        assert int(counts.cpu()[0]) == len(new) == expected_count
        assert misses[0, : len(new)].cpu().tolist() == new
        resident.update({t: (cursor + i) % capacity for i, t in enumerate(new)})
        assert top[0, 0, : len(selected)].cpu().tolist() == [resident[t] for t in selected]
        assert int(top[1, 0, 0].cpu()) == resident[selected[0]]
        cursor = (cursor + len(new)) % capacity
        begin = (cursor + 1024) % capacity
        resident = {t: s for t, s in resident.items() if (s - begin) % capacity < width}
        for shard in range(shards):
            ids = sorted(t for t in resident if t % shards == shard)
            assert int(state.counts[0, shard, 0].cpu()) == len(ids)
            assert state.tokens[0, shard, : len(ids)].cpu().tolist() == ids
            assert state.slots[0, shard, : len(ids)].cpu().tolist() == [resident[t] for t in ids]


@pytest.mark.parametrize("world,rank", [(1, 0), (4, 2)])
def test_ring_graph_kv_parity(world, rank, monkeypatch):
    pytest.importorskip("torch_npu")
    from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool

    from vllm_ascend.compilation.sfa_retrieval_overlap import RetrievalEdge, SharedPrefetchGroup
    from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
        ResidentDcpLayout,
        allocate_sorted_resident_state,
        allocate_sorted_resident_workspace,
    )

    sys.path.insert(0, str(ROOT / "tools"))
    from sfa_retrieval_overlap_benchmark import Workload

    from .test_sfa_retrieval_overlap import _row_signature, _tag_registered_rows

    lanes, mtp, k, block, history = 2, 2, 2048, 128, 8192
    width, cap = mtp * k, 2 * mtp * k
    monkeypatch.setenv("VLLM_ASCEND_SFA_PREFETCH_TYPE", "3")
    monkeypatch.setenv("VLLM_ASCEND_SFA_SCRATCH_TOKENS", str(cap))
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
        pool = HostDmaPool(2, ring=True, dma_streams=4)
        group = SharedPrefetchGroup(edges, width, dma_pool=pool, ring_dma=True, diagnostics=True)
        assert len(set(group.host_dma.storage[2].stream_ids())) == 4
        for i, transfer in enumerate(w.transfers):
            transfer.bind_batch(w.sources, i)

        def enqueue():
            top.copy_(raw)
            _, ids, n, slots = _plan(
                top,
                boundaries,
                rows,
                table[:, :1],  # Each request supplies its first contiguous block, with the original row stride.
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
            metadata, state_slots, state_counts = state.tokens.cpu(), state.slots.cpu(), state.counts.cpu()
            device_misses = workspace.miss_tokens.cpu()
            device_targets = workspace.target_slots.cpu()
            shards = metadata.shape[1]
            expected_ranges = 0
            for lane in range(lanes):
                prior = cursor[lane]
                per_query = [
                    [t for t in input_rows[lane * mtp + q].tolist() if t // block % world == rank] for q in range(mtp)
                ]
                good, new = _ring_oracle(tags[lane], prior, (t for query in per_query for t in query), shards)
                misses = len(new)
                assert device_misses[lane, :misses].tolist() == new
                appended = [(prior + i) % cap for i in range(misses)]
                assert device_targets[lane, :misses].tolist() == [block + lane * cap + s for s in appended]
                for q, query in enumerate(per_query):
                    query = _shard_order(query, shards) if world > 1 else query
                    source = torch.tensor(query, dtype=torch.long)
                    slots = [good[token] for token in query]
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
                assert state.generations[lane, 7].item() == cursor[lane]
                readable = {(cursor[lane] + j) % cap for j in range(1024, cap)}
                for shard in range(shards):
                    expected = sorted(
                        (tags[lane][slot], slot)
                        for slot in readable
                        if tags[lane][slot] >= 0 and tags[lane][slot] % shards == shard
                    )
                    count = int(state_counts[lane, shard, 0])
                    actual = list(
                        zip(
                            metadata[lane, shard, :count].tolist(),
                            state_slots[lane, shard, :count].tolist(),
                            strict=True,
                        )
                    )
                    assert actual == expected
            assert group.host_dma.job.dma_ranges() == [expected_ranges] * 3
            id_bytes, worker_download_us = group.host_dma.job.miss_id_d2h()
            assert id_bytes == workspace.miss_tokens.numel() * workspace.miss_tokens.element_size()
            assert worker_download_us == 0
            if step == 1:
                assert expected_ranges == 0
        if world == 1:
            assert wraps > 0
    finally:
        w.close()
