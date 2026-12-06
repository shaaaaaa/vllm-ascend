import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache import (
    allocate_sorted_resident_state,
    allocate_sorted_resident_workspace,
    prepare_ring_resident_cache_,
    resident_shard_count,
    sorted_resident_workspace_prefix,
)


@pytest.mark.parametrize("publish", [False, True])
def test_ring_publishes_once_with_physical_slot_tags(monkeypatch, publish):
    from types import SimpleNamespace

    cpu = torch.device("cpu")
    state = allocate_sorted_resident_state(1, 1, 2, device=cpu, ring=True)
    work = allocate_sorted_resident_workspace(1, 2, device=cpu, ring=True)
    width, shards = 4096, 8
    assert state.tokens.shape == (2, 1, 2 * width)
    assert state.slots.shape == state.counts.shape == (2, 1, 1)
    assert work.shard_packed.shape == (1, 1, 1)
    assert work.shard_mapping.shape == (1, shards, width)
    calls = []

    def op(*args):
        assert args[6] is state.tokens
        expected = (work.shard_mapping, work.shard_counts, work.prior_slots)
        assert all(a is b for a, b in zip(args[-1], expected, strict=True))
        calls.append("misses")

    def ready(ids, counts, slots, *, ring_header):
        assert ids is work.miss_tokens and slots is work.target_slots
        assert ring_header is work.miss_counts and counts.data_ptr() == ring_header.data_ptr()
        calls.append("dma")

    monkeypatch.setattr(torch.ops._C_ascend, "npu_dsa_ring_plan_", SimpleNamespace(offset=op), raising=False)
    topk = torch.empty((2, 1, 2048), dtype=torch.int32)
    rows = torch.zeros(2, dtype=torch.int32)
    result = prepare_ring_resident_cache_(
        topk,
        rows,
        rows,
        rows.view(1, 2),
        rows[:1],
        rows[:1].long(),
        state,
        work,
        block_size=128,
        on_misses_ready=ready if publish else None,
    )
    assert result[0] is topk
    assert calls == (["misses", "dma"] if publish else ["misses"])


@pytest.mark.parametrize(
    "mtp,capacity,shard_count,shard_count_override",
    [
        (1, 2048, 4, None),
        (1, 2048, 1, 1),
        (1, 2048, 2, 2),
        (1, 2048, 4, 4),
        (2, 4096, 8, None),
        (2, 4096, 2, 2),
        (2, 4096, 4, 4),
        (2, 4096, 8, 8),
    ],
)
def test_sorted_resident_allocations_are_cacheline_partitioned(
    mtp, capacity, shard_count, shard_count_override
):
    requests = 3
    state = allocate_sorted_resident_state(
        requests,
        requests,
        mtp,
        device=torch.device("cpu"),
        shard_count=shard_count_override,
    )
    workspace = allocate_sorted_resident_workspace(
        requests,
        mtp,
        device=torch.device("cpu"),
        shard_count=shard_count_override,
    )

    assert state.tokens.shape == (
        2 * requests,
        shard_count,
        capacity,
    )
    assert state.slots.shape == state.tokens.shape
    assert state.counts.shape == (
        2 * requests,
        shard_count,
        16,
    )
    assert state.generations.shape == (2 * requests, 8)
    assert state.dummy_state_base == requests
    assert workspace.shard_packed.shape == (
        requests,
        shard_count,
        capacity,
    )
    assert workspace.shard_mapping.shape == workspace.shard_packed.shape
    assert workspace.shard_mapping.dtype == torch.int16
    assert workspace.prior_slots.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_tokens.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_tokens.dtype == torch.int32
    assert workspace.shard_miss_positions.shape == workspace.shard_packed.shape
    assert workspace.shard_miss_positions.dtype == torch.int16
    assert workspace.shard_evictable_slots.shape == workspace.shard_packed.shape
    assert workspace.shard_evictable_slots.dtype == torch.int16
    assert not hasattr(workspace, "assigned_slots")
    assert not hasattr(workspace, "overwritten_slots")
    assert workspace.shard_counts.shape == (requests, shard_count, 16)
    assert workspace.miss_counts.shape == (requests, 16)
    assert state.tokens.data_ptr() % 64 == 0
    assert state.slots.data_ptr() % 64 == 0
    assert state.counts.data_ptr() % 64 == 0
    assert workspace.shard_packed.data_ptr() % 64 == 0
    assert workspace.shard_mapping.data_ptr() % 64 == 0
    assert workspace.shard_counts.data_ptr() % 64 == 0
    assert state.tokens.stride(1) * state.tokens.element_size() % 64 == 0
    assert state.slots.stride(1) * state.slots.element_size() % 64 == 0
    assert workspace.shard_mapping.stride(1) * workspace.shard_mapping.element_size() % 64 == 0
    assert workspace.prior_slots.stride(1) * workspace.prior_slots.element_size() % 64 == 0
    assert workspace.shard_miss_tokens.stride(1) * workspace.shard_miss_tokens.element_size() % 64 == 0
    assert workspace.shard_miss_positions.stride(1) * workspace.shard_miss_positions.element_size() % 64 == 0
    assert workspace.shard_evictable_slots.stride(1) * workspace.shard_evictable_slots.element_size() % 64 == 0


@pytest.mark.parametrize(
    "mtp,shards_per_row,expected",
    [
        (1, 1, 1),
        (1, 2, 2),
        (1, 4, 4),
        (2, 1, 2),
        (2, 2, 4),
        (2, 4, 8),
    ],
)
def test_sorted_resident_resolves_shards_per_row(
    mtp, shards_per_row, expected
):
    assert resident_shard_count(mtp, shards_per_row) == expected


def test_sorted_resident_defaults_to_four_shards_per_row():
    assert resident_shard_count(1) == 4
    assert resident_shard_count(2) == 8


def test_sorted_resident_rejects_unsupported_mtp_and_state_size():
    with pytest.raises(ValueError, match="MTP=1 or MTP=2"):
        allocate_sorted_resident_workspace(1, 3, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="cover every active request"):
        allocate_sorted_resident_state(
            1,
            2,
            1,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="MTP=1 or MTP=2"):
        resident_shard_count(3)
    for shards_per_row in (0, 3, 8):
        with pytest.raises(ValueError, match="power of two from 1 to 4"):
            resident_shard_count(1, shards_per_row)
    with pytest.raises(ValueError, match="power of two from 1 to 8"):
        allocate_sorted_resident_workspace(
            1,
            2,
            device=torch.device("cpu"),
            shard_count=16,
        )


@pytest.mark.parametrize("mtp", [1, 2])
def test_sorted_resident_workspace_prefix_keeps_fixed_storage(mtp):
    workspace = allocate_sorted_resident_workspace(
        4,
        mtp,
        device=torch.device("cpu"),
    )
    active = sorted_resident_workspace_prefix(workspace, 2)

    assert active.shard_packed.shape[0] == 2
    assert active.miss_tokens.shape[0] == 2
    assert active.target_slots.shape[0] == 2
    assert active.shard_packed.data_ptr() == workspace.shard_packed.data_ptr()
    assert active.miss_tokens.data_ptr() == workspace.miss_tokens.data_ptr()
    assert active.target_slots.data_ptr() == workspace.target_slots.data_ptr()
    assert active.shard_packed.is_contiguous()
    assert active.prior_slots.data_ptr() % 64 == 0
    assert active.shard_miss_tokens.data_ptr() == workspace.shard_miss_tokens.data_ptr()
    assert active.shard_miss_positions.data_ptr() == workspace.shard_miss_positions.data_ptr()
    assert active.shard_evictable_slots.data_ptr() == workspace.shard_evictable_slots.data_ptr()

    with pytest.raises(ValueError, match="out of range"):
        sorted_resident_workspace_prefix(workspace, 0)
    with pytest.raises(ValueError, match="out of range"):
        sorted_resident_workspace_prefix(workspace, 5)
