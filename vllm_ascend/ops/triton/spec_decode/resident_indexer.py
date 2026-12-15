# SPDX-License-Identifier: Apache-2.0
"""Write current indexer KV and translate its paged-attention table in one launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _coordinates(logical, PAGE_COUNT: tl.constexpr, BUNDLE_WIDTH: tl.constexpr):
    valid = (logical >= 0) & (logical < PAGE_COUNT)
    block = tl.where(valid, logical, 0).to(tl.int32)
    if BUNDLE_WIDTH:
        parent = block // BUNDLE_WIDTH
        return valid, parent, block - parent * BUNDLE_WIDTH
    else:
        return valid, 0, block


@triton.jit
def _page(parent, child, page_map, PAGE_COUNT: tl.constexpr, BUNDLE_WIDTH: tl.constexpr, PLANE: tl.constexpr):
    if BUNDLE_WIDTH:
        entry = page_map + (PLANE * BUNDLE_WIDTH + child) * 2
        base = tl.load(entry).to(tl.int32)
        stride = tl.load(entry + 1).to(tl.int32)
        return base + parent * stride
    else:
        return tl.load(page_map + PLANE * PAGE_COUNT + child)


@triton.jit
def _store_indexer_kv(
    keys,
    scales,
    key_cache,
    scale_cache,
    mapping,
    requests,
    logical_table,
    physical_table,
    page_map,
    num_slots,
    table_size,
    TABLE_COLS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_BLOCKS: tl.constexpr,
    PAGE_COUNT: tl.constexpr,
    BUNDLE_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KEY_DIM: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    MASK_REQUESTS: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
):
    program = tl.program_id(0)
    # Triton merges same-name locals across this runtime branch. Table vectors
    # have 128 lanes, while the KV write path below has 8.
    if program < TABLE_BLOCKS:
        i = program * 128 + tl.arange(0, 128)
        table_idx = tl.where(i < table_size, i, 0)
        logical = tl.load(logical_table + table_idx // TABLE_COLS * TABLE_STRIDE + table_idx % TABLE_COLS)
        table_valid, table_parent, table_child = _coordinates(logical, PAGE_COUNT, BUNDLE_WIDTH)
        padding = tl.minimum(logical, -1)
        key_block = _page(table_parent, table_child, page_map, PAGE_COUNT, BUNDLE_WIDTH, 0)
        tl.store(physical_table + i, tl.where(table_valid, key_block, padding), i < table_size)
        if HAS_SCALE:
            scale_block = _page(table_parent, table_child, page_map, PAGE_COUNT, BUNDLE_WIDTH, 1)
            tl.store(physical_table + table_size + i, tl.where(table_valid, scale_block, padding), i < table_size)
    else:
        rows = (program - TABLE_BLOCKS) * 8 + tl.arange(0, 8)
        safe = tl.where(rows < num_slots, rows, 0)
        slot = tl.load(mapping + safe)
        live = (rows < num_slots) & (slot >= 0)
        if MASK_REQUESTS:
            live = live & (tl.load(requests + safe) >= 0)
        safe_slot = tl.where(live, slot, 0)
        block = safe_slot // BLOCK_SIZE
        token = safe_slot % BLOCK_SIZE
        valid, parent, child = _coordinates(block, PAGE_COUNT, BUNDLE_WIDTH)
        key_page = _page(parent, child, page_map, PAGE_COUNT, BUNDLE_WIDTH, 0).to(tl.int64)
        live = live & valid & (key_page >= 0)
        target = key_page * BLOCK_SIZE + token
        d = tl.arange(0, KEY_DIM)
        updates = tl.load(keys + safe[:, None] * KEY_STRIDE + d[None, :])
        tl.store(key_cache + target[:, None] * KEY_DIM + d[None, :], updates, live[:, None])
        if HAS_SCALE:
            scale_page = _page(parent, child, page_map, PAGE_COUNT, BUNDLE_WIDTH, 1).to(tl.int64)
            target_scale = scale_page * BLOCK_SIZE + token
            values = tl.load(scales + safe * SCALE_STRIDE)
            tl.store(scale_cache + target_scale, values, live)


def write_resident_indexer(keys, scales, cache, scale_cache, slots, requests, table, page_map, logical_pages=0):
    rows = slots.numel()
    batch, cols = table.shape
    if page_map.ndim == 3:
        planes, bundle_width, fields = page_map.shape
        if fields != 2 or not bundle_width or logical_pages <= 0 or logical_pages % bundle_width:
            raise ValueError("Invalid resident indexer bundle template or logical page count")
    else:
        planes, logical_pages = page_map.shape
        bundle_width = 0
    if keys.numel() != rows * 128 or cache.shape[2:] != (1, 128):
        raise ValueError("Resident indexer scatter requires one 128-element key per input row")
    if (planes == 2) != (scales is not None and scale_cache is not None):
        raise ValueError("Indexer scale metadata disagrees with resident storage")
    key_rows = keys.reshape(rows, 128)
    physical = torch.empty((planes * batch, cols), dtype=table.dtype, device=table.device)
    table_blocks = triton.cdiv(table.numel(), 128)
    grid = (table_blocks + triton.cdiv(rows, 8),)
    if grid[0] == 0:
        return physical
    _store_indexer_kv[grid](
        key_rows,
        scales if planes == 2 else keys,
        cache,
        scale_cache if planes == 2 else cache,
        slots,
        requests if requests is not None else slots,
        table,
        physical,
        page_map,
        rows,
        table.numel(),
        TABLE_COLS=max(cols, 1),
        TABLE_STRIDE=table.stride(0),
        TABLE_BLOCKS=table_blocks,
        PAGE_COUNT=logical_pages,
        BUNDLE_WIDTH=bundle_width,
        BLOCK_SIZE=cache.shape[1],
        KEY_DIM=128,
        HAS_SCALE=planes == 2,
        MASK_REQUESTS=requests is not None,
        KEY_STRIDE=key_rows.stride(0),
        SCALE_STRIDE=scales.stride(0) if planes == 2 else 1,
    )
    return physical
