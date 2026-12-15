# SPDX-License-Identifier: Apache-2.0
"""Compare a graph replay on borrowed pages with the dense BF16/C8 indexer."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("compact", [True, False])
@torch.inference_mode()
def test_indexer_reads_borrowed_pages_on_replay(quantized, compact):
    from vllm_ascend.utils import enable_custom_op

    torch.npu.set_device(0)
    assert enable_custom_op()
    gen = torch.Generator().manual_seed(19)
    key_dtype = torch.int8 if quantized else torch.bfloat16
    logical = torch.arange(38)
    # The two child pages come from donor slices with different parent strides.
    template = torch.tensor([[(1, 5), (3, 10)], [(2, 7), (5, 14)]], dtype=torch.int64)
    key_page, scale_page = template[:, logical % 2, 0] + logical // 2 * template[:, logical % 2, 1]
    dense_key = torch.randint(-8, 9, (38, 128, 1, 128), generator=gen).to(key_dtype)
    dense_scale = (0.5 + torch.rand(38, 128, 1, 1, generator=gen)).half()
    native_key = torch.zeros(int(key_page.max()) + 1, 128, 1, 128, dtype=key_dtype)
    native_scale = torch.zeros(int(scale_page.max()) + 1, 128, 1, 1, dtype=torch.float16)
    native_key[key_page] = dense_key
    native_scale[scale_page] = dense_scale
    native_key, native_scale = native_key.npu(), native_scale.npu()
    if compact:
        page_map = template[: 1 + quantized].npu()
    else:
        page_map = torch.stack([key_page, scale_page] if quantized else [key_page]).to(device="npu", dtype=torch.int32)
    table = torch.full((2, 21), -1, dtype=torch.int32, device="npu")[:, :18]
    table.copy_(torch.arange(2, 38, dtype=torch.int32).view(2, 18))
    ends = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    lengths = torch.tensor([2247, 2213], dtype=torch.int32, device="npu")
    query = torch.randint(-8, 9, (2, 64, 128), generator=gen).to(key_dtype).npu()
    weights = torch.rand(2, 64, generator=gen).to(torch.float16 if quantized else key_dtype).npu()
    q_scales = torch.ones(2, 64, dtype=torch.float16, device="npu")
    owners = torch.tensor([0, 1, -1], dtype=torch.int32, device="npu")
    slot_cpu = [2 * 128 + 2246, 20 * 128 + 2212, 2 * 128]
    slots = torch.tensor(slot_cpu, dtype=torch.int64, device="npu")
    updates = torch.empty(3, 128, dtype=key_dtype, device="npu")
    scales = torch.empty(3, 1, dtype=torch.float16, device="npu")

    def select(k, s, pages):
        kwargs = dict(
            actual_seq_lengths_query=ends,
            actual_seq_lengths_key=lengths,
            block_table=pages,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=2048,
            sparse_mode=3,
        )
        if quantized:
            return torch.ops._C_ascend.npu_lightning_indexer_quant(
                query, k, weights, q_scales, s.squeeze(2), query_quant_mode=0, key_quant_mode=0, **kwargs
            )
        return torch.ops._C_ascend.npu_lightning_indexer(query, k, weights, **kwargs)

    def on_borrowed_pages():
        pages = torch.ops._C_ascend.npu_dsa_store_indexer_kv_(
            updates,
            scales if quantized else None,
            native_key,
            native_scale if quantized else None,
            slots,
            owners,
            table,
            lengths,
            page_map,
            logical.numel(),
        )
        return select(native_key, native_scale, pages), pages

    updates.zero_()
    scales.fill_(1)
    on_borrowed_pages()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result, pages = on_borrowed_pages()
    for step in range(2):
        values = torch.randint(-8, 9, (3, 128), generator=gen).to(key_dtype)
        sv = torch.tensor([[2.0 + step], [1.5 + step], [17.0]], dtype=torch.float16)
        current_lengths = [2247, 2213] if step == 0 else [2175, 2160]
        lengths.copy_(torch.tensor(current_lengths, dtype=torch.int32))
        slot_cpu[:2] = [base * 128 + length - 1 for base, length in zip((2, 20), current_lengths)]
        slots.copy_(torch.tensor(slot_cpu))
        updates.copy_(values)
        scales.copy_(sv)
        dense_key.view(-1, 128)[slot_cpu[:2]] = values[:2]
        dense_scale.view(-1, 1)[slot_cpu[:2]] = sv[:2]
        pages.fill_(-99)
        graph.replay()
        expected = select(dense_key.npu(), dense_scale.npu(), table.contiguous())
        assert torch.equal(result.cpu(), expected.cpu())
        expected_pages = [key_page[2:].view(2, 18)]
        if quantized:
            expected_pages.append(scale_page[2:].view(2, 18))
            assert torch.equal(native_scale.cpu()[scale_page], dense_scale)
        expected = torch.cat(expected_pages).int()
        if step:
            expected[:, -1] = -99
        assert torch.equal(pages.cpu(), expected)
        assert torch.equal(native_key.cpu()[key_page], dense_key)


def _wide_batch(quantized, batch=17):
    """16 Q2 requests and one attention-only padding lane, under a 1M-token graph."""
    from vllm_ascend.utils import enable_custom_op

    torch.npu.set_device(0)
    assert enable_custom_op()
    width, cols, tokens, block, pages = 25, 8200, 32, 128, 100
    planes = 2 if quantized else 1
    key_dtype = torch.int8 if quantized else torch.bfloat16
    child = torch.arange(width)
    # K and scale use different units. Children can have different strides.
    template = torch.stack(
        [
            torch.stack([child * 8, 1 + child % 2], dim=1),
            torch.stack([child * 9 + 1, 1 + (child + 1) % 2], dim=1),
        ]
    )[:planes].contiguous()
    blocks = torch.arange(pages)
    dense = template[:, blocks % width, 0] + (blocks // width) * template[:, blocks % width, 1]
    table = torch.arange(batch * (cols + 3), dtype=torch.int32).reshape(batch, -1) % pages
    table[:, 1] = -7
    table[:, 2] = pages
    table[:, 3] = -1
    dev_table = table.npu()[:, :cols]
    lengths = torch.zeros(batch, device="npu", dtype=torch.int32)
    slots = torch.arange(tokens, dtype=torch.int32) + 25 * block
    slots[-1] = -1
    slots[-2] = pages * block
    updates = torch.randint(1, 9, (tokens, 128), dtype=torch.int32).to(key_dtype)
    scales = torch.arange(1, tokens + 1, dtype=torch.float16)
    native = torch.zeros(int(dense[0].max()) + 1, block, 1, 128, dtype=key_dtype, device="npu")
    scale_cache = None
    if quantized:
        scale_cache = torch.zeros(int(dense[1].max()) + 1, block, 1, 1, dtype=torch.float16, device="npu")
    args = (
        updates.npu(),
        scales.npu() if quantized else None,
        native,
        scale_cache,
        slots.npu(),
        None,
        dev_table,
        lengths,
        template.npu(),
        pages,
    )
    ref = dense[:, table[:, :cols].clamp(0, pages - 1).long()].int()
    ref[:, :, 1:4] = torch.tensor([-7, -1, -1])
    return args, ref, int(dense[0, 25]), int(dense[-1, 25])


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("batch", [1, 17, 45])
@torch.inference_mode()
def test_indexer_replay_live_pages(quantized, batch):
    args, expected, key_page, scale_page = _wide_batch(quantized, batch)
    keys, scales, cache, scale_cache, _, _, _, lengths, _, _ = args
    op = torch.ops._C_ascend.npu_dsa_store_indexer_kv_
    op(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        physical = op(*args)
    cols = expected.size(-1)
    for step in range(4):
        sizes = [0, 1, 127, 128, 129, 2049, 65536, 122880, 131073, 1048576]
        lens = torch.tensor([sizes[(i + step) % len(sizes)] for i in range(batch)], dtype=torch.int32)
        lens[0] = [1048576, 0, 129, 130944][step]
        lengths.copy_(lens)
        physical.fill_(-99)
        graph.replay()
        used = (lens + 127) // 128
        wanted = expected.masked_fill(torch.arange(cols)[None, :] >= used[:, None], -99)
        assert torch.equal(physical.cpu().view_as(wanted), wanted)
    assert torch.equal(cache[key_page, :30, 0].cpu(), keys[:30].cpu())
    assert torch.count_nonzero(cache.cpu()) == 30 * 128
    if quantized:
        assert torch.equal(scale_cache[scale_page, :30, 0, 0].cpu(), scales[:30].cpu())
        assert torch.count_nonzero(scale_cache.cpu()) == 30


@pytest.mark.parametrize("quantized", [False, True])
@torch.inference_mode()
def test_resident_indexer_latency(quantized):
    """Compare real lengths against the full-width work on the very same graph."""
    from statistics import median

    args, _, _, _ = _wide_batch(quantized)
    lengths = args[7]
    op = torch.ops._C_ascend.npu_dsa_store_indexer_kv_
    lengths.fill_(65536)
    lengths[-1].zero_()
    op(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    calls = 32
    with torch.npu.graph(graph):
        for _ in range(calls):
            pages = op(*args)
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    timings = {tokens: [] for tokens in (16384, 65536, 122880, 1048576)}
    for i in range(11):
        for size in reversed(timings) if i % 2 else timings:
            lengths[:-1].fill_(size)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if i:
                timings[size].append(start.elapsed_time(end) * 1000 / calls)
    assert pages.shape == (17 * (1 + quantized), 8200)
    for tokens, values in timings.items():
        duration = median(values)
        print(
            f"[INDEXER] {'C8' if quantized else 'BF16'} requests=16 tokens={tokens} "
            f"logical_pages={16 * ((tokens + 127) // 128)} calls/replay={calls} "
            f"median_us/layer={duration:.2f} full_length_minus_current_us={median(timings[1048576]) - duration:+.2f}"
        )
        assert duration > 0
