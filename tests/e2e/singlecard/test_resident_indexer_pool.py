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
    from vllm_ascend.ops.triton.spec_decode.resident_indexer import write_resident_indexer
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
        page_map = template[:1 + quantized].npu()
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
        pages = write_resident_indexer(
            updates,
            scales if quantized else None,
            native_key,
            native_scale if quantized else None,
            slots,
            owners,
            table,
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
        slot_cpu[0] -= step
        slots.copy_(torch.tensor(slot_cpu))
        updates.copy_(values)
        scales.copy_(sv)
        dense_key.view(-1, 128)[slot_cpu[:2]] = values[:2]
        dense_scale.view(-1, 1)[slot_cpu[:2]] = sv[:2]
        graph.replay()
        expected = select(dense_key.npu(), dense_scale.npu(), table.contiguous())
        assert torch.equal(result.cpu(), expected.cpu())
        expected_pages = [key_page[2:].view(2, 18)]
        if quantized:
            expected_pages.append(scale_page[2:].view(2, 18))
            assert torch.equal(native_scale.cpu()[scale_page], dense_scale)
        assert torch.equal(pages.cpu(), torch.cat(expected_pages).int())
        assert torch.equal(native_key.cpu()[key_page], dense_key)
