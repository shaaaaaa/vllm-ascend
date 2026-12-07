# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.compilation.sfa_miss_trace import CapturedMissCounts, SFAMissWriter

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")


def test_two_real_replays_report_their_own_planner_counts(tmp_path):
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    writer = SFAMissWriter(tmp_path, device, dp_rank=0, tp_rank=0, dcp_rank=0, dcp_size=1, prefetch_type=3)
    graph = torch.npu.NPUGraph()
    key = SimpleNamespace(token_capacity=4, request_capacity=2, query_profile="decode_bounded", max_query_len=2)
    header = torch.zeros((2, 16), dtype=torch.int32, device=device)
    source = torch.zeros(2, dtype=torch.int32, device=device)
    scratch = torch.empty_like(source)
    transfers = [SimpleNamespace(k_bytes=1024, pe_bytes=128) for _ in range(4)]
    capture = CapturedMissCounts(2)
    stream = torch.npu.current_stream()
    torch.npu.synchronize()
    try:
        with torch.npu.graph(graph):
            header[:, 0].copy_(source)
            capture.observe(0, header[:, 0], transfers[0], header, "sfa_copy")
            capture.observe(1, header[:, 0], transfers[1], header, "ring_dma")
            scratch.copy_(source + 1)
            capture.observe(2, scratch, transfers[2], None, "sfa_copy")
            scratch.copy_(source + 2)
            capture.observe(3, scratch, transfers[3], None, "sfa_copy")
            capture.finish(transfers)
        writer.prepare(capture.table)
        for value in (3, 9):
            source.fill_(value)
            graph.replay()
            writer.submit(capture, key, ("one",), stream, value)
    finally:
        writer.clear()
    records = [json.loads(line) for line in writer.path.read_text().splitlines()]
    assert [[row["miss_topk"] for row in rec["layers"]] for rec in records] == [[3, 3, 4, 5], [9, 9, 10, 11]]
    assert [rec["total_kv_bytes"] for rec in records] == [15 * 1152, 39 * 1152]
