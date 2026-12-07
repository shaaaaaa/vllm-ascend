# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import sys
from threading import current_thread
from types import SimpleNamespace

import pytest
import torch

from tools.summarize_sfa_misses import main, read_rank
from vllm_ascend.compilation.sfa_miss_trace import CapturedMissCounts, SFAMissWriter


def transfer(k=1024, pe=128):
    return SimpleNamespace(k_bytes=k, pe_bytes=pe)


def test_capture_uses_live_payloads_and_freezes_reused_builder_scratch():
    sources = [transfer(), transfer(), transfer(), transfer(64, 32)]
    header = torch.zeros(3, 16, dtype=torch.int32)
    fallback = torch.tensor([2, 1, 99], dtype=torch.int32)
    capture = CapturedMissCounts(3)
    capture.observe(0, header[:, 0], sources[0], header, "sfa_copy", miss_id_d2h_bytes=3 * 4096 * 4)
    capture.observe(1, header[:, 0], sources[1], header, "ring_dma")
    capture.observe(2, fallback, sources[2], header, "dummy")
    fallback.fill_(5)
    capture.observe(3, fallback, sources[3], None, "sfa_copy")
    fallback.fill_(10)
    header[:, 0] = torch.tensor([0, 7, 88])
    header[:, 1:] = 12345
    capture.finish(sources)
    rec = capture.record(capture.table, ("a", "b"))
    assert rec["plan_misses_per_request"] == [[0, 7], [2, 1], [5, 5]]
    assert [layer["miss_topk"] for layer in rec["layers"]] == [7, 7, 3, 10]
    assert [layer["kv_bytes"] for layer in rec["layers"]] == [8064, 8064, 0, 960]
    assert [layer["padding_miss_topk"] for layer in rec["layers"]] == [88, 88, 99, 5]
    assert [layer["miss_id_d2h_bytes"] for layer in rec["layers"]] == [49152, 0, 0, 0]
    assert rec["total_miss_id_d2h_bytes"] == 49152
    assert rec["total_kv_bytes"] == 17088
    with pytest.raises(ValueError, match="Duplicate"):
        capture.observe(0, fallback, transfer(), None, "dummy")
    with pytest.raises(RuntimeError, match="every registered"):
        capture.finish([*sources, transfer()])


def test_writer_orders_snapshots_and_keeps_padded_lanes_out(tmp_path, monkeypatch, capsys):
    class Event:
        def record(self, stream):
            assert stream == "main"

        def synchronize(self):
            assert current_thread().name.startswith("sfa-miss")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event, set_device=lambda device: None), raising=False)
    writer = SFAMissWriter(tmp_path, "cpu", dp_rank=0, tp_rank=3, dcp_rank=3, dcp_size=4, prefetch_type=3)
    key = SimpleNamespace(token_capacity=4, request_capacity=2, query_profile="decode_bounded", max_query_len=2)
    capture = CapturedMissCounts(2)
    xfer = transfer()
    capture.observe(4, torch.zeros(2, dtype=torch.int32), xfer, None, "ring_dma")
    capture.finish([xfer])
    for generation in range(2):
        writer.prepare(capture.table)
        for step in range(5):
            value = 5 * generation + step
            capture.table[0] = torch.tensor([value, 91])
            writer.submit(capture, key, ("req",), "main", value + 100)
        writer.clear()
    records = [json.loads(line) for line in writer.path.read_text().splitlines()]
    assert [rec["forward"] for rec in records] == list(range(1, 11))
    assert [rec["total_kv_bytes"] for rec in records] == [i * 1152 for i in range(10)]
    assert all(rec["tp_rank"] == rec["dcp_rank"] == 3 for rec in records)
    assert [rec["submit_ns"] for rec in records] == list(range(100, 110))
    assert read_rank(tmp_path, 0, 3, None)[("decode_bounded", 2, 4, 1)] == [10, 45, 51840]
    read_rank(tmp_path, 0, 3, 2)
    assert "total_KV_bytes=1152" in capsys.readouterr().out


def test_console_percentage_sums_real_dcp_misses_once(caplog, tmp_path):
    import logging

    import numpy as np

    from vllm_ascend.compilation.sfa_miss_trace import selected_topk_per_layer

    # Two real queries see 1 and 4 valid positions. Each plan serves two layers.
    assert selected_topk_per_layer(np.array([0, 7]), 4) == 5
    assert selected_topk_per_layer(np.array([15, 20]), 4) == 8
    store = torch.distributed.FileStore(str(tmp_path / "miss.store"), 1)
    caplog.set_level(logging.INFO, logger="vllm.sfa_miss")
    for rank in (2, 0, 3, 1):
        writer = SFAMissWriter(None, "cpu", dp_rank=0, tp_rank=rank, dcp_rank=rank, dcp_size=4,
                               prefetch_type=3, selected_topk=lambda n: 5, counter_store=store)
        header = torch.tensor([[int(rank < 2)], [87]], dtype=torch.int32)
        capture = CapturedMissCounts(2)
        sources = [transfer(), transfer()]
        for layer in range(2):
            capture.observe(layer, header[:, 0], sources[layer], header, "ring_dma")
        capture.finish(sources)
        writer._write(capture, ("a",), capture.table, SimpleNamespace(synchronize=lambda: None),
                      dict(writer.config, forward=1, total_topk=10))
    assert not store.check(["1/miss"]) and not store.check(["1/ranks"])
    assert len([r for r in caplog.records if "[SFA_MISS]" in r.message]) == 1
    assert "miss_topk=4 total_topk=10 load_pct=40.000" in caplog.text


def test_native_miss_snapshot_preserves_reused_counts_and_resident_layer():
    capture = CapturedMissCounts(2)
    planes = [torch.empty(1, 1, 512, dtype=torch.bfloat16), torch.empty(1, 1, 64, dtype=torch.bfloat16)]
    counts = torch.tensor([4, 7], dtype=torch.int32)
    capture.observe_native("A", counts, planes, False)
    counts.zero_()
    capture.observe_native("B", counts, planes, False)
    capture.observe_native("C", None, planes, False)
    capture.finish(())
    report = capture.record(capture.table, ("r0", "r1"))
    assert [r["miss_topk"] for r in report["layers"]] == [11, 0, 0]
    assert report["total_kv_bytes"] == 11 * 1152


def test_cli_weights_bytes_by_first_run_shape_mix(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "dcp4.jsonl", tmp_path / "dcp1.jsonl"
    for path, shapes in ((first, [(4, 100), (4, 100), (8, 300)]), (second, [(4, 400), (8, 600), (8, 600)])):
        with path.open("w", encoding="utf-8") as output:
            for tokens, rows in shapes:
                output.write(
                    json.dumps(
                        dict(
                            query_profile="decode_bounded",
                            max_query_len=2,
                            token_capacity=tokens,
                            request_ids=["a"],
                            total_kv_bytes=rows * 1152,
                            layers=[{"miss_topk": rows}],
                        )
                    )
                    + "\n"
                )
    monkeypatch.setattr(sys, "argv", ["summarize_sfa_misses", str(first), str(second)])
    main()
    report = capsys.readouterr().out
    assert "matched 3/3 forwards" in report
    assert "bytes second/first=2.800x" in report
