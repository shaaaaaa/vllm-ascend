# SPDX-License-Identifier: Apache-2.0
import ctypes
import json
import multiprocessing
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import bench_sfa_rank_bandwidth as bench  # noqa: E402
import sfa_bandwidth_profile as physical  # noqa: E402


def test_tagged_descriptors_wrap_and_both_kv_planes():
    lanes, history = 2, 2051
    ring = object.__new__(bench.Ring)
    ring.torch, ring.device, ring.lanes, ring.history = torch, "cpu", lanes, history
    memory, desc, handles = bench.source_tables(lanes, history)
    ids, header = bench.inputs(lanes, history, 5, 3)
    ids[:, :5] = [0, 4, 1023, 1024, 2050]  # Both chunk boundaries and a partial last chunk.
    header[:, 1] = [8190, 0]
    slots = bench.PAGE + lanes * bench.CAPACITY
    ring.planes = [
        [torch.zeros(slots, size // 2, dtype=torch.bfloat16) for _ in range(3)]
        for size in (bench.K_BYTES, bench.PE_BYTES)
    ]
    for layer in range(3):
        for lane in range(lanes):
            row = ctypes.cast(int(handles[layer, lane]), ctypes.POINTER(ctypes.c_int64))
            assert tuple(row[:2]) == (history, bench.CHUNK)
            for col, token in enumerate(ids[lane, :5].tolist()):
                chunk, offset = divmod(token, row[1])
                slot = header[lane, 2].item() * bench.PAGE + (header[lane, 1].item() + col) % bench.CAPACITY
                for index, size in enumerate((bench.K_BYTES, bench.PE_BYTES)):
                    src = row[2 + 2 * chunk + index] + offset * size
                    assert memory.ctypes.data <= src < memory.ctypes.data + memory.nbytes
                    ctypes.memmove(ring.planes[index][layer].data_ptr() + slot * size, src, size)
    assert desc.shape == (3, lanes, 8)
    ring.verify(ids, header)
    ring.planes[1][2][0].fill_(1)
    with pytest.raises(RuntimeError, match="byte validation"):
        ring.verify(ids, header)


def diagnostics(rank, head):
    count = int(head[:, 0].sum())
    nrange = int(2 * (np.count_nonzero(head[:, 0]) + np.count_nonzero(head[:, 1] + head[:, 0] > bench.CAPACITY)))
    wire = count * (bench.K_BYTES + bench.PE_BYTES)
    spans = [0 if not count else 2700 + 400 * rank + layer for layer in range(3)]
    job = SimpleNamespace(
        last_sample=lambda: [2, 3] + [11 + rank, 4, count, wire] * 3 + [4] * 3,
        h2d_time_us=lambda: spans,
        dma_ranges=lambda: [nrange] * 3,
        h2d_api_calls=lambda: [int(bool(count))] * 3,
    )
    return job


def cpu_worker(rank, args, root, barrier):
    class Fixture:
        def __init__(self, rank):
            self.rank, self.seen = rank, []

        def set_inputs(self, ids, head):
            self.seen.append([zlib.crc32(ids), zlib.crc32(head)])
            if head[0, 0]:
                assert all(np.all(np.diff(lane[:410]) > 0) for lane in ids)

        def verify(self, ids, head):
            assert self.seen[-1] == [zlib.crc32(ids), zlib.crc32(head)]

        def run(self, head):
            start = time.monotonic_ns()
            data = bench.sample(diagnostics(self.rank, head), head, 4050 + self.rank)
            return dict(data, start=start, end=time.monotonic_ns())

    ring = Fixture(rank)
    samples = bench.run_trials(rank, args, ring, barrier)
    (root / f"rank{rank}.json").write_text(json.dumps(dict(rank=rank, samples=samples, fingerprints=ring.seen)))


def test_run_both_arms_four_ranks_and_report_same_input_tails(capsys, tmp_path):
    args = bench.parse_args(["--requests", "2", "--misses", "0", "410", "--repeats", "2"])
    barrier = multiprocessing.get_context("spawn").Barrier(4, timeout=60)
    torch.multiprocessing.spawn(cpu_worker, args=(args, tmp_path, barrier), nprocs=4)
    results = [json.loads((tmp_path / f"rank{i}.json").read_text()) for i in range(4)]
    for result in results:
        assert result["fingerprints"] == results[0]["fingerprints"]
        assert len(result["samples"]) == 2 * 2 * 2
        assert {(s["mode"], s["trial"]) for s in result["samples"]} == {
            (mode, t) for mode in ("solo", "together") for t in (1, 2)
        }
    bench.report(results)
    out = capsys.readouterr().out
    assert "[TAIL] together r1 worst H2D=3102.0 us layer=C" in out and "r0_same_input_H2D=2702.0" in out
    assert "A(pack/H2D)=+1.0/+400.0" in out and "all-rank-overlap=0/2" in out
    job = diagnostics(1, bench.inputs(2, 410, 410, 0)[1])
    job.dma_ranges = lambda: [0] * 3
    with pytest.raises(RuntimeError, match="observed"):
        bench.sample(job, bench.inputs(2, 410, 410, 0)[1], 1)


def test_physical_dma_ignores_metadata_and_links_batch_queue(tmp_path, capsys):
    rows = [dict(ph="M", name="process_name", pid=6, args={"name": "Ascend Hardware"})]

    def add(name, pid, stream, ts, dur, **attrs):
        rows.append(dict(ph="X", name=name, pid=pid, tid=stream, ts=ts, dur=dur, args=attrs))

    for i in range(3):
        start = 100 * i
        add("aclrtMemcpyBatchAsync", 22, 77, start + 2, 2, connection_id=i + 20)
        add("Memcpy", 6, 91, start + 10, 3, connection_id=i + 20)
        add("MEMCPY_ASYNC", 6, 91, start + 15, 2, connection_id=i + 20)
        add("MEM_WRITE_VALUE", 6, 91, start + 18, 0.5)
        add("MEMCPY_ASYNC", 6, 88, start + 1, 1, Direction="D2H")
        add("MEM_WRITE_VALUE", 6, 88, start + 3, 0.5)
    path = tmp_path / "msprof_1.json"
    path.write_text(json.dumps(rows))
    values = physical.read_engine([path], 999, 3)  # Logical and physical stream IDs differ.
    assert values == [(5, 2, 6, 2)] * 3
    with pytest.raises(ValueError, match="published"):
        physical.read_engine([path], 91, 4)
    capture = tmp_path / "raw/rank0/test_ascend_pt/PROF_1/mindstudio_profiler_output"
    capture.mkdir(parents=True)
    (capture / path.name).write_bytes(path.read_bytes())
    layers = [dict(dma=3200.0, pack=80.0, submit=15.0)] * 3
    physical.report_engine(
        tmp_path,
        [dict(rank=0, stream=91, profile_cases=[[2, "solo", 0, layers]], samples=[dict(misses=2, bytes=4608)])],
    )
    assert "physical_active=5.0 between_copies=2.0 return_to_first=6.0 pack=80.0 submit=15.0" in capsys.readouterr().out
