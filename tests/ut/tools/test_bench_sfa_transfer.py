# SPDX-License-Identifier: Apache-2.0
"""CPU-side correctness checks for the transfer microbenchmark."""

import ctypes as C
import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    import bench_sfa_transfer

    return bench_sfa_transfer


@pytest.fixture
def ring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "e2e" / "singlecard"))
    import test_sfa_dma_streams

    return test_sfa_dma_streams


def test_sfa_and_host_read_same_registered_chunks(ring):
    lanes, chunks = 2, 3
    size = 3 * lanes * chunks * ring.CHUNK * (ring.K_BYTES + ring.PE_BYTES)
    buf = (C.c_ubyte * size)()
    memory, desc, handles = ring.source_tables(lanes, chunks * ring.CHUNK, buffer=buf)
    assert memory.ctypes.data == C.addressof(buf)
    mapped = (1 << 63) + 4096
    table = ring._device_tables(memory, desc, mapped)
    assert table.shape == (3, 2, lanes * chunks) and table.flags.c_contiguous
    for layer in range(3):
        for lane in range(lanes):
            row = C.cast(int(handles[layer, lane]), C.POINTER(C.c_int64))
            for chunk in range(chunks):
                for plane in range(2):
                    pointer = int(table.view(np.uint64)[layer, plane, lane * chunks + chunk])
                    assert pointer - mapped == row[2 + chunk * 2 + plane] - memory.ctypes.data


@pytest.mark.parametrize("case", ("uniform", "skew", "wrap"))
def test_sfa_slots_follow_intact_dma_runs(ring, case):
    ids, header = ring._inputs(case, 5)
    slots = ring._slot_map(header)
    assert slots.dtype == np.int64 and slots.shape == ids.shape
    assert np.all(slots[ids == -1] == -1)
    assert np.unique(slots[ids >= 0]).size == (ids >= 0).sum() == 1280
    for lane, (count, cursor, base, page, _, capacity, *_) in enumerate(header.tolist()):
        tail = min(count, capacity - cursor)
        first = base * page
        np.testing.assert_array_equal(slots[lane, :tail], first + cursor + np.arange(tail))
        np.testing.assert_array_equal(slots[lane, tail:count], first + np.arange(count - tail))


def test_dma_savings_are_paired_and_order_balanced(ring, capsys):
    for position in zip(*ring.ORDERS, strict=True):
        assert all(position.count(m) == 2 for m in ring.METHODS)
    ring._report("skew", 3, {"sfa_copy": [100, 200, 400], "dma1": [150, 210, 240], "dma4": [130, 170, 180]})
    line = capsys.readouterr().out
    assert "sfa_copy-dma1=-10.00 (1/3)" in line
    assert "sfa_copy-dma4=+30.00 (2/3)" in line
    assert "dma1-dma4=+40.00 (3/3)" in line


@pytest.mark.parametrize("layout", ("contiguous", "per_request", "gather", "scattered"))
@pytest.mark.parametrize("rows", (1, 3423, 65536))
def test_dma_matches_device_tables(bench, layout, rows):
    lanes, history = 16, 8192
    p = bench.make_plan(layout, rows, lanes, history, 47, 3)
    assert p.counts.sum() == rows
    assert len(np.unique(p.dst)) == len(np.unique(p.src)) == rows
    assert np.all(p.src < lanes * history) and np.all(p.dst < lanes * bench.WIDTH)
    assert np.all((p.ids >= 0).sum(axis=1) == p.counts)
    assert np.array_equal(p.slots[p.ids >= 0], p.dst)
    host, dest = 0x100000000, (0x200000000, 0x300000000)
    desc, handles = bench.source_table(p, host, history)
    assert np.all(desc[:, :2] == (history, bench.CHUNK))
    assert handles.tolist() == [[d.ctypes.data for d in desc]]
    lane, col = np.nonzero(p.ids >= 0)
    chunk, offset = divmod(p.ids[lane, col], bench.CHUNK)
    dst, src, size = p.ranges(host, dest, history)
    assert size.sum() == rows * bench.ROW
    if layout == "contiguous":
        assert len(size) == 2
    if layout == "per_request" and rows == 3423:
        assert len(size) == 32
    if layout == "scattered" and rows == 3423:
        assert len(size) > 6800
    for plane, width in enumerate(bench.PLANES):
        addr = desc[lane, 2 + 2 * chunk + plane] + offset * width
        start, stop = np.split(np.arange(len(size)), 2)[plane][[0, -1]]
        region = slice(start, stop + 1)
        assert np.all(size[region] % width == 0)
        lengths = size[region] // width
        indexes = np.repeat(np.arange(start, stop + 1), lengths.astype(int))
        byte = (np.arange(rows, dtype=np.uint64) - np.repeat(lengths.cumsum() - lengths, lengths.astype(int))) * width
        np.testing.assert_array_equal(src[indexes] + byte, addr)
        np.testing.assert_array_equal(dst[indexes] + byte, dest[plane] + p.dst * width)


@pytest.mark.parametrize("layout", ("contiguous", "per_request", "gather", "scattered"))
def test_rotate_sources_without_changing_slots(bench, layout):
    first, second = (bench.make_plan(layout, 3423, 16, 8192, 47, t) for t in (0, 1))
    assert np.array_equal(first.slots, second.slots)
    assert np.array_equal(first.counts, second.counts)
    assert not np.array_equal(first.src, second.src)


def test_batch_abi_and_buffer_lifetime(bench):
    rt = bench.Runtime.__new__(bench.Runtime)
    p = bench.make_plan("scattered", 85, 2, 1024, 7)
    host = 0x100000000
    targets = (0x200000000, 0x300000000)
    expected = p.ranges(host, targets, 1024)

    def submit(dst, cap, src, sizes, n, attr, first, attrs, failed, stream):
        assert n == expected.shape[1] and stream == 123 and attrs == 1
        assert C.cast(first, C.POINTER(C.c_size_t))[0] == 0
        assert C.sizeof(bench.BatchAttr) == 32
        loc = C.cast(attr, C.POINTER(bench.BatchAttr))[0]
        assert (loc.dst_id, loc.dst_type, loc.src_type) == (2, 1, 0)
        for ptr, vector in zip((dst, src, sizes, cap), (0, 1, 2, 2)):
            assert C.string_at(ptr, n * C.sizeof(C.c_size_t)) == expected[vector].tobytes()
        return 0

    rt.MemcpyBatchAsync = submit
    call = rt.dma(p.ranges(host, targets, 1024), "batch", 2, 123)
    gc.collect()
    assert call() == 0


@pytest.mark.skipif(sys.platform != "linux", reason="Linux native helper")
def test_real_submit_loop(bench, tmp_path):
    rt = bench.Runtime.__new__(bench.Runtime)
    rt.submit = bench.compile_submitter(tmp_path)
    rt.submit.argtypes = [bench.PTR] * 4 + [bench.SIZE, bench.INT, bench.PTR]
    callback = C.CFUNCTYPE(bench.INT, bench.PTR, bench.SIZE, bench.PTR, bench.SIZE, bench.INT, bench.PTR)

    @callback
    def memcopy(dst, capacity, src, size, kind, stream):
        if capacity != size or stream != 42 or kind != bench.H2D:
            return 1
        C.memmove(dst, src, size)
        return 0

    rt.MemcpyAsync = memcopy
    data = np.random.default_rng(123).integers(256, size=1024 * bench.ROW, dtype=np.uint8)
    for layout in bench.LAYOUTS:
        p = bench.make_plan(layout, 40, 1, 1024, 0)
        dest = [np.zeros((bench.WIDTH, w), np.uint8) for w in bench.PLANES]
        ranges = p.ranges(data.ctypes.data, [a.ctypes.data for a in dest], 1024)
        assert rt.dma(ranges, bench.H2D, 0, 42)() == 0
        for plane, src in zip(dest, np.split(data, [1024 * bench.PLANES[0]])):
            expected = np.zeros_like(plane)
            expected[p.dst] = src.reshape(1024, -1)[p.src]
            np.testing.assert_array_equal(plane, expected)


def test_task_identity_from_profiler(bench):
    def event(sid, ts, dur, task, name="MEMCPY_ASYNC"):
        return dict(ph="X", ts=ts, dur=dur, name=name, args={"Physic Stream Id": sid, "Task Type": task})

    events = [
        event(95, 0, 2, "AI_VECTOR_CORE", "sfa_copy_i32_s64_155"),
        event(95, 3, 4, "SDMA_SQE"),
        event(89, 5, 1, "SDMA_SQE"),
        event(92, 400, 8, "PCIE_DMA_SQE"),
        event(92, 410, 7, "PCIE_DMA_SQE"),
        event(88, 0, 2, "PCIE_DMA_SQE"),
        event(88, 4, 3, "AI_VECTOR_CORE", "sfa_dma_scatter_s64"),
    ]
    assert list(bench.device_tasks(events, {"95": "sfa_copy", "92": "H2D", "89": "D2D_local", "88": "type2"})) == [
        ("sfa_copy", "AI_VECTOR_CORE", 1, 2, 0),
        ("D2D_local", "SDMA_SQE", 1, 1, 0),
        ("H2D", "PCIE_DMA_SQE", 2, 15, 2),
        ("type2", "AI_VECTOR_CORE", 1, 3, 0),
    ]


def test_arguments_and_packet_bytes(bench):
    assert bench.packet_size(3423) == 13760 + 3423 * 1152
    assert bench.packet_size(16 * 4096) == 75759680
    for args in ((0, 16, 1024), (1025, 1, 1024), (4097, 1, 8192), (1, 0, 8192), (20, 1, 63)):
        with pytest.raises(ValueError):
            bench.make_plan("gather", *args, 0)


def packed_job(bench, rows=3423):
    packed = bench.Packed.__new__(bench.Packed)
    packed.args = SimpleNamespace(rows=rows)
    packed.job = Mock()
    packed.job.last_sample.return_value = [1, 2, 57, 5, rows, bench.packet_size(rows), 16]
    return packed


@pytest.mark.parametrize("api", ["single", "adaptive", "device", "host"])
def test_type2_source_table_abis(bench, monkeypatch, capsys, api):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(bench.os, "sched_getaffinity", lambda pid: range(4), raising=False)
    args = SimpleNamespace(rows=20, requests=2, history=2048, threads=4, cores=20)
    job = Mock()
    ops = SimpleNamespace(HostDmaArena=Mock(), HostDmaJob=Mock(return_value=job))
    if api == "host":
        ops.HostDmaSourceTable = Mock()
    if api == "adaptive":
        ops.HostDmaPackTeam = lambda n: (n, True)
    elif api != "single":
        ops.HostDmaPackTeam = lambda n, adaptive: (n, adaptive)
    packed = bench.Packed(torch, ops, args, "cpu")
    init = ops.HostDmaJob.call_args.args
    if api == "single":
        assert len(init) == 5
    else:
        assert init[-1] == (4, api == "adaptive")
    log = capsys.readouterr().out
    assert ("source_table=host" if api == "host" else "extra_D2H_bytes=16") in log
    for turn in range(2):
        plan = bench.make_plan("contiguous", args.rows, args.requests, args.history, 47, turn)
        ids, counts, slots = map(torch.from_numpy, (plan.ids, plan.counts, plan.slots))
        packed.bind(torch, plan, 0x100000000, ids, counts, slots, (None, None))
        packed()
        pointers = job.begin.call_args.args[-1]
        if api == "host":
            assert pointers == []
            handles = packed.table.publish.call_args.args[0]
        else:
            assert pointers == [packed.handles.data_ptr()]
            handles = packed.handles
        assert handles.tolist() == [[row.ctypes.data for row in packed.desc]]
        assert packed.desc[0, 2] == 0x100000000 + turn * args.rows * bench.PLANES[0]
    job.last_sample.return_value = [1, 2, 3, 4, args.rows, bench.packet_size(args.rows)]
    if api != "single":
        job.last_sample.return_value.append(3)
    job.h2d_time_us.return_value = [90]
    assert packed.breakdown(synchronize_device=Mock())[-1] == (1 if api == "single" else 3)


def test_type2_waits_for_dma_timestamps_outside_measurement(bench, capsys):
    packed = packed_job(bench)
    order = []

    def read_wire():
        assert order == ["submit", "consumer_done", "device_done"]
        return [250.0]

    packed.job.h2d_time_us.side_effect = read_wire
    rt = bench.Runtime.__new__(bench.Runtime)
    rt.start, rt.end = 1, 2
    rt.RecordEvent = Mock()
    rt.SynchronizeStream = lambda stream: order.append("consumer_done")
    rt.EventElapsedTime = lambda elapsed, start, end: setattr(elapsed._obj, "value", 0.5)
    sample = rt.time(lambda: order.append("submit"), 42)
    part = packed.breakdown(synchronize_device=lambda: order.append("device_done"))
    assert sample[0] == 500 and part[4] == 250
    bench.report_packed([part], packed.args.rows)
    out = capsys.readouterr().out
    assert "H2D_event_us=250.00 wire_GB/s=15.828 valid_H2D_events=1/1" in out


def test_type2_handles_unavailable_wire_times_without_fabricating_bandwidth(bench, capsys):
    packed = packed_job(bench)
    invalid = RuntimeError("SFA host DMA read H2D device events rc=107006")
    packed.job.h2d_time_us.side_effect = [invalid, [0], [250], [290], RuntimeError("DMA rc=123")]
    sync = Mock()
    parts = [packed.breakdown(synchronize_device=sync) for _ in range(4)]
    assert sync.call_count == 4
    bench.report_packed(parts[:2], packed.args.rows)
    out = capsys.readouterr().out
    assert "pack_us=57.00 H2D_submit_us=5.00" in out
    assert "H2D_event_us=N/A wire_GB/s=N/A valid_H2D_events=0/2" in out
    bench.report_packed(parts, packed.args.rows)
    assert "H2D_event_us=270.00 wire_GB/s=14.656 valid_H2D_events=2/4" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="DMA rc=123"):
        packed.breakdown(synchronize_device=sync)
    packed.args.rows += 1
    with pytest.raises(RuntimeError, match="wrong type2 packet"):
        packed.breakdown(synchronize_device=sync)
