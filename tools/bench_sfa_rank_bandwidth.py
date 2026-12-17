#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare type-3 KV delivery across local NPUs with identical rank-local miss IDs.

One process per device. The captured graph downloads the misses and wakes the real
LMCache-Ascend pack team. Its independent stream writes K and PE into A/B/C rings.
Run on the D node: python tools/bench_sfa_rank_bandwidth.py --devices 0 1 2 3
"""

import argparse
import json
import multiprocessing as mp
import os
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import numpy as np

LAYERS = "ABC"
WIDTH, CAPACITY, PAGE, CHUNK = 4096, 8192, 128, 1024
K_BYTES, PE_BYTES = 1024, 128


def inputs(lanes, history, misses, trial):
    # Rank and test mode deliberately do not enter the seed.
    rng = np.random.default_rng([719, trial, misses])
    ids = np.full((lanes, WIDTH), -1, dtype=np.int32)
    header = np.zeros((lanes, 16), dtype=np.int32)
    for lane in range(lanes):
        ids[lane, :misses] = np.sort(rng.choice(history, misses, replace=False))
    header[:, 0] = misses
    header[:, 1] = rng.integers(CAPACITY, size=lanes)
    header[:, 2] = 1 + np.arange(lanes) * (CAPACITY // PAGE)
    header[:, 3] = PAGE
    header[:, 5] = CAPACITY
    return ids, header


def source_tables(lanes, history, *, buffer=None, layers=3):
    chunks = (history + CHUNK - 1) // CHUNK
    k_words, pe_words = K_BYTES // 4, PE_BYTES // 4
    # Independent per-layer KV. Spread each request's logical chunks across the
    # allocation, as with a populated host block pool. First-touch on this rank.
    memory = np.ndarray((chunks, lanes, layers, CHUNK * (k_words + pe_words)), dtype=np.int32, buffer=buffer)
    desc = np.empty((layers, lanes, 2 + 2 * chunks), dtype=np.int64)
    handles = np.empty((layers, lanes), dtype=np.int64)
    tokens = np.arange(chunks * CHUNK, dtype=np.int32).reshape(chunks, CHUNK, 1)
    rng = np.random.default_rng(214)
    for layer in range(layers):
        for lane in range(lanes):
            data = memory[:, lane, layer]
            placement = rng.permutation(chunks)
            k = data[:, : CHUNK * k_words].reshape(chunks, CHUNK, k_words)
            pe = data[:, CHUNK * k_words :].reshape(chunks, CHUNK, pe_words)
            tags = tokens[np.argsort(placement)] + 1 + (layer * lanes + lane) * history
            k[:] = tags
            pe[:] = -tags
            row = desc[layer, lane]
            row[:2] = history, CHUNK
            row[2::2] = k.ctypes.data + placement * k.strides[0]
            row[3::2] = pe.ctypes.data + placement * pe.strides[0]
            handles[layer, lane] = row.ctypes.data
    return memory, desc, handles


def sample(job, header, group_us, *, synchronize_device):
    raw = job.last_sample()
    ranges, calls = job.dma_ranges(), job.h2d_api_calls()
    count = int(header[:, 0].sum())
    if count:
        # The graph waits for KV on its own stream. The timestamps belong to
        # the native pack worker's separate DMA stream in the same context.
        synchronize_device()
        spans = job.h2d_time_us()
    else:
        spans = (0.0,) * len(LAYERS)
    payload = count * (K_BYTES + PE_BYTES)
    segments = 2 * int(np.count_nonzero(header[:, 0]) + np.count_nonzero(header[:, 0] + header[:, 1] > CAPACITY))
    if len(raw) != 17 or not all(len(x) == 3 for x in (spans, ranges, calls)):
        raise RuntimeError("unexpected HostDmaJob diagnostics layout")
    layers = []
    for i in range(3):
        pack, submit, rows, wire = raw[2 + 4 * i : 6 + 4 * i]
        if (rows, wire, ranges[i]) != (count, payload, segments):
            raise RuntimeError(f"{LAYERS[i]} expected {(count, payload, segments)}, observed {(rows, wire, ranges[i])}")
        if (count and calls[i] not in (1, segments, segments + 1)) or (not count and calls[i]):
            raise RuntimeError(f"{LAYERS[i]} invalid H2D call count {calls[i]} for {segments} ranges")
        layers.append(dict(pack=pack, submit=submit, dma=spans[i], threads=int(raw[14 + i]), calls=calls[i]))
    return dict(group=group_us, wake=raw[0], select=raw[1], rows=count, bytes=payload, ranges=segments, layers=layers)


class Ring:
    def __init__(self, torch, ops, device, args, threads):
        self.torch, self.device = torch, device
        self.lanes, self.history = args.requests, args.history
        self.sources = source_tables(self.lanes, self.history)
        handles = torch.from_numpy(self.sources[2])
        stage = torch.empty((3, 0), dtype=torch.uint8, device=device)
        ready = torch.zeros(1, dtype=torch.int64, device=device)
        self.arena = ops.HostDmaArena(self.lanes, WIDTH, 3, K_BYTES, PE_BYTES, stage, ready)
        team = ops.HostDmaPackTeam(threads, False) if threads > 1 else None
        self.job = ops.HostDmaJob(self.arena, self.lanes, WIDTH, 3, True, team)
        blocks = 1 + self.lanes * (CAPACITY // PAGE)
        self.planes = [
            [torch.zeros((blocks, PAGE, 1, width), dtype=torch.bfloat16, device=device) for _ in LAYERS]
            for width in (K_BYTES // 2, PE_BYTES // 2)
        ]
        self.job.set_destinations(*self.planes)
        self.pointers = []
        if hasattr(ops, "HostDmaSourceTable"):
            self.table = ops.HostDmaSourceTable(3, self.lanes)
            self.job.set_source_table(self.table, [0, 1, 2])
            self.table.publish(handles)
        else:
            self.device_handles = handles.to(device)
            self.pointers = [row.data_ptr() for row in self.device_handles]
        self.ids = torch.empty((self.lanes, WIDTH), dtype=torch.int32, device=device)
        self.header = torch.empty((self.lanes, 16), dtype=torch.int32, device=device)
        self.start, self.end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        self.set_inputs(*inputs(self.lanes, self.history, 1, 0))
        # Initialize the ACL callbacks, timings and batch-vs-scalar choice before capture.
        self.enqueue()
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.enqueue()
        self.graph.replay()
        torch.npu.synchronize()

    def enqueue(self):
        self.job.begin_ring(self.ids.data_ptr(), self.header.data_ptr(), self.pointers)
        for layer in range(3):
            self.job.wait_layer(layer)

    def set_inputs(self, ids, header):
        self.ids.copy_(self.torch.from_numpy(ids))
        self.header.copy_(self.torch.from_numpy(header))
        self.torch.npu.synchronize()

    def run(self, header):
        started = time.monotonic_ns()
        self.start.record()
        self.graph.replay()
        self.end.record()
        self.end.synchronize()
        ended = time.monotonic_ns()
        group_us = self.start.elapsed_time(self.end) * 1000
        data = sample(self.job, header, group_us, synchronize_device=self.torch.npu.synchronize)
        data.update(start=started, end=ended)
        return data

    def verify(self, ids, header):
        indexes, tags = [0], [0]  # Reserved block 0 remains untouched.
        for lane, (count, cursor, base, page, *_) in enumerate(header.tolist()):
            tail = min(count, CAPACITY - cursor)
            for col in sorted({0, count - 1, tail - 1, tail}):
                if 0 <= col < count:
                    indexes.append(base * page + (cursor + col) % CAPACITY)
                    tags.append(1 + int(ids[lane, col]) + lane * self.history)
        ix = self.torch.tensor(indexes, dtype=self.torch.int64, device=self.device)
        for sign, planes in zip((1, -1), self.planes):
            for layer, plane in enumerate(planes):
                words = plane.view(self.torch.int32).reshape(-1, plane.shape[-1] // 2)
                got = words.index_select(0, ix).cpu().numpy()
                want = np.array(tags, dtype=np.int32)
                want[1:] += layer * self.lanes * self.history
                if not np.all(got == (sign * want[:, None])):
                    raise RuntimeError(f"KV byte validation failed on {self.device} layer {LAYERS[layer]}, sign={sign}")


def bindings(rank, device, mode):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    physical = int(visible.split(",")[device]) if visible else device
    if mode != "inherit":
        try:
            from vllm_ascend.cpu_binding import CpuAlloc

            plan = CpuAlloc(rank, migrate_memory=False)
            plan.rank_id = plan.device_info.running_npu_list.index(physical)
            plan.build_cpu_pools()
            plan.allocate()
            allowed = set(os.sched_getaffinity(0))
            if not set(plan.assign_main[physical]) <= allowed:
                raise ValueError("service CPU mask falls outside inherited affinity")
            plan.bind_threads()  # Own PID only. No host IRQ or page migration.
            if set(os.sched_getaffinity(0)) != set(plan.assign_main[physical]):
                raise RuntimeError("service CPU binding was not applied")
        except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError) as exc:
            if mode == "service":
                raise RuntimeError(f"rank {rank} service CPU binding failed: {exc}") from exc
            print(f"[AFFINITY] rank={rank} using current CPU mask (service binding: {exc})", flush=True)
    return physical, sorted(os.sched_getaffinity(0))


def turns(ranks, trial, mode):
    # Rotate both interleaved arms and the first solo rank.
    solo = [(i + trial) % ranks for i in range(ranks)]
    if mode == "solo":
        return solo
    if mode == "concurrent":
        return [None]
    return [None, *solo] if trial % 2 == 0 else [*solo, None]


def profiler(torch_npu, root, rank):
    prof = torch_npu.profiler
    folder = root / "raw" / f"rank{rank}"
    folder.mkdir(parents=True)
    return prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        experimental_config=prof._ExperimentalConfig(
            profiler_level=prof.ProfilerLevel.Level1, export_type=prof.ExportType.Text
        ),
        on_trace_ready=prof.tensorboard_trace_handler(str(folder), worker_name=f"rank{rank}", analyse_flag=False),
    )


def run_trials(rank, args, ring, barrier):
    samples = []
    for misses in args.misses:
        if rank == 0:
            print(f"[BENCH] misses/request={misses}", flush=True)
        for trial in range(args.repeats + 1):
            ids, head = inputs(args.requests, args.history, misses, trial)
            ring.set_inputs(ids, head)
            for which in turns(len(args.devices), trial, args.mode):
                barrier.wait()
                if which is None or which == rank:
                    data = ring.run(head)
                    if trial:
                        data.update(mode="together" if which is None else "solo", misses=misses, trial=trial)
                        samples.append(data)
                barrier.wait()
            if trial in (0, args.repeats):
                ring.verify(ids, head)
    return samples


def worker(rank, args, root, barrier):
    import torch
    import torch_npu
    from lmcache_ascend import c_ops

    torch.set_num_threads(1)
    device = args.devices[rank]
    torch.npu.set_device(device)
    torch.empty(1, device=f"npu:{device}").zero_()
    torch.npu.synchronize()
    barrier.wait()
    physical, cpus = bindings(rank, device, args.affinity)
    threads = min(args.threads, len(cpus))
    ring = Ring(torch, c_ops, f"npu:{device}", args, threads)
    print(f"[RANK] {rank} device={device} physical={physical} pack_threads={threads} cpus={cpus}", flush=True)
    samples = run_trials(rank, args, ring, barrier)
    result = dict(rank=rank, stream=ring.arena.stream_id(), samples=samples, profile_cases=[])
    (root / f"rank{rank}.json").write_text(json.dumps(result))
    barrier.wait()
    if args.profile:
        if rank == 0:
            report(read_results(root, len(args.devices)))
        barrier.wait()
    if args.profile and any(args.misses):
        with profiler(torch_npu, root, rank):
            for misses in filter(None, args.misses):
                for trial in range(2):
                    ids, head = inputs(args.requests, args.history, misses, trial)
                    ring.set_inputs(ids, head)
                    for which in turns(len(args.devices), trial, args.mode):
                        barrier.wait()
                        if which is None or which == rank:
                            ring.graph.replay()
                            torch.npu.current_stream().synchronize()
                            layers = sample(ring.job, head, 0, synchronize_device=torch.npu.synchronize)["layers"]
                            result["profile_cases"].append(
                                [misses, "together" if which is None else "solo", trial, layers]
                            )
                        barrier.wait()
        (root / f"rank{rank}.json").write_text(json.dumps(result))


def pct(values, p):
    return float(np.percentile(values, p))


def read_results(root, ranks):
    return [json.loads((root / f"rank{rank}.json").read_text()) for rank in range(ranks)]


def report(results):
    groups = defaultdict(list)
    for result in results:
        for record in result["samples"]:
            groups[record["misses"], record["mode"], result["rank"]].append(record)
    print(
        "[BANDWIDTH] Times in us. Pack includes range construction. GB/s = payload / device H2D event span. "
        "ABC is measured from graph start until all three layers are ready."
    )
    print(
        "miss/req mode rank rows/layer MiB/layer pack50/95 submit95 H2D50/95/max GB/s "
        "H2D95_A/B/C >=3ms/layers ABC50/95 wake95/select95 ranges/calls/threads(p50)"
    )
    tails = {}
    for (misses, mode, rank), records in sorted(groups.items()):
        layers = [x for r in records for x in r["layers"]]
        pack, submit, dma = ([x[k] for x in layers] for k in ("pack", "submit", "dma"))
        total = sum(dma)
        bw = f"{3 * sum(r['bytes'] for r in records) / (1000 * total):.2f}" if total else "-"
        per_layer = "/".join(f"{pct([r['layers'][i]['dma'] for r in records], 95):.0f}" for i in range(3))
        g = [r["group"] for r in records]
        print(
            f"{misses:4} {mode:8} r{rank} {records[0]['rows']:6} {records[0]['bytes'] / 2**20:6.2f} "
            f"{median(pack):.1f}/{pct(pack, 95):.1f} {pct(submit, 95):.1f} "
            f"{median(dma):.1f}/{pct(dma, 95):.1f}/{max(dma):.1f} {bw:>5} {per_layer} "
            f"{sum(x >= 3000 for x in dma)}/{len(dma)} {median(g):.1f}/{pct(g, 95):.1f} "
            f"{pct([r['wake'] for r in records], 95):.1f}/{pct([r['select'] for r in records], 95):.1f} "
            f"{median(r['ranges'] for r in records):g}/{median(x['calls'] for x in layers):g}/"
            f"{median(x['threads'] for x in layers):g}"
        )
        for r in records:
            for i, x in enumerate(r["layers"]):
                if x["dma"] >= 3000 and x["dma"] > tails.get((rank, mode, misses), (0,))[0]:
                    tails[rank, mode, misses] = (x["dma"], r, i)
    for (rank, mode, _), (dma, r, i) in sorted(tails.items()):
        x = r["layers"][i]
        peer_us = next(s["layers"][i]["dma"] for s in groups[r["misses"], mode, 0] if s["trial"] == r["trial"])
        print(
            f"[TAIL] {mode} r{rank} worst H2D={dma:.1f} us layer={LAYERS[i]} trial={r['trial']} "
            f"miss/req={r['misses']} bytes={r['bytes']} pack={x['pack']:.1f} submit={x['submit']:.1f} "
            f"r0_same_input_H2D={peer_us:.1f}"
        )
    print("[PAIR] rank1 minus rank0, paired medians in us. Overlap counts intersecting host replay intervals.")
    for misses, mode in sorted({k[:2] for k in groups}):
        left, right = groups.get((misses, mode, 0)), groups.get((misses, mode, 1))
        if not left or not right:
            continue
        pairs = list(zip(left, right, strict=True))
        if any(a["trial"] != b["trial"] for a, b in pairs):
            raise RuntimeError("unpaired trials")
        by_layer = []
        for i, label in enumerate(LAYERS):
            deltas = [median(b["layers"][i][k] - a["layers"][i][k] for a, b in pairs) for k in ("pack", "dma")]
            by_layer.append(f"{label}(pack/H2D)={deltas[0]:+.1f}/{deltas[1]:+.1f}")
        cohort = sorted(k for k in groups if k[:2] == (misses, mode))
        batches = zip(*(groups[k] for k in cohort), strict=True)
        overlap = sum(max(r["start"] for r in batch) < min(r["end"] for r in batch) for batch in batches)
        print(
            f"{misses:4} {mode:8} {' '.join(by_layer)}  ABC={median(b['group'] - a['group'] for a, b in pairs):+.1f}"
            f"  all-rank-overlap={overlap}/{len(pairs)}"
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--devices", type=int, nargs="+", default=[0, 1, 2, 3], help="local visible NPU ordinals, in rank order"
    )
    p.add_argument("--misses", type=int, nargs="+", default=[0, 1, 32, 128, 410, 1024, 4096], help="misses per request")
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--history", type=int, default=24576)
    p.add_argument("--threads", type=int, default=int(os.environ.get("VLLM_ASCEND_SFA_HOST_PACK_THREADS", 16)))
    p.add_argument("--repeats", type=int, default=20, help="timed trials per size and arm, plus one discarded warmup")
    p.add_argument("--mode", choices=("both", "solo", "concurrent"), default="both")
    p.add_argument(
        "--affinity",
        choices=("auto", "service", "inherit"),
        default="auto",
        help="auto applies the service CPU plan when available and reports any fallback",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="also measure physical DMA busy time, holes and host-to-device queue on short MindStudio captures",
    )
    args = p.parse_args(argv)
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        p.error("device ordinals must be distinct nonnegative integers")
    if min(args.requests, args.history, args.threads, args.repeats) < 1 or args.requests * args.history * 3 >= 2**31:
        p.error("requests/history/threads/repeats must be positive and source tags must fit int32")
    if len(set(args.misses)) != len(args.misses) or min(args.misses) < 0 or max(args.misses) > min(args.history, WIDTH):
        p.error(f"miss counts must be distinct and between 0 and min(history, {WIDTH})")
    return args


def main():
    args = parse_args()
    import torch.multiprocessing as tmp

    ctx = mp.get_context("spawn")
    print(
        f"[CONFIG] requests={args.requests}, history={args.history}, miss-ID D2H={args.requests * WIDTH * 4} B/group, "
        f"K+PE={K_BYTES + PE_BYTES} B/row/layer; zero misses exercises the instrumented empty group",
        flush=True,
    )
    if args.profile:
        folder = Path(tempfile.mkdtemp(prefix="sfa-rank-bw-", dir=".")).resolve()
        print(f"[PROFILE] {folder}", flush=True)
        work = nullcontext(folder)
    else:
        work = tempfile.TemporaryDirectory(prefix="sfa-rank-bw-")
    with work as dirname:
        root = Path(dirname)
        tmp.spawn(worker, args=(args, root, ctx.Barrier(len(args.devices), timeout=300)), nprocs=len(args.devices))
        results = read_results(root, len(args.devices))
        if not args.profile:
            report(results)
        if args.profile and any(args.misses):
            from sfa_bandwidth_profile import report_engine

            report_engine(root, results)


if __name__ == "__main__":
    main()
