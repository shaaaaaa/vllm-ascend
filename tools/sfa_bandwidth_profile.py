# SPDX-License-Identifier: Apache-2.0
"""Physical H2D breakdown for the independent rank bandwidth benchmark."""

from collections import defaultdict, deque
from statistics import median

import compare_decode_host_dma as trace
from summarize_dcp_group_profile import native_timelines


def partition(tracks, acl_stream, count):
    # An external worker stream publishes exactly once after each nonempty layer.
    candidates = {}
    for key, tasks in tracks.items():
        packets, pending = [], []
        for task in sorted(set(tasks)):
            if task.op == "write":
                packets.append(pending)
                pending = []
            elif task.direction in ("", "H2D"):
                pending.append(task)
            else:
                break
        else:
            if not pending and len(packets) == count and all(packets):
                candidates[key] = packets
    preferred = [key for key in candidates if key[1] == acl_stream]
    keys = preferred or list(candidates)
    if len(keys) != 1:
        observed = {k: (sum(t.op == "write" for t in v), sum(t.op == "dma" for t in v)) for k, v in tracks.items()}
        raise ValueError(f"expected {count} published layers on one stream, candidates={keys}, (writes,DMA)={observed}")
    return keys[0], candidates[keys[0]]


def read_engine(paths, acl_stream, count):
    cpu, tracks, hardware = trace.HostDmaCpu(apis_only=True), defaultdict(list), set()

    def normalize(path):
        for ev in trace.events(path):
            args = ev.get("args") or {}
            name = ev.get("name", "")
            if "Task Type" not in args:
                cpu.observe(ev, name, args)
                if name.lower() == "memcpy":
                    ev = dict(ev, name="MEMCPY")
            elif args["Task Type"] == "Memcpy":
                ev = dict(ev, args={**args, "Task Type": "MEMCPY"})
            yield ev

    for path in paths:
        events = trace.device_events(path, trace.DMA | {"MEM_WRITE_VALUE"}, hardware, source=normalize(path))
        for pid, stream, kind, name, args, lo, hi in events:
            if hi < lo or name.lower().startswith(("aclrt", "rtmemcpy", "ascendcl@")):
                continue
            if pid not in hardware and "Physic Stream Id" not in args and "Task Type" not in args:
                continue
            op = "write" if kind == "MEM_WRITE_VALUE" else "dma"
            tracks[pid, stream].append(
                trace.Task(
                    lo,
                    hi,
                    stream,
                    -1,
                    trace.device_id(args.get("Task Id")),
                    op,
                    name,
                    direction=trace.copy_dir(name, args),
                    connection=trace.dma_connection(args),
                )
            )
    (pid, stream), packets = partition(tracks, acl_stream, count)
    cpu.kv_tasks.update(task for packet in packets for task in packet)
    for path in paths:
        deque(cpu.capture_flows(trace.events(path), pid, {stream}), maxlen=0)
    owners = {}
    cpu.link_ring(pid, owners)
    return [timings(packet, owners) for packet in packets]


def timings(packet, owners):
    first = packet[0]
    span = (max(t.end for t in packet) - first.start) / 1000
    active = trace.Intervals((t.start, t.end) for t in packet).prefix[-1] / 1000
    api = owners.get((first.stream, first.start, first.end, first.task))
    queue = max(0, first.start - api.end) / 1000 if api is not None else None
    return active, span - active, queue, len(packet)


def report_engine(root, results):
    print("[ENGINE] separate MindStudio capture. A/B/C active time shown individually; other medians pool layers (us).")
    print(
        "miss/req mode rank physical_H2D_active_A/B/C_us between_copies_us API_return_to_first_DMA_us "
        "linked/layers tasks/layer active_GB/s"
    )
    failed = []
    for result in results:
        rank, cases = result["rank"], result["profile_cases"]
        try:
            paths = native_timelines(root, rank, None)
            packets = read_engine(paths, result["stream"], 3 * len(cases))
        except (OSError, ValueError) as exc:
            failed.append(rank)
            print(f"[ENGINE] rank {rank} export or matching failed: {exc}", flush=True)
            continue
        grouped = defaultdict(list)
        tails = {}
        for i, (misses, mode, trial, layers) in enumerate(cases):
            slices = packets[3 * i : 3 * i + 3]
            grouped[misses, mode].extend(slices)
            for label, times, layer in zip("ABC", slices, layers, strict=True):
                if layer["dma"] >= 3000 and layer["dma"] > tails.get((mode, misses), (0,))[0]:
                    tails[mode, misses] = layer["dma"], trial, label, times, layer
        for (misses, mode), group in sorted(grouped.items()):
            active, gaps, queue, tasks = zip(*group, strict=True)
            linked = [q for q in queue if q is not None]
            lag = f"{median(linked):.1f}" if linked else "-"
            payload = next(r["bytes"] for r in result["samples"] if r["misses"] == misses)
            speed = f"{payload * len(active) / (1000 * sum(active)):.2f}" if sum(active) else "-"
            abc = "/".join(f"{median(active[i::3]):.1f}" for i in range(3))
            print(
                f"{misses:4} {mode:8} r{rank} {abc:>18} {median(gaps):9.1f} "
                f"{lag:>9} {len(linked)}/{len(queue)} {median(tasks):g} {speed}"
            )
        for (mode, misses), (dma, trial, label, (active, gaps, queue, tasks), layer) in sorted(tails.items()):
            lag = "-" if queue is None else f"{queue:.1f}"
            print(
                f"[ENGINE_TAIL] {mode} r{rank} {label} miss/req={misses} trial={trial} H2D_event={dma:.1f} us "
                f"physical_active={active:.1f} between_copies={gaps:.1f} return_to_first={lag} "
                f"pack={layer['pack']:.1f} submit={layer['submit']:.1f} tasks={tasks}"
            )
    if failed:
        raise SystemExit(f"Engine breakdown incomplete for ranks {failed}. Captures and measured results: {root}")
