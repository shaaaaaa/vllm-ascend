# SPDX-License-Identifier: Apache-2.0
"""Place beside test_sfa_retrieval_overlap.py. One NPU, service-independent."""

import statistics
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path

GROUPS = 19
MISSES = 410


def p95_us(ns):
    return sorted(ns)[ceil(0.95 * len(ns)) - 1] / 1000 if ns else None


def close_waits(main, stream, model, low, high):
    # A close is a word write followed by a take on the same stream. An open
    # records a Notify instead. Merge consecutive hardware polls of one take.
    tracked = defaultdict(list)
    for t in main:
        if t.stream == stream and t.model in (model, -1, 4294967295) and low <= t.start < high:
            if t.kind in ("MEM_WRITE_VALUE", "NOTIFY_WAIT", "CAPTURE_WAIT", "EVENT_WAIT"):
                tracked[t.task, t.kind].append(t)
    durations = []
    for (task, kind), writes in tracked.items():
        if (kind == "MEM_WRITE_VALUE" and (task - 2, "MEM_WRITE_VALUE") in tracked
                and any((task - 1, wait) in tracked for wait in ("CAPTURE_WAIT", "EVENT_WAIT"))):
            durations.append(0)
            continue
        waits = tracked.get((task + 1, "NOTIFY_WAIT"), ())
        if kind == "MEM_WRITE_VALUE" and len(writes) == 1 and waits:
            start = min(t.start for t in waits)
            stop = max(t.stop for t in waits)
            if start >= writes[0].stop - 1000:
                durations.append(stop - start)
    return durations


def profile_gates(w, graph, pieces, path, torch, profiler):
    from analyze_decode_layer_gaps import _grouped_copy_replays, grouped_copy_waits, read_tasks

    torch.npu.synchronize()
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]) as prof:
        for i in range(GROUPS):
            w.set_payload(MISSES, 43 + 613 * i)
            graph.replay()
        torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    schedule = [pieces] * GROUPS
    devices, _ = read_tasks(path, include_controls=True)
    closes, copy_ns = [], []
    for pid, _, root, layers, high in _grouped_copy_replays(path, devices, schedule, 4, pieces):
        closes.extend(close_waits(devices[pid], root.stream, root.model, root.start, high))
        copy_ns.extend(t.stop - t.start for layer in layers for t in layer)
    close = p95_us(closes)
    print(
        f"[PIECES] gated={pieces} copy_active_ms_57_layers={sum(copy_ns) / 1e6:.3f} "
        f"piece_p95_us={p95_us(copy_ns):.2f} "
        f"close_wait_p95_us={close if close is not None else 'unavailable'} close_count={len(closes)}",
        flush=True,
    )
    try:
        waits = grouped_copy_waits(path, schedule, 4, pieces)
    except ValueError as exc:
        print(f"[PIECES] consumer wait mapping unavailable: {exc}; trace={path}", flush=True)
        return
    for layer in (1, 2, 3):
        pending = [r[0] for r in waits[pieces, layer]]
        print(
            f"[PIECES] gated={pieces} layer={'ABC'[layer - 1]} "
            f"kv_pending_mean_us={statistics.mean(pending) / 1000:.2f} kv_pending_p95_us={p95_us(pending):.2f}"
        )


def test_copy_piece_cost(request, tmp_path):
    import pytest

    pytest.importorskip("torch_npu")
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parent), str(here.parents[3] / "tools")]
    from sfa_retrieval_overlap_benchmark import paired_graph_times
    from test_sfa_retrieval_overlap import glm_group_workload, torch, torch_npu

    with glm_group_workload(request) as w:
        w.set_copy_core_limit(20)
        dense = torch.empty_like(w.counts, memory_format=torch.contiguous_format)
        w.set_payload(MISSES)
        dense.copy_(w.counts)
        assert w.group.copy_plan is None, "comparison requires legacy copy on both sides"

        def raw(pieces):
            def enqueue():
                for transfer in w.transfers[1:]:
                    transfer.load(w.selected, dense, w.slots, max_aiv_cores=20, pieces=pieces)

            return w._capture(enqueue)

        def gated(pieces):
            for edge in w.group.edges:
                edge.pieces = pieces
            w.group.pieces = pieces
            return w.capture(True, multi_layer=True, bridge_counts=dense)

        raw_graphs = {p: raw(p) for p in (1, 16, 8)}
        gated_graphs = {p: gated(p) for p in (16, 8)}
        for graph in (*raw_graphs.values(), *gated_graphs.values()):
            tokens = w.set_payload(MISSES, 91)
            graph.replay()
            for layer in (1, 2, 3):
                w.check_copied_layer(layer, tokens, MISSES)

        def compare(scope, modes, other):
            t = paired_graph_times(
                modes[16],
                modes[other],
                names=("ref", "candidate"),
                pairs=8,
                replays=GROUPS,
                include_means=True,
                prepare_pair=lambda i: w.set_payload(MISSES, 43 + 613 * i),
            )
            scale = GROUPS / 1000
            print(
                f"[PIECES] {scope} 16_vs_{other} batch_ms={t['ref_mean_us'] * scale:.3f}"
                f"->{t['candidate_mean_us'] * scale:.3f} saved_ms={t['paired_mean_saved_us'] * scale:+.3f} "
                f"candidate_faster_pairs={t['candidate_faster_pairs']}/{t['pairs']}",
                flush=True,
            )

        compare("copy_only", raw_graphs, 1)
        compare("copy_only", raw_graphs, 8)
        compare("gated_group", gated_graphs, 8)
        for pieces in (16, 8):
            path = tmp_path / f"gated-{pieces}.json"
            print(f"[PIECES] profiling gated={pieces} trace={path}", flush=True)
            profile_gates(w, gated_graphs[pieces], pieces, path, torch, torch_npu.profiler)
