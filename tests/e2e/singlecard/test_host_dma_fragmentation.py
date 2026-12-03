# SPDX-License-Identifier: Apache-2.0
"""Cost of writing the same rank-local KV misses to increasingly fragmented scratch."""

import json
import random
import statistics
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import pytest
import torch

LANES, WIDTH, MISSES = 16, 4096, 256
ROWS = LANES * MISSES
WIRE_BYTES = ROWS * (512 + 64) * 2
LAYERS = ("indexer", "A", "B", "C")
RUN_ROWS = {"compact": ROWS, "runs16": 16, "isolated": 1}
SCOPES = ("copy_only", "glm_projections")
BACKENDS = ("adjacent_aiv", "direct_dma")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))


def slot_layouts():
    gen = torch.Generator().manual_seed(731)
    ordinal = torch.stack([torch.randperm(MISSES, generator=gen) for _ in range(LANES)])
    ordinal += torch.arange(LANES)[:, None] * MISSES
    layouts = {}
    for name, run in RUN_ROWS.items():
        stride = run * (WIDTH // MISSES)
        offsets = torch.randint(stride - run, (ROWS // run,), generator=gen)
        offsets[0] = 0
        # Each bin reserves its last slot. Consecutive runs always have a hole,
        # including at request boundaries. All three layouts sort the same rows.
        bins = ordinal // run
        slots = torch.full((LANES, WIDTH), -1, dtype=torch.int64)
        slots[:, :MISSES] = bins * stride + offsets[bins] + ordinal % run
        layouts[name] = slots
    return layouts


def test_physical_runs_keep_the_cpu_read_order():
    order = None
    for name, slots in slot_layouts().items():
        live = slots[:, :MISSES].flatten()
        sorted_slots, indices = live.sort()
        steps = sorted_slots.diff()
        assert sorted_slots[0] >= 0 and sorted_slots[-1] < LANES * WIDTH
        assert (steps > 0).all() and (slots[:, MISSES:] == -1).all()
        assert 1 + (steps != 1).sum().item() == ROWS // RUN_ROWS[name]
        if order is not None:
            assert torch.equal(order, indices)
        order = indices


def _source_ids(history, round_id):
    # Draw one token from each bin throughout the registered history. Leave its
    # last token unused so that even across bins no two active tokens touch.
    stride = history // MISSES
    assert stride >= 2 and history % MISSES == 0
    gen = torch.Generator().manual_seed(911 + round_id)
    ids = torch.arange(MISSES) * stride + torch.randint(stride - 1, (LANES, MISSES), generator=gen)
    order = torch.stack([torch.randperm(MISSES, generator=gen) for _ in range(LANES)])
    return ids.gather(1, order)


def test_source_rows_are_isolated_across_every_registered_chunk():
    previous = None
    for pair in range(8):
        ids = _source_ids(8192, pair)
        ordered = ids.sort(dim=1).values
        assert torch.all(ordered.diff(dim=1) >= 2)
        assert torch.equal(ordered // 32, torch.arange(MISSES).expand(LANES, -1))
        assert not torch.equal(ids, ordered)
        if previous is not None:
            assert not torch.equal(previous, ids)
        previous = ids


def _profile_bursts(tasks, acl_stream, replays):
    from summarize_sfa_host_dma import interval_union_us, is_dma

    tracks = defaultdict(list)
    for task in sorted(tasks):
        tracks[task.stream].append(task)
    candidates = {}
    for stream, track in tracks.items():
        ready = [t for t in track if "MEM_WRITE_VALUE" in (t.kind, t.name)]
        if len(ready) != len(LAYERS) * replays:
            continue  # Metadata has three writes per replay. External H2D publishes four.
        dma = [t for t in track if is_dma(t)]
        lower = -1
        bursts = []
        for flag in ready:
            batch = [t for t in dma if lower <= t.start < flag.start]
            bursts.append(batch)
            lower = flag.stop
        if all(bursts) and sum(map(len, bursts)) == len(dma):
            candidates[stream] = bursts
    if acl_stream in candidates:
        bursts = candidates[acl_stream]
    elif len(candidates) == 1:
        bursts = next(iter(candidates.values()))
    else:
        observed = {
            stream: (sum("MEM_WRITE_VALUE" in (t.kind, t.name) for t in track), sum(is_dma(t) for t in track))
            for stream, track in tracks.items()
        }
        raise ValueError(
            f"expected {len(LAYERS) * replays} published H2D bursts, "
            f"candidates={list(candidates)}, stream:(writes,DMA tasks)={observed}"
        )
    results = []
    for i in range(replays):
        layers = bursts[i * len(LAYERS) : (i + 1) * len(LAYERS)]
        results.append(
            {
                label: dict(
                    tasks=len(batch),
                    active_us=interval_union_us((t.start, t.stop) for t in batch),
                    span_us=(max(t.stop for t in batch) - batch[0].start) / 1000,
                )
                for label, batch in zip(LAYERS, layers, strict=True)
            }
        )
    return results


def test_hardware_accounting_excludes_host_gaps_and_metadata():
    from analyze_decode_layer_gaps import Task

    def task(lo, hi, stream, kind):
        return Task(lo * 1000, hi * 1000, stream, 1, 1, kind, kind)

    tasks = []
    for i in range(12):
        t = 100 * i
        tasks.extend(
            [
                task(t, t + 2, 71, "SDMA_SQE"),
                task(t + 12, t + 16, 71, "PCIE_DMA_SQE"),
                task(t + 17, t + 18, 71, "MEM_WRITE_VALUE"),
            ]
        )
    tasks += [task(i * 20, i * 20 + 1, 87, "MEM_WRITE_VALUE") for i in range(9)]
    tasks += [task(2, 8, 87, "SDMA_SQE")]
    for stream in (71, 99):  # Logical and physical stream IDs may differ in MindStudio.
        replays = _profile_bursts(tasks, stream, 3)
        assert len(replays) == 3
        for layers in replays:
            assert list(layers.values()) == [dict(tasks=2, active_us=6, span_us=16)] * 4
    with pytest.raises(ValueError, match="published H2D bursts"):
        _profile_bursts(tasks[1:2] + tasks[3:], 71, 3)


def _capture(w, group, adjacent, scope, torch_npu):
    compute = scope == "glm_projections"

    def enqueue():
        if compute:
            w.qkv_projections[0]()
        if group is not None:
            group.launch_from_plan(w.selected, w.counts, w.slots)
        else:
            w.transfers[0].load(w.selected, w.counts, w.slots, max_aiv_cores=20)
        for i in range(len(LAYERS)):
            if group is not None:
                group.transfers[i].join()
            elif i:
                adjacent[i - 1].join()
            if compute and i:
                w.qkv_projections[i]()
            if group is None and i < len(adjacent):
                adjacent[i].launch(w.selected, w.counts, w.slots, w.caches[i + 1])
            if compute:
                w.products[i] = torch_npu.npu_transpose_batchmatmul(
                    w.x, w.vup_weights[i], perm_x1=(1, 0, 2), perm_y=(1, 0, 2)
                )
                torch.nn.functional.linear(w.router_x, w.router_weights[i])

    return w._capture(enqueue)


def _verify_kv(w, ids, slots, signature):
    lane = torch.arange(LANES)[:, None].expand_as(ids).reshape(-1)
    target = slots[:, :MISSES].flatten()
    hole = torch.ones(LANES * WIDTH, dtype=torch.bool)
    hole[target] = False
    for layer, planes in enumerate(w.caches):
        for plane, cache in enumerate(planes):
            rows = cache.view(-1, cache.shape[-1]).cpu()
            values = (w.values(ids.flatten(), lane, layer) + 32 * plane).to(rows.dtype)
            wanted = values[:, None].expand(-1, rows.shape[1]).clone()
            wanted[:, -3:] = signature(w, ids.flatten(), lane, layer, plane)
            assert torch.equal(rows[target], wanted), f"{LAYERS[layer]} plane={plane} wrong registered KV"
            assert torch.equal((rows == -7).all(dim=1), hole), f"{LAYERS[layer]} plane={plane} hole overwritten"


def _set_ids(w, round_id):
    ids = _source_ids(w.history, round_id)
    dense = torch.full((LANES, WIDTH), -1, dtype=w.selected.dtype)
    dense[:, :MISSES] = ids
    w.selected.copy_(dense)
    w.counts.fill_(MISSES)
    return ids


def _sample(job, name):
    sample = job.last_sample()
    desc, calls, spans = job.dma_ranges(), job.h2d_api_calls(), job.h2d_time_us()
    assert len(sample) == 2 + 5 * len(LAYERS)
    assert desc == [2 * ROWS // RUN_ROWS[name]] * len(LAYERS), (name, desc)
    layers = {}
    for i, label in enumerate(LAYERS):
        pack, submit, rows, wire = sample[2 + 4 * i : 6 + 4 * i]
        assert (rows, wire) == (ROWS, WIRE_BYTES), (name, label, rows, wire)
        assert calls[i] in (1, desc[i], desc[i] + 1), (name, label, calls[i])
        layers[label] = dict(
            pack_ranges_us=pack,
            submit_us=submit,
            h2d_event_span_us=spans[i],
            descriptors=desc[i],
            api_calls=calls[i],
            threads=int(sample[2 + 4 * len(LAYERS) + i]),
        )
    return dict(wake_us=sample[0], select_sort_us=sample[1], layers=layers)


def _dma_tasks(paths):
    from analyze_decode_layer_gaps import Task, ns
    from summarize_dcp_group_profile import trace_id
    from summarize_prefill_profile import complete_events
    from summarize_sfa_host_dma import is_dma

    hardware_pids = set()
    for path in paths:
        for ev in complete_events(path):
            name, pid, args = ev.get("name", ""), str(ev.get("pid")), ev.get("args") or {}
            if ev.get("ph") == "M" and name == "process_name" and args.get("name", "").lower() == "ascend hardware":
                hardware_pids.add(pid)
            if (
                ev.get("ph") != "X"
                or name.lower().startswith(("aclrtmemcpy", "rtmemcpy"))
                or (pid not in hardware_pids and "Physic Stream Id" not in args and "Task Type" not in args)
            ):
                continue
            start = ns(ev["ts"])
            task = Task(
                start,
                start + ns(ev.get("dur", 0)),
                trace_id(args.get("Physic Stream Id", ev.get("tid"))),
                -1,
                -1,
                name,
                args.get("Task Type") or name,
            )
            if "MEM_WRITE_VALUE" in (task.kind, task.name) or is_dma(task):
                yield task


def test_native_export_excludes_host_memcpy(tmp_path):
    path = tmp_path / "msprof_0.json"
    track = dict(ph="M", name="process_name", pid=11, args={"name": "Ascend Hardware"})
    device = dict(ph="X", name="Memcpy", pid=11, tid=7, ts="101.230", dur="3.080")
    host = dict(device, pid=12, name="aclrtMemcpyAsync", args={"Task Type": "MEMCPY_ASYNC"}, dur=80)
    path.write_text(json.dumps([track, device, host]))
    tasks = list(_dma_tasks([path]))
    assert len(tasks) == 1 and (tasks[0].stream, tasks[0].stop - tasks[0].start) == (7, 3080)


def _profile(directory, w, layouts, graph, dma, torch_npu):
    from summarize_dcp_group_profile import native_timelines

    raw = directory / "raw" / "rank0"
    raw.mkdir(parents=True)
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1, export_type=profiler.ExportType.Text
        ),
        on_trace_ready=profiler.tensorboard_trace_handler(str(raw), worker_name="rank0", analyse_flag=False),
    ):
        for slots in layouts.values():
            w.slots.copy_(slots)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
    # One physical device and one external stream. Its ordered publications
    # identify all twelve layers even when host and device clocks have offsets.
    tasks = _dma_tasks(native_timelines(directory, 0, None))
    results = _profile_bursts(tasks, dma.storage[2].stream_id(), len(layouts))
    hardware = dict(zip(layouts, results, strict=True))
    for name, layers in hardware.items():
        for label, data in layers.items():
            print(
                f"[DMA_ENGINE] {name} {label} tasks={data['tasks']} active_us={data['active_us']:.2f} "
                f"first_to_last_us={data['span_us']:.2f}",
                flush=True,
            )
    return hardware


def _report(timings, diagnostics):
    med = statistics.median
    for scope in SCOPES:
        for name in RUN_ROWS:
            aiv = [r[name][scope]["adjacent_aiv"] for r in timings]
            dma = [r[name][scope]["direct_dma"] for r in timings]
            gains = [a - d for a, d in zip(aiv, dma, strict=True)]
            print(
                f"[DMA_FRAGMENT] {scope} {name} AIV_p50_us={med(aiv):.2f} DMA_p50_us={med(dma):.2f} "
                f"paired_saved_us={med(gains):+.2f} DMA_faster_pairs={sum(g > 0 for g in gains)}/{len(gains)}"
            )
        growth = [r["isolated"][scope]["direct_dma"] - r["compact"][scope]["direct_dma"] for r in timings]
        print(f"[DMA_FRAGMENT] {scope} isolated_minus_compact_paired_us={med(growth):+.2f}", flush=True)
    for name, samples in diagnostics.items():
        print(
            f"[DMA_HOST] {name} wake_p50_us={med(s['wake_us'] for s in samples):.2f} "
            f"select_sort_p50_us={med(s['select_sort_us'] for s in samples):.2f}"
        )
        for label in LAYERS:
            values = [s["layers"][label] for s in samples]
            fields = " ".join(
                f"{field}={med(v[field] for v in values):.2f}"
                for field in ("pack_ranges_us", "submit_us", "h2d_event_span_us")
            )
            print(
                f"[DMA_HOST] {name} {label} descriptors={values[0]['descriptors']} "
                f"api_calls={sorted({v['api_calls'] for v in values})} threads={values[0]['threads']} {fields}"
            )
    for label in LAYERS:
        paired = [
            (s["layers"][label], c["layers"][label])
            for s, c in zip(diagnostics["isolated"], diagnostics["compact"], strict=True)
        ]
        deltas = " ".join(
            f"{field}={med(s[field] - c[field] for s, c in paired):+.2f}"
            for field in ("pack_ranges_us", "submit_us", "h2d_event_span_us")
        )
        print(f"[DMA_FRAGMENT_COST] {label} isolated_minus_compact_paired {deltas}", flush=True)


def test_host_dma_fragmentation(request, tmp_path):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires a single Ascend NPU")
    from lmcache_ascend import c_ops
    from lmcache_ascend.v1.npu_connector.host_dma import HostDmaPool

    from vllm_ascend import envs
    from vllm_ascend.compilation.sfa_retrieval_overlap import RetrievalEdge, SharedPrefetchGroup

    from .test_sfa_retrieval_overlap import _row_signature, _tag_registered_rows, glm_group_workload

    job_type = getattr(c_ops, "HostDmaJob", None)
    missing = [
        name
        for name in ("begin_direct", "set_destinations", "dma_ranges", "h2d_api_calls")
        if not hasattr(job_type, name)
    ]
    if missing:
        pytest.fail(
            f"rebuild the dev-lmy LMCache-Ascend direct-scratch extension; missing HostDmaJob.{', '.join(missing)}"
        )
    with glm_group_workload(request, pieces=1) as w:
        _tag_registered_rows(w)
        cpu_slots = slot_layouts()
        layouts = {name: slots.to(w.device) for name, slots in cpu_slots.items()}
        _set_ids(w, 0)
        w.slots.copy_(layouts["compact"])
        pool = HostDmaPool(envs.VLLM_ASCEND_SFA_HOST_PACK_THREADS)

        def make_group(diagnostics):
            edges = [
                RetrievalEdge(w.stream, transfer, planes)
                for transfer, planes in zip(w.transfers, w.caches, strict=True)
            ]
            return SharedPrefetchGroup(
                tuple(edges[1:]), WIDTH, dma_pool=pool, indexer_edge=edges[0], diagnostics=diagnostics
            )

        direct, diagnostic = make_group(False), make_group(True)
        # The fixture bound AIV tables earlier. Host handles are allocated by
        # group construction and must be populated before the first captured D2H.
        for i, transfer in enumerate(w.transfers):
            transfer.bind_batch(w.sources, i)
        adjacent = [RetrievalEdge(w.stream, w.transfers[i], w.caches[i], max_aiv_cores=20) for i in range(1, 4)]
        graphs = {
            (scope, backend): _capture(w, direct if backend == "direct_dma" else None, adjacent, scope, torch_npu)
            for scope in SCOPES
            for backend in BACKENDS
        }
        diag_graph = _capture(w, diagnostic, adjacent, "glm_projections", torch_npu)
        job = diagnostic.host_dma.job
        # A rejected batch switches the production arena to per-range submits.
        # Exercise every descriptor count before timing and expose that transition.
        warmup = []
        for name in (*layouts, "compact"):
            w.slots.copy_(layouts[name])
            diag_graph.replay()
            torch.npu.synchronize()
            sample = _sample(job, name)
            calls = [v["api_calls"] for v in sample["layers"].values()]
            warmup.append(dict(layout=name, api_calls=calls))
            print(f"[DMA_WARM] {name} api_calls={calls}", flush=True)

        ids = _set_ids(w, 1)
        for name, slots in layouts.items():
            w.slots.copy_(slots)
            for graph in graphs.values():
                for planes in w.caches:
                    for plane in planes:
                        plane.fill_(-7)
                graph.replay()
                torch.npu.synchronize()
                _verify_kv(w, ids, cpu_slots[name], _row_signature)
        print(
            f"[DMA_FRAGMENT] parity=pass local_rows={ROWS} wire_bytes_per_layer={WIRE_BYTES} "
            "group=indexer+A+B+C unit=us/group; positive paired_saved_us favors direct DMA",
            flush=True,
        )

        orders = list(permutations(layouts))
        random.Random(17).shuffle(orders)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        end.synchronize()
        diagnostics = {name: [] for name in layouts}
        timings = []
        for pair, order in enumerate(orders):
            _set_ids(w, pair + 2)  # Same changing source pages for every arm within this pair.
            row = {}
            for name in order:
                w.slots.copy_(layouts[name])
                torch.npu.synchronize()
                row[name] = {}
                scope_order = SCOPES if pair % 2 == 0 else SCOPES[::-1]
                for scope in scope_order:
                    row[name][scope] = {}
                    backend_order = BACKENDS if (pair + SCOPES.index(scope)) % 2 == 0 else BACKENDS[::-1]
                    for backend in backend_order:
                        start.record()
                        graphs[scope, backend].replay()
                        end.record()
                        end.synchronize()
                        elapsed = start.elapsed_time(end) * 1000
                        assert elapsed > 0, (name, scope, backend, elapsed)
                        row[name][scope][backend] = elapsed
                diag_graph.replay()
                torch.npu.synchronize()
                diagnostics[name].append(_sample(job, name))
            timings.append(row)
        _report(timings, diagnostics)
        report = dict(
            local_rows=ROWS,
            wire_bytes_per_layer=WIRE_BYTES,
            source_tokens_per_request=w.history,
            pack_thread_limit=pool.pack_threads,
            warmup=warmup,
            paired_graph_us=timings,
            native=diagnostics,
        )
        path = tmp_path / "fragmentation.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"[DMA_FRAGMENT] report={path} exporting three diagnostic replays", flush=True)
        try:
            report["hardware"] = _profile(tmp_path, w, layouts, diag_graph, diagnostic.host_dma, torch_npu)
            report["hardware_status"] = "measured"
        except (FileNotFoundError, ValueError) as exc:
            # Some HDK exports omit the external stream or its publications.
            # Preserve the raw trace and the independently measured graph/host
            # values. Never substitute the ACL event span for engine busy time.
            report["hardware_status"] = "unresolved"
            report["hardware_error"] = str(exc)
            print(f"[DMA_ENGINE] unresolved: {exc}; raw={tmp_path / 'raw'}; timed report={path}", flush=True)
        path.write_text(json.dumps(report, indent=2))
