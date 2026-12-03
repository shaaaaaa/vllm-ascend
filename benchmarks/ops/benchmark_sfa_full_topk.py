# SPDX-License-Identifier: Apache-2.0
"""Four-layer TP4/DCP4 graph latency with full scratch throughout a decode trajectory."""

import numpy as np
import torch
import torch.distributed as dist
from benchmark_sfa_dcp_query_first import current_slots
from benchmark_sfa_target_preparation import BLOCK, LATENT, QUERY_ROWS, ROPE, TOPK, source_values

STAGED = "resident_staged_dma"
MODES = ("resident_adjacent_aiv", "resident_direct_dma", STAGED, "full_topk_direct_dma")
FULL = MODES[-1]
ROW_BYTES = (LATENT + ROPE) * 2


class RollingTopK:
    """Balanced, scattered history. Only the changing input needs host storage."""

    def __init__(self, requests, history, *, width=TOPK, block=BLOCK, world=4, change=205):
        if history % (world * block) or history % (world * QUERY_ROWS) or history // world < QUERY_ROWS * width:
            raise ValueError("history must have enough whole DCP stripes to fill the scratch on every rank")
        if not 0 < change < width:
            raise ValueError("invalid number of replacements per MTP row")
        self.requests, self.history, self.width = requests, history, width
        self.block, self.world, self.change = block, world, change
        rng = np.random.default_rng(71029)
        local_size = history // world
        self.ids = np.empty((requests, QUERY_ROWS, local_size // QUERY_ROWS, world), dtype=np.int32)
        for request in range(requests):
            for owner in range(world):
                local = rng.permutation(local_size).reshape(QUERY_ROWS, -1)
                self.ids[request, :, :, owner] = (local // block * world + owner) * block + local % block
        self.rings = self.ids.reshape(requests, QUERY_ROWS, -1)
        self.order = rng.permutation(width - 1)

    def seed(self, owner):
        # One real planner + KV fill for each owner. When a rank receives its
        # frame, its two MTP rows contain 4096 distinct local historical IDs.
        # Other ranks see zero local IDs. No attention is needed for this setup.
        return np.ascontiguousarray(self.ids[:, :, :self.width, owner])

    def target(self, step):
        # Step zero selects only seeded rows. Later steps replace 205 entries
        # per query; physical host token IDs stay scattered even across wraps.
        start = self.width * self.world - (self.width - 1) + step * self.change
        cols = (start + self.order) % self.rings.shape[-1]
        raw = np.empty((self.requests, QUERY_ROWS, self.width), dtype=np.int32)
        raw[:, :, :-1] = self.rings[:, :, cols]
        positions = self.history + 127 + step * QUERY_ROWS + np.arange(QUERY_ROWS, dtype=np.int64)
        raw[:, :, -1] = positions
        return raw, torch.from_numpy(np.tile(positions, self.requests))


def write_frame(pipe, frame, raw, positions, table, row_requests, frequencies):
    # Replay always uses the captured addresses. Input upload, RoPE generation
    # and benchmark counters are outside its timed NPU events.
    frame[0].copy_(torch.from_numpy(raw).reshape_as(frame[0]))
    frame[1].copy_(positions)
    _, cos, sin, slots = pipe.frame_inputs[frame[0].data_ptr()]
    angles = (positions.float()[:, None] / frequencies).repeat_interleave(2, dim=-1).reshape_as(cos)
    cos.copy_(angles.cos().to(cos.dtype))
    sin.copy_(angles.sin().to(sin.dtype))
    slots.copy_(current_slots(positions, row_requests, table, pipe.origin, pipe.args.dcp_size, pipe.args.rank))


def seed_resident(pipe, frame, inputs):
    pipe.reset()
    for rank in range(inputs.world):
        frame[0].copy_(torch.from_numpy(inputs.seed(rank)).reshape_as(frame[0]))
        _, _, _, ids, counts, slots = pipe.prepare(frame)
        for transfer in pipe.transfers:
            transfer.load(ids, counts, slots, max_aiv_cores=20)
    torch.npu.synchronize()
    used = pipe.state.counts[:inputs.requests, :, 0].cpu().sum(dim=1)
    assert used.tolist() == [inputs.width * QUERY_ROWS] * inputs.requests, f"seeded rows per request: {used.tolist()}"


def verify_payload(pipe, arm, mode, raw, table):
    """Recover every attended token ID and check both KV planes on all four layers."""
    rank, world, history = pipe.args.rank, pipe.args.dcp_size, pipe.args.history
    capacity, requests = pipe.origin, len(raw)
    _, _, indices, ids, counts, slots = arm[2]
    indices = indices.cpu().numpy().reshape(raw.shape)
    ids, counts, slots = (x.cpu().numpy() for x in (ids, counts, slots))
    attention_counts = pipe.counts[:, 0].cpu().numpy().reshape(requests, QUERY_ROWS)
    # The native no-reuse path writes the current round's mapping to a
    # request-private dummy row. Its next invocation never reads old token IDs.
    base = pipe.state.dummy_state_base if mode == FULL else 0
    state_rows = slice(base, base + requests)
    state_counts = pipe.state.counts[state_rows, :, 0].cpu().numpy()
    state_ids = pipe.state.tokens[state_rows].cpu().numpy()
    state_slots = pipe.state.slots[state_rows].cpu().numpy()
    used = np.arange(capacity) < state_counts[:, :, None]
    lookup = np.full((requests, capacity), -1, np.int32)
    lanes = np.nonzero(used)[0]
    locations = state_slots[used]
    assert np.all((locations >= 0) & (locations < capacity))
    assert np.unique(lanes * capacity + locations).size == len(lanes)
    lookup[lanes, locations] = state_ids[used]
    if mode != FULL:
        assert np.all(state_counts.sum(axis=1) == capacity)

    historical_ids, physical_slots, request_ids, emitted_slots = [], [], [], []
    for lane in range(requests):
        wanted = raw[lane]
        owner = (wanted >= 0) & (wanted // BLOCK % world == rank)
        need = np.unique(wanted[owner & (wanted < history)])
        n = int(counts[lane])
        assert 0 <= n <= len(need)
        sent = ids[lane, :n]
        assert np.unique(sent).size == n and np.isin(sent, need).all()
        emitted_slots.extend(slots[lane, :n].tolist())
        if mode == FULL:
            np.testing.assert_array_equal(np.sort(sent), need)
            assert state_counts[lane].sum() == n
            dense = np.arange(n)
            np.testing.assert_array_equal(slots[lane, :n], table[lane, dense // BLOCK] * BLOCK + dense % BLOCK)
        for query in range(QUERY_ROWS):
            count = int(attention_counts[lane, query])
            logical = indices[lane, query, :count].astype(np.int64)
            assert count == int(owner[query].sum()) and np.all(logical >= 0)
            live = logical >= capacity
            hist = logical[~live]
            tokens = lookup[lane, hist]
            local = logical[live] - capacity
            live_tokens = (local // BLOCK * world + rank) * BLOCK + local % BLOCK
            np.testing.assert_array_equal(np.sort(np.r_[tokens, live_tokens]), np.sort(wanted[query, owner[query]]))
            historical_ids.extend(tokens.tolist())
            physical_slots.extend((table[lane, hist // BLOCK] * BLOCK + hist % BLOCK).tolist())
            request_ids.extend([lane] * len(hist))
    destinations = torch.tensor(physical_slots, dtype=torch.long, device=pipe.device)
    tokens, lanes = torch.tensor(historical_ids, dtype=torch.long), torch.tensor(request_ids, dtype=torch.long)
    for i, caches in enumerate(pipe.layer_caches):
        values = source_values(tokens, lanes, i).to(pipe.device)
        for j, cache in enumerate(caches):
            expected = (values + j * 32).to(cache.dtype)[:, None]
            actual = cache.reshape(-1, cache.shape[-1]).index_select(0, destinations)
            assert bool((actual == expected).all().item()), f"layer={i} plane={j} stale KV"
    destinations = np.sort(emitted_slots)
    assert np.unique(destinations).size == len(destinations)
    return 2 * (int(len(destinations) > 0) + np.count_nonzero(np.diff(destinations) != 1))


def arm_summary(gathered, mode):
    arms = [rank[mode] for rank in gathered]
    # Keep the two complete passes and every input position aligned before
    # taking the critical TP rank; a different rank can dominate each arm.
    times = np.max([a["ms"] for a in arms], axis=0)
    rows = np.asarray([a["rows"] for a in arms])
    return times, rows


def capture_dma_arms(pipe, frame, never_resident, *, diagnostic):
    real_indices, old_markers = pipe.states, pipe.mark_joins
    # Each request still owns its real scratch, block table and MTP rows.
    # The only changed argument is the pointer to request_state_indices.
    try:
        pipe.mark_joins = diagnostic
        resident = pipe.capture_group("host_dma", frame)
        staged = pipe.capture_group("host_dma_indexer_staged", frame)
        pipe.states = never_resident
        full = pipe.capture_group("host_dma", frame)
    finally:
        pipe.states, pipe.mark_joins = real_indices, old_markers
    return {MODES[1]: resident, STAGED: staged, FULL: full}


def read_native_dma(job, rows, slot_ranges, *, staged=False):
    sample, calls, spans = job.last_sample(), job.h2d_api_calls(), job.h2d_time_us()
    ranges = int(rows > 0) if staged else slot_ranges
    assert list(job.dma_ranges()) == [ranges] * 4
    header = ((rows + 2) * 4 + 63) // 64 * 64 if rows and staged else 0
    layers = []
    for i in range(4):
        pack, submit, wire_rows, wire_bytes = sample[2 + 4*i : 6 + 4*i]
        assert (wire_rows, wire_bytes) == (rows, header + rows * ROW_BYTES)
        layers.append((pack, submit, spans[i], calls[i]))
    return dict(rows=rows, ranges=ranges, layers=layers)


def configure_pages(pipe, layout):
    if layout == "permuted":
        blocks = torch.randperm(pipe.table.numel(), generator=torch.Generator().manual_seed(53117),
                                dtype=pipe.table.dtype).reshape_as(pipe.table)
        pipe.table.copy_(blocks)
    elif layout != "linear":
        raise ValueError(f"unknown physical page layout {layout}")
    pipe.attention_table[:len(pipe.table)].copy_(pipe.table)
    return pipe.table.cpu()


def compare_full_topk(pipe, frame, control, steps, page_layout):
    from benchmark_sfa_dcp_grouped_prefetch import agree_on_error

    rank = pipe.args.rank
    inputs = RollingTopK(pipe.args.requests, pipe.args.history)
    table, row_requests = configure_pages(pipe, page_layout), pipe.rows.cpu()
    frequencies = 10000 ** (torch.arange(ROPE // 2).float() / (ROPE // 2))
    raw, positions = inputs.target(0)
    write_frame(pipe, frame, raw, positions, table, row_requests, frequencies)
    adjacent = pipe.capture_group("adjacent", frame)
    never_resident = torch.full_like(pipe.states, -1)
    dma = capture_dma_arms(pipe, frame, never_resident, diagnostic=False)
    diag = capture_dma_arms(pipe, frame, never_resident, diagnostic=True)
    arms = {MODES[0]: adjacent, **dma}

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    rendezvous = torch.zeros(1, device=pipe.device)
    results = {m: dict(ms=[], rows=[], descriptors=[], repeated=[], changed=[]) for m in MODES}
    checkpoints = {1, (steps + 1) // 2, steps}
    reference_attention = {}
    if rank == 0:
        print(f"[SFA_FULL_TOPK] capacity={pipe.origin}/request/rank TP4 DCP4 steps={steps} passes=2 "
              f"pages={page_layout} "
              "four_layer_group=indexer+A+B+C service_TPOT=unmeasured", flush=True)

    def check(arm, mode, step, raw):
        metrics = verify_payload(pipe, arm, mode, raw, table.numpy())
        attention = arm[1][0].attention.cpu()
        if step not in reference_attention:
            reference_attention[step] = attention
        else:
            torch.testing.assert_close(attention, reference_attention[step], rtol=0, atol=0)
        return metrics

    for number, order in enumerate((MODES, MODES[::-1]), start=1):
        for mode in order:
            arm = arms[mode]
            probe = diag.get(mode, arm)
            backend = "host_dma_indexer_staged" if mode == STAGED else "host_dma"
            result = results[mode]
            error = None
            try:
                seed_resident(pipe, frame, inputs)
            except Exception as exc:
                error = f"rank={rank} {mode} saturation: {type(exc).__name__}: {exc}"
            agree_on_error(error, control)
            raw, positions = inputs.target(0)
            write_frame(pipe, frame, raw, positions, table, row_requests, frequencies)
            for iteration, repeat_arm in enumerate((arm, probe)):
                repeat_arm[0].replay()
                torch.npu.synchronize()
                try:
                    counts = repeat_arm[2][4].cpu().numpy()
                    hits = (raw < inputs.history) & (raw // BLOCK % inputs.world == rank)
                    expected = hits.sum(axis=(1, 2)) if mode == FULL else np.zeros(len(raw), dtype=np.int32)
                    np.testing.assert_array_equal(counts, expected)
                    ranges = check(repeat_arm, mode, 0, raw)
                    if iteration == 1 and mode in diag:
                        job = pipe.dma_groups[backend, True].host_dma.job
                        native = read_native_dma(job, int(counts.sum()), ranges, staged=mode == STAGED)
                        result["repeated"].append(native)
                except Exception as exc:
                    error = f"rank={rank} {mode} identical top-k: {type(exc).__name__}: {exc}"
                agree_on_error(error, control)
            samples, loaded, descriptors = [], [], []
            for step in range(1, steps + 1):
                raw, positions = inputs.target(step)
                write_frame(pipe, frame, raw, positions, table, row_requests, frequencies)
                torch.npu.synchronize()
                dist.barrier(group=control)
                dist.all_reduce(rendezvous)
                start.record()
                arm[0].replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
                counts = arm[2][4].cpu().numpy()
                loaded.append(int(counts.sum()))
                if mode == FULL:
                    # The generated two MTP rows are disjoint within each request.
                    eligible = (raw < inputs.history) & (raw // BLOCK % inputs.world == rank)
                    if not np.array_equal(counts, eligible.sum(axis=(1, 2))):
                        error = f"rank={rank} step={step}: full DMA omitted rank-local history"
                if step in checkpoints:
                    try:
                        descriptors.append(check(arm, mode, step, raw))
                    except Exception as exc:
                        error = f"rank={rank} {mode} step={step}: {type(exc).__name__}: {exc}"
                    agree_on_error(error, control)
            if not all(np.isfinite(samples)) or min(samples) <= 0:
                error = f"rank={rank} {mode}: invalid graph event duration"
            agree_on_error(error, control)
            result["ms"].append(samples)
            result["rows"].append(loaded)
            result["descriptors"].extend(descriptors)
            # Sample the next changing frame once, outside the timed trajectory.
            # Real native counters include packed bytes, ACL submission and H2D events.
            raw, positions = inputs.target(steps + 1)
            write_frame(pipe, frame, raw, positions, table, row_requests, frequencies)
            probe[0].replay()
            torch.npu.synchronize()
            try:
                ranges = check(probe, mode, steps + 1, raw)
                if mode in diag:
                    job = pipe.dma_groups[backend, True].host_dma.job
                    rows = int(probe[2][4].sum().item())
                    result["changed"].append(read_native_dma(job, rows, ranges, staged=mode == STAGED))
            except Exception as exc:
                error = f"rank={rank} {mode} final DMA counters: {type(exc).__name__}: {exc}"
            agree_on_error(error, control)
            if rank == 0:
                print(f"[SFA_FULL_TOPK] pass={number} mode={mode} steps={steps} parity=pass", flush=True)

    gathered = [None] * inputs.world
    dist.all_gather_object(gathered, results, group=control)
    adjacent, misses = arm_summary(gathered, MODES[0])
    direct, direct_rows = arm_summary(gathered, MODES[1])
    staged, staged_rows = arm_summary(gathered, STAGED)
    full, full_rows = arm_summary(gathered, FULL)
    np.testing.assert_array_equal(misses, direct_rows)
    np.testing.assert_array_equal(misses, staged_rows)
    for rows in (misses, full_rows):
        np.testing.assert_array_equal(rows[:, 0], rows[:, 1])
    assert np.all(misses <= full_rows)
    if rank == 0:
        for mode, times, rows in zip(MODES, (adjacent, direct, staged, full),
                                     (misses, direct_rows, staged_rows, full_rows), strict=True):
            ranges = [n for result in gathered for n in result[mode]["descriptors"]]
            print(f"[SFA_FULL_TOPK] {mode} mean_ms/group={times.mean():.3f} p50_ms={np.median(times):.3f} "
                  f"p95_ms={np.percentile(times, 95):.3f} rows/layer/rank={rows.mean():.1f} "
                  f"MiB/layer/rank={rows.mean() * ROW_BYTES / 2**20:.3f} "
                  f"sampled_K_PE_ranges_from_slots={min(ranges)}..{max(ranges)}", flush=True)
        for baseline, times in ((MODES[0], adjacent), (MODES[1], direct), (STAGED, staged)):
            saved = times - full
            print(f"[SFA_FULL_TOPK] full_vs={baseline} paired_saved_mean_ms/group={saved.mean():+.3f} "
                  f"faster_replays={np.count_nonzero(saved > 0)}/{saved.size} service_TPOT=unmeasured", flush=True)
        staged_saved = adjacent - staged
        print(f"[SFA_FULL_TOPK] staged_vs={MODES[0]} paired_saved_mean_ms/group={staged_saved.mean():+.3f} "
              f"faster_replays={np.count_nonzero(staged_saved > 0)}/{staged_saved.size}", flush=True)
        for mode in (MODES[1], STAGED, FULL):
            for name in ("repeated", "changed"):
                samples = [s for rank_result in gathered for s in rank_result[mode][name]]
                layer_values = np.mean([s["layers"] for s in samples], axis=0)
                print(f"[SFA_FULL_TOPK_DMA] {mode} input={name} "
                      f"actual_rows/layer/rank={np.mean([s['rows'] for s in samples]):.1f} "
                      f"actual_ranges/layer/rank={np.mean([s['ranges'] for s in samples]):.1f} "
                      f"per_layer_indexer_A_B_C pack_us={layer_values[:, 0].round(1).tolist()} "
                      f"submit_us={layer_values[:, 1].round(1).tolist()} "
                      f"H2D_event_us={layer_values[:, 2].round(1).tolist()} "
                      f"mean_ACL_calls={layer_values[:, 3].round(1).tolist()}", flush=True)
