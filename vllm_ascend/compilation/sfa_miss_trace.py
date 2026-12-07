# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, rank-local KV payload accounting for live SFA target replays."""

import json
import logging
import os
import socket
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time_ns
from types import SimpleNamespace

import numpy as np
import torch

logger = logging.getLogger("vllm.sfa_miss")


def selected_topk_per_layer(positions, topk):
    """Causal top-k entries requested by real query rows, including MTP rows."""
    if len(positions) == 0:
        return 0
    if positions.min() >= topk - 1:
        return len(positions) * topk
    return int(np.minimum(positions + 1, topk).sum())


class CapturedMissCounts:
    def __init__(self, capacity):
        self.capacity = capacity
        self.layers = {}
        self.counts = []
        self.resident_rows = {}
        self.transfers = set()

    def observe(self, layer, counts, transfer, header, path, *, miss_id_d2h_bytes=0):
        if layer in self.layers or id(transfer) in self.transfers:
            raise ValueError(f"Duplicate SFA miss counter for layer {layer}")
        if counts.ndim != 1 or counts.shape[0] < self.capacity or counts.dtype != torch.int32:
            raise ValueError(f"Invalid SFA miss counts for layer {layer}: {counts.shape}, {counts.dtype}")
        counts = counts[: self.capacity]
        # Only the resident planner owns a distinct persistent header per plan.
        # Fallback planners reuse builder scratch. Freeze their value at this
        # layer even if a subsequent layer returns the same tensor address.
        stable = header is not None and counts.data_ptr() == header.data_ptr() and counts.stride(0) == header.stride(0)
        row = self.resident_rows.get(id(header)) if stable else None
        if row is None:
            row = len(self.counts)
            self.counts.append(counts if stable else counts.clone())
            if stable:
                self.resident_rows[id(header)] = row
        self.layers[layer] = (row, transfer.k_bytes + transfer.pe_bytes, path, miss_id_d2h_bytes)
        self.transfers.add(id(transfer))

    def observe_native(self, layer, counts, planes, dummy):
        if layer in self.layers:
            raise ValueError(f"Duplicate native SFA miss counts for {layer}")
        # Native builders reuse their counters on the next layer.
        if counts is None:
            row = self.resident_rows.get(None)
            if row is None:
                row = len(self.counts)
                self.counts.append(planes[0].new_zeros(self.capacity, dtype=torch.int32))
                self.resident_rows[None] = row
        else:
            if counts.ndim != 1 or counts.numel() < self.capacity:
                raise ValueError(f"Native SFA miss counts do not cover {self.capacity} requests")
            row = len(self.counts)
            self.counts.append(counts[:self.capacity].clone())
        width = sum(t.shape[-1] * t.element_size() for t in planes[:2])
        self.layers[layer] = (row, width, "dummy" if dummy else "sfa_copy", 0)

    def finish(self, transfers):
        if not self.counts or self.transfers != {id(transfer) for transfer in transfers}:
            raise RuntimeError("SFA miss trace did not observe every registered target layer")
        # This operation is captured once at the end of the real target graph.
        self.table = torch.stack(self.counts)

    def record(self, host_table, request_ids):
        all_lanes = host_table.tolist()
        per_request = [counts[: len(request_ids)] for counts in all_lanes]
        padding = [sum(counts[len(request_ids) :]) for counts in all_lanes]
        totals = list(map(sum, per_request))
        layers = []
        for layer, (row, width, path, miss_id_bytes) in self.layers.items():
            count = totals[row]
            layers.append(
                {
                    "layer": layer,
                    "plan": row,
                    "path": path,
                    "miss_topk": count,
                    "kv_bytes": 0 if path == "dummy" else count * width,
                    "bytes_per_row": width,
                    "miss_id_d2h_bytes": miss_id_bytes,
                    "padding_miss_topk": padding[row],
                }
            )
        return {
            "request_ids": request_ids,
            "plan_misses_per_request": per_request,
            "layers": layers,
            "total_kv_bytes": sum(layer["kv_bytes"] for layer in layers),
            "total_miss_id_d2h_bytes": sum(layer["miss_id_d2h_bytes"] for layer in layers),
        }


class SFAMissWriter:
    """Snapshot once on the replay stream. Wait and serialize on a CPU thread."""

    _depth = 4

    def __init__(self, directory, device, *, dp_rank, tp_rank, dcp_rank, dcp_size, prefetch_type,
                 selected_topk=None, counter_store=None):
        self.selected_topk = selected_topk
        self.counter_store = counter_store
        self.path = None
        if directory:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.path = (
                directory / f"miss-dp{dp_rank}-tp{tp_rank}-{socket.gethostname()}-{os.getpid()}-{time_ns()}.jsonl"
            )
        self.config = dict(
            dp_rank=dp_rank, tp_rank=tp_rank, dcp_rank=dcp_rank, dcp_size=dcp_size, prefetch_type=prefetch_type
        )
        self.device = device
        self.forward = 0
        self.free = {}
        self.pending = deque()
        self.executor = self.output = None

    def prepare(self, table):
        # Preallocate pinned slots during startup, outside capture. Captures of
        # the same shape share slots. A slot returns only after its write finishes.
        shape = tuple(table.shape)
        if shape not in self.free:
            self.free[shape] = [
                (torch.empty_like(table, device="cpu", pin_memory=not table.is_cpu), torch.npu.Event())
                for _ in range(self._depth)
            ]

    def _reclaim(self):
        future, slots, slot = self.pending.popleft()
        future.result()
        slots.append(slot)

    def submit(self, captured, key, request_ids, stream, submit_ns):
        if len(request_ids) > captured.capacity:
            raise ValueError("SFA miss trace request count exceeds the capture capacity")
        if self.executor is None:
            if self.path is not None:
                self.output = self.path.open("a", encoding="utf-8", buffering=1)
            self.executor = ThreadPoolExecutor(
                1, thread_name_prefix="sfa-miss", initializer=torch.npu.set_device, initargs=(self.device,)
            )
        # Backpressure only if the opt-in logger falls four forwards behind.
        while self.pending and (self.pending[0][0].done() or len(self.pending) >= self._depth):
            self._reclaim()
        slots = self.free[tuple(captured.table.shape)]
        slot = slots.pop()
        host, event = slot
        host.copy_(captured.table, non_blocking=True)
        event.record(stream)
        self.forward += 1
        fields = dict(
            self.config,
            forward=self.forward,
            submit_ns=submit_ns,
            token_capacity=key.token_capacity,
            request_capacity=key.request_capacity,
            query_profile=key.query_profile,
            max_query_len=key.max_query_len,
        )
        if self.selected_topk is not None:
            fields["total_topk"] = self.selected_topk(len(request_ids)) * len(captured.layers)
        task = self.executor.submit(self._write, captured, request_ids, host, event, fields)
        self.pending.append((task, slots, slot))

    def submit_native(self, captured, request_ids, tokens, width, submit_ns):
        captured.finish(())
        self.prepare(captured.table)
        key = SimpleNamespace(request_capacity=len(request_ids), token_capacity=tokens,
                              max_query_len=width, query_profile="native_decode")
        self.submit(captured, key, request_ids, torch.npu.current_stream(), submit_ns)

    def _write(self, captured, request_ids, host, event, fields):
        event.synchronize()
        if "total_topk" in fields:
            # Count a shared plan once per consuming layer. Ignore padded requests.
            per_plan = host.numpy()[:, : len(request_ids)].sum(axis=1)
            misses = sum(int(per_plan[row]) for row, *_ in captured.layers.values())
            total = fields["total_topk"]
            fields["local_miss_topk"] = misses
            group_misses = misses
            if self.counter_store is not None:
                # Only this background thread uses these keys. The last DCP writer
                # prints the cluster sum. No collective or barrier on the replay stream.
                batch = str(fields["forward"])
                self.counter_store.add(batch + "/miss", misses)
                last = self.counter_store.add(batch + "/ranks", 1) == fields["dcp_size"]
                group_misses = int(self.counter_store.get(batch + "/miss")) if last else None
                if last:
                    self.counter_store.delete_key(batch + "/miss")
                    self.counter_store.delete_key(batch + "/ranks")
            if group_misses is not None:
                ratio = 100.0 * group_misses / total if total else 0.0
                logger.info(
                    "[SFA_MISS] dp=%d tp=%d dcp_size=%d forward=%d miss_topk=%d total_topk=%d load_pct=%.3f",
                    fields["dp_rank"], fields["tp_rank"], fields["dcp_size"], fields["forward"],
                    group_misses, total, ratio,
                )
                fields.update(miss_topk=group_misses, load_pct=ratio)
        if self.output is not None:
            fields.update(captured.record(host, request_ids))
            self.output.write(json.dumps(fields, separators=(",", ":")) + "\n")

    def clear(self):
        try:
            while self.pending:
                self._reclaim()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                if self.output is not None:
                    self.output.close()
                self.executor = self.output = None
            self.free.clear()
