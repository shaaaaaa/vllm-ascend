# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in, rank-local KV payload accounting for live SFA target replays."""

import json
import os
import socket
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time_ns

import torch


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

    def __init__(self, directory, device, *, dp_rank, tp_rank, dcp_rank, dcp_size, prefetch_type):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"miss-dp{dp_rank}-tp{tp_rank}-{socket.gethostname()}-{os.getpid()}-{time_ns()}.jsonl"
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
        task = self.executor.submit(self._write, captured, request_ids, host, event, fields)
        self.pending.append((task, slots, slot))

    def _write(self, captured, request_ids, host, event, fields):
        event.synchronize()
        fields.update(captured.record(host, request_ids))
        self.output.write(json.dumps(fields, separators=(",", ":")) + "\n")

    def clear(self):
        try:
            while self.pending:
                self._reclaim()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.output.close()
                self.executor = self.output = None
            self.free.clear()
