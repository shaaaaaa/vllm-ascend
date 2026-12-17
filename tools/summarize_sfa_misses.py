#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read rank-local SFA miss JSONL. Accept a file or the capture directory."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_rank(source, dp, tp, forward):
    if source.is_dir():
        matches = sorted(source.glob(f"miss-dp{dp}-tp{tp}-*.jsonl"))
        if len(matches) != 1:
            raise ValueError(f"{source}: found {len(matches)} files for DP{dp}/TP{tp}. Pass the worker's JSONL file.")
        source = matches[0]
    totals = defaultdict(lambda: [0, 0, 0])
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            if forward is not None and rec["forward"] != forward:
                continue
            layers = rec["layers"]
            key = (rec["query_profile"], rec["max_query_len"], rec["token_capacity"], len(rec["request_ids"]))
            count = totals[key]
            count[0] += 1
            count[1] += sum(layer["miss_topk"] for layer in layers)
            count[2] += rec["total_kv_bytes"]
            if forward is not None:
                print(
                    f"{source.name} forward={forward} DCP={rec['dcp_size']} type={rec['prefetch_type']} "
                    f"requests={len(rec['request_ids'])} total_KV_bytes={rec['total_kv_bytes']}"
                )
                lanes_label = ("logical_misses_per_request" if "logical_miss_topk" in rec else "misses_per_request")
                print("layer  path           miss_topk       KV_bytes   ID_D2H_bytes  padding_misses ", lanes_label)
                for layer in layers:
                    lanes = rec["plan_misses_per_request"][layer["plan"]]
                    print(
                        f"{layer['layer']:>5}  {layer['path']:<12}  {layer['miss_topk']:>9}  "
                        f"{layer['kv_bytes']:>13}  {layer['miss_id_d2h_bytes']:>13}  "
                        f"{layer['padding_miss_topk']:>14}  {lanes}"
                    )
    if not totals:
        raise ValueError(f"{source}: no matching live forwards (selection={forward})")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, nargs="?")
    parser.add_argument("--dp-rank", type=int, default=0)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--forward", type=int, help="Print every layer of one worker-local target forward")
    args = parser.parse_args()
    sources = [args.first] if args.second is None else [args.first, args.second]
    try:
        runs = [read_rank(path, args.dp_rank, args.tp_rank, args.forward) for path in sources]
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print("profile/max_q/tokens/requests     forwards, miss_layer_rows/forward, KV_MiB/forward (in input order)")
    for key in sorted(set().union(*runs)):
        columns = []
        sizes = []
        for run in runs:
            if key not in run:
                columns.append("missing")
                continue
            forwards, rows, nbytes = run[key]
            sizes.append(nbytes / forwards)
            columns.append(f"{forwards:4d} {rows / forwards:10.1f} {sizes[-1] / 2**20:10.3f}")
        ratio = f"   bytes second/first={sizes[1] / sizes[0]:.3f}x" if len(sizes) == 2 and sizes[0] else ""
        print(f"{'/'.join(map(str, key)):32} {'  |  '.join(columns)}{ratio}")
    if len(runs) == 2:
        first, second = runs
        common = first.keys() & second.keys()
        matched = sum(first[key][0] for key in common)
        first_bytes = sum(first[key][2] for key in common)
        if first_bytes:
            weighted_bytes = sum(first[key][0] * second[key][2] / second[key][0] for key in common)
            print(
                f"Weighted by first run, matched {matched}/{sum(row[0] for row in first.values())} forwards: "
                f"{first_bytes / matched / 2**20:.3f} -> {weighted_bytes / matched / 2**20:.3f} KV MiB/forward, "
                f"bytes second/first={weighted_bytes / first_bytes:.3f}x"
            )


if __name__ == "__main__":
    main()
