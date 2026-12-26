# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Summarize single-stream, one-kernel-per-call msprof traces. No third-party dependencies."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


def ub_plan(log):
    expected = [
        (r, n, (r + p) % 3)
        for r in range(5)
        for n in (64, 512, 4096, 8192)
        for p in range(3)
    ]
    verified = [
        tuple(map(int, line.split()[1:]))
        for line in log.read_text().splitlines()
        if line.startswith("verified ")
    ]
    if verified != expected:
        raise ValueError("missing or out-of-order UB verification")
    return {
        "op": "ub_path",
        "skip": 10,
        "samples": 30,
        "order": [
            f"{n}/{('scalar', 'tile_barrier', 'batch')[mode]}"
            for _, n, mode in expected
        ],
    }


def summarize(path, plan):
    skip, count = plan["skip"], plan["samples"]
    order = plan["order"]
    if not (
        type(skip) is int
        and skip >= 0
        and type(count) is int
        and count > 0
        and isinstance(order, list)
        and order
        and all(isinstance(k, str) and k for k in order)
    ):
        raise ValueError("invalid sampling plan")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    size = skip + count
    if len(rows) != size * len(order) or any(r["Op Name"] != plan["op"] for r in rows):
        raise ValueError("unexpected task count or operation")
    streams = {(r["Device_id"], r["Stream ID"]) for r in rows}
    if len(streams) != 1:
        raise ValueError("mixed devices or streams")
    times = [float(r["Task Start Time(us)"]) for r in rows]
    if not all(map(math.isfinite, times)) or times != sorted(times):
        raise ValueError("invalid task order")
    groups = {}
    shapes = {}
    for i, label in enumerate(order):
        lo = i * size
        hi = lo + size
        batch = rows[lo:hi]
        for row in batch:
            shape = tuple(
                row[k]
                for k in (
                    "Input Shapes",
                    "Input Data Types",
                    "Output Shapes",
                    "Block Num",
                )
            )
            if shapes.setdefault(label, shape) != shape:
                raise ValueError(f"shape or launch changed within {label}")
            duration = float(row["Task Duration(us)"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid duration")
        groups.setdefault(label, []).append(
            median(float(r["Task Duration(us)"]) for r in batch[skip:])
        )
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "device": rows[0]["Device_id"],
        "op": plan["op"],
        "skip": skip,
        "samples": count,
        "results": {
            k: {
                "group_medians_us": [round(x, 6) for x in seq],
                "median_us": round(median(seq), 6),
            }
            for k, seq in groups.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--plan", type=Path)
    choice.add_argument("--ub-log", type=Path)
    args = p.parse_args()
    try:
        plan = (
            ub_plan(args.ub_log) if args.ub_log else json.loads(args.plan.read_text())
        )
        print(json.dumps(summarize(args.csv, plan), indent=2))
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        sys.exit(f"BLOCKED: {exc}")


if __name__ == "__main__":
    main()
