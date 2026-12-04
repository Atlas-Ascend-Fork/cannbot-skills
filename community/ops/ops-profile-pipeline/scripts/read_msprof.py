#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# ----------------------------------------------------------------------------------------------------------
"""Strict single-case/stage CSV reduction; never guesses a case-to-stream mapping."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def summarize(path, kernels, warmup=3, samples=5, stream=None):
    if warmup < 0 or samples < 1 or not kernels or len(set(kernels)) != len(kernels):
        raise ValueError("Need unique exact kernel names and valid sample counts")
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = set(reader.fieldnames or [])
        if {"Op Name", "Task Duration(us)", "Stream ID"} <= header:
            name, duration, sid = "Op Name", "Task Duration(us)", "Stream ID"
        elif {"kernel_name", "task_time(us)", "stream_id"} <= header:
            name, duration, sid = "kernel_name", "task_time(us)", "stream_id"
        else:
            raise ValueError("Unsupported CSV schema; no heuristic column guessing")
        rows = list(reader)
    selected = defaultdict(list)
    for row in rows:
        if row[name] in kernels and (stream is None or row[sid] == str(stream)):
            selected[row[name]].append(row)
    if set(selected) != set(kernels):
        raise ValueError("Missing required native stage")
    streams = set()
    devices = set()
    for group in selected.values():
        for r in group:
            streams.add(r[sid])
            devices.add(r.get("Device_id", "unknown"))
    if len(streams) != 1:
        raise ValueError(
            "Multiple streams: choose a known --stream-id; don't infer case order"
        )
    if len(devices) != 1:
        raise ValueError("Multiple device ids in selected stage rows")
    stages = {}
    for kernel in kernels:
        group = selected[kernel]
        if len(group) != warmup + samples:
            raise ValueError(
                f"{kernel}: expected exactly {warmup + samples} rows, got {len(group)}"
            )
        values = [float(r[duration]) for r in group[warmup:]]
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Nonpositive/nonfinite timing")
        # PMU values remain raw. Ratios are not summed or reinterpreted as throughput.
        stages[kernel] = {
            "samples_us": values,
            "mean_us": statistics.mean(values),
            "formal_rows": group[warmup:],
        }
    return {
        "status": "selected_native_stages_only",
        "stream_id": next(iter(streams)),
        "warmup_rows_discarded_per_stage": warmup,
        "samples": samples,
        "stages": stages,
        "total_native_mean_us": sum(s["mean_us"] for s in stages.values()),
        "unselected_row_count": len(rows) - sum(len(v) for v in selected.values()),
        "caveat": "Caller must declare every required stage. Not a replacement for the original benchmark score.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--kernel", action="append", required=True)
    p.add_argument("--stream-id")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=5)
    a = p.parse_args()
    try:
        print(
            json.dumps(
                summarize(a.csv, a.kernel, a.warmup, a.samples, a.stream_id), indent=2
            )
        )
    except (OSError, ValueError, KeyError) as e:
        p.exit(2, f"msprof CSV: {e}\n")


if __name__ == "__main__":
    main()
