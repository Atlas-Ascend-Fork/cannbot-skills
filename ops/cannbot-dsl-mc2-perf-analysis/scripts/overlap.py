# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Union and intersect measured time intervals from one rank and one invocation."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path


def union(intervals):
    merged = []
    for left, right in sorted(intervals):
        if not merged or merged[-1][1] < left:
            merged.append((left, right))
        else:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
    return merged


def intersect(a, b):
    i = j = 0
    spans = []
    while i < len(a) and j < len(b):
        left = max(a[i][0], b[j][0])
        right = min(a[i][1], b[j][1])
        if right > left:
            spans.append((left, right))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return spans


def duration(spans):
    return math.fsum(b - a for a, b in spans)


def window(t, d):
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (t, d)):
        raise ValueError("expected finite timestamp and duration")
    if d <= 0 or not math.isfinite(t + d) or t + d <= t:
        raise ValueError("invalid duration")
    return t, t + d


def pipe(trace, a, b):
    if not a or not b or a == b:
        raise ValueError("select two distinct pipe names")
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    tracks = defaultdict(list)
    pids = defaultdict(set)
    for event in events:
        if event.get("ph") != "X" or event.get("dur") == 0:
            continue
        if event.get("name", "").startswith("MarkStamp"):
            continue
        name = event.get("tid", event.get("name"))
        tracks[name].append(window(event["ts"], event["dur"]))
        pids[name].add(str(event["pid"]))
    if not tracks.get(a) or not tracks.get(b):
        raise ValueError("requested pipe missing from trace")
    x, y = union(tracks[a]), union(tracks[b])
    return {
        "scope": "observed_pipes_only",
        "time_unit": "trace_native",
        "events": {k: len(v) for k, v in tracks.items()},
        "observed_pids": {k: sorted(v) for k, v in pids.items()},
        "active_union": {a: duration(x), b: duration(y)},
        "simultaneous": duration(intersect(x, y)),
        "communication_overlap": None,
    }


def stages(doc):
    required = ("case_id", "rank", "iteration", "clock_id", "source")
    identity = {k: doc[k] for k in required}
    if any(
        not isinstance(doc[k], str) or not doc[k].strip()
        for k in ("case_id", "clock_id", "source")
    ):
        raise ValueError("missing case, clock domain or attribution source")
    if any(type(doc[k]) is not int or doc[k] < 0 for k in ("rank", "iteration")):
        raise ValueError("invalid rank or iteration")
    groups = {"compute": [], "communication": [], "wait": []}
    for row in doc["intervals"]:
        if any(row.get(k, doc[k]) != doc[k] for k in required):
            raise ValueError("mixed invocation or clock domain")
        groups[row["kind"]].append(window(row["start_us"], row["duration_us"]))
    c, m, w = (union(groups[k]) for k in ("compute", "communication", "wait"))
    if not c or not m:
        raise ValueError("both attributed computation and communication are required")
    overlap = duration(intersect(c, m))
    return dict(
        scope="attributed_intervals",
        **identity,
        compute_us=duration(c),
        communication_us=duration(m),
        simultaneous_us=overlap,
        communication_without_compute_us=duration(m) - overlap,
        communication_overlap_fraction=overlap / duration(m),
        observed_wait_us=duration(w) if w else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pipe", "stages"))
    parser.add_argument("file", type=Path)
    parser.add_argument("--pipes", nargs=2, default=["CUBE", "MTE2"])
    args = parser.parse_args()
    try:
        opener = gzip.open if args.file.suffix == ".gz" else open
        with opener(args.file, "rt", encoding="utf-8") as f:
            data = json.load(f)
        answer = pipe(data, *args.pipes) if args.mode == "pipe" else stages(data)
        print(json.dumps(answer, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as e:
        parser.error(str(e))
