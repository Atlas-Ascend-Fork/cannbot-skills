# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Import a single msOpProf track class with explicitly verified queue templates."""

import json
from pathlib import Path

from correlation import correlate
from dataset import file_hash, require, unique


def attach_events(report, profile, config, asc=None, source=None):
    """Each template cell is [PC offset, instance ID]. Path order must be justified."""
    folder = Path(profile)

    def one(name):
        matches = list(folder.rglob(name))
        require(len(matches) == 1, "need one " + name)
        return matches[0]

    binary = one("aicore_binary.o")
    image = file_hash(binary)
    trace = one("trace.json")
    meta = report["meta"]
    require(
        image == meta.get("image") == config["image"]
        and config["capture"] == meta["capture"]
        and config["call"] == meta["call"],
        "capture or binary mismatch",
    )
    require(
        config["mode"] == meta["mode"] and config["mode"] in ("same_capture", "replay"),
        "mode mismatch",
    )
    require(
        config.get("basis") and config.get("trace_hash") == file_hash(trace),
        "unverified trace or schedule",
    )
    base = int(one("pc_start_addr.txt").read_text().strip(), 0)
    records = json.loads(trace.read_text())["traceEvents"]
    instances = unique(report["instances"])
    templates = {}
    for block, path in config["paths"].items():
        for _, row_id in path:
            row = instances[row_id]
            require(
                row["block"] == int(block)
                and row["rank"] == config["rank"]
                and row["launch"] == config["launch"],
                "wrong template owner",
            )
        templates[block] = path
    selected = []
    for i, e in enumerate(records):
        if e.get("ph") != "X" or e.get("tid") != config["pipe"]:
            continue
        pc = e.get("args", {}).get("pc_addr")
        require(pc, "no PC on this track; preserve aggregate Pipe evidence separately")
        selected.append(dict(e, offset=int(pc, 0) - base, record=i))
    links = correlate(
        selected,
        templates,
        image,
        config["image"],
        config["ticks_per_ts"],
        config["mode"],
    )
    require(bool(asc) == bool(source), "supply both generated and DSL source")
    if asc:
        from compiler_map import mappings

        resolve = mappings(asc, source, config)
    prefix = len(report["correlations"])
    for row in links:
        event = selected[int(row["id"])]
        if asc:
            row["source"] = resolve(event)
        row.update(
            record=event["record"],
            id=str(prefix + int(row["id"])),
            trace_hash=config["trace_hash"],
            schedule_basis=config["basis"],
            ts=event["ts"],
            pipe=config["pipe"],
            time_unit=config["time_unit"],
        )
    report["correlations"].extend(links)
    return report


def pipe_summary(profile, image, trace_hash, time_unit, capture):
    """Preserve an aggregate Pipe run as a separate evidence record."""
    folder = Path(profile)
    objects = list(folder.rglob("aicore_binary.o"))
    traces = list(folder.rglob("trace.json"))
    require(
        len(objects) == len(traces) == 1
        and file_hash(objects[0]) == image
        and file_hash(traces[0]) == trace_hash,
        "unverified Pipe recording",
    )
    tracks = {}
    for event in json.loads(traces[0].read_text())["traceEvents"]:
        if event.get("ph") != "X":
            continue
        require(event["dur"] >= 0, "negative duration")
        intervals = tracks.setdefault((event["pid"], event["tid"]), [])
        intervals.append((event["ts"], event["ts"] + event["dur"]))
    rows = []
    for (pid, pipe), intervals in sorted(tracks.items()):
        merged = []
        for left, right in sorted(intervals):
            if not merged or left > merged[-1][1]:
                merged.append([left, right])
            else:
                merged[-1][1] = max(right, merged[-1][1])
        rows.append(
            dict(
                pid=pid,
                pipe=pipe,
                count=len(intervals),
                observed_union=sum(b - a for a, b in merged),
                intervals=merged,
            )
        )
    return dict(
        capture=capture,
        image=image,
        trace=trace_hash,
        unit=time_unit,
        tracks=rows,
        mode="independent_pipe",
        instance_assignment="unavailable",
    )
