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
"""Single-core instruction residency analysis. Never infers PMU service time."""

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import re

CONTROL = {"S", "SCALAR", "SCALARLDST", "FLOWCTRL", "CACHEMISS", "ALL"}
ALIASES = {
    "CUBE": "M",
    "MMA": "M",
    "FIXP": "FIX",
    "VECTOR": "V",
    "FLOWCTRL": "FLOWCTRL",
}


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def length(intervals):
    return sum(b - a for a, b in intervals)


def intersection(left, right):
    # Inputs are disjoint, sorted unions; never multiply overlapping lane durations.
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def is_sync(event):
    name = event["name"].lower()
    return bool(
        re.search(r"(^|[/_])(wait|set)(_|flag)|barrier|^bar$", name)
    ) or event.get("cat") in {"sync", "stall"}


def pipe_name(name):
    last = name.upper().split("/")[-1]
    for prefix in ("MTE1", "MTE2", "MTE3", "FIX"):
        if last.startswith(prefix):
            return prefix
    return ALIASES.get(last, last)


CANN_CORE_PATH = re.compile(r"core(\d+)\.(cubecore|veccore)(\d+)")
# msopprof simulator aggregated trace encodes the core group and pipe in pid/tid
# (pid="core0.veccore0", tid="SCALAR"), while per-core trace.json files use numeric
# pids with process_name metadata for the pipe. Both are selected core-by-core.
MSO_CORE_PID = re.compile(r"^core(\d+)\.(cubecore|veccore)(\d+)$")
# Hardware msprof PipeTrace.json encodes the core group in the event pid instead of
# the file path: groupN.cubecore / groupN.veccore0 / groupN.veccore1, optionally
# prefixed by processN.resultN.deviceN.replayN.
PIPE_TRACE_PID = re.compile(
    r"^(?:process\d+\.result\d+\.device\d+\.replay\d+\.)?"
    r"group(?P<group>\d+)\.(?P<core>cubecore|veccore\d+)$"
)


def pair_be_events(events):
    """Pair msopprof simulator B/E sync events into complete X intervals.

    Aggregated simulator traces emit SET_FLAG/WAIT_FLAG as B/E with an ``id``;
    the elapsed time is a real measured range, so pairing it is not fabrication.
    Unpaired endpoints are rejected instead of being given an invented duration.
    """
    stacks, paired = {}, []
    for index, event in enumerate(events):
        phase = event.get("ph")
        if phase == "X":
            paired.append((index, event))
            continue
        if phase not in {"B", "E"}:
            continue
        key = (event.get("pid"), event.get("tid"), event.get("id"))
        if event.get("id") is None:
            raise ValueError(
                "msopprof simulator B/E event lacks id; cannot pair safely"
            )
        if phase == "B":
            stacks.setdefault(key, []).append((index, event))
            continue
        stack = stacks.get(key)
        if not stack:
            raise ValueError("Unmatched msopprof simulator E event")
        begin_index, begin = stack.pop()
        duration = event.get("ts") - begin.get("ts")
        if duration < 0:
            raise ValueError("Negative B/E interval in msopprof simulator trace")
        packed = dict(begin)
        packed.update(ph="X", dur=duration)
        paired.append((begin_index, packed))
    if any(stacks.values()):
        raise ValueError("Unmatched msopprof simulator B event")
    paired.sort(key=lambda item: item[1].get("ts", 0))
    return paired


def load(paths, engine, core=0, timestamp_unit=None):
    records, sources, auxiliary = [], [], []
    units = set()
    raw_cann_roots = set()
    seen_paths = set()
    for file_index, path in enumerate(map(Path, paths)):
        path = path.resolve(strict=True)
        if path in seen_paths:
            raise ValueError("Duplicate input trace would double-count events")
        seen_paths.add(path)
        data = json.loads(path.read_text())
        events = data.get("traceEvents") if isinstance(data, dict) else data
        if not isinstance(events, list):
            raise ValueError("Expected Chrome traceEvents array")
        meta = [e for e in events if e.get("ph") == "M"]
        processes = {
            e["pid"]: e.get("args", {}).get("name", "")
            for e in meta
            if e.get("name") == "process_name"
        }
        threads = {
            (e["pid"], e.get("tid")): e.get("args", {}).get("name", "")
            for e in meta
            if e.get("name") == "thread_name"
        }
        msopprof = engine == "msopprof-sim"
        raw = (
            CANN_CORE_PATH.search(str(path))
            if engine in {"cann", "msopprof-sim"}
            else None
        )
        # A single PipeTrace.json carries every group; the pid selects one.
        pipe_trace = engine == "cann" and any(
            PIPE_TRACE_PID.fullmatch(str(e.get("pid", "")))
            for e in events
            if e.get("ph") == "X"
        )
        if raw:
            raw_cann_roots.add(str(path.parent.parent))
        elif msopprof:
            raw_cann_roots.add(str(path.parent))
        elif pipe_trace:
            raw_cann_roots.add(str(path))
        unit = timestamp_unit
        if unit is None:
            if engine == "cann":
                unit = (
                    "us"  # Chrome numeric ts/dur; displayTimeUnit is only presentation.
                )
            elif msopprof:
                # Simulator ts/dur are microseconds: span matches the simulator's
                # reported per-core duration/µs, not ns; displayTimeUnit is presentational.
                unit = "us"
            else:
                declared = [
                    e.get("args", {}).get("timestamp_unit")
                    for e in meta
                    if e.get("name") == "simulator_metadata"
                ]
                unit = "cycle" if "simulator_cycle" in declared else None
        if unit not in {"us", "ns", "cycle"}:
            raise ValueError(
                "Unknown numeric timestamp units; provide --timestamp-unit, not displayTimeUnit"
            )
        units.add(unit)
        sources.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "displayTimeUnit": data.get("displayTimeUnit")
                if isinstance(data, dict)
                else None,
            }
        )
        auxiliary.append(
            {"source": str(path), "events": [e for e in events if e.get("ph") != "X"]}
        )
        iterable = pair_be_events(events) if msopprof else enumerate(events)
        for index, original in iterable:
            if original.get("ph") != "X":
                if original.get("ph") in {"B", "E"}:
                    raise ValueError(
                        "B/E trace requires conversion to complete intervals first"
                    )
                continue
            pid, tid = original.get("pid"), original.get("tid")
            if pipe_trace:
                pid_match = PIPE_TRACE_PID.fullmatch(str(pid))
                if not pid_match:
                    raise ValueError(
                        "PipeTrace event pid does not identify a core group"
                    )
                event_core = int(pid_match.group("group"))
                core_name = pid_match.group("core")
                owner = "cube" if core_name == "cubecore" else "vector" + core_name[-1]
                pipe = pipe_name(
                    str(tid if tid is not None else original.get("name", ""))
                )
                lane = owner + "/" + pipe
            elif msopprof:
                pid_match = MSO_CORE_PID.fullmatch(str(pid))
                source = pid_match if pid_match else raw
                if source is None:
                    raise ValueError(
                        "msopprof simulator event lacks core identity in pid/path"
                    )
                event_core = int(source.group(1))
                owner = (
                    "cube"
                    if source.group(2) == "cubecore"
                    else "vector" + source.group(3)
                )
                # Aggregated trace puts the pipe on tid; per-core trace on process_name.
                pipe_token = (
                    str(tid) if isinstance(tid, str) else processes.get(pid, "")
                )
                pipe = pipe_name(pipe_token)
                if not pipe:
                    raise ValueError("msopprof simulator event lacks pipe metadata")
                lane = owner + "/" + pipe
            elif raw:
                event_core = int(raw.group(1))
                owner = (
                    "cube" if raw.group(2) == "cubecore" else "vector" + raw.group(3)
                )
                pipe = pipe_name(processes.get(pid, ""))
                lane = owner + "/" + pipe
            else:
                tag = str(pid) + " " + processes.get(pid, "")
                match = re.search(r"core[- ]?(\d+)", tag, re.I)
                if not match:
                    raise ValueError(
                        "Cannot establish core identity; don't mix launch/host streams"
                    )
                event_core = int(match.group(1))
                lane = threads.get((pid, tid), str(tid))
                pipe = pipe_name(lane)
            if event_core != core:
                continue
            if not pipe or not isinstance(original.get("name"), str):
                raise ValueError("Instruction lacks pipe/name metadata")
            start, duration = original.get("ts"), original.get("dur")
            if (
                any(
                    isinstance(x, bool)
                    or not isinstance(x, (float, int))
                    or not math.isfinite(x)
                    for x in (start, duration)
                )
                or duration < 0
            ):
                raise ValueError("Invalid timestamp/duration")
            records.append(
                {
                    "event": copy.deepcopy(original),
                    "lane": lane,
                    "pipe": pipe,
                    "source": str(path),
                    "source_index": file_index,
                    "event_index": index,
                }
            )
    if len(raw_cann_roots) > 1:
        raise ValueError(
            "Different raw CANN launch roots; select exactly one launch/core group"
        )
    if len(units) != 1 or not records:
        raise ValueError("Mixed units or no instructions for selected core")
    return records, sources, auxiliary, units.pop()


def analyze(records, unit):
    groups, work = defaultdict(list), defaultdict(list)
    for row in records:
        e = row["event"]
        groups[row["pipe"]].append((e["ts"], e["ts"] + e["dur"]))
        if not is_sync(e):
            work[row["pipe"]].append((e["ts"], e["ts"] + e["dur"]))
    unions = {p: union(v) for p, v in groups.items()}
    work_unions = {p: union(v) for p, v in work.items()}
    start = min(r["event"]["ts"] for r in records)
    end = max(r["event"]["ts"] + r["event"]["dur"] for r in records)
    span = end - start
    overlaps = {}
    for other in ("MTE1", "FIX", "V"):
        a, b = work_unions.get("M", []), work_unions.get(other, [])
        overlap = intersection(a, b)
        overlaps["M-" + other] = {
            "intersection": overlap,
            "fraction_of_M": overlap / length(a) if length(a) else None,
        }
    mma = union(
        [
            (r["event"]["ts"], r["event"]["ts"] + r["event"]["dur"])
            for r in records
            if r["pipe"] == "M" and not is_sync(r["event"])
        ]
    )
    gaps = []
    for previous, following in zip(mma, mma[1:]):
        left, right = previous[1], following[0]
        if right > left:
            gaps.append(
                {
                    "start": left,
                    "end": right,
                    "duration": right - left,
                    "overlapping_residency": {
                        p: intersection([[left, right]], u) for p, u in unions.items()
                    },
                    "cause": "unknown_without_dependency_or_probe",
                }
            )
    waits = [
        dict(
            name=r["event"]["name"],
            lane=r["lane"],
            start=r["event"]["ts"],
            duration=r["event"]["dur"],
            args=r["event"].get("args", {}),
        )
        for r in records
        if "wait" in r["event"]["name"].lower() or r["event"].get("cat") == "stall"
    ]
    return {
        "unit": unit,
        "instruction_count": len(records),
        "span": span,
        "by_name": dict(Counter(r["event"]["name"] for r in records)),
        "pipe_residency": {
            p: {
                "union": length(u),
                "fraction_of_span": length(u) / span if span else None,
            }
            for p, u in unions.items()
        },
        "overlaps": overlaps,
        "overlap_policy": "Non-sync instruction intervals only; still residency, not useful service",
        "major_M_gaps": sorted(gaps, key=lambda x: x["duration"], reverse=True)[:10],
        "explicit_waits": sorted(waits, key=lambda x: x["duration"], reverse=True)[:10],
        "scalar_compute_bound": "unknown; occupancy/residency alone cannot distinguish work from wait",
        "interpretation": "Original instruction residency unions/intersections, "
        "not PMU service, exclusive stall or causal proof",
    }


def view(records, sources, auxiliary, core, compute=False):
    lanes = {lane: i + 1 for i, lane in enumerate(sorted({r["lane"] for r in records}))}
    events = [
        {
            "ph": "M",
            "name": "process_name",
            "pid": 1,
            "tid": 0,
            "args": {"name": f"core{core}"},
        }
    ]
    events.extend(
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": i, "args": {"name": lane}}
        for lane, i in lanes.items()
    )
    hidden = 0
    for r in records:
        e = copy.deepcopy(r["event"])
        if compute and (r["pipe"] in CONTROL or is_sync(e)):
            hidden += 1
            continue
        e.setdefault("args", {}).update(
            _source=r["source"], _original_pid=e.get("pid"), _original_tid=e.get("tid")
        )
        e.update(pid=1, tid=lanes[r["lane"]])
        events.append(e)
    return {
        "traceEvents": events,
        "sources": sources,
        "source_auxiliary_events": auxiliary,
        "view": "compute_visibility_only"
        if compute
        else "all_selected_instruction_intervals",
        "hidden_instruction_count": hidden,
        "policy": "Names, args, PC, ts/dur unchanged. Auxiliary metadata/counters/flows "
        "retained as provenance, not rendered/remapped.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--engine", choices=("cann", "tilelang", "msopprof-sim"), required=True
    )
    p.add_argument("--trace", action="append", type=Path, required=True)
    p.add_argument("--core", type=int, default=0)
    p.add_argument("--timestamp-unit", choices=("us", "ns", "cycle"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.output.exists() or a.output.is_symlink() or a.core < 0:
            raise ValueError("Output must be new and core id nonnegative")
        rows, sources, aux, unit = load(a.trace, a.engine, a.core, a.timestamp_unit)
        report = analyze(rows, unit)
        a.output.mkdir(parents=True)
        for name, data in (
            ("all.json", view(rows, sources, aux, a.core)),
            ("compute.json", view(rows, sources, aux, a.core, True)),
            ("summary.json", {**report, "engine": a.engine, "sources": sources}),
        ):
            with (a.output / name).open("x") as out:
                json.dump(data, out, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(2, f"trace analysis: {e}\n")


if __name__ == "__main__":
    main()
