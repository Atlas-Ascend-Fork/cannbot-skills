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
"""Causal pipeline metrics for msopprof simulator traces.

The key difference from plain pipe residency is that this module reports
*gaps between intervals of the same pipe*, the sync waits that overlap those
gaps, and the producer/consumer pair recorded by SET_FLAG/WAIT_FLAG.  It does
not convert residency into PMU service time, does not infer a cause from a
visual gap, and never claims whole-kernel or cross-core behaviour from a
single-core trace.

Input is the record list produced by ``analyze_trace.load()``; attachment is
optional and only used to enrich instruction/source hotspots.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

SYNC_RE = re.compile(r"(^|[/_])(wait|set)(_|flag)|barrier|^bar$", re.I)
DETAIL_RE = re.compile(r"(\w+):([^,]+)")

COMPUTE_PIPES = ("M", "V", "FIX")
MTE_PIPES = ("MTE1", "MTE2", "MTE3")
CONTROL_PIPES = ("SCALAR", "SCALARLDST", "FLOWCTRL", "ALL", "CACHEMISS")

LIMITS = [
    "Single selected core/launch: cannot prove global tail or inter-core imbalance.",
    "Interval residency is not PMU service time or exclusive stall.",
    "Scalar residency mixes real scalar work with wait/issue back-pressure.",
    "A gap with a waiting consumer is a dependency clue, not a unique root cause.",
    "Hotspot and sync-pair totals sum across the selected core's lanes; "
    "parallel Vector subcores can make them exceed the span.",
]


def _is_sync(event: dict) -> bool:
    return bool(SYNC_RE.search(str(event.get("name", ""))))


def _union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def _length(intervals) -> float:
    return sum(end - start for start, end in intervals)


def _intersection(left, right) -> float:
    total = 0.0
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def _intervals(records, pipes, include_sync=False):
    return [
        (row["event"]["ts"], row["event"]["ts"] + row["event"]["dur"])
        for row in records
        if row["pipe"] in pipes and (include_sync or not _is_sync(row["event"]))
    ]


def _busy(records, pipes):
    return _union(_intervals(records, set(pipes)))


def _gaps(merged, span_start, span_end):
    """Internal gaps only; head/tail are reported separately."""
    result = []
    for previous, following in zip(merged, merged[1:]):
        start, end = previous[1], following[0]
        if end > start:
            result.append([start, end])
    return result


def _parse_detail(detail: str) -> dict:
    return {key: value.strip() for key, value in DETAIL_RE.findall(str(detail or ""))}


def _sync_pairs(records):
    """Group WAIT_FLAG by (producer, consumer, flag) using the recorded detail."""
    waits = []
    for row in records:
        event = row["event"]
        if "WAIT" not in str(event.get("name", "")).upper():
            continue
        detail = _parse_detail(event.get("args", {}).get("detail", ""))
        waits.append(
            {
                "name": event.get("name"),
                "lane": row["lane"],
                "start": event["ts"],
                "duration": event["dur"],
                "producer": detail.get("PIPE"),
                "consumer": detail.get("TRIGGERPIPE"),
                "flag_id": detail.get("FLAGID"),
                "pc": event.get("args", {}).get("pc_addr"),
            }
        )
    grouped = {}
    for item in waits:
        key = (item["producer"], item["consumer"], item["flag_id"])
        entry = grouped.setdefault(
            key,
            {
                "producer": item["producer"],
                "consumer": item["consumer"],
                "flag_id": item["flag_id"],
                "count": 0,
                "total_us": 0.0,
                "max_us": 0.0,
                "pc": item["pc"],
            },
        )
        entry["count"] += 1
        entry["total_us"] += item["duration"]
        entry["max_us"] = max(entry["max_us"], item["duration"])
    pairs = sorted(grouped.values(), key=lambda entry: entry["total_us"], reverse=True)
    top = sorted(waits, key=lambda item: item["duration"], reverse=True)[:5]
    return pairs, top


def _attach_instr(records, simulator_dirs):
    """Aggregate instr_exe.csv across the selected core's lanes (Cube + Vectors).

    The simulator writes one CSV per lane; a lane's rows are already aggregated
    by instruction. Summing across the selected core's lanes ranks hotspots
    without mixing in other cores. Fall back to trace events if CSVs are absent.
    """
    merged, sources = {}, []
    for directory in simulator_dirs:
        for path in sorted(Path(directory).rglob("*instr_exe*.csv")):
            try:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
            except OSError:
                continue
            if rows:
                sources.append(str(path))
            for row in rows:
                try:
                    key = (row.get("instr", ""), row.get("pipe", ""))
                    entry = merged.setdefault(
                        key,
                        {
                            "instruction": key[0],
                            "pipe": key[1],
                            "call_count": 0,
                            "cycles": 0,
                            "running_us": 0.0,
                            "detail": (row.get("detail") or "")[:160],
                        },
                    )
                    entry["call_count"] += int(float(row.get("call_count") or 0))
                    entry["cycles"] += int(float(row.get("cycles") or 0))
                    entry["running_us"] += float(row.get("running_time(us)") or 0.0)
                except ValueError:
                    continue
    if merged:
        return {
            "source": "; ".join(sources),
            "instructions": sorted(
                merged.values(), key=lambda item: item["running_us"], reverse=True
            )[:10],
        }

    aggregates = {}
    for row in records:
        event = row["event"]
        if _is_sync(event):
            continue
        key = (event.get("name", ""), row["pipe"])
        entry = aggregates.setdefault(
            key,
            {
                "instruction": key[0],
                "pipe": key[1],
                "call_count": 0,
                "cycles": None,
                "running_us": 0.0,
            },
        )
        entry["call_count"] += 1
        entry["running_us"] += event.get("dur", 0.0)
    return {
        "source": "trace_aggregate",
        "instructions": sorted(
            aggregates.values(), key=lambda item: item["running_us"], reverse=True
        )[:10],
    }


def _attach_code(simulator_dirs):
    for directory in simulator_dirs:
        for path in sorted(Path(directory).rglob("*code_exe*.csv")):
            try:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
            except OSError:
                continue
            lines = []
            for row in rows:
                try:
                    lines.append(
                        {
                            "code": (row.get("code") or "").strip(),
                            "call_count": int(float(row.get("call_count") or 0)),
                            "cycles": int(float(row.get("cycles") or 0)),
                            "running_us": float(row.get("running_time(us)") or 0.0),
                        }
                    )
                except ValueError:
                    continue
            if lines:
                return {
                    "source": str(path),
                    "lines": sorted(
                        lines, key=lambda item: item["running_us"], reverse=True
                    )[:10],
                }
    return {
        "source": None,
        "lines": [],
        "reason": "no code_exe rows (rebuild kernel with -g for source mapping)",
    }


def _classify(metrics, representative_ok):
    compute = metrics["compute"]
    mte2 = metrics["busy"].get("MTE2", {}).get("coverage_pct", 0.0)
    mte3 = metrics["busy"].get("MTE3", {}).get("coverage_pct", 0.0)
    vector = metrics["busy"].get("V", {}).get("coverage_pct", 0.0)
    scalar = metrics["scalar"]["coverage_pct"]
    overlap = metrics["overlap"]["compute_mte_fraction"]
    gap_pct = metrics["gaps"]["compute"]["pct_of_span"]
    wait_pct = metrics["waits"]["pct_of_span"]
    compute_pct = compute["coverage_pct"]

    if not representative_ok:
        return (
            "near_optimal",
            "mixed_unknown",
            0.30,
            "short kernel dominated by startup/drain; rerun a steady-state case before attribution",
        )
    if wait_pct >= 30.0 and overlap < 0.10:
        producer = (
            metrics["sync_pairs"][0]["producer"] if metrics["sync_pairs"] else "unknown"
        )
        return (
            "no_overlap",
            "insufficient_supply_or_overlap",
            0.65,
            f"sync waits {wait_pct:.0f}% of span with producer {producer}; compute/MTE overlap {100 * overlap:.0f}%",
        )
    if compute_pct >= 70.0 and gap_pct < 20.0:
        pipe = (
            "V"
            if vector >= (metrics["busy"].get("M", {}).get("coverage_pct", 0.0))
            else "M"
        )
        diagnosis = "inefficient_vector" if pipe == "V" else "inefficient_cube"
        return (
            "compute_bound",
            diagnosis,
            0.65,
            f"{pipe} active {compute_pct:.0f}% of span with only {gap_pct:.0f}% internal gap",
        )
    if compute_pct < 70.0 and gap_pct >= 25.0 and mte2 >= 10.0 and overlap < 0.10:
        return (
            "no_overlap",
            "insufficient_supply_or_overlap",
            0.60,
            f"compute gaps {gap_pct:.0f}% of span, MTE2 active {mte2:.0f}%, overlap {100 * overlap:.0f}%",
        )
    bars = metrics.get("sync_bars") or {}
    if compute_pct < 70.0 and gap_pct >= 30.0 and bars.get("count", 0) >= 50:
        return (
            "partial_overlap",
            "insufficient_supply_or_overlap",
            0.45,
            f"{bars['count']} BAR instructions with compute gaps {gap_pct:.0f}% of span; "
            "check whether each barrier guards a real cross-pipe dependency",
        )
    if mte2 >= 50.0 and compute_pct < 40.0:
        return (
            "mte2_stall",
            "inefficient_mte",
            0.55,
            f"MTE2 active {mte2:.0f}% while compute {compute_pct:.0f}%",
        )
    if mte3 >= 50.0 and compute_pct < 40.0:
        return (
            "mte3_stall",
            "inefficient_mte",
            0.55,
            f"MTE3 active {mte3:.0f}% while compute {compute_pct:.0f}%",
        )
    if scalar >= 35.0 and scalar >= max(vector, mte2, mte3):
        return (
            "scalar_loading",
            "inefficient_vector",
            0.45,
            f"scalar/SCALARLDST active {scalar:.0f}%; residency alone cannot separate work from wait",
        )
    return (
        "balanced",
        "mixed_unknown",
        0.35,
        "no dominant gap, residency or wait signal",
    )


def analyze(records, unit, span=None, simulator_dirs=None):
    """Build the simulator evidence block from analyze_trace records."""
    simulator_dirs = [Path(path) for path in (simulator_dirs or [])]
    if not records:
        raise ValueError("no simulator records")

    all_intervals = [
        (row["event"]["ts"], row["event"]["ts"] + row["event"]["dur"])
        for row in records
    ]
    span_start = min(start for start, _ in all_intervals)
    span_end = max(end for _, end in all_intervals)
    span = float(span or (span_end - span_start))
    if span <= 0:
        raise ValueError("non-positive simulator span")

    pipes = sorted({row["pipe"] for row in records})
    busy = {}
    for pipe in pipes:
        merged = _busy(records, (pipe,))
        busy[pipe] = {
            "active_us": _length(merged),
            "coverage_pct": 100.0 * _length(merged) / span,
            "interval_count": len(merged),
            "first_start": merged[0][0] if merged else None,
            "last_end": merged[-1][1] if merged else None,
        }

    compute_pipe = (
        "M"
        if busy.get("M", {}).get("active_us", 0.0)
        >= busy.get("V", {}).get("active_us", 0.0)
        else "V"
    )
    compute_union = _busy(records, COMPUTE_PIPES)
    compute = {
        "pipes": [
            pipe for pipe in COMPUTE_PIPES if busy.get(pipe, {}).get("active_us")
        ],
        "pipe": compute_pipe,
        "active_us": _length(compute_union),
        "coverage_pct": 100.0 * _length(compute_union) / span,
        "first_start": compute_union[0][0] if compute_union else None,
        "last_end": compute_union[-1][1] if compute_union else None,
    }
    mte_union = _busy(records, MTE_PIPES)
    mte2_union = _busy(records, ("MTE2",))
    mte3_union = _busy(records, ("MTE3",))
    scalar_union = _busy(records, ("SCALAR", "SCALARLDST"))
    wait_union = _union(
        [
            (row["event"]["ts"], row["event"]["ts"] + row["event"]["dur"])
            for row in records
            if _is_sync(row["event"])
        ]
    )

    compute_gaps = _gaps(compute_union, span_start, span_end)
    enriched_gaps = []
    for start, end in sorted(
        compute_gaps, key=lambda item: item[1] - item[0], reverse=True
    )[:5]:
        during = {}
        for pipe in ("MTE2", "MTE3", "SCALAR", "SCALARLDST"):
            value = _intersection([[start, end]], _busy(records, (pipe,)))
            if value > 0:
                during[pipe] = value
        enriched_gaps.append(
            {
                "start": start,
                "end": end,
                "duration": end - start,
                "during_us": during,
                "wait_us": _intersection([[start, end]], wait_union),
            }
        )

    overlap = {
        "compute_mte_us": _intersection(compute_union, mte_union),
        "compute_mte2_us": _intersection(compute_union, mte2_union),
        "compute_mte3_us": _intersection(compute_union, mte3_union),
        "mte2_mte3_us": _intersection(mte2_union, mte3_union),
    }
    compute_active = _length(compute_union)
    mte_active = _length(mte_union)
    overlap["compute_mte_fraction"] = (
        overlap["compute_mte_us"] / compute_active if compute_active else 0.0
    )
    overlap["mte_matched_by_compute_fraction"] = (
        overlap["compute_mte_us"] / mte_active if mte_active else 0.0
    )

    bar_rows = []
    for row in records:
        if str(row["event"].get("name", "")).startswith("BAR"):
            bar_rows.append(row)
    sync_pairs, top_waits = _sync_pairs(records)
    head_tail = {
        "head_us": (compute["first_start"] - span_start)
        if compute["first_start"] is not None
        else None,
        "tail_us": (span_end - compute["last_end"])
        if compute["last_end"] is not None
        else None,
        "first_compute_us": compute["first_start"],
        "last_compute_end_us": compute["last_end"],
    }
    head_tail["head_tail_pct"] = (
        100.0 * ((head_tail["head_us"] or 0.0) + (head_tail["tail_us"] or 0.0)) / span
    )

    metrics = {
        "span": span,
        "busy": busy,
        "compute": compute,
        "scalar": {
            "active_us": _length(scalar_union),
            "coverage_pct": 100.0 * _length(scalar_union) / span,
        },
        "overlap": overlap,
        "gaps": {
            "compute": {
                "total_us": sum(end - start for start, end in compute_gaps),
                "pct_of_span": 100.0
                * sum(end - start for start, end in compute_gaps)
                / span,
                "max_us": max(
                    (end - start for start, end in compute_gaps), default=0.0
                ),
                "count": len(compute_gaps),
                "top": enriched_gaps,
            }
        },
        "waits": {
            "total_us": _length(wait_union),
            "pct_of_span": 100.0 * _length(wait_union) / span,
        },
        "sync_pairs": sync_pairs,
        "sync_bars": {
            "count": len(bar_rows),
            "total_us": sum(row["event"].get("dur", 0.0) for row in bar_rows),
        },
        "top_waits": top_waits,
        "head_tail": head_tail,
    }

    representative_ok = span >= 20.0 and head_tail["head_tail_pct"] < 40.0
    raw, diagnosis, confidence, note = _classify(metrics, representative_ok)
    if not representative_ok:
        confidence = min(confidence, 0.30)

    hotspots = _attach_instr(records, simulator_dirs)
    code = _attach_code(simulator_dirs)
    metrics["hotspots"] = hotspots
    metrics["code"] = code
    metrics["representative"] = {
        "ok": representative_ok,
        "span_us": span,
        "head_tail_pct": head_tail["head_tail_pct"],
        "rule": "span >= 20us and compute head+tail < 40% of span",
    }

    chain = []
    chain.append(
        f"core span {span:.2f}{unit}; compute({compute_pipe}) {compute['coverage_pct']:.1f}%, "
        f"MTE2 {busy.get('MTE2', {}).get('coverage_pct', 0.0):.1f}%, "
        f"MTE3 {busy.get('MTE3', {}).get('coverage_pct', 0.0):.1f}%, "
        f"scalar {metrics['scalar']['coverage_pct']:.1f}%"
    )
    chain.append(
        f"compute/MTE overlap {100 * overlap['compute_mte_fraction']:.1f}% of compute; "
        f"internal compute gaps {metrics['gaps']['compute']['pct_of_span']:.1f}% of span"
    )
    if sync_pairs:
        top = sync_pairs[0]
        chain.append(
            f"top sync pair {top['producer']}->{top['consumer']} flag {top['flag_id']}: "
            f"{top['count']} waits, {top['total_us']:.2f}{unit} total"
        )
    if code["lines"]:
        chain.append(
            f"source hotspot: {code['lines'][0]['code']} ({code['lines'][0]['running_us']:.2f}{unit})"
        )
    elif hotspots["instructions"]:
        top = hotspots["instructions"][0]
        chain.append(
            f"instruction hotspot: {top['instruction']}/{top['pipe']} "
            f"({top['running_us']:.2f}{unit}, {top['call_count']} calls)"
        )
    if not representative_ok:
        chain.append(
            "case is startup/drain dominated; do not attribute a steady-state bottleneck"
        )

    return {
        "schema": "msopprof-sim/v1",
        "unit": unit,
        "span": span,
        "metrics": metrics,
        "classification": {
            "raw_bottleneck": raw,
            "component_diagnosis": diagnosis,
            "confidence": confidence,
            "diagnosis_note": note,
        },
        "causal_chain": chain,
        "limitations": LIMITS,
    }
