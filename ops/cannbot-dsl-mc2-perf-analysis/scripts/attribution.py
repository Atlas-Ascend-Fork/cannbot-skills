# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Resolve audited local intervals. An issue marker never proves active work."""

from collections import defaultdict
from decimal import Decimal

from critical_path import check, number, text
from overlap import stages, union, duration, intersect


def intervals(report, rows, spec):
    meta = report["meta"]
    samples = {x["id"]: x for x in report["correlations"]}
    result = {}
    clocks = {}
    for key, tag in spec.get("labels", {}).items():
        row = rows[key]
        rank = row["rank"]
        if "correlation" in tag:
            event = samples[tag["correlation"]]
            check(
                event["status"] == "unique"
                and event["mode"] == "same_capture"
                and event["candidates"] == [key]
                and event["time_unit"] == "us",
                "unverified hardware correlation",
            )
            clock = "trace:" + text(event["trace_hash"])
            check(clocks.setdefault(rank, clock) == clock, "mixed rank clocks")
            check(
                tag["kind"] in ("compute", "wait", "control")
                and number(event["duration"]) > 0,
                "a pipe event cannot establish transfer completion",
            )
            result[key] = dict(
                id=key,
                rank=rank,
                lane=text(tag["lane"]),
                source=text(tag["source"]),
                kind=tag["kind"],
                clock=clock,
                start_us=number(event["ts"]),
                duration_us=event["duration"],
            )
            continue
        check(
            clocks.setdefault(rank, row["clock"]) == row["clock"], "mixed rank clocks"
        )
        check(
            tag["kind"] in ("compute", "transfer", "wait", "control", "latency"),
            "unknown activity kind",
        )
        check(
            row["time_semantics"] == "hardware" and row["end"] > row["start"],
            "require observed hardware span, not a marker",
        )
        source = text(tag["source"])
        scale = 1
        origin = 0
        if meta.get("unit") != "us":
            check(meta.get("unit") == "rank-local ticks", "unsupported time unit")
            origin = meta["origins"][str(rank)]
            scale = number(spec["cycles_per_us"])
            check(scale > 0 and text(spec["frequency_evidence"]), "missing calibration")

        def us(delta, scale=scale):
            return float(Decimal(str(delta)) / Decimal(str(scale)))

        result[key] = dict(
            id=key,
            rank=rank,
            lane=text(tag["lane"]),
            source=source,
            kind=tag["kind"],
            clock=row["clock"],
            start_us=us(row["start"] - origin),
            duration_us=us(Decimal(str(row["end"])) - Decimal(str(row["start"]))),
        )
    return result


def overlap_by_rank(active, identity):
    groups = defaultdict(list)
    for row in active.values():
        if row["kind"] in ("compute", "transfer", "wait"):
            groups[row["rank"]].append(row)
    result = []
    for rank, rows in sorted(groups.items()):
        if {"compute", "transfer"} <= {r["kind"] for r in rows}:
            result.append(
                stages(
                    dict(
                        case_id=identity["case_id"],
                        iteration=identity["iteration"],
                        rank=rank,
                        clock_id=rows[0]["clock"],
                        source="audited hardware intervals",
                        intervals=[
                            dict(
                                kind="communication"
                                if r["kind"] == "transfer"
                                else r["kind"],
                                start_us=r["start_us"],
                                duration_us=r["duration_us"],
                            )
                            for r in rows
                        ],
                    )
                )
            )
    return result


def schedule(rows, pair):
    """Separate descriptive stage overlap from hardware communication overlap."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows.values():
        legacy = row.get("legacy", {})
        if (
            legacy.get("evidence") == "measured"
            and row["node"] in pair
            and row["end"] is not None
        ):
            groups[row["rank"]][row["node"]].append((row["start"], row["end"]))
    return [
        dict(
            rank=rank,
            stages=pair,
            intersection_us=duration(
                intersect(union(values[pair[0]]), union(values[pair[1]]))
            ),
        )
        for rank, values in sorted(groups.items())
        if all(k in values for k in pair)
    ]
