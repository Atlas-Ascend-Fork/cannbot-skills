# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Local waits and publication checks use separate evidence from elapsed time."""

from critical_path import check, text
from wait_evidence import measure
from probe_evidence import assess
from dataset import digest, natural


def waits(active, spec):
    observations = []
    for item in spec.get("gaps", []):
        prev, nxt = (active[item[k]] for k in ("previous", "next"))

        def lane(row):
            return row["rank"], row["clock"], row["lane"]

        check(
            lane(prev) == lane(nxt) and prev["id"] != nxt["id"], "mixed consumer lane"
        )
        spans = []
        for key in item["waits"]:
            row = active[key]
            check(row["kind"] == "wait" and lane(row) == lane(nxt), "wrong wait")
            spans.append([row["start_us"], row["start_us"] + row["duration_us"]])
        observations.append(
            dict(
                identity=spec["identity"],
                rank=nxt["rank"],
                lane=nxt["lane"],
                clock=nxt["clock"],
                instance=nxt["id"],
                group=text(item["group"]),
                gap_us=[prev["start_us"] + prev["duration_us"], nxt["start_us"]],
                waits_us=spans,
                issue_us=item.get("issue_us"),
                valid=True,
                audit=text(item["audit"]),
            )
        )
    if observations:
        return measure(dict(identity=spec["identity"], observations=observations))


def publications(report, active, spec):
    """Match poll evidence by communication edge, including fan-out and joins."""
    if not spec.get("polls"):
        return None
    producers, consumers, lanes = [], [], {}
    ident = spec["identity"]
    edges = {e["id"]: e for e in report["dependencies"] if e["kind"] == "communication"}
    check(spec["polls"].keys() <= edges.keys(), "unknown publication")
    for key, item in spec["polls"].items():
        edge = edges[key]
        check(
            edge["evidence"] != "candidate" and text(item["audit"]),
            "unverified publication",
        )
        m = edge["message"]
        src = active[edge["from"]]
        check(natural(m.get("generation")), "missing generation")
        tag = dict(
            identity=ident,
            valid=True,
            resource=digest(m),
            generation=str(m["generation"]),
        )
        producers.append(
            dict(
                tag,
                rank=str(m["source"]),
                destination=str(m["destination"]),
                lane=src["lane"],
            )
        )
        consumers.append(
            dict(
                tag,
                rank=str(m["destination"]),
                group=text(item["group"]),
                polls=item["count"],
            )
        )
        lane = (str(src["rank"]), src["lane"])
        finish = src["start_us"] + src["duration_us"]
        lanes[lane] = dict(
            identity=ident,
            rank=lane[0],
            lane=lane[1],
            valid=True,
            clock=src["clock"],
            finish=max(finish, lanes.get(lane, {}).get("finish", 0)),
        )
    return assess(
        dict(
            identity=ident,
            producers=producers,
            consumers=consumers,
            lanes=list(lanes.values()),
            suspected_lane=spec["suspected_lane"],
            complete=spec.get("complete") is True
            and spec["polls"].keys() == edges.keys()
            and not report["meta"].get("unmatched"),
            coverage_evidence=spec.get("coverage_evidence"),
        )
    )
