# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Counterfactual latency for a single observed completion graph (microseconds)."""

import argparse
import json
import math
from decimal import Decimal
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    check(
        type(value) in (int, float) and math.isfinite(value) and value >= 0,
        "invalid time",
    )
    return value


def interval(pair):
    low, high = map(number, pair)
    check(low <= high, "reversed interval")
    return low, high


def text(value):
    check(isinstance(value, str) and value.strip(), "missing evidence or identity")
    return value


def cited(value):
    return isinstance(value, str) and bool(value.strip())


def timestamp(value):
    """Use decimal microseconds throughout the DAG, even for API float inputs."""
    return Decimal(str(number(value)))


def bounds(pair):
    return tuple(map(timestamp, interval(pair)))


def graph(doc):
    """Edges are finish-to-start. An observed stall is not a second producer task."""
    identity = doc["identity"]
    for key in ("case_id", "capture", "clock", "program", "input"):
        text(identity[key])
    check(
        type(identity["iteration"]) is int and identity["iteration"] >= 0, "iteration"
    )
    ranks = doc["ranks"]
    check(type(ranks) is int and ranks > 0, "ranks")
    nodes, deps, lanes, reasons = {}, {}, {}, set()
    if ranks > 1 and not cited(doc.get("alignment_evidence")):
        return {}, {}, ["unverified_clock_alignment"]
    published = set()
    for row in sorted(doc["activities"], key=lambda item: number(item["start_us"])):
        key = text(row["id"])
        rank = row["rank"]
        check(type(rank) is int and 0 <= rank < ranks, "unexpected rank")
        check(
            key not in nodes and row.get("identity", identity) == identity,
            "duplicate or mixed identity",
        )
        check(
            row["kind"] in ("compute", "transfer", "control", "latency"),
            "wait is not work",
        )
        text(row["source"])
        if row.get("valid") is not True:
            reasons.add("invalid_channel_or_marker")
        start = timestamp(row["start_us"])
        duration = timestamp(row["duration_us"])
        end = start + duration
        check(math.isfinite(end) and end > start, "empty activity")
        lane = rank, text(row["lane"])
        for token in row.get("signals", []):
            generation = token["generation"]
            check(
                type(generation) is int and generation >= 0, "invalid signal generation"
            )
            instance = text(token["resource"]), text(token["event"]), generation
            check(instance not in published, "ambiguous signal")
            published.add(instance)
        parents = set()
        if lane in lanes:
            prev = lanes[lane]
            check(nodes[prev]["end"] <= start, "overlapping work on a serial lane")
            parents.add(prev)
        for edge in row["after"]:
            parent = text(edge["id"])
            check(parent in nodes, "missing or noncausal predecessor")
            previous = nodes[parent]
            check(previous["end"] <= start, "dependency violates time order")
            text(edge["source"])
            if edge["kind"] in ("publish", "reuse"):
                # Match dynamic instances, not the numeric event alone.
                token = edge["token"]
                for field in ("resource", "event"):
                    text(token[field])
                check(
                    type(token["generation"]) is int and token["generation"] >= 0,
                    "generation",
                )
                check(token in previous.get("signals", []), "wrong event instance")
                if edge.get("wait_us") is not None:
                    left, right = bounds(edge["wait_us"])
                    check(
                        left <= right <= start and right >= previous["end"],
                        "invalid wait bracket",
                    )
            else:
                check(
                    edge["kind"] == "data" and previous["rank"] == rank,
                    "missing remote publication",
                )
            parents.add(parent)
        ready = max((nodes[p]["end"] for p in parents), default=0)
        # Unexplained slack cannot be assumed to follow the producer when it moves.
        if ready != start:
            reasons.add("unexplained_release")
        nodes[key] = dict(row, end=end, start_us=start, duration_us=duration)
        deps[key] = sorted(parents)
        lanes[lane] = key
    check(nodes, "empty graph")
    if len({r for r, _ in lanes}) != ranks:
        reasons.add("incomplete_ranks")
    if doc.get("complete") is not True or not cited(doc.get("coverage_evidence")):
        reasons.add("partial_capture")
    if max(v["end"] for v in nodes.values()) != timestamp(doc["span_us"]):
        reasons.add("span_mismatch")
    return nodes, deps, sorted(reasons)


def longest(nodes, deps, savings):
    finish, back = {}, {}
    for key, row in nodes.items():
        parent = max(deps[key], key=finish.get, default=None)
        back[key] = parent
        finish[key] = finish.get(parent, 0) + (row["duration_us"] - savings.get(key, 0))
    last = max(finish, key=finish.get)
    route = []
    current = last
    while current is not None:
        route.append(current)
        current = back[current]
    return finish[last], route[::-1]


def slack(nodes, deps, span):
    """Time each task can slip before affecting completion, including tied paths."""
    latest = dict.fromkeys(nodes, span)
    for key in reversed(nodes):
        start = latest[key] - nodes[key]["duration_us"]
        for parent in deps[key]:
            latest[parent] = min(latest[parent], start)
    return {key: max(0, latest[key] - row["end"]) for key, row in nodes.items()}


def analyze(doc):
    nodes, deps, reasons = graph(doc)
    result = {
        "identity": doc["identity"],
        "scope": "single_invocation_model",
        "missing": reasons,
        "observed_dependencies": deps,
        "critical_path": None,
        "candidates": [],
    }
    candidates = doc.get("candidates", [])
    check(
        len({text(c["id"]) for c in candidates}) == len(candidates),
        "candidate IDs",
    )
    if not reasons:
        total, route = longest(nodes, deps, {})
        result.update(
            critical_path=route,
            span_us=float(total),
            slack_us={k: float(v) for k, v in slack(nodes, deps, total).items()},
        )
    for candidate in candidates:
        text(candidate["falsifier"])
        text(candidate["mechanism"])
        if not nodes:
            result["candidates"].append(
                {
                    "id": candidate["id"],
                    "net_us": None,
                    "gross_us": None,
                    "missing": reasons,
                }
            )
            continue
        savings = {key: bounds(pair) for key, pair in candidate["savings_us"].items()}
        check(
            savings
            and all(
                k in nodes and pair[1] <= nodes[k]["duration_us"]
                for k, pair in savings.items()
            ),
            "savings outside observed work",
        )
        item = {
            "id": candidate["id"],
            "net_us": None,
            "gross_us": None,
            "missing": reasons.copy(),
        }
        result["candidates"].append(item)
        if candidate.get("cost_us") is None:
            item["missing"].append("unknown_cost")
        else:
            low_cost, high_cost = bounds(candidate["cost_us"])
        if not cited(candidate.get("bound_evidence")):
            item["missing"].append("unsupported_bounds")
        if reasons:
            continue
        lo = longest(nodes, deps, {k: v[0] for k, v in savings.items()})
        hi = longest(nodes, deps, {k: v[1] for k, v in savings.items()})
        item.update(
            gross_us=[float(total - lo[0]), float(total - hi[0])], limiting_path=hi[1]
        )
        if not item["missing"]:
            item["net_us"] = [
                float(total - lo[0] - high_cost),
                float(total - hi[0] - low_cost),
            ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                analyze(json.loads(args.graph.read_text())), indent=2, allow_nan=False
            )
        )
    except (TypeError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
