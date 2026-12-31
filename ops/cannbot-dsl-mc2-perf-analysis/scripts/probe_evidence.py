# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test necessary conditions for batching or rebalancing on baseline observations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from critical_path import check, text, number, cited


def instances(rows, keys):
    indexed = {}
    for row in rows:
        key = tuple(text(row[k]) for k in keys)
        check(key not in indexed, "duplicate instance")
        indexed[key] = row
    return indexed


def assess(doc):
    """Producer visibility is a separate observation from producer issue completion."""
    identity = doc["identity"]
    for key in ("capture", "program", "case_id", "input"):
        text(identity[key])
    check(
        type(identity["iteration"]) is int and identity["iteration"] >= 0, "iteration"
    )
    producers = instances(doc["producers"], ("resource", "generation"))
    consumers = instances(doc["consumers"], ("resource", "generation"))
    lanes = instances(doc["lanes"], ("rank", "lane"))
    check(producers and consumers and lanes, "empty evidence")
    for rows in (producers, consumers, lanes):
        for row in rows.values():
            check(row["identity"] == identity, "mixed calls")
    groups, ranks = defaultdict(list), defaultdict(list)
    for key, lane in lanes.items():
        number(lane["finish"])
        text(lane["clock"])
        ranks[key[0]].append(lane)
    for group in ranks.values():
        check(len({r["clock"] for r in group}) == 1, "incompatible local clocks")
    missing = []
    if producers.keys() != consumers.keys():
        missing.append("unmatched_publications")
    if doc.get("complete") is not True or not cited(doc.get("coverage_evidence")):
        missing.append("unverified_coverage")
    if any(
        row.get("valid") is not True
        for rows in (producers, consumers, lanes)
        for row in rows.values()
    ):
        missing.append("invalid_observations")
    report = {
        "identity": identity,
        "missing": missing,
        "scope": "observed_instances_only",
    }
    if missing:
        return report
    for key, consumer in consumers.items():
        producer = producers[key]
        check((producer["rank"], producer["lane"]) in lanes, "unknown producer")
        check(producer["destination"] == text(consumer["rank"]), "destination mismatch")
        polls = consumer["polls"]
        check(type(polls) is int and polls > 0, "invalid poll count")
        groups[consumer["rank"], text(consumer["group"])].append(polls)
    # Never compare time values across ranks. Equal finish times retain every contender.
    last = {}
    suspected = text(doc["suspected_lane"])
    for rank, group in ranks.items():
        check((rank, suspected) in lanes, "missing suspected lane")
        finish = max(row["finish"] for row in group)
        last[rank] = sorted(row["lane"] for row in group if row["finish"] == finish)
    first = sum(count == 1 for group in groups.values() for count in group)
    whole = sum(max(group) == 1 for group in groups.values())
    return dict(
        report,
        records=len(consumers),
        first_check=first,
        groups=len(groups),
        all_first_check=whole,
        last_by_rank=last,
        counterexamples={
            "all_groups_first_check": len(groups) - whole,
            "suspected_always_last": sum(
                suspected not in group for group in last.values()
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                assess(json.loads(args.input.read_text())), indent=2, allow_nan=False
            )
        )
    except (TypeError, ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
