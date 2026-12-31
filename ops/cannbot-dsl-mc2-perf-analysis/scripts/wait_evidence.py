# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure local coincidence on audited consumer lanes, never pool rank clocks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from overlap import union, duration, intersect
from critical_path import check, text, number, cited, interval


def measure(doc):
    identity = doc["identity"]
    for key in ("case_id", "program", "capture", "input"):
        text(identity[key])
    check(
        type(identity["iteration"]) is int and identity["iteration"] >= 0, "iteration"
    )
    groups, seen, clocks, rejected = defaultdict(list), set(), {}, []
    for row in doc["observations"]:
        rank = row["rank"]
        check(type(rank) is int and rank >= 0, "rank")
        key = rank, text(row["lane"]), text(row["instance"])
        check(key not in seen, "duplicate dynamic instance")
        seen.add(key)
        check(row["identity"] == identity, "mixed captures")
        clock = text(row["clock"])
        check(clocks.setdefault(rank, clock) == clock, "mixed clocks")
        if row.get("valid") is not True or not cited(row.get("audit")):
            rejected.append(key)
            continue
        left, right = interval(row["gap_us"])
        issue = row.get("issue_us")
        waits = row.get("waits_us")
        before = overlap = waiting = None
        if issue is not None:
            issue = number(issue)
            before = max(0, min(issue, right) - left)
        if waits is not None:
            waits = union([interval(pair) for pair in waits])
            if issue is not None and waits:
                check(waits[-1][1] <= issue, "invalid pre-issue wait")
            waiting = duration(waits)
            overlap = duration(intersect([(left, right)], waits))
        groups[rank, text(row["group"])].append(
            {
                "lane": key[1],
                "instance": key[2],
                "gap_us": right - left,
                "wait_us": waiting,
                "wait_in_gap_us": overlap,
                "other_pre_issue_us": (
                    before - overlap
                    if before is not None and overlap is not None
                    else None
                ),
                "post_issue_us": right - left - before if before is not None else None,
                "missing": [
                    key for key in ("issue_us", "waits_us") if row.get(key) is None
                ],
                "audit": row["audit"],
            }
        )
    check(seen, "empty observations")
    rows = []
    for (rank, group), samples in sorted(groups.items()):
        fields = [k for k in samples[0] if k.endswith("_us")]
        values = {k: [s[k] for s in samples if s[k] is not None] for k in fields}
        rows.append(
            {
                "rank": rank,
                "group": group,
                "clock": clocks[rank],
                "count": len(samples),
                "valid_count": {k: len(v) for k, v in values.items()},
                "missing_count": {k: len(samples) - len(v) for k, v in values.items()},
                "median_us": {k: median(v) if v else None for k, v in values.items()},
                "samples": samples,
            }
        )
    return {
        "scope": "local_coincidence_only",
        "identity": identity,
        "groups": rows,
        "excluded": rejected,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                measure(json.loads(args.observations.read_text())),
                indent=2,
                allow_nan=False,
            )
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
