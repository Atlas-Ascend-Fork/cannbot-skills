# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Offline MC² analysis. No compiler, device, or workflow state required."""

import argparse
from collections import Counter
import json
from pathlib import Path

import activity_graph
import attribution
import dataset
import observations
from critical_path import check, text


def diagnose(path, spec=None, pair=None, program=None):
    report, rows, parents = dataset.read_call(path)
    meta = report["meta"]
    ranks = sorted({row["rank"] for row in rows.values()})
    fingerprint = dataset.digest(report)
    edges = report["dependencies"]
    result = dict(
        schema_version=1,
        diagnostic_only=True,
        capture=meta["capture"],
        call=meta["call"],
        fingerprint=fingerprint,
        ranks=ranks,
        instances=len(rows),
        dependencies=Counter(e["kind"] for e in edges),
        candidate_edges=sum(e["evidence"] == "candidate" for e in edges),
        unmatched=len(meta.get("unmatched", [])),
        overlap=[],
        waits=None,
        publications=None,
        model=None,
        missing=[],
    )
    result["evidence_scope"] = dict(
        time_semantics=Counter(row["time_semantics"] for row in rows.values()),
        clocks=sorted({row["clock"] for row in rows.values()}),
        unit=meta.get("unit"),
    )
    result["messages"] = [
        dict(
            edge=e["id"],
            source=rows[e["from"]]["rank"],
            destination=rows[e["to"]]["rank"],
            producer=e["from"],
            consumer=e["to"],
            evidence=e["evidence"],
            timing=e.get("timing", {"order": "unknown"}),
        )
        for e in edges
        if e["kind"] == "communication"
    ]
    if pair:
        check(len(set(pair)) == 2, "select distinct stages")
        result["schedule_only"] = attribution.schedule(rows, pair)
    if spec is None:
        check(program is None, "program requires bound evidence")
        result["missing"].append("audited_attribution")
        return result
    identity = spec["identity"]
    for key in ("capture", "call", "case_id", "input", "program"):
        text(identity[key])
    check(
        dataset.natural(identity["iteration"])
        and dataset.natural(spec["ranks"])
        and spec["ranks"] > 0,
        "invalid iteration or rank count",
    )
    check(
        spec["fingerprint"] == fingerprint
        and all(identity[k] == meta[k] for k in ("capture", "call")),
        "foreign capture or call",
    )
    check(program is None or program == identity["program"], "stale program")
    check(
        all(k not in meta or meta[k] == identity[k] for k in identity),
        "metadata identity mismatch",
    )
    check(all(rank < spec["ranks"] for rank in ranks), "unexpected rank")
    active = attribution.intervals(report, rows, spec)
    result.update(
        identity=identity,
        evidence_digest=dataset.digest(spec),
        overlap=attribution.overlap_by_rank(active, identity),
        waits=observations.waits(active, spec),
        publications=observations.publications(report, active, spec),
        model=activity_graph.build(report, active, spec),
    )
    for name in ("overlap", "waits", "publications"):
        if not result[name]:
            result["missing"].append(name)
    result["missing"].extend(result["model"]["missing"])
    if result["publications"]:
        result["missing"].extend(result["publications"].get("missing", []))
    result["missing"] = sorted(set(result["missing"]))
    result["wait_sources"] = {
        gap["next"]: [
            edge["from"]
            for edge in parents[gap["next"]]
            if edge["evidence"] != "candidate"
        ]
        for gap in spec.get("gaps", [])
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--program")
    parser.add_argument("--stages", nargs=2)
    args = parser.parse_args()
    try:
        spec = (
            json.loads(args.evidence.read_text(encoding="utf8"))
            if args.evidence
            else None
        )
        print(
            json.dumps(
                diagnose(args.report, spec, args.stages, args.program),
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        )
    except (TypeError, KeyError, ValueError, OSError, ArithmeticError) as error:
        parser.error(str(error))
