# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Build a completion DAG only from complete, audited, aligned work."""

from decimal import Decimal
from critical_path import analyze, cited, check, text
from dataset import digest, natural


def build(report, active, spec):
    missing = set()
    ranks = spec["ranks"]
    offsets = spec.get("offsets_us", {})
    if (
        not cited(spec.get("common_clock"))
        or len(offsets) != ranks
        or set(offsets) != {str(i) for i in range(ranks)}
        or (ranks > 1 and not cited(spec.get("alignment_evidence")))
    ):
        missing.add("unverified_clock_alignment")
    if spec.get("complete") is not True or not cited(spec.get("coverage_evidence")):
        missing.add("partial_capture")
    if report["meta"].get("unmatched"):
        missing.add("unmatched_publications")
    rows = {
        k: dict(v, valid=True, signals=[], after=[])
        for k, v in active.items()
        if v["kind"] != "wait"
    }
    excluded = spec.get("excluded", {})
    ids = {x["id"] for x in report["instances"]}
    check(
        excluded.keys() <= ids - active.keys() and all(map(cited, excluded.values())),
        "unjustified exclusions",
    )
    if not rows or ids - active.keys() - excluded.keys():
        missing.add("unclassified_instances")
    if "span_us" not in spec:
        missing.add("missing_span")
    messages = {e["id"] for e in report["dependencies"] if e["kind"] == "communication"}
    if ranks > 1 and not messages:
        missing.add("missing_remote_dependencies")
    bindings = spec.get("publication_evidence", {})
    check(bindings.keys() <= messages, "unknown publication evidence")
    for edge in report["dependencies"]:
        src, dst = edge["from"], edge["to"]
        if edge["evidence"] == "candidate" or src not in rows or dst not in rows:
            missing.add("unresolved_dependency")
            continue
        relation = dict(id=src, source=text(edge["reason"]), kind="data")
        if edge["kind"] == "communication":
            m = edge["message"]
            if (
                not cited(bindings.get(edge["id"]))
                or not natural(m.get("generation"))
                or edge.get("timing", {}).get("order") in ("conflict", "ambiguous")
            ):
                missing.add("unverified_publication")
                continue
            token = dict(
                resource=digest(m), event="publish", generation=m["generation"]
            )
            rows[src]["signals"].append(token)
            relation.update(kind="publish", token=token)
        rows[dst]["after"].append(relation)
    if missing:
        return dict(critical_path=None, missing=sorted(missing), candidates=[])
    for row in rows.values():
        offset = Decimal(str(offsets[str(row["rank"])]))
        check(offset.is_finite(), "invalid clock offset")
        row["start_us"] = float(Decimal(str(row["start_us"])) + offset)
    doc = dict(
        spec,
        identity=dict(spec["identity"], clock=text(spec["common_clock"])),
        activities=list(rows.values()),
    )
    return analyze(doc)
