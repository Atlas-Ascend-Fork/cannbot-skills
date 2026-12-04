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
"""Component lower-bound arithmetic, not automatic certification of an optimum."""

import argparse
import json
import math
from pathlib import Path


def number(x, label, allow_zero=False):
    if (
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(x)
        or (x < 0 if allow_zero else x <= 0)
    ):
        raise ValueError(f"Invalid {label}")
    return x


def evaluate(data):
    total = number(data["total_us"], "total_us")
    scope = data["scope"]
    if scope not in {"single-core-group", "device", "synthetic"}:
        raise ValueError("Explicit single-core-group/device scope required")
    if not data.get("platform") or not data.get("measurement_source"):
        raise ValueError("Platform and actual timing provenance required")
    if not data.get("components"):
        raise ValueError("Empty component workload")
    components, names = [], set()
    for c in data["components"]:
        if c["name"] in names:
            raise ValueError("Duplicate component")
        names.add(c["name"])
        if not c.get("serialization_source") or not c.get("terms"):
            raise ValueError(
                "Need resource grouping/serialization evidence and work terms"
            )
        terms, ideal = [], 0.0
        for t in c["terms"]:
            work = number(t["work"], "work", True)
            peak = number(t["peak_per_second"], "peak")
            if t["scope"] != scope or t.get("platform") != data["platform"]:
                raise ValueError(
                    "Don't mix single-core/device peaks or hardware platforms"
                )
            if t["unit"] not in {"FLOP", "byte", "instruction"} or not t.get(
                "peak_source"
            ):
                raise ValueError("Work unit and peak calibration provenance required")
            cost = work / peak * 1e6
            ideal += cost
            terms.append(
                {"kind": t["kind"], "ideal_us": cost, "unit": t["unit"], "work": work}
            )
        active = c.get("active_us")
        semantics = c.get("active_semantics", "unknown")
        if semantics not in {
            "service",
            "queue_nonempty",
            "instruction_residency",
            "unknown",
        }:
            raise ValueError("Unknown active counter semantics")
        if active is not None:
            active = number(active, "active_us")
            if active > total * (1 + 1e-9):
                raise ValueError(
                    "Active duration exceeds scope wall time; "
                    "check units, aggregation or overlapping cores"
                )
        components.append(
            {
                "name": c["name"],
                "ideal_us": ideal,
                "relative_utilization": ideal / total,
                "time_ratio": active / total if active is not None else None,
                "service_efficiency": ideal / active
                if active and semantics == "service"
                else None,
                "active_semantics": semantics,
                "terms": terms,
                "inconsistent_bound": ideal > total * (1 + 1e-6)
                or (
                    semantics == "service"
                    and active is not None
                    and ideal > active * (1 + 1e-6)
                ),
            }
        )
    chain = number(data.get("critical_chain_lower_bound_us", 0), "critical chain", True)
    lower = max([chain] + [c["ideal_us"] for c in components])
    return {
        "platform": data["platform"],
        "scope": scope,
        "total_us": total,
        "components": components,
        "optimistic_lower_bound_us": lower,
        "observed_time_over_lower_bound": total / lower if lower else None,
        "valid_arithmetic_bound": not any(c["inconsistent_bound"] for c in components)
        and chain <= total,
        "ceiling_certified": False,
        "limitations": [
            "Only declared work/resources; missing shared-bandwidth/launch/dependency "
            "constraints make the bound optimistic",
            "Implementation work can include avoidable padding/recompute; "
            "saturation of waste is not an algorithmic limit",
            "Queue/residency occupancy, particularly scalar waits, is not service efficiency",
            "Provenance fields are declarations, not independent verification of a peak calibration",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(evaluate(json.loads(a.input.read_text())), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(2, f"component roofline: {e}\n")


if __name__ == "__main__":
    main()
