# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Bind an optional independent benchmark and summarize one capture, never compare runs."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import median


def inspect_capture(data, ref):
    if ref.get("identity") != data["identity"]:
        raise ValueError("Measurement metadata belongs to another report")
    n = ref.get("expected_ranks")
    if n is not None and (type(n) is not int or n <= 0):
        raise ValueError("Invalid expected rank count")
    timing = ref.get("benchmark")
    if timing is not None:
        value = timing.get("us")
        if (
            type(value) not in (int, float)
            or not isfinite(value)
            or value <= 0
            or not all(
                isinstance(timing.get(k), str) and timing[k].strip()
                for k in ("case", "revision", "binary", "protocol", "evidence")
            )
            or timing.get("instrumented") is not False
        ):
            raise ValueError(
                "Require an independent, identified uninstrumented benchmark"
            )
    stage = ref.get("anchor")
    if stage is not None and (not isinstance(stage, str) or not stage.strip()):
        raise ValueError("Invalid anchor stage")
    ranks = defaultdict(list)
    for t in data["tasks"]:
        ranks[t["rank"]].append(t)
    result = {}
    for rank, rows in ranks.items():
        cores = {t["core"] for t in rows}
        events = [t for t in rows if t["name"] == stage and t["evidence"] == "measured"]
        expected = data.get("expected")
        complete = (
            len(events) == len(cores)
            and {t["core"] for t in events} == cores
            and (expected is None or len(cores) == expected)
        )
        result[str(rank)] = dict(
            cores=len(cores),
            records=len(rows),
            timing=Counter(t["evidence"] for t in rows),
            inferred_ranges=sum(t.get("range_evidence") == "inferred" for t in rows),
            anchor_us=median(t["end"] for t in events) if complete else None,
            duration_us=median(t["end"] - t["start"] for t in events)
            if complete
            else None,
        )
    return dict(
        ranks=result,
        expected_ranks=n,
        anchor=stage,
        benchmark=timing,
        clock_basis=ref.get("clock_basis"),
        capture_mode=ref.get("capture_mode"),
    )
