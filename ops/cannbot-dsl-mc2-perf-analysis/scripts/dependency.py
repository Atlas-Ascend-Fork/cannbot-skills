# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Two-sided message checks. Local clocks remain separate from causal order."""

from bisect import bisect_right
from statistics import median
from dataset import require, link, digest


def transfer(report, src, dst, send, receive):
    m = report["meta"]
    require(send == receive and send.get("payload"), "unmatched message")
    for key in ("capture", "call", "sequence", "group", "protocol"):
        require(send[key] == m[key], "mismatched " + key)
    require(
        src["rank"] == send["source"] != send["destination"] == dst["rank"]
        and src["tile"] == send["tile"] == dst["tile"],
        "endpoint mismatch",
    )
    if send["protocol"] == "ub":
        require(send["generation"] == send["sequence"], "stale generation")
    # A logical task can publish to several peers or join their contributions.
    for row, role in ((src, "publish"), (dst, "observe")):
        previous = row.get(role, [])
        messages = previous if isinstance(previous, list) else [previous]
        require(send not in messages, "duplicate publication or observation")
    for row, role in ((src, "publish"), (dst, "observe")):
        previous = row.get(role)
        if previous is None:
            row[role] = dict(send)
        else:
            row[role] = (previous if isinstance(previous, list) else [previous]) + [
                dict(send)
            ]
    return link(
        report,
        src,
        dst,
        "communication",
        "matched operation and payload",
        message=dict(send),
    )


def calibrate(batches, run):
    anchors = []
    seen = set()
    for batch in batches:
        require(len(batch) >= 2, "insufficient exchanges")
        for a, b, c, d, seq in batch:
            require(a <= d and b <= c and seq not in seen, "invalid clock sample")
            seen.add(seq)
        lo = max(c - d for a, b, c, d, _ in batch)
        hi = min(b - a for a, b, c, d, _ in batch)
        require(lo <= hi, "inconsistent clock bounds")
        anchors.append(
            [
                median([(a + d) / 2 for a, b, c, d, _ in batch]),
                (lo + hi) / 2,
                (hi - lo) / 2,
            ]
        )
    require(
        len(anchors) >= 2
        and all(
            a[0] < b[0] and a[0] + a[1] < b[0] + b[1]
            for a, b in zip(anchors, anchors[1:])
        ),
        "unordered anchors",
    )
    return dict(
        run=run,
        anchors=anchors,
        samples=digest(batches),
        margin=max(a[2] for a in anchors),
    )


def gap(model, run, rank, release, observed):
    if not model or model["run"] != run or rank not in (0, 1):
        return {"order": "unknown"}
    anchors = model["anchors"]
    ticks = [a + b for a, b, _ in anchors]
    t = release if rank else observed
    local = observed if rank else release
    i = bisect_right(ticks, t)
    if not 0 < i < len(ticks) or not anchors[0][0] <= local <= anchors[-1][0]:
        return {"order": "unknown"}
    offset = anchors[i - 1][1] + (t - ticks[i - 1]) / (ticks[i] - ticks[i - 1]) * (
        anchors[i][1] - anchors[i - 1][1]
    )
    delta = (observed - release) + (offset if rank else -offset)
    margin = model["margin"]
    return dict(
        delta_ticks=delta,
        margin_ticks=margin,
        order=(
            "consistent"
            if delta > margin
            else "conflict"
            if delta < -margin
            else "ambiguous"
        ),
    )


def transfer_timing(meta, source, destination):
    """The exchange model covers only the two calibrated peers."""
    model = meta.get("clock_model")
    if model:
        require(model["run"] == meta["capture"], "foreign calibration")
    if (
        meta["protocol"] != "ub"
        or {source["rank"], destination["rank"]} != {0, 1}
        or source["time_semantics"] != "publication"
        or destination["time_semantics"] != "observation"
    ):
        return {"order": "unknown"}
    return gap(
        model, meta["capture"], source["rank"], source["start"], destination["end"]
    )
