# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Join normalized send and receive evidence independently of rank file order."""

from dataset import digest, require, unique, validate
from dependency import transfer, transfer_timing


def join(r, endpoints, model=None):
    """Use a fresh report per collective or slot exchange. Missing records remain gaps."""
    rows = unique(r["instances"])
    m = r["meta"]
    require(
        not any("publish" in x or "observe" in x for x in rows.values()),
        "already joined",
    )
    groups = {}
    for event in endpoints:
        role = event["role"]
        msg = event["message"]
        row = rows[event["instance"]]
        require(
            role in ("publish", "observe"),
            "ambiguous endpoint",
        )
        peer = "source" if role == "publish" else "destination"
        require(
            row["rank"] == msg[peer] and row["tile"] == msg["tile"] and msg["payload"],
            "bad endpoint",
        )
        require(
            all(
                msg[k] == m[k]
                for k in ("capture", "call", "protocol", "group", "sequence")
            ),
            "foreign operation",
        )
        if msg["protocol"] == "ub":
            require(msg["generation"] == msg["sequence"], "stale generation")
        # Exclude payload so conflicting values cannot become two apparently missing endpoints.
        channel = digest({k: v for k, v in msg.items() if k != "payload"})
        pair = groups.setdefault(channel, {})
        require(role not in pair, "duplicate publication")
        pair[role] = (row, msg)
    require(
        all(len(v) != 2 or v["publish"][1] == v["observe"][1] for v in groups.values()),
        "payload mismatch",
    )
    gaps = []
    if model:
        require(model["run"] == m["capture"], "calibration belongs to another capture")
        m["clock_model"] = model
    for pair in groups.values():
        if len(pair) < 2:
            role, (row, msg) = next(iter(pair.items()))
            gaps.append(dict(instance=row["id"], seen=role, message=msg))
            continue
        x, s = pair["publish"]
        y, d = pair["observe"]
        edge = transfer(r, x, y, s, d)
        edge["timing"] = transfer_timing(m, x, y)
    m["unmatched"] = gaps
    return validate(r)
