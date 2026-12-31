# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Local extension: distinguish repeated claims by queue index."""

from dataset import require, new, instance, validate
from scoped import generate
from graph import inspect_source


def rewrite(path):
    return generate(
        path.read_text(),
        dict(
            consume=dict(
                begin="total",
                finish="d.scalar.vec_store_bypass(out",
                fields="tile d.get_block_idx() d.get_core_id() $start $end ticket length".split(),
                engine="vec",
                slot="ticket",
                width=7,
                bounds_basis="atomic ticket while <32, fresh zeroed counter, exactly 32 rows",
            )
        ),
    )


def analyze(rows, queue, capture, source):
    g = inspect_source(source)
    anchors = [x for x in g["nodes"] if x["op"] == "vec_store_bypass"]
    require(
        len(anchors) == 1 and len(rows) == len(queue) == 32, "shape/anchor mismatch"
    )
    r = new(capture, 0, g, unit="ticks", scope="queue")
    for slot, row in enumerate(rows):
        tile, b, c, start, end, ticket, length = row
        require(
            len(row) == 7
            and all(type(x) is int and x >= 0 for x in row)
            and tile < 16
            and 1 <= length <= 256
            and slot == ticket
            and queue[ticket] == [tile, length]
            and 0 <= b < 4,
            "wrong claim",
        )
        instance(
            r,
            anchors[0]["id"],
            0,
            0,
            tile,
            b,
            c,
            start,
            end,
            ticket=ticket,
            length=length,
            slot_index=slot,
        )
    return validate(r)
