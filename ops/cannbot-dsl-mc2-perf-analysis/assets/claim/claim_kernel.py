# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import cannbotdsl as d


@d.kernel
def consume(x, queue, cursor, out):
    ticket = d.scalar.atomic_add(cursor.ptr(0), 1)
    while ticket < 32:
        tile = d.scalar.load_bypass(queue.ptr((ticket, 0)))
        length = d.scalar.load_bypass(queue.ptr((ticket, 1)))
        total = d.dtypes.int64(0)
        for j in range(length):
            total = total + d.scalar.load_bypass(x.ptr((tile, j)))
        d.scalar.vec_store_bypass(out.ptr(ticket), total)
        ticket = d.scalar.atomic_add(cursor.ptr(0), 1)
    d.scalar.data_barrier(scope="gm")


@d.host
def run(x, queue, cursor, out):
    consume[4](x, queue, cursor, out)
