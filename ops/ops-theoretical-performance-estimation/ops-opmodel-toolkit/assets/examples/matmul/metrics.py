# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BF16 密集矩阵乘。按完整输入各读一次、输出写一次计算有效工作量。"""

DTYPE = "bf16"


def flops(shape, hw):
    return 2 * shape["M"] * shape["N"] * shape["K"]


def bytes_in(shape, hw):
    return (shape["M"] + shape["N"]) * shape["K"] * hw.dtype_bytes(DTYPE)


def bytes_out(shape, hw):
    return shape["M"] * shape["N"] * hw.dtype_bytes(DTYPE)
