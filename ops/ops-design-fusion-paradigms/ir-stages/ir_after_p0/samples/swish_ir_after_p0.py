# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Swish P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：逐元素 Swish（x * sigmoid(x)），三段流水 +
具名 UB buffer（无 VF 融合）。
"""

from dataclasses import dataclass

import numpy as np


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


# ---- 常量 ----
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def swish_dag(x):
    neg_x = -x
    exp_neg = np.exp(neg_x)
    one_plus = 1.0 + exp_neg
    sigmoid = 1.0 / one_plus
    y = x * sigmoid
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


@host
def preprocess(x):
    shape = tuple(x.shape)
    assert 1 <= len(shape) <= 8
    pattern = "A" * len(shape)
    merged_shape = shape
    dtype = x.dtype
    stride = _stride(merged_shape)
    return pattern, merged_shape, stride, dtype


# ---- 切分（来自 ir_after_tiling.py，保持不变）----
@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    ub_split_axis: int
    ub_inner: int
    ub_outer: int
    h: int


@host
def compute_tiling(pattern, merged_shape, stride, dtype):
    n = merged_shape[0]
    h = int(np.prod(merged_shape[1:]))
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    return TilingData(block_dim, base, rem, 0, 1, n, h)


# ---- UB buffer 申请（本阶段新增）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.h), dtype=np.float32)  # 搬入分片（db=2）
    ub_neg = np.empty((td.h,), dtype=np.float32)  # -x
    ub_exp = np.empty((td.h,), dtype=np.float32)  # exp(-x)
    ub_one_plus = np.empty((td.h,), dtype=np.float32)  # 1 + exp
    ub_sigmoid = np.empty((td.h,), dtype=np.float32)  # 1 / one_plus
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return ub_x, ub_neg, ub_exp, ub_one_plus, ub_sigmoid, ub_y


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_x, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_neg, ub_exp, ub_one_plus, ub_sigmoid, ub_y = init_buffer(td)
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn
            ub_neg[: td.h] = -ub_x[0, : td.h]
            ub_exp[: td.h] = np.exp(ub_neg[: td.h])
            ub_one_plus[: td.h] = 1.0 + ub_exp[: td.h]
            ub_sigmoid[: td.h] = 1.0 / ub_one_plus[: td.h]
            ub_y[: td.h] = ub_x[0, : td.h] * ub_sigmoid[: td.h]
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
