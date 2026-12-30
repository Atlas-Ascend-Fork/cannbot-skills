# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GELU P0 IR（ir_after_p0）

在 ir_after_tiling 基础上增量式新增具名UB计算流：逐元素 GELU（tanh 近似），三段流水 +
具名 UB buffer（无 VF 融合，每个中间量一个 buffer）。
"""

from dataclasses import dataclass

import numpy as np


# ---- 侧别标注（@host / @kernel 为纯可读性装饰器，无运行时语义）----
def host(fn):
    return fn


def kernel(fn):
    return fn


# ---- 常量 ----
SQRT_2_OVER_PI = 0.7978845608028654
COEFF = 0.044715
VECTOR_CORE_NUM = 56
UB_SIZE = 256 * 1024


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def gelu_dag(x):
    x2 = x * x
    x3 = x2 * x
    coeff_term = COEFF * x3
    inner = x + coeff_term
    tanh_arg = SQRT_2_OVER_PI * inner
    tanh_val = np.tanh(tanh_arg)
    one_plus = 1.0 + tanh_val
    half_x = 0.5 * x
    y = half_x * one_plus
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
    ub_x3 = np.empty((td.h,), dtype=np.float32)  # x^3
    ub_coeff = np.empty((td.h,), dtype=np.float32)  # COEFF * x3
    ub_inner = np.empty((td.h,), dtype=np.float32)  # x + coeff
    ub_tanh_arg = np.empty((td.h,), dtype=np.float32)  # sqrt(2/pi) * inner
    ub_tanh = np.empty((td.h,), dtype=np.float32)  # tanh(arg)
    ub_one_plus = np.empty((td.h,), dtype=np.float32)  # 1 + tanh
    ub_half_x = np.empty((td.h,), dtype=np.float32)  # 0.5 * x
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return (
        ub_x,
        ub_x3,
        ub_coeff,
        ub_inner,
        ub_tanh_arg,
        ub_tanh,
        ub_one_plus,
        ub_half_x,
        ub_y,
    )


# ---- 计算流（本阶段新增）----
@kernel
def simulate_kernel(gm_x, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        (
            ub_x,
            ub_x3,
            ub_coeff,
            ub_inner,
            ub_tanh_arg,
            ub_tanh,
            ub_one_plus,
            ub_half_x,
            ub_y,
        ) = init_buffer(td)
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn
            ub_x3[: td.h] = ub_x[0, : td.h] * ub_x[0, : td.h]  # x^2（平方）
            ub_x3[: td.h] = (
                ub_x3[: td.h] * ub_x[0, : td.h]
            )  # x^3（in-place 复用 ub_x3）
            ub_coeff[: td.h] = COEFF * ub_x3[: td.h]
            ub_inner[: td.h] = ub_x[0, : td.h] + ub_coeff[: td.h]
            ub_tanh_arg[: td.h] = SQRT_2_OVER_PI * ub_inner[: td.h]
            ub_tanh[: td.h] = np.tanh(ub_tanh_arg[: td.h])
            ub_one_plus[: td.h] = 1.0 + ub_tanh[: td.h]
            ub_half_x[: td.h] = 0.5 * ub_x[0, : td.h]
            ub_y[: td.h] = ub_half_x[: td.h] * ub_one_plus[: td.h]
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
