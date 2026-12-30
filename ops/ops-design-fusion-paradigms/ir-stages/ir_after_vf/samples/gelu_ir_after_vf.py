# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GELU VF IR（ir_after_vf）

在 ir_after_p0 基础上增量式表达 VF 融合：GELU 全部 7 个逐元素中间量融合成一条 vf_gelu 链，
链内中间值留寄存器不落 UB，P1按实际计数器结果记录。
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


# ---- UB buffer 申请（本阶段更新：7 个中间量全部移除）----
@kernel
def init_buffer(td):
    ub_x = np.empty((2, td.h), dtype=np.float32)  # 搬入分片（db=2）
    ub_y = np.empty((td.h,), dtype=np.float32)  # 输出
    return ub_x, ub_y


# ---- VF 链（本阶段新增）----
@kernel
def vf_gelu(ub_y, ub_x, m):
    x2 = ub_x[:m] * ub_x[:m]  # vf_mul（寄存器）
    x3 = x2 * ub_x[:m]  # vf_mul（寄存器）
    coeff = COEFF * x3  # vf_muls（寄存器）
    inner = ub_x[:m] + coeff  # vf_add（寄存器）
    tanh_arg = SQRT_2_OVER_PI * inner  # vf_muls（寄存器）
    tanh_val = np.tanh(tanh_arg)  # vf_tanh（寄存器）
    one_plus = 1.0 + tanh_val  # vf_adds（寄存器）
    half_x = 0.5 * ub_x[:m]  # vf_muls（寄存器）
    ub_y[:m] = half_x * one_plus  # vf_mul（链尾，写 UB）


# ---- 计算流（更新：调用 VF 链）----
@kernel
def simulate_kernel(gm_x, td):
    gm_y = np.empty(gm_x.shape, dtype=gm_x.dtype)

    for block_idx in range(td.block_dim):
        ub_x, ub_y = init_buffer(td)
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for local_i in range(length):
            row = offset + local_i
            ub_x[0, : td.h] = gm_x[row, : td.h]  # CopyIn
            vf_gelu(ub_y, ub_x[0], td.h)  # VF 链
            gm_y[row, : td.h] = ub_y[: td.h]  # CopyOut

    return gm_y
