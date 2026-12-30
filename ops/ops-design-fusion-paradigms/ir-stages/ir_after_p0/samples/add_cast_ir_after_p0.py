# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""AddCast P0 IR（ir_after_p0）

升精度正例：fp16/fp32 输入、fp32 计算。演示 RULE.md §4.1/§5.1：
  - 搬入只做同 dtype 搬移（staging 用输入 dtype）；
  - 升位 Cast 是独立语句（`ub_f1[...] = ub_x1[0, ...].astype(np.float32)`）；
  - 降位 Cast 也是独立语句，输出槽用输入 dtype；
  - 反例（本样例不得出现）：`ub_x1[...] = gm_x1[...].astype(np.float32)`。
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
UB_INNER_MAX = 2048
COMPUTE_DTYPE = np.float32


# ---- DAG（数学参考，保持不变）----
def add_cast_dag(x1, x2):
    x1_f32 = x1.astype(np.float32)
    x2_f32 = x2.astype(np.float32)
    y_f32 = (x1_f32 + x2_f32) * 2.0
    return y_f32.astype(x1.dtype)


# ---- 预处理 ----
@host
def preprocess(x1, x2):
    assert tuple(x1.shape) == tuple(x2.shape)
    n = int(np.prod(x1.shape)) if x1.shape else 1
    return (n,), x1.dtype


# ---- 切分 ----
@dataclass
class TilingData:
    block_dim: int
    base: int
    rem: int
    ub_inner: int
    ub_outer: int


@host
def compute_tiling(pattern, in_dtype):
    n = pattern[0]
    block_dim = min(VECTOR_CORE_NUM, n)
    base = n // block_dim
    rem = n % block_dim
    max_len = base + (1 if rem else 0)
    ub_inner = min(UB_INNER_MAX, max_len)
    ub_outer = (max_len + ub_inner - 1) // ub_inner
    return TilingData(block_dim, base, rem, ub_inner, ub_outer)


# ---- UB buffer 申请（搬入槽 = 输入 dtype；Cast 目的槽独立）----
@kernel
def init_buffer(td, in_dtype):
    ub_x1 = np.empty((2, td.ub_inner), dtype=in_dtype)  # db=2 搬入槽位（输入 dtype）
    ub_x2 = np.empty((2, td.ub_inner), dtype=in_dtype)  # db=2 搬入槽位（输入 dtype）
    ub_f1 = np.empty((td.ub_inner,), dtype=COMPUTE_DTYPE)  # Cast 升位目的槽
    ub_f2 = np.empty((td.ub_inner,), dtype=COMPUTE_DTYPE)  # Cast 升位目的槽
    ub_acc = np.empty((td.ub_inner,), dtype=COMPUTE_DTYPE)  # 计算载体
    ub_y = np.empty((td.ub_inner,), dtype=in_dtype)  # Cast 降位目的槽（输出 dtype）
    return ub_x1, ub_x2, ub_f1, ub_f2, ub_acc, ub_y


# ---- 计算流（三段流水 + 独立 Cast 语句）----
@kernel
def simulate_kernel(gm_x1, gm_x2, td, in_dtype):
    n = td.block_dim * td.base + td.rem
    gm_y = np.empty((n,), dtype=in_dtype)

    for block_idx in range(td.block_dim):
        ub_x1, ub_x2, ub_f1, ub_f2, ub_acc, ub_y = init_buffer(td, in_dtype)
        length = td.base + 1 if block_idx < td.rem else td.base
        offset = block_idx * td.base + min(block_idx, td.rem)
        for i in range(td.ub_outer):
            off = offset + i * td.ub_inner
            n_len = min(td.ub_inner, offset + length - off)
            if n_len <= 0:
                continue
            end = off + n_len
            ub_x1[0, :n_len] = gm_x1[off:end]  # CopyIn（输入 dtype）
            ub_x2[0, :n_len] = gm_x2[off:end]  # CopyIn（输入 dtype）
            ub_f1[:n_len] = ub_x1[0, :n_len].astype(
                COMPUTE_DTYPE
            )  # Cast 升位（独立语句）
            ub_f2[:n_len] = ub_x2[0, :n_len].astype(
                COMPUTE_DTYPE
            )  # Cast 升位（独立语句）
            ub_acc[:n_len] = ub_f1[:n_len] + ub_f2[:n_len]  # Add
            ub_acc[:n_len] = ub_acc[:n_len] * 2.0  # Muls
            ub_y[:n_len] = ub_acc[:n_len].astype(in_dtype)  # Cast 降位（独立语句）
            gm_y[off:end] = ub_y[:n_len]  # CopyOut（输入 dtype）

    return gm_y
