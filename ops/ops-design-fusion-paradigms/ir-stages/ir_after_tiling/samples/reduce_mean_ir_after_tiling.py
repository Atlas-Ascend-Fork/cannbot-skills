# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ReduceMean Tiling IR（ir_after_tiling）

参考 samples/reduce 下 reduce_sum 样例的 tiling 逻辑，按 RULE.md 规则重新生成：
block 优先切 A、不够切 R；大小核均衡（base/rem）；UB 切分 R 全载优先、A 占剩余容量。
"""

from dataclasses import dataclass

import numpy as np

# ---- 常量 ----
REDUCE_AXIS = -1
VECTOR_CORE_NUM = 56  # Vector 核数
CUBE_CORE_NUM = 28  # Cube 核数
UB_SIZE = 256 * 1024  # UB 总大小（字节）
CACHE_BUF_SIZE = 16 * 1024  # reduce 缓存（16KB）


# ---- DAG（来自 ir_after_dag.py，保持不变）----
def reduce_mean_dag(x):
    s = x.sum(axis=REDUCE_AXIS)
    y = s / x.shape[REDUCE_AXIS]
    return y


# ---- 预处理（来自 ir_after_preprocess.py，保持不变）----
def _stride(shape):
    s = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s[i] = s[i + 1] * shape[i + 1]
    return tuple(s)


def preprocess(x):
    shape = tuple(x.shape)
    rank = len(shape)
    assert 1 <= rank <= 8
    rows = int(np.prod(shape[:-1], dtype=np.int64))
    merged_shape = (rows, shape[-1])
    return "AR", merged_shape, _stride(merged_shape), x.dtype


# ---- 切分（本阶段新增：切分 C++ 代码的 Python 翻译）----
@dataclass
class TilingData:
    block_dim: int  # 总核数（block_split_a * block_split_r）
    block_split_a: int  # 多核切 A 份数
    block_split_r: int  # 样例固定为 1，完整 R 归同一核
    base_a: int  # A 轴每核基础量（大小核均衡）
    rem_a: int  # A 轴余量（前 rem_a 核各多 1）
    base_r: int  # R 轴每核基础量
    rem_r: int  # R 轴余量
    ub_split_axis_a: int  # A 轴 UB 切分轴索引
    ub_inner_a: int  # UB A 因子（整个 A 轴每片元素数）
    ub_outer_a: int  # A 轴外层数
    ub_split_axis_r: int  # R 轴 UB 切分轴索引
    ub_inner_r: int  # UB R 因子（整个 R 轴每片元素数）
    ub_outer_r: int  # R 轴外层数


def compute_tiling(pattern, merged_shape, stride, dtype):
    a_axis = pattern.index("A")
    r_axis = pattern.index("R")
    a_len, r_len = merged_shape[a_axis], merged_shape[r_axis]
    if r_len == 0:
        raise ValueError("ReduceMean 样例要求归约轴非空")
    block_split_a = max(1, min(VECTOR_CORE_NUM, a_len))
    base_a, rem_a = divmod(a_len, block_split_a)
    max_a = base_a + int(rem_a > 0)

    # 双槽输入、分片部分和及每核累加器共享同一 UB 预算。
    # 两个输入槽、部分和与累加槽各自按 32 B 对齐，预留最多 4 个槽的补齐。
    acc_width = np.result_type(dtype, np.float32).itemsize
    input_width = dtype.itemsize
    scratch = UB_SIZE - CACHE_BUF_SIZE - 4 * 31 - max_a * acc_width
    if scratch < 2 * input_width + acc_width:
        raise ValueError("ReduceMean 的 UB 预算不足以容纳一片")
    ub_inner_r = min(r_len, (scratch - acc_width) // (2 * input_width))
    ub_inner_a = min(
        max(1, max_a), scratch // (2 * ub_inner_r * input_width + acc_width)
    )
    ub_outer_a = (max_a + ub_inner_a - 1) // ub_inner_a
    ub_outer_r = (r_len + ub_inner_r - 1) // ub_inner_r
    return TilingData(
        block_split_a,
        block_split_a,
        1,
        base_a,
        rem_a,
        r_len,
        0,
        a_axis,
        ub_inner_a,
        ub_outer_a,
        r_axis,
        ub_inner_r,
        ub_outer_r,
    )


# ---- 循环边界示意（§5：外层按 A 分核，R 在核内归约）----
# for block_idx in range(block_dim):
#     len_a = base_a + (block_idx < rem_a)
#     for i in range(ceil(len_a / ub_inner_a)):
#         for k in range(ub_outer_r):
#             ...
