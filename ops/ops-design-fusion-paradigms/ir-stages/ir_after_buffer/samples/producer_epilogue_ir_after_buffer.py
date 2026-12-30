# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ir_after_buffer 样例：C1 型（单核 sort/projection → barrier → 多核 epilogue）。

纯数值演示；真实算子还需物理槽/DB/最终切分与完整契约。
"""

import numpy as np

# ---- 常量 ----
NUM_ROWS = 8
K = 1
H = 2
ACT = 8
USED_CORE_NUM = 1
EPI_CORE_NUM = 4
EPI_ROWS_PER_CORE = 2
BLOCK_DIM = 4
P_PHYS = 2

# ---- UB buffer 申请 ----
UB_BUFFERS = [
    {
        "name": "ub_x",
        "role": "epilogue output",
        "stages": ["epilogue"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "EPI_ROWS_PER_CORE*H",
        "dtype": "int8",
        "slots": ["ub_x_0"],
        "capacity_bytes": "EPI_ROWS_PER_CORE*H",
        "alignment": "32",
    },
    {
        "name": "ub_src_map",
        "role": "published src_map",
        "stages": ["sort_project", "epilogue"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "ACT",
        "dtype": "int32",
        "slots": ["ub_src_map_0"],
        "capacity_bytes": "ACT*4",
        "alignment": "32",
    },
]


def _alloc_ub(name, capacity_bytes):
    return np.empty(capacity_bytes, dtype=np.uint8)


# ---- PhasePlan ----
PHASE_PLAN = [
    {
        "name": "sort_project",
        "role": "producer",
        "domain": 1,
        "partition": "outer_rows",
        "publish": ["src_map"],
        "consume": [],
        "sync_after": "ALL_CORE_BARRIER",
    },
    {
        "name": "epilogue",
        "role": "consumer",
        "domain": 4,
        "partition": "act_rows",
        "publish": [],
        "consume": ["src_map"],
        "sync_after": "NONE",
    },
]


def ir_after_buffer(x, expert, scale=0.5, offset=0.0):
    """返回 (expanded_x, expanded_row_idx, expanded_expert_idx)。"""
    x = np.asarray(x, dtype=np.float16)
    expert = np.asarray(expert, dtype=np.int32)
    n = NUM_ROWS * K
    flat_expert = expert.reshape(-1)[:n]

    gm_expanded_x = np.empty((ACT, H), dtype=np.int8)
    ub_src_map = _alloc_ub("ub_src_map_0", ACT * 4).view(np.int32)
    gm_src_map = np.empty((ACT,), dtype=np.int32)

    # producer：block 0 的排序与投影，发布 src_map 到 GM
    if USED_CORE_NUM > 0:
        perm = np.argsort(flat_expert, kind="stable")
        d2s = perm.astype(np.int32) % NUM_ROWS
        ub_src_map[:] = d2s
        gm_src_map[:] = ub_src_map
        expanded_expert_idx = flat_expert[perm].astype(np.int32)
        expanded_row_idx = np.argsort(d2s, kind="stable").astype(np.int32)
    else:
        ub_src_map[:] = 0
        gm_src_map[:] = 0
        expanded_expert_idx = np.zeros((n,), dtype=np.int32)
        expanded_row_idx = np.zeros((n,), dtype=np.int32)

    # barrier（coarse all-core；数值仿真中由程序序表达）

    # consumer：每核按 epi_rows_per_core 处理自己的行区间
    for block_idx in range(BLOCK_DIM):
        epi_row_begin = block_idx * EPI_ROWS_PER_CORE
        epi_row_end = min(epi_row_begin + EPI_ROWS_PER_CORE, ACT)
        if epi_row_begin >= ACT:
            continue
        # block 0 在同次启动内复用发布阶段已经申请的本核槽。
        local_src_map = (
            ub_src_map
            if block_idx == 0
            else _alloc_ub("ub_src_map_0", ACT * 4).view(np.int32)
        )
        ub_x = (
            _alloc_ub("ub_x_0", EPI_ROWS_PER_CORE * H)
            .view(np.int8)
            .reshape(EPI_ROWS_PER_CORE, H)
        )
        rows = epi_row_end - epi_row_begin
        local_src_map[:rows] = gm_src_map[epi_row_begin:epi_row_end]
        for i in range(rows):
            src_row = int(local_src_map[i]) % NUM_ROWS
            q = np.rint(
                x[src_row].astype(np.float16) * np.float16(scale) + np.float16(offset)
            )
            ub_x[i] = np.clip(q, -128, 127).astype(np.int8)
        gm_expanded_x[epi_row_begin:epi_row_end] = ub_x[:rows]
    return gm_expanded_x, expanded_row_idx, expanded_expert_idx
