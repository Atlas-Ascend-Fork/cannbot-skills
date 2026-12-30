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

"""ir_after_buffer 样例：C2 型（core_in_row tile owner → H/P/S barrier → epilogue）。

纯数值演示：每个 block 只处理 `core_in_row + n*cores_per_row` 的 tile；
barrier 由程序序表达。S 阶段用 VBS/VMS/SortOut 粗合同（局部排序 + 归并）。
"""

import numpy as np

# ---- 常量 ----
CORES_PER_ROW = 4
TILES_PER_ROW = 8
TILE_ELEMS = 4
N = TILES_PER_ROW * TILE_ELEMS
BLOCK_DIM = 4
P_PHYS = 2

# ---- UB buffer 申请 ----
UB_BUFFERS = [
    {
        "name": "ub_value",
        "role": "tile value",
        "stages": ["epilogue"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "TILE_ELEMS",
        "dtype": "int32",
        "slots": ["ub_value_0"],
        "capacity_bytes": "TILE_ELEMS*4",
        "alignment": "32",
    },
    {
        "name": "ub_frequency",
        "role": "tile histogram",
        "stages": ["H"],
        "residency": "STREAMING",
        "resident_scope": None,
        "db": 1,
        "shape": "8",
        "dtype": "int32",
        "slots": ["ub_frequency_0"],
        "capacity_bytes": "8*4",
        "alignment": "32",
    },
]


def _alloc_ub(name, capacity_bytes):
    return np.empty(capacity_bytes, dtype=np.uint8)


# ---- PhasePlan ----
PHASE_PLAN = [
    {
        "name": "H",
        "role": "producer",
        "domain": 4,
        "partition": "owned_tiles",
        "publish": ["tile_hist"],
        "consume": [],
        "sync_after": "ALL_CORE_BARRIER",
    },
    {
        "name": "P",
        "role": "prefix",
        "domain": 1,
        "domain_justification": "当前前缀按固定 tile 顺序更新 running，每步依赖前一步累加值。",
        "partition": "all_tiles_in_order",
        "publish": ["tile_control"],
        "consume": ["tile_hist"],
        "sync_after": "ALL_CORE_BARRIER",
    },
    {
        "name": "S",
        "role": "consumer",
        "domain": 4,
        "partition": "owned_tiles",
        "publish": ["perm"],
        "consume": ["tile_hist", "tile_control"],
        "merge": "VBS_VMS_SortOut",
        "sync_after": "ALL_CORE_BARRIER",
    },
    {
        "name": "epilogue",
        "role": "consumer",
        "domain": 4,
        "partition": "owned_tiles",
        "publish": [],
        "consume": ["perm", "tile_control"],
        "sync_after": "NONE",
    },
]


def ir_after_buffer(values):
    """返回 (owners, tile_hist, tile_sorted)。"""
    values = np.asarray(values, dtype=np.int32)
    owners = np.full((TILES_PER_ROW,), -1, dtype=np.int32)
    gm_tile_hist = np.empty((TILES_PER_ROW, 8), dtype=np.int32)
    gm_tile_control = np.empty((TILES_PER_ROW,), dtype=np.int32)
    gm_sorted = np.empty((N,), dtype=np.int32)
    gm_perm = np.empty((N,), dtype=np.int32)

    # H：核内计算频数并发布到 GM。
    for block_idx in range(BLOCK_DIM):
        core_in_row = block_idx % CORES_PER_ROW
        ub_frequency = _alloc_ub("ub_frequency_0", 8 * 4).view(np.int32)
        for tile in range(core_in_row, TILES_PER_ROW, CORES_PER_ROW):
            begin = tile * TILE_ELEMS
            end = begin + TILE_ELEMS
            tv = values[begin:end]
            ub_frequency[:] = np.bincount(tv, minlength=8)[:8].astype(np.int32)
            gm_tile_hist[tile] = ub_frequency
            owners[tile] = core_in_row

    # barrier：所有 block 到达后，P/S 读取完整 hist（程序序表达）

    # P：按固定 tile 顺序做 exclusive prefix，发布 tile_control
    running = 0
    for tile in range(TILES_PER_ROW):
        gm_tile_control[tile] = running
        running += int(gm_tile_hist[tile].sum())

    # barrier

    # S：按 GM 前缀和与频数排序，发布 perm。
    for block_idx in range(BLOCK_DIM):
        core_in_row = block_idx % CORES_PER_ROW
        for tile in range(core_in_row, TILES_PER_ROW, CORES_PER_ROW):
            begin = tile * TILE_ELEMS
            base = int(gm_tile_control[tile])
            valid = int(gm_tile_hist[tile].sum())
            if valid == TILE_ELEMS:
                output_end = base + valid
                input_end = begin + valid
                gm_perm[base:output_end] = np.argsort(values[begin:input_end]) + begin

    # barrier

    # epilogue：每个 block 读取自己 tile 的 perm 与排序结果
    for block_idx in range(BLOCK_DIM):
        core_in_row = block_idx % CORES_PER_ROW
        ub_value = _alloc_ub("ub_value_0", TILE_ELEMS * 4).view(np.int32)
        for tile in range(core_in_row, TILES_PER_ROW, CORES_PER_ROW):
            base = int(gm_tile_control[tile])
            stop = base + TILE_ELEMS
            ub_value[:] = values[gm_perm[base:stop]]
            gm_sorted[base:stop] = ub_value
    return owners, gm_tile_hist, gm_sorted
