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

"""tile_owner_ir_after_buffer 的算子验证文件。"""

import numpy as np

from tile_owner_ir_after_buffer import *  # noqa: F401,F403


def make_inputs():
    rng = np.random.default_rng(11)
    return rng.integers(0, 8, size=(N,)).astype(np.int32)


def check():
    assert BLOCK_DIM == max(p["domain"] for p in PHASE_PLAN), "BLOCK_DIM != max(domain)"
    assert [p["domain"] for p in PHASE_PLAN] == [
        CORES_PER_ROW,
        1,
        CORES_PER_ROW,
        CORES_PER_ROW,
    ]
    assert [p["name"] for p in PHASE_PLAN] == ["H", "P", "S", "epilogue"]
    assert all(p["sync_after"] == "ALL_CORE_BARRIER" for p in PHASE_PLAN[:3])
    assert (PHASE_PLAN[1]["role"], PHASE_PLAN[1]["partition"]) == (
        "prefix",
        "all_tiles_in_order",
    )
    assert PHASE_PLAN[3]["sync_after"] == "NONE"
    assert PHASE_PLAN[2].get("merge") == "VBS_VMS_SortOut"
    assert (
        "tile_hist" in PHASE_PLAN[0]["publish"]
        and "tile_hist" in PHASE_PLAN[2]["consume"]
    )
    assert "perm" in PHASE_PLAN[2]["publish"] and "perm" in PHASE_PLAN[3]["consume"]

    # 每核 tile 归属完备、互斥
    owner_sets = []
    for bi in range(BLOCK_DIM):
        core = bi % CORES_PER_ROW
        owner_sets.append(list(range(core, TILES_PER_ROW, CORES_PER_ROW)))
    flat = sorted(x for s in owner_sets for x in s)
    assert flat == list(range(TILES_PER_ROW)), "tile owner 不完整/重叠"

    values = make_inputs()
    owners, hist, sorted_vals = ir_after_buffer(values)
    assert np.all(owners >= 0), "存在未分配 owner 的 tile"
    for core in range(CORES_PER_ROW):
        assert int(np.sum(owners == core)) == TILES_PER_ROW // CORES_PER_ROW
    for tile in range(TILES_PER_ROW):
        begin = tile * TILE_ELEMS
        end = begin + TILE_ELEMS
        tv = values[begin:end]
        assert np.array_equal(
            hist[tile], np.bincount(tv, minlength=8)[:8].astype(np.int32)
        )
        assert np.array_equal(sorted_vals[begin:end], np.sort(tv))

    print("BLOCK_DIM = %d" % BLOCK_DIM)
    print("P_phys = %d" % P_PHYS)
    print("PASS")


if __name__ == "__main__":
    check()
