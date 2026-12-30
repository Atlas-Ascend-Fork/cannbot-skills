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

"""producer_epilogue_ir_after_buffer 的算子验证文件。"""

import numpy as np

from producer_epilogue_ir_after_buffer import *  # noqa: F401,F403


def make_inputs():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((NUM_ROWS, H)) * 4.0).astype(np.float16)
    expert = rng.integers(0, 4, size=(NUM_ROWS, K)).astype(np.int32)
    return x, expert


def golden(x, expert, scale=0.5, offset=0.0):
    n = NUM_ROWS * K
    flat = expert.reshape(-1)[:n]
    perm = np.argsort(flat, kind="stable")
    d2s = perm.astype(np.int32) % NUM_ROWS
    src_map = d2s
    exp_x = np.empty((ACT, H), dtype=np.int8)
    for i in range(ACT):
        q = np.rint(
            x[int(src_map[i])].astype(np.float16) * np.float16(scale)
            + np.float16(offset)
        )
        exp_x[i] = np.clip(q, -128, 127).astype(np.int8)
    exp_idx = np.argsort(d2s, kind="stable").astype(np.int32)
    exp_exp = flat[perm].astype(np.int32)
    return exp_x, exp_idx, exp_exp


def check():
    # PhasePlan 结构
    assert BLOCK_DIM == max(p["domain"] for p in PHASE_PLAN), "BLOCK_DIM != max(domain)"
    assert PHASE_PLAN[0]["domain"] == USED_CORE_NUM == 1
    assert PHASE_PLAN[1]["domain"] == EPI_CORE_NUM == 4
    assert PHASE_PLAN[0]["sync_after"] == "ALL_CORE_BARRIER"
    assert PHASE_PLAN[1]["sync_after"] == "NONE"
    assert "src_map" in PHASE_PLAN[0]["publish"]
    assert "src_map" in PHASE_PLAN[1]["consume"]

    # 每核行区间完备、互斥
    owned = []
    for bi in range(BLOCK_DIM):
        begin = bi * EPI_ROWS_PER_CORE
        end = min(begin + EPI_ROWS_PER_CORE, ACT)
        if begin < ACT:
            owned.extend(range(begin, end))
    assert sorted(owned) == list(range(ACT)), "epilogue 行区间不完整/重叠"

    x, expert = make_inputs()
    got = ir_after_buffer(x, expert)
    exp = golden(x, expert)
    for name, a, b in zip(
        ("expanded_x", "expanded_row_idx", "expanded_expert_idx"), got, exp
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b)), "%s mismatch" % name

    print("BLOCK_DIM = %d" % BLOCK_DIM)
    print("P_phys = %d" % P_PHYS)
    print("PASS")


if __name__ == "__main__":
    check()
