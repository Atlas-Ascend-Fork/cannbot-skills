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

"""zero_ub_ir_after_buffer 的算子验证文件。"""

import numpy as np

from zero_ub_ir_after_buffer import *  # noqa: F401,F403


def make_inputs():
    rng = np.random.default_rng(3)
    return ((rng.standard_normal((8, 4)) * 2.0).astype(np.float16),)


def golden(x):
    return x + np.float16(1.0)


def check():
    assert BLOCK_DIM == 1
    assert UB_BUFFERS == []
    (x,) = make_inputs()
    assert np.array_equal(ir_after_buffer(x), golden(x))
    print("BLOCK_DIM = 1")
    print("P_phys = 0")
    print("PASS")


if __name__ == "__main__":
    check()
