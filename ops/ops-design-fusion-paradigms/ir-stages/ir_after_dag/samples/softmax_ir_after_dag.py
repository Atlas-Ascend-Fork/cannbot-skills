# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Softmax 数学 DAG（ir_after_dag）

数学语义：y = exp(x - max) / sum(exp(x - max))，沿最后一维。
DAG 拓扑：x -> max -> shifted(=x-max) -> exp -> sum -> 广播除 -> y。
"""

import numpy as np

# ---- 常量 ----
REDUCE_AXIS = -1


# ---- DAG（纯数学计算，中间变量按拓扑序）----
def softmax_dag(x):
    max_x = x.max(axis=REDUCE_AXIS)
    shifted = x - max_x[..., None]
    exp_x = np.exp(shifted)
    sum_exp = exp_x.sum(axis=REDUCE_AXIS)
    y = exp_x / sum_exp[..., None]
    return y
