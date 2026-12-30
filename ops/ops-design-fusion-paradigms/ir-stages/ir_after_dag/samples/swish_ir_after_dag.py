# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Swish 数学 DAG（ir_after_dag）

数学语义：y = x * sigmoid(x)，其中 sigmoid(x) = 1 / (1 + exp(-x))。
DAG 拓扑：x -> neg_x -> exp_neg -> one_plus -> sigmoid -> 乘 x -> y。
"""

import numpy as np

# ---- 常量 ----
# 无


# ---- DAG（纯数学计算，中间变量按拓扑序）----
def swish_dag(x):
    neg_x = -x
    exp_neg = np.exp(neg_x)
    one_plus = 1.0 + exp_neg
    sigmoid = 1.0 / one_plus
    y = x * sigmoid
    return y
