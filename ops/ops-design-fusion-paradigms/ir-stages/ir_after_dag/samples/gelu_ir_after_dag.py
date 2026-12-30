# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""GELU 数学 DAG（ir_after_dag）

数学语义（tanh 近似）：y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))。
DAG 拓扑：x -> x3 -> coeff_term -> inner -> tanh_arg -> tanh -> one_plus，与 half_x 相乘 -> y。
"""

import numpy as np

# ---- 常量 ----
SQRT_2_OVER_PI = 0.7978845608028654
COEFF = 0.044715


# ---- DAG（纯数学计算，中间变量按拓扑序）----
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
