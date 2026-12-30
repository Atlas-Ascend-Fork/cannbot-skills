# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""LayerNorm 数学 DAG（ir_after_dag）

数学语义：y = (x - mean) / sqrt(var + eps) * gamma + beta，沿最后一维归一化。
DAG 拓扑：x -> mean -> centered(=x-mean) -> sq -> var -> +eps -> sqrt -> 倒数 -> 广播乘(normed) -> 乘 gamma -> 加 beta -> y。
"""

import numpy as np

# ---- 常量 ----
EPS = 1e-5


# ---- DAG（纯数学计算，中间变量按拓扑序）----
def layer_norm_dag(x, gamma, beta):
    mean = x.mean(axis=-1)
    centered = x - mean[..., None]
    sq = centered * centered
    var = sq.mean(axis=-1)
    var_eps = var + EPS
    sqrt_var = np.sqrt(var_eps)
    rstd = 1.0 / sqrt_var
    normed = centered * rstd[..., None]
    scaled = normed * gamma
    y = scaled + beta
    return y
