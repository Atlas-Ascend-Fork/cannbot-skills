# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""BroadcastAdd 数学 DAG（ir_after_dag）

数学语义：y = a + b + c，a/b/c 形状不同，按 numpy 广播规则相加。
DAG 拓扑：a,b -> ab(=a+b) -> 加 c -> y。
"""

import numpy as np

# ---- 常量 ----
# 无


# ---- DAG（纯数学计算，中间变量按拓扑序）----
def broadcast_add_dag(a, b, c):
    ab = a + b
    y = ab + c
    return y
