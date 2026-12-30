# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Conv2dBiasRelu 数学 DAG（ir_after_dag）

数学语义：y = relu(conv2d(x, w) + bias)，二维有效卷积（valid、stride=1）+ 偏置 + ReLU 激活。
DAG 拓扑：x -> windows(滑窗视图) -> conv(沿 C/kh/kw 乘加归约) -> +bias -> relu -> y。

注意：本样例使用 einsum/sliding_window_view，属于 Contraction/Conv 数学参考，不在通用
Vector IR 白名单内，不参与后续 p0/vf 等阶段；实际 Conv/MatMul 类算子应走 Contraction 范式。
"""

import numpy as np

# ---- 常量 ----
# 无


# ---- DAG（纯数学计算，中间变量按拓扑序）----
def conv2d_bias_relu_dag(x, w, bias):
    # 滑窗视图：x (N,C,H,W) -> (N,C,H',W',kh,kw)
    windows = np.lib.stride_tricks.sliding_window_view(
        x, (w.shape[2], w.shape[3]), axis=(2, 3)
    )
    # 卷积：沿 C、kh、kw 乘加归约 -> (N,C_out,H',W')
    conv = np.einsum("nchwab,ocab->nohw", windows, w)
    # bias 广播加
    biased = conv + bias[None, :, None, None]
    # relu
    y = np.maximum(biased, 0)
    return y
