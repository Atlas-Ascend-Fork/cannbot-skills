/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_H

#include "kernel_operator.h"
#include "rfft_plan_gen/rfft_plan_gen_core.h"

namespace CustomRfft1D {

// 公共 CT/Bluestein plan 生成入口。调用方负责 TPipe、BlockDim 和生成后的发布同步。
template <uint32_t PLAN_PATH>
__aicore__ inline void RfftPlanInvoke(TPipe& pipe, GM_ADDR plan, GM_ADDR wrappedBeta, const RfftPlanGenParams& params,
                                      uint32_t workerIdx, uint32_t workerCapacity)
{
    RfftPlanGenCore<PLAN_PATH> op(pipe);
    op.Init(plan, wrappedBeta, params, workerIdx, workerCapacity);
    op.Process();
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_H
