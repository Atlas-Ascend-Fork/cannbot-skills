/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_FIRST_DFT_SIMT_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_FIRST_DFT_SIMT_H

#ifndef __CCE_AICORE_SUPPORT_SIMT__
#error "RfftPlanGen requires SIMT support"
#endif
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "rfft_plan_gen_params.h"

namespace CustomRfft1D {

using namespace AscendC;

constexpr float RFFT_PLAN_FIRST_DFT_SIMT_PI = 3.14159265358979323846f;

template <bool BLUESTEIN>
__simt_vf__ __aicore__ __launch_bounds__(RFFT_PLAN_FIRST_DFT_SIMT_THREADS) inline void RfftPlanFirstDftSimtVF(
    __gm__ float* plan, uint32_t radix, uint64_t realBase, uint64_t packSize, float normScale, float invM,
    uint32_t workerIdx, uint32_t workerCapacity)
{
    __gm__ float2* realPair = reinterpret_cast<__gm__ float2*>(plan + realBase);
    __gm__ float2* invPair = reinterpret_cast<__gm__ float2*>(plan + packSize + realBase);
    const uint32_t total = radix * radix;
    const float invN = 1.0f / static_cast<float>(radix);
    const float scale = -2.0f * RFFT_PLAN_FIRST_DFT_SIMT_PI * invN;
    for (uint32_t idx = workerIdx * blockDim.x + threadIdx.x; idx < total; idx += workerCapacity * blockDim.x) {
        const uint32_t row = idx / radix;
        const uint32_t col = idx - row * radix;
        const uint32_t phase = (row * col) % radix;
        const float angle = static_cast<float>(phase) * scale;
        float sinValue;
        float cosValue;
        sincosf(angle, &sinValue, &cosValue);
        sinValue = (sinValue < RFFT_PLAN_CLAMP_THRESHOLD && sinValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : sinValue;
        cosValue = (cosValue < RFFT_PLAN_CLAMP_THRESHOLD && cosValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : cosValue;

        asc_stcg(realPair + idx, make_float2(cosValue * normScale, sinValue * normScale));
        if constexpr (BLUESTEIN) {
            asc_stcg(realPair + total + idx, make_float2(sinValue * (-normScale), cosValue * normScale));
            asc_stcg(invPair + idx, make_float2(cosValue * invM, sinValue * (-invM)));
            asc_stcg(invPair + total + idx, make_float2(sinValue * invM, cosValue * invM));
        }
    }
}

template <bool BLUESTEIN>
__aicore__ inline void RfftPlanFirstDftSimtLaunch(__gm__ float* plan, uint32_t radix, uint64_t realBase,
                                                  uint64_t packSize, float normScale, float invM, uint32_t workerIdx,
                                                  uint32_t workerCapacity)
{
    asc_vf_call<RfftPlanFirstDftSimtVF<BLUESTEIN>>(dim3{RFFT_PLAN_FIRST_DFT_SIMT_THREADS}, plan, radix, realBase,
                                                   packSize, normScale, invM, workerIdx, workerCapacity);
}

__aicore__ inline void RfftPlanFirstDftSimtGenerate(__gm__ float* plan, uint32_t radix, bool bluestein,
                                                    uint64_t realBase, uint64_t packSize, float normScale, float invM,
                                                    uint32_t workerIdx, uint32_t workerCapacity)
{
    if (bluestein) {
        RfftPlanFirstDftSimtLaunch<true>(plan, radix, realBase, packSize, normScale, invM, workerIdx, workerCapacity);
    } else {
        RfftPlanFirstDftSimtLaunch<false>(plan, radix, realBase, packSize, normScale, invM, workerIdx, workerCapacity);
    }
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_FIRST_DFT_SIMT_H
