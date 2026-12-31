/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_TWIDDLE_SIMT_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_TWIDDLE_SIMT_H

#ifndef __CCE_AICORE_SUPPORT_SIMT__
#error "RfftPlanGen requires SIMT support"
#endif
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "rfft_plan_gen_params.h"

namespace CustomRfft1D {

using namespace AscendC;

constexpr float RFFT_PLAN_TWIDDLE_SIMT_PI = 3.14159265358979323846f;

template <bool BLUESTEIN>
__simt_vf__ __aicore__ __launch_bounds__(RFFT_PLAN_TWIDDLE_SIMT_THREADS) inline void RfftPlanTwiddleSimtVF(
    __gm__ float* plan, uint32_t radix, uint32_t prev, uint64_t twRealBase, uint64_t twImagBase, uint64_t packSize,
    uint32_t workerIdx, uint32_t workerCapacity)
{
    __gm__ float2* realPair = reinterpret_cast<__gm__ float2*>(plan + twRealBase);
    __gm__ float2* imagPair = reinterpret_cast<__gm__ float2*>(plan + twImagBase);
    __gm__ float2* invRealPair = reinterpret_cast<__gm__ float2*>(plan + packSize + twRealBase);
    __gm__ float2* invImagPair = reinterpret_cast<__gm__ float2*>(plan + packSize + twImagBase);
    const uint32_t total = radix * prev;
    const uint32_t period = radix * prev;
    const float invN = 1.0f / static_cast<float>(period);
    const float scale = -2.0f * RFFT_PLAN_TWIDDLE_SIMT_PI * invN;
    for (uint32_t idx = workerIdx * blockDim.x + threadIdx.x; idx < total; idx += workerCapacity * blockDim.x) {
        const uint32_t row = idx / prev;
        const uint32_t col = idx - row * prev;
        const uint32_t phase = (row * col) % period;
        const float angle = static_cast<float>(phase) * scale;
        float sinValue;
        float cosValue;
        sincosf(angle, &sinValue, &cosValue);
        sinValue = (sinValue < RFFT_PLAN_CLAMP_THRESHOLD && sinValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : sinValue;
        cosValue = (cosValue < RFFT_PLAN_CLAMP_THRESHOLD && cosValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : cosValue;

        asc_stcg(realPair + idx, make_float2(cosValue, cosValue));
        asc_stcg(imagPair + idx, make_float2(-sinValue, sinValue));
        if constexpr (BLUESTEIN) {
            asc_stcg(invRealPair + idx, make_float2(cosValue, cosValue));
            asc_stcg(invImagPair + idx, make_float2(sinValue, -sinValue));
        }
    }
}

template <bool BLUESTEIN>
__aicore__ inline void RfftPlanTwiddleSimtLaunch(__gm__ float* plan, uint32_t radix, uint32_t prev, uint64_t twRealBase,
                                                 uint64_t twImagBase, uint64_t packSize, uint32_t workerIdx,
                                                 uint32_t workerCapacity)
{
    asc_vf_call<RfftPlanTwiddleSimtVF<BLUESTEIN>>(dim3{RFFT_PLAN_TWIDDLE_SIMT_THREADS}, plan, radix, prev, twRealBase,
                                                  twImagBase, packSize, workerIdx, workerCapacity);
}

__aicore__ inline void RfftPlanTwiddleSimtGenerate(__gm__ float* plan, uint32_t radix, uint32_t prev, bool bluestein,
                                                   uint64_t twRealBase, uint64_t twImagBase, uint64_t packSize,
                                                   uint32_t workerIdx, uint32_t workerCapacity)
{
    if (bluestein) {
        RfftPlanTwiddleSimtLaunch<true>(plan, radix, prev, twRealBase, twImagBase, packSize, workerIdx, workerCapacity);
    } else {
        RfftPlanTwiddleSimtLaunch<false>(plan, radix, prev, twRealBase, twImagBase, packSize, workerIdx,
                                         workerCapacity);
    }
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_TWIDDLE_SIMT_H
