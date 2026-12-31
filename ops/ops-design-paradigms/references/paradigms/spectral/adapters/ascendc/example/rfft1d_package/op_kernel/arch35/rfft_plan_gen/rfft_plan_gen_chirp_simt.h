/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_CHIRP_SIMT_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_CHIRP_SIMT_H

#ifndef __CCE_AICORE_SUPPORT_SIMT__
#error "RfftPlanGen requires SIMT support"
#endif
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "rfft_plan_gen_params.h"

namespace CustomRfft1D {

using namespace AscendC;

constexpr float RFFT_PLAN_CHIRP_SIMT_PI = 3.14159265358979323846f;

// 保持 Vector chirp 的块内相位分解和浮点运算顺序。
template <bool TAIL>
__simt_callee__ __aicore__ inline float RfftPlanChirpSimtAngle(uint32_t local, uint32_t s0, uint32_t n)
{
    const uint32_t twoN = 2 * n;
    const uint32_t base = static_cast<uint32_t>((static_cast<uint64_t>(s0) * s0) % twoN);
    const float coeff = (TAIL ? -2.0f : 2.0f) * static_cast<float>(s0);
    const float ramp = static_cast<float>(local);
    float angle = ramp * ramp;
    float corr = coeff * ramp;
    angle = angle + corr;
    angle = angle + static_cast<float>(base);
    corr = floorf(angle * (1.0f / static_cast<float>(twoN)));
    angle = angle - corr * static_cast<float>(twoN);
    return angle * (RFFT_PLAN_CHIRP_SIMT_PI / static_cast<float>(n));
}

template <bool TAIL>
__simt_vf__ __aicore__ __launch_bounds__(RFFT_PLAN_CHIRP_SIMT_THREADS) inline void RfftPlanChirpSimtVF(
    __gm__ float* plan, __gm__ float* wrappedBeta, uint32_t n, uint32_t lengthPad, uint32_t tailBegin,
    uint32_t chirpBlock, uint64_t alphaBase, uint64_t conjRealBase, uint64_t conjImagBase, uint32_t workerIdx,
    uint32_t workerCapacity)
{
    const uint32_t total = TAIL ? (lengthPad - tailBegin) : n;
    const uint32_t perBlock = (total + workerCapacity - 1) / workerCapacity;
    const uint32_t start = workerIdx * perBlock;
    const uint32_t end = (start + perBlock < total) ? start + perBlock : total;
    for (uint32_t idx = start + threadIdx.x; idx < end; idx += blockDim.x) {
        const uint32_t pos = TAIL ? (tailBegin + idx) : idx;
        const uint32_t block = idx / chirpBlock;
        const uint32_t local = idx - block * chirpBlock;
        const uint32_t blockPos = TAIL ? (tailBegin + block * chirpBlock) : (block * chirpBlock);
        const uint32_t s0 = TAIL ? (lengthPad - blockPos) : blockPos;
        const float angle = RfftPlanChirpSimtAngle<TAIL>(local, s0, n);
        float sinValue;
        float cosValue;
        sincosf(angle, &sinValue, &cosValue);
        sinValue = (sinValue < RFFT_PLAN_CLAMP_THRESHOLD && sinValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : sinValue;
        cosValue = (cosValue < RFFT_PLAN_CLAMP_THRESHOLD && cosValue > -RFFT_PLAN_CLAMP_THRESHOLD) ? 0.0f : cosValue;

        if constexpr (!TAIL) {
            asc_stcg(reinterpret_cast<__gm__ float2*>(plan + alphaBase + 2ULL * pos), make_float2(cosValue, -sinValue));
        }
        asc_stcg(reinterpret_cast<__gm__ float2*>(wrappedBeta + 2ULL * pos), make_float2(cosValue, sinValue));
        asc_stcg(reinterpret_cast<__gm__ float2*>(plan + conjRealBase + 2ULL * pos), make_float2(cosValue, cosValue));
        asc_stcg(reinterpret_cast<__gm__ float2*>(plan + conjImagBase + 2ULL * pos), make_float2(sinValue, -sinValue));
    }
}

__aicore__ inline void RfftPlanChirpSimtGenerate(__gm__ float* plan, __gm__ float* wrappedBeta, uint32_t n,
                                                 uint32_t lengthPad, uint32_t tailBegin, uint64_t packSize,
                                                 uint32_t workerIdx, uint32_t workerCapacity)
{
    const uint32_t chirpBlock = (1024 < ((1u << 22) / n)) ? 1024 : ((1u << 22) / n);
    const uint64_t alphaBase = 2ULL * packSize;
    const uint64_t conjRealBase = alphaBase + 2ULL * n;
    const uint64_t conjImagBase = conjRealBase + 2ULL * lengthPad;

    asc_vf_call<RfftPlanChirpSimtVF<false>>(dim3{RFFT_PLAN_CHIRP_SIMT_THREADS}, plan, wrappedBeta, n, lengthPad,
                                            tailBegin, chirpBlock, alphaBase, conjRealBase, conjImagBase, workerIdx,
                                            workerCapacity);
    asc_vf_call<RfftPlanChirpSimtVF<true>>(dim3{RFFT_PLAN_CHIRP_SIMT_THREADS}, plan, wrappedBeta, n, lengthPad,
                                           tailBegin, chirpBlock, alphaBase, conjRealBase, conjImagBase, workerIdx,
                                           workerCapacity);
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_CHIRP_SIMT_H
