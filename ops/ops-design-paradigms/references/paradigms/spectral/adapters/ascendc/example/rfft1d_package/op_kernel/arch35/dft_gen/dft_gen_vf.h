/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_DFT_GEN_VF_H
#define CUSTOM_RFFT1D_DFT_GEN_VF_H

#include "kernel_operator.h"

namespace CustomRfft1D {

using namespace AscendC;

__simd_vf__ inline void DftEvalWrappedVF(__ubuf__ float* angleAddr, __ubuf__ float* rampAddr, uint32_t count,
                                         uint16_t repeatTimes, float row, float j0, float invN, float scale, float n)
{
    Reg::RegTensor<float> angleReg;
    Reg::RegTensor<float> corrReg;
    const uint32_t vecFloats = GetVecLen() / sizeof(float);
    for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        Reg::LoadAlign(angleReg, rampAddr + repeat * vecFloats);
        Reg::Adds(angleReg, angleReg, j0, mask);
        Reg::Muls(angleReg, angleReg, row, mask);
        Reg::Muls(corrReg, angleReg, invN, mask);
        Reg::Truncate<float, RoundMode::CAST_FLOOR>(corrReg, corrReg, mask);
        Reg::Muls(corrReg, corrReg, n, mask);
        Reg::Sub(angleReg, angleReg, corrReg, mask);
        Reg::Muls(angleReg, angleReg, scale, mask);
        Reg::StoreAlign(angleAddr + repeat * vecFloats, angleReg, mask);
    }
}

__simd_vf__ inline void DftClampTinyValuesVF(__ubuf__ float* sinAddr, __ubuf__ float* cosAddr, uint32_t count,
                                             uint16_t repeatTimes)
{
    Reg::RegTensor<float> sinReg;
    Reg::RegTensor<float> cosReg;
    Reg::RegTensor<float> absSinReg;
    Reg::RegTensor<float> absCosReg;
    Reg::RegTensor<float> zeroReg;
    Reg::MaskReg sinMask;
    Reg::MaskReg cosMask;
    const uint32_t vecFloats = GetVecLen() / sizeof(float);
    for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(count);
        Reg::LoadAlign(sinReg, sinAddr + repeat * vecFloats);
        Reg::LoadAlign(cosReg, cosAddr + repeat * vecFloats);
        Reg::Abs(absSinReg, sinReg, mask);
        Reg::Abs(absCosReg, cosReg, mask);
        Reg::Duplicate(zeroReg, 0.0f, mask);
        Reg::Compares<float, CMPMODE::LT>(sinMask, absSinReg, 1.0e-6f, mask);
        Reg::Select(sinReg, zeroReg, sinReg, sinMask);
        Reg::Compares<float, CMPMODE::LT>(cosMask, absCosReg, 1.0e-6f, mask);
        Reg::Select(cosReg, zeroReg, cosReg, cosMask);
        Reg::StoreAlign(sinAddr + repeat * vecFloats, sinReg, mask);
        Reg::StoreAlign(cosAddr + repeat * vecFloats, cosReg, mask);
    }
}

__simd_vf__ inline void DftScaleAndPackVF(__ubuf__ float* dstAddr, __ubuf__ float* cosAddr, __ubuf__ float* sinAddr,
                                          uint32_t calcCount, uint32_t count, float normScale, uint16_t repeatTimes)
{
    Reg::RegTensor<float> cosReg;
    Reg::RegTensor<float> sinReg;
    Reg::RegTensor<float> outReg0;
    Reg::RegTensor<float> outReg1;
    const uint32_t vecFloats = GetVecLen() / sizeof(float);
    uint32_t calcRemaining = calcCount;
    uint32_t outRemaining = 2 * count;
    for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
        Reg::MaskReg inputMask = Reg::UpdateMask<float>(calcRemaining);
        Reg::MaskReg outMask0 = Reg::UpdateMask<float>(outRemaining);
        Reg::MaskReg outMask1 = Reg::UpdateMask<float>(outRemaining);
        Reg::LoadAlign(cosReg, cosAddr + repeat * vecFloats);
        Reg::LoadAlign(sinReg, sinAddr + repeat * vecFloats);
        Reg::Muls(cosReg, cosReg, normScale, inputMask);
        Reg::Muls(sinReg, sinReg, normScale, inputMask);
        Reg::Interleave(outReg0, outReg1, cosReg, sinReg);
        Reg::StoreAlign(dstAddr + 2 * repeat * vecFloats, outReg0, outMask0);
        Reg::StoreAlign(dstAddr + (2 * repeat + 1) * vecFloats, outReg1, outMask1);
    }
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_DFT_GEN_VF_H
