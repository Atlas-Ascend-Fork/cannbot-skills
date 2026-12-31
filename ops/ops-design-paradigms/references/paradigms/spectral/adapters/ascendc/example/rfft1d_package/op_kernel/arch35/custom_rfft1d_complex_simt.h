/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_COMPLEX_SIMT_H
#define CUSTOM_RFFT1D_COMPLEX_SIMT_H

#ifndef __CCE_AICORE_SUPPORT_SIMT__
#error "Rfft1D complex SIMT requires SIMT support"
#endif

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace CustomRfft1D {

using namespace AscendC;

constexpr uint32_t RFFT1D_COMPLEX_SIMT_THREADS = 2048U;

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DComplexMulUbSimtVF(
    __ubuf__ float* src, __ubuf__ float* dst, __ubuf__ float* betaReal, __ubuf__ float* betaImag, uint32_t pairCount)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const uint32_t base = idx * 2U;
        const float realValue = src[base];
        const float imagValue = src[base + 1U];
        const float betaReal0 = betaReal[base];
        const float betaReal1 = betaReal[base + 1U];
        const float betaImag0 = betaImag[base];
        const float betaImag1 = betaImag[base + 1U];
        dst[base] = realValue * betaReal0 + imagValue * betaImag0;
        dst[base + 1U] = imagValue * betaReal1 + realValue * betaImag1;
    }
}

__aicore__ inline void Rfft1DComplexMulUbSimt(__ubuf__ float* src, __ubuf__ float* dst, __ubuf__ float* betaReal,
                                              __ubuf__ float* betaImag, uint32_t pairCount)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DComplexMulUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, src, dst, betaReal, betaImag,
                                              pairCount);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DComplexMulSplitUbSimtVF(
    __ubuf__ float* src, __ubuf__ float* betaReal, __ubuf__ float* betaImag, __ubuf__ float* real, __ubuf__ float* imag,
    uint32_t pairCount)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const uint32_t base = idx * 2U;
        const float realValue = src[base];
        const float imagValue = src[base + 1U];
        real[idx] = realValue * betaReal[base] + imagValue * betaImag[base];
        imag[idx] = imagValue * betaReal[base + 1U] + realValue * betaImag[base + 1U];
    }
}

__aicore__ inline void Rfft1DComplexMulSplitUbSimt(__ubuf__ float* src, __ubuf__ float* betaReal,
                                                   __ubuf__ float* betaImag, __ubuf__ float* real, __ubuf__ float* imag,
                                                   uint32_t pairCount)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DComplexMulSplitUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, src, betaReal, betaImag, real,
                                                   imag, pairCount);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DInverseInputUbSimtVF(
    __ubuf__ float* src, __ubuf__ float* dst, uint32_t pairCount, uint32_t negativeImag)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const uint32_t base = idx * 2U;
        const float realValue = src[base];
        const float imagValue = src[base + 1U];
        dst[base] = negativeImag != 0U ? -imagValue : imagValue;
        dst[base + 1U] = realValue;
    }
}

__aicore__ inline void Rfft1DInverseInputUbSimt(__ubuf__ float* src, __ubuf__ float* dst, uint32_t pairCount,
                                                uint32_t negativeImag)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DInverseInputUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, src, dst, pairCount, negativeImag);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DSplitInputUbSimtVF(
    __ubuf__ float* src, __ubuf__ float* real, __ubuf__ float* imag, uint32_t pairCount)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const uint32_t base = idx * 2U;
        real[idx] = src[base];
        imag[idx] = src[base + 1U];
    }
}

__aicore__ inline void Rfft1DSplitInputUbSimt(__ubuf__ float* src, __ubuf__ float* real, __ubuf__ float* imag,
                                              uint32_t pairCount)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DSplitInputUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, src, real, imag, pairCount);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DMulInputCoeffsUbSimtVF(
    __ubuf__ float* input, __ubuf__ float* alpha, __ubuf__ float* real, __ubuf__ float* imag, uint32_t pairCount)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const float value = input[idx];
        real[idx] = value * alpha[2U * idx];
        imag[idx] = value * alpha[2U * idx + 1U];
    }
}

__aicore__ inline void Rfft1DMulInputCoeffsUbSimt(__ubuf__ float* input, __ubuf__ float* alpha, __ubuf__ float* real,
                                                  __ubuf__ float* imag, uint32_t pairCount)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DMulInputCoeffsUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, input, alpha, real, imag,
                                                  pairCount);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DPackCtBetaUbSimtVF(
    __ubuf__ float* src, __ubuf__ float* real, __ubuf__ float* imag, uint32_t pairCount, float invNormScale)
{
    for (uint32_t idx = threadIdx.x; idx < pairCount; idx += blockDim.x) {
        const uint32_t base = idx * 2U;
        const float realValue = src[base] * invNormScale;
        const float imagValue = src[base + 1U] * invNormScale;
        real[base] = realValue;
        real[base + 1U] = realValue;
        imag[base] = -imagValue;
        imag[base + 1U] = imagValue;
    }
}

__aicore__ inline void Rfft1DPackCtBetaUbSimt(__ubuf__ float* src, __ubuf__ float* real, __ubuf__ float* imag,
                                              uint32_t pairCount, float invNormScale)
{
    if (pairCount != 0U) {
        asc_vf_call<Rfft1DPackCtBetaUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, src, real, imag, pairCount,
                                              invNormScale);
    }
}

__simt_vf__ __aicore__ __launch_bounds__(RFFT1D_COMPLEX_SIMT_THREADS) inline void Rfft1DFillUbSimtVF(
    __ubuf__ float* dst, uint32_t count, float value)
{
    for (uint32_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
        dst[idx] = value;
    }
}

__aicore__ inline void Rfft1DFillUbSimt(__ubuf__ float* dst, uint32_t count, float value)
{
    if (count != 0U) {
        asc_vf_call<Rfft1DFillUbSimtVF>(dim3{RFFT1D_COMPLEX_SIMT_THREADS}, dst, count, value);
    }
}

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_COMPLEX_SIMT_H
