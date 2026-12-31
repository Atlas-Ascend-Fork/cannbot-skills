/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_rfft_fast_dft.h
 * \brief KernelRfftFastDFT（FastDFT path）+ 设备侧 TCubeTiling 构造（PrepareTiling 系列）
 */

#ifndef CUSTOM_RFFT1D_H
#define CUSTOM_RFFT1D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matrix/matmul/matmul.h"
#include "lib/pad/kernel_operator_pad_intf.h"

#ifdef __CCE_AICORE__
#include "lib/matmul_intf.h"
#endif

namespace CustomRfft1D {

using namespace AscendC;

#ifdef __CCE_AICORE__
using namespace matmul;

constexpr uint32_t BLOCK_LEN_FP32 = 8;
constexpr uint32_t MAX_VEC_ELEMS_PER_REP = 64;
constexpr uint32_t TMP_BUF_NUM_FIRST_PART = 3;
constexpr uint32_t TMP_BUF_NUM_SECOND_PART = 2;
constexpr uint32_t MAX_FACTORS_LEN = 3;
constexpr uint32_t RFFT_HALF = 2;

constexpr uint32_t TILING_FAST_BASE_M = 128;
constexpr uint32_t TILING_FAST_BASE_N = 128;
constexpr uint32_t TILING_FAST_BASE_K = 64;
constexpr uint32_t TILING_FAST_BASE_DEFAULT = 16;
constexpr uint32_t TILING_FAST_DEPTH_A = 8;
constexpr uint32_t TILING_FAST_DEPTH_B = 7;

constexpr uint32_t TILING_SECOND_BASE_M = 64;
constexpr uint32_t TILING_SECOND_BASE_N = 128;
constexpr uint32_t TILING_SECOND_BASE_K = 64;
constexpr uint32_t TILING_THIRD_BASE_M = 16;
constexpr uint32_t TILING_THIRD_BASE_N = 256;
constexpr uint32_t TILING_THIRD_BASE_K = 16;

constexpr uint32_t BATCHES_PER_CORE_BLUESTEIN = 1;
constexpr uint32_t LEFT_OVER_BATCHES_BLUESTEIN = 0;

constexpr uint32_t COMPLEX = 2;
constexpr uint8_t TMP_TENSOR_SIZE_MULTIPLIER = 3;

constexpr uint32_t MAX_FFT_LEN = 64 * 64 * 64 * 2;

__aicore__ inline uint32_t GetLogicalCoreIdx()
{
    const uint32_t ratio = static_cast<uint32_t>(GetTaskRatio());
    return static_cast<uint32_t>(GetBlockIdx()) / (ratio == 0U ? 1U : ratio);
}

class KernelRfftFastDFT {
public:
    TPipe& pipe;
    using inputAType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_X>;
    using outputCType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_Y>;
    Matmul<inputAType, inputAType, outputCType> matmulObj;

    uint32_t batches;
    uint32_t modeLength;
    uint32_t cores;
    uint32_t batchesPerCoreCeil;

    __aicore__ inline KernelRfftFastDFT(TPipe& pipe_, const uint32_t& length, const uint32_t& batchesPerCore,
                                        const uint32_t& leftOverBatches, const uint32_t& dftOverallSize)
        : pipe(pipe_),
          fftLength(length),
          batchesPerCore(batchesPerCore),
          leftOverBatches(leftOverBatches),
          dftOverallSize(dftOverallSize)
    {
        modeLength = (fftLength / RFFT_HALF + 1) * COMPLEX;

        cores = GetBlockNum();
        if (cores == 0) {
            return;
        }

        batches = batchesPerCore * cores + leftOverBatches;
        batchesPerCoreCeil = static_cast<uint32_t>((static_cast<uint64_t>(batches) + cores - 1) / cores);
    }

    // 满核仍处理 ceil(B/C) 个 Batch，尾核只处理 rem 个，避免从 B-ceil 起点造成重叠。
    // 非活跃核返回合法的 dummy M，仅用于 Matmul 注册，Process 不会启动计算。
    __aicore__ inline uint32_t LocalBatches() const
    {
        const uint32_t coreIdx = GetLogicalCoreIdx();
        const uint32_t fullBlocks = batches / batchesPerCoreCeil;
        const uint32_t rem = batches % batchesPerCoreCeil;
        if (coreIdx < fullBlocks) {
            return batchesPerCoreCeil;
        }
        if (rem > 0 && coreIdx == fullBlocks) {
            return rem;
        }
        return batchesPerCoreCeil;
    }

    __aicore__ inline int64_t BatchOffset() const
    {
        const uint32_t coreIdx = GetLogicalCoreIdx();
        const uint32_t fullBlocks = batches / batchesPerCoreCeil;
        const uint32_t rem = batches % batchesPerCoreCeil;
        if (coreIdx < fullBlocks) {
            return static_cast<int64_t>(batchesPerCoreCeil) * coreIdx;
        }
        if (rem > 0 && coreIdx == fullBlocks) {
            return static_cast<int64_t>(batchesPerCoreCeil) * fullBlocks;
        }
        return -1;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dftMatrix, GM_ADDR y)
    {
        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, static_cast<uint64_t>(batches) * fftLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y, static_cast<uint64_t>(batches) * modeLength);

        dftGm.SetGlobalBuffer((__gm__ DTYPE_X*)dftMatrix, dftOverallSize);
    }

    __aicore__ inline void Process()
    {
        Compute();
    }

private:
    const uint32_t fftLength;
    const uint32_t batchesPerCore;
    const uint32_t leftOverBatches;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_X> dftGm;

    uint32_t dftOverallSize;

    __aicore__ void CubeDftMul(GlobalTensor<DTYPE_X>& a1, GlobalTensor<DTYPE_X>& b1, GlobalTensor<DTYPE_Y>& c1,
                               bool accumulate = false)
    {
        const uint32_t localBatches = LocalBatches();
        if (localBatches != batchesPerCoreCeil) {
            // 注册时使用统一 ceil M；尾核必须通过执行消息下发真实 rem，限制实际读写行数。
            matmulObj.SetTail(static_cast<int>(localBatches));
        }
        matmulObj.SetTensorA(a1);
        matmulObj.SetTensorB(b1);
        matmulObj.IterateAll(c1, accumulate);

        matmulObj.End();
        PipeBarrier<PIPE_ALL>();
    }

    // Count DFT directly (the entire input is multiplied on 1 DFT matrix)
    __aicore__ inline void CountWholeDft()
    {
        if (g_coreType == AIV and GetSubBlockIdx() != 0) {
            return;
        }
        const int64_t offset = BatchOffset();
        if (offset < 0) {
            return;
        }
        int64_t offsetX = fftLength * offset;
        int64_t offsetY = modeLength * offset;

        GlobalTensor<DTYPE_X> inputX = xGm[offsetX];
        GlobalTensor<DTYPE_X> inputDFT = dftGm;
        GlobalTensor<DTYPE_Y> outputY = yGm[offsetY];
        CubeDftMul(inputX, inputDFT, outputY);
    }

    // Depending on the input length perform an FFT computation
    __aicore__ inline void Compute()
    {
        CountWholeDft();
    }
};

#endif // #ifdef __CCE_AICORE__

__aicore__ inline uint32_t RoundUpBlock(const uint32_t& src, const uint32_t& blockLen = BLOCK_LEN_FP32)
{
    if (blockLen != 0) {
        return src != 0 ? src + (blockLen - src % blockLen) % blockLen : blockLen;
    }
    return blockLen;
}

__aicore__ inline uint32_t RoundDownBlock(const uint32_t& src, const uint32_t& blockLen = BLOCK_LEN_FP32)
{
    if (blockLen != 0) {
        return (src / blockLen) * blockLen;
    }
    return blockLen;
}

__aicore__ inline TCubeTiling PrepareTiling(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    bool good_tiling = (k > MAX_VEC_ELEMS_PER_REP) || ((k & (k - 1)) == 0);
    tiling.baseM = good_tiling ? TILING_FAST_BASE_M : TILING_FAST_BASE_DEFAULT;
    tiling.baseN = good_tiling ? TILING_FAST_BASE_N : TILING_FAST_BASE_DEFAULT;
    tiling.baseK = good_tiling ? TILING_FAST_BASE_K : TILING_FAST_BASE_DEFAULT;
    tiling.depthA1 = TILING_FAST_DEPTH_A;
    tiling.depthB1 = TILING_FAST_DEPTH_B;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

__aicore__ inline TCubeTiling PrepareTiling1(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = TILING_FAST_BASE_M;
    tiling.baseN = TILING_FAST_BASE_N;
    tiling.baseK = TILING_FAST_BASE_K;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

__aicore__ inline void SetRfftBatchTiling(TCubeTiling& tiling, uint32_t batch, uint32_t m, uint32_t n, uint32_t k)
{
    tiling.BatchNum = batch;
    tiling.batchM = 1;
    tiling.batchN = 1;
    tiling.singleBatchM = 1;
    tiling.singleBatchN = 1;
    tiling.ALayoutInfoB = 1;
    tiling.ALayoutInfoS = m;
    tiling.ALayoutInfoN = 1;
    tiling.ALayoutInfoG = 1;
    tiling.ALayoutInfoD = k;
    tiling.BLayoutInfoB = batch;
    tiling.BLayoutInfoS = n;
    tiling.BLayoutInfoN = 1;
    tiling.BLayoutInfoG = 1;
    tiling.BLayoutInfoD = k;
    tiling.CLayoutInfoB = batch;
    tiling.CLayoutInfoS1 = m;
    tiling.CLayoutInfoN = 1;
    tiling.CLayoutInfoG = 1;
    tiling.CLayoutInfoS2 = n;
}

__aicore__ inline TCubeTiling PrepareTiling2(unsigned int m, unsigned int n, unsigned int k, unsigned int batch)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = TILING_SECOND_BASE_M;
    tiling.baseN = TILING_SECOND_BASE_N;
    tiling.baseK = TILING_SECOND_BASE_K;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    SetRfftBatchTiling(tiling, batch, m, n, k);

    return tiling;
}

__aicore__ inline TCubeTiling PrepareTiling3(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = TILING_THIRD_BASE_M;
    tiling.baseN = TILING_THIRD_BASE_N;
    tiling.baseK = TILING_THIRD_BASE_K;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

__aicore__ inline TCubeTiling PrepareTiling4(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = TILING_THIRD_BASE_M;
    tiling.baseN = TILING_THIRD_BASE_N;
    tiling.baseK = TILING_THIRD_BASE_K;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

__aicore__ inline TCubeTiling PrepareTiling5(unsigned int m, unsigned int n, unsigned int k, unsigned int batch)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = 64;
    tiling.baseN = 128;
    tiling.baseK = 64;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    SetRfftBatchTiling(tiling, batch, m, n, k);

    return tiling;
}

__aicore__ inline TCubeTiling PrepareTiling6(unsigned int m, unsigned int n, unsigned int k)
{
    TCubeTiling tiling;

    tiling.usedCoreNum = 1;
    tiling.M = m;
    tiling.N = n;
    tiling.Ka = k;
    tiling.Kb = k;
    tiling.singleCoreM = tiling.M;
    tiling.singleCoreN = tiling.N;
    tiling.singleCoreK = tiling.Ka;
    tiling.baseM = 16;
    tiling.baseN = 256;
    tiling.baseK = 16;
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 1;
    tiling.iterateOrder = 1;
    tiling.shareMode = 0;
    tiling.shareL1Size = 0;
    tiling.shareL0CSize = 0;
    tiling.shareUbSize = 0;
    tiling.batchM = 0;
    tiling.batchN = 0;
    tiling.singleBatchM = 0;
    tiling.singleBatchN = 0;

    return tiling;
}

} // namespace CustomRfft1D

#endif
