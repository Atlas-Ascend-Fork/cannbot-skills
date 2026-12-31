/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_rfft_bluestein.h
 * \brief KernelRfftBluestein（Bluestein chirp-z path）
 */

#ifndef CUSTOM_RFFT1D_BLUESTEIN_H
#define CUSTOM_RFFT1D_BLUESTEIN_H

#include "kernel_rfft_fast_dft.h"
#include "custom_rfft1d_complex_simt.h"
#include "kernel_rfft_cooley_tukey.h"
#include "custom_rfft1d_tiling_data.h"

namespace CustomRfft1D {

using namespace AscendC;
using namespace matmul;

class KernelRfftBluestein {
public:
    KernelRfftCooleyTukey ct;

    __aicore__ inline KernelRfftBluestein(TPipe& pipe, CustomRfft1DTilingData* tilingData_)
        : ct(pipe, tilingData_),
          tilingData(tilingData_)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dft, GM_ADDR y, GM_ADDR workspace)
    {
        this->dftAddr = dft;
        if (GetBlockNum() == 0) {
            return;
        }

        dftGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dft, dftRealOverallSize);
        auto dftPointer = (__gm__ DTYPE_X*)dft + dftRealOverallSize;
        dftGmImag.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, dftImagOverallSize);
        dftPointer += dftImagOverallSize;

        twiddleGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, twiddleOverallSize);
        dftPointer += twiddleOverallSize;
        twiddleGmImag.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, twiddleOverallSize);

        auto bluesteinPointer = (__gm__ DTYPE_X*)dft + COMPLEX * fftMatrOverallSize;

        alphaGm.SetGlobalBuffer((__gm__ DTYPE_X*)bluesteinPointer, COMPLEX * fftLength);
        bluesteinPointer += COMPLEX * fftLength;
        conjBetaRealGm.SetGlobalBuffer((__gm__ DTYPE_X*)bluesteinPointer, COMPLEX * fftLengthPad);
        bluesteinPointer += COMPLEX * fftLengthPad;
        conjBetaImagGm.SetGlobalBuffer((__gm__ DTYPE_X*)bluesteinPointer, COMPLEX * fftLengthPad);
        bluesteinPointer += COMPLEX * fftLengthPad;
        ctBetaRealGm.SetGlobalBuffer((__gm__ DTYPE_X*)bluesteinPointer, COMPLEX * fftLengthPad);
        bluesteinPointer += COMPLEX * fftLengthPad;
        ctBetaImagGm.SetGlobalBuffer((__gm__ DTYPE_X*)bluesteinPointer, COMPLEX * fftLengthPad);

        uint32_t copyLenIn = fftLength * batchesCurCore;
        uint32_t copyLenOut = COMPLEX * outLength * batchesCurCore;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + inputOffset, copyLenIn);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + outputOffset, copyLenOut);
        auto doubleXPos = workspace + matmulTmpsSize;

        const uint32_t tmpResSize = COMPLEX * fftLengthPad + BLOCK_LEN_FP32;

        doubleXGm.SetGlobalBuffer((__gm__ DTYPE_X*)doubleXPos + coreIdx * tmpResSize, tmpResSize);
        auto ctResPos = doubleXPos + (coreNum * tmpResSize + 1) * sizeof(DTYPE_X);
        ctResGm.SetGlobalBuffer((__gm__ DTYPE_X*)ctResPos + coreIdx * tmpResSize, tmpResSize);

        ct.Init(workspace + matmulTmpsSize, dft, ctResPos + sizeof(DTYPE_X), workspace);

        this->workspace = workspace;
    }

    __aicore__ inline void Process()
    {
        if (g_coreType == AIV && (coreIdx >= coreNum || subIdx != 0)) {
            return;
        }

        Compute();
    }

    // Kernel 内置 plan：由 0 号 MIX 组复用正向 CT 生成未归一化 beta 频谱。
    __aicore__ inline void GenerateCtBeta(GM_ADDR betaInterleaved)
    {
        if (GetBlockIdx() != 0) {
            return;
        }
        GlobalTensor<DTYPE_X> betaGm;
        betaGm.SetGlobalBuffer((__gm__ DTYPE_X*)betaInterleaved, COMPLEX * fftLengthPad);
        SplitInput(betaGm, doubleXGm);

        const uint32_t tmpResSize = COMPLEX * fftLengthPad + BLOCK_LEN_FP32;
        GM_ADDR doubleXPos = workspace + matmulTmpsSize;
        GM_ADDR ctXPos = doubleXPos + (coreNum * tmpResSize + 1) * sizeof(DTYPE_X);
        ct.ReInit(doubleXPos, dftAddr, ctXPos + sizeof(DTYPE_X));
        PipeBarrier<PIPE_ALL>();
        ct.Process();
        PipeBarrier<PIPE_ALL>();
        PackCtBeta();
        PipeBarrier<PIPE_ALL>();
    }

private:
    CustomRfft1DTilingData* tilingData;
    const int32_t& fftLength = tilingData->length;
    const int32_t& fftLengthPad = tilingData->lengthPad;
    const int32_t& outLength = tilingData->outLength; // other mentions must be multiplied by 2!
    const uint32_t& batchesPerCore = tilingData->batchesPerCore;
    const uint32_t& leftOverBatches = tilingData->leftOverBatches;

    const uint32_t& matmulTmpsSize = tilingData->matmulTmpsSize;

    const uint32_t& dftRealOverallSize = tilingData->dftRealOverallSize;
    const uint32_t& dftImagOverallSize = tilingData->dftImagOverallSize;
    const uint32_t& twiddleOverallSize = tilingData->twiddleOverallSize;
    const uint32_t& fftMatrOverallSize = tilingData->fftMatrOverallSize;

    GM_ADDR dftAddr;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;

    GlobalTensor<DTYPE_X> dftGmReal;
    GlobalTensor<DTYPE_X> dftGmImag;

    GlobalTensor<DTYPE_X> twiddleGmReal;
    GlobalTensor<DTYPE_X> twiddleGmImag;

    GlobalTensor<DTYPE_X> alphaGm;
    GlobalTensor<DTYPE_X> ctBetaRealGm;
    GlobalTensor<DTYPE_X> ctBetaImagGm;
    GlobalTensor<DTYPE_X> conjBetaRealGm;
    GlobalTensor<DTYPE_X> conjBetaImagGm;

    GlobalTensor<DTYPE_X> doubleXGm;
    GlobalTensor<DTYPE_X> ctResGm;

    const uint32_t coreIdx = GetLogicalCoreIdx();
    const uint32_t subIdx = GetSubBlockIdx();
    const uint32_t coreNum = GetBlockNum();

    const uint32_t batchesCurCore = batchesPerCore + (coreIdx < leftOverBatches);
    const uint32_t batchesOffset = coreIdx * batchesPerCore + (coreIdx < leftOverBatches ? coreIdx : leftOverBatches);
    const uint32_t inputOffset = batchesOffset * fftLength;
    const uint32_t outputOffset = batchesOffset * COMPLEX * outLength;
    GM_ADDR workspace;

    __aicore__ inline void MulInputCoeffsFused(const uint32_t& curBatch)
    {
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        // 直接从实数输入和 alpha 生成 CT 所需的 real/imag 两个平面，省去 [x,x] 中间区和首次 SplitInput。
        const uint32_t pairsPerIter = RoundDownBlock(ct.ubLen / 5, 64);
        LocalTensor<DTYPE_X> inputUb = ct.AllocTmpTensor(pairsPerIter);
        LocalTensor<DTYPE_X> alphaUb = ct.AllocTmpTensor(COMPLEX * pairsPerIter);
        LocalTensor<DTYPE_X> realUb = ct.AllocTmpTensor(pairsPerIter);
        LocalTensor<DTYPE_X> imagUb = ct.AllocTmpTensor(pairsPerIter);

        for (uint32_t offset = 0; offset < static_cast<uint32_t>(fftLength); offset += pairsPerIter) {
            const uint32_t count = (fftLength - offset < pairsPerIter) ? fftLength - offset : pairsPerIter;
            DataCopyPad(inputUb, xGm[curBatch * fftLength + offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(alphaUb, alphaGm[COMPLEX * offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(COMPLEX * count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            Rfft1DMulInputCoeffsUbSimt((__ubuf__ float*)inputUb.GetPhyAddr(), (__ubuf__ float*)alphaUb.GetPhyAddr(),
                                       (__ubuf__ float*)realUb.GetPhyAddr(), (__ubuf__ float*)imagUb.GetPhyAddr(),
                                       count);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(doubleXGm[offset], realUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            DataCopyPad(doubleXGm[fftLengthPad + offset], imagUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t offset = fftLength; offset < static_cast<uint32_t>(fftLengthPad); offset += pairsPerIter) {
            const uint32_t count = (fftLengthPad - offset < pairsPerIter) ? fftLengthPad - offset : pairsPerIter;
            Rfft1DFillUbSimt((__ubuf__ float*)realUb.GetPhyAddr(), count, 0.0f);
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(doubleXGm[offset], realUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            DataCopyPad(doubleXGm[fftLengthPad + offset], realUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        ct.FreeTmpTensor(5 * pairsPerIter);
    }

    __aicore__ inline void SplitInput(GlobalTensor<DTYPE_X> src, GlobalTensor<DTYPE_X> dst)
    {
        const uint32_t xLen = COMPLEX * fftLengthPad;
        const uint32_t partUb = RoundDownBlock(ct.ubLen / 3, 64);

        LocalTensor<DTYPE_X> ubInput = ct.AllocTmpTensor(partUb);
        LocalTensor<DTYPE_X> realUb = ct.AllocTmpTensor(partUb);
        LocalTensor<DTYPE_X> imagUb = ct.AllocTmpTensor(partUb);

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        for (uint32_t offset = 0; offset < xLen; offset += partUb) {
            const uint32_t count = (xLen - offset < partUb) ? xLen - offset : partUb;
            DataCopyPad(ubInput, src[offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            Rfft1DSplitInputUbSimt((__ubuf__ float*)ubInput.GetPhyAddr(), (__ubuf__ float*)realUb.GetPhyAddr(),
                                   (__ubuf__ float*)imagUb.GetPhyAddr(), count / COMPLEX);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(dst[offset / COMPLEX], realUb,
                        DataCopyExtParams{1, static_cast<uint32_t>((count / COMPLEX) * sizeof(DTYPE_X)), 0, 0, 0});
            DataCopyPad(dst[offset / COMPLEX + xLen / COMPLEX], imagUb,
                        DataCopyExtParams{1, static_cast<uint32_t>((count / COMPLEX) * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        ct.FreeTmpTensor(3 * partUb);
    }

    __aicore__ inline void MulsCoeffs(GlobalTensor<DTYPE_X> input, GlobalTensor<DTYPE_X> output, bool last = 0)
    {
        const uint32_t whole = COMPLEX * (last ? outLength : fftLengthPad);
        const uint32_t partSize = RoundDownBlock(ct.ubLen / 4, 64);
        auto curBetaReal = last ? conjBetaRealGm : ctBetaRealGm;
        auto curBetaImag = last ? conjBetaImagGm : ctBetaImagGm;

        LocalTensor<DTYPE_X> srcUb = ct.AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> dstUb = ct.AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> betaRealUb = ct.AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> betaImagUb = ct.AllocTmpTensor(partSize);

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        for (uint32_t offset = 0; offset < whole; offset += partSize) {
            const uint32_t count = (whole - offset < partSize) ? whole - offset : partSize;
            DataCopyPad(srcUb, input[1 + offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(betaRealUb, curBetaReal[offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(betaImagUb, curBetaImag[offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            Rfft1DComplexMulUbSimt((__ubuf__ float*)srcUb.GetPhyAddr(), (__ubuf__ float*)dstUb.GetPhyAddr(),
                                   (__ubuf__ float*)betaRealUb.GetPhyAddr(), (__ubuf__ float*)betaImagUb.GetPhyAddr(),
                                   count / COMPLEX);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(output[offset], dstUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        ct.FreeTmpTensor(4 * partSize);
    }

    __aicore__ inline void MulsCoeffsSplitInputFused()
    {
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        // ctBeta 复数乘与第二次 SplitInput 合并，直接生成反向 CT 的 real/imag 平面。
        const uint32_t pairsPerIter = RoundDownBlock(ct.ubLen / 8, 64);
        LocalTensor<DTYPE_X> srcUb = ct.AllocTmpTensor(COMPLEX * pairsPerIter);
        LocalTensor<DTYPE_X> betaRealUb = ct.AllocTmpTensor(COMPLEX * pairsPerIter);
        LocalTensor<DTYPE_X> betaImagUb = ct.AllocTmpTensor(COMPLEX * pairsPerIter);
        LocalTensor<DTYPE_X> realUb = ct.AllocTmpTensor(pairsPerIter);
        LocalTensor<DTYPE_X> imagUb = ct.AllocTmpTensor(pairsPerIter);

        for (uint32_t pairOffset = 0; pairOffset < static_cast<uint32_t>(fftLengthPad); pairOffset += pairsPerIter) {
            const uint32_t count =
                (fftLengthPad - pairOffset < pairsPerIter) ? fftLengthPad - pairOffset : pairsPerIter;
            const uint32_t floatCount = COMPLEX * count;
            const uint32_t floatOffset = COMPLEX * pairOffset;
            DataCopyPad(srcUb, ctResGm[1 + floatOffset],
                        DataCopyExtParams{1, static_cast<uint32_t>(floatCount * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(betaRealUb, ctBetaRealGm[floatOffset],
                        DataCopyExtParams{1, static_cast<uint32_t>(floatCount * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(betaImagUb, ctBetaImagGm[floatOffset],
                        DataCopyExtParams{1, static_cast<uint32_t>(floatCount * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            Rfft1DComplexMulSplitUbSimt((__ubuf__ float*)srcUb.GetPhyAddr(), (__ubuf__ float*)betaRealUb.GetPhyAddr(),
                                        (__ubuf__ float*)betaImagUb.GetPhyAddr(), (__ubuf__ float*)realUb.GetPhyAddr(),
                                        (__ubuf__ float*)imagUb.GetPhyAddr(), count);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(doubleXGm[pairOffset], realUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            DataCopyPad(doubleXGm[fftLengthPad + pairOffset], imagUb,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        ct.FreeTmpTensor(8 * pairsPerIter);
    }

    __aicore__ inline void PackCtBeta()
    {
        const uint32_t whole = COMPLEX * fftLengthPad;
        const uint32_t partSize = RoundDownBlock(ct.ubLen / 3, 64);
        LocalTensor<DTYPE_X> input = ct.AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> real = ct.AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> imag = ct.AllocTmpTensor(partSize);

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        for (uint32_t offset = 0; offset < whole; offset += partSize) {
            const uint32_t count = (whole - offset < partSize) ? whole - offset : partSize;
            DataCopyPad(input, ctResGm[1 + offset],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            Rfft1DPackCtBetaUbSimt((__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ float*)real.GetPhyAddr(),
                                   (__ubuf__ float*)imag.GetPhyAddr(), count / COMPLEX, tilingData->planInvNormScale);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            DataCopyPad(ctBetaRealGm[offset], real,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            DataCopyPad(ctBetaImagGm[offset], imag,
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        ct.FreeTmpTensor(3 * partSize);
    }

    // Depending on the input length perform an FFT computation
    __aicore__ inline void Compute()
    {
        const uint32_t tmpResSize = 2 * fftLengthPad + BLOCK_LEN_FP32;

        GM_ADDR doubleXPos = workspace + matmulTmpsSize;
        GM_ADDR ctXPos = doubleXPos + (coreNum * tmpResSize + 1) * sizeof(DTYPE_X);

        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));

        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        for (uint32_t curBatch = 0; curBatch < batchesCurCore; ++curBatch) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            MulInputCoeffsFused(curBatch);

            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

            ct.ReInit(doubleXPos, dftAddr, ctXPos + sizeof(DTYPE_X));
            PipeBarrier<PIPE_ALL>();
            this->ct.Process();

            PipeBarrier<PIPE_ALL>();
            MulsCoeffsSplitInputFused();

            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

            ct.ReInit(doubleXPos, dftAddr + fftMatrOverallSize * sizeof(DTYPE_X), doubleXPos + sizeof(DTYPE_X));
            PipeBarrier<PIPE_ALL>();
            this->ct.Process();

            PipeBarrier<PIPE_ALL>();
            MulsCoeffs(doubleXGm, yGm[curBatch * COMPLEX * outLength], 1);

            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }
};

} // namespace CustomRfft1D

#endif
