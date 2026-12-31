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
 * \file kernel_rfft_cooley_tukey.h
 * \brief KernelRfftCooleyTukey（Cooley-Tukey path，3 级混合基数）
 */

#ifndef CUSTOM_RFFT1D_COLLEY_TUKEY_H
#define CUSTOM_RFFT1D_COLLEY_TUKEY_H

#include "kernel_rfft_fast_dft.h"
#include "custom_rfft1d_complex_simt.h"
#include "custom_rfft1d_tiling_data.h"

namespace CustomRfft1D {

using namespace AscendC;
using namespace matmul;

constexpr auto RFFT1D_BATCH_MM_CONFIG = GetNormalConfig(false, false, false, BatchMode::BATCH_LARGE_THAN_L1);

class KernelRfftCooleyTukey {
public:
    CustomRfft1DTilingData* tilingData;

    GlobalTensor<DTYPE_X> matmulTmps;

    uint32_t curBufPos = 0;
    uint32_t maxBufSize = 0;
    uint32_t ubLen = 0;

    TPipe& pipe;
    using inputAType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_X, true>;
    using inputBType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_X, true>;
    using outputCType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_Y>;
    using inputBatchAType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_X, true, LayoutMode::NORMAL>;
    using outputBatchCType = MatmulType<TPosition::GM, CubeFormat::ND, DTYPE_Y, false, LayoutMode::NORMAL>;
    Matmul<inputAType, inputBType, outputCType> matmulObj1, matmulObj3;
    Matmul<inputBatchAType, inputBatchAType, outputBatchCType, outputBatchCType, RFFT1D_BATCH_MM_CONFIG> matmulObj2;

    __aicore__ inline KernelRfftCooleyTukey(TPipe& pipe_, CustomRfft1DTilingData* tilingData_)
        : tilingData(tilingData_),
          pipe(pipe_)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dft, GM_ADDR y, GM_ADDR workspace)
    {
        if (GetBlockNum() == 0) {
            return;
        }

        dftGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dft, dftRealOverallSize);
        dftGmImag.SetGlobalBuffer((__gm__ DTYPE_X*)dft + dftRealOverallSize, dftImagOverallSize);

        twiddleGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dft + (dftRealOverallSize + dftImagOverallSize),
                                      twiddleOverallSize);
        twiddleGmImag.SetGlobalBuffer(
            (__gm__ DTYPE_X*)dft + (dftRealOverallSize + dftImagOverallSize + twiddleOverallSize), twiddleOverallSize);

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + inputOffset, copyLenIn);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + outputOffset, copyLenOut);

        matmulTmps.SetGlobalBuffer((__gm__ DTYPE_X*)workspace + coreIdx * tmpLenPerBatch, tmpLenPerBatch);

        // Host 通过运行期平台接口查询可用 UB 并下发，Kernel 消费同一份预算。
        maxBufSize = tilingData->ubSize;
        ubLen = maxBufSize / sizeof(DTYPE_X);
        pipe.InitBuffer(workspaceBuf, maxBufSize);
    }

    __aicore__ inline void ReInit(GM_ADDR x, GM_ADDR dft, GM_ADDR y)
    {
        dftGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dft, dftRealOverallSize);
        auto dftPointer = dft + dftRealOverallSize * sizeof(DTYPE_X);
        dftGmImag.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, dftImagOverallSize);
        dftPointer += dftImagOverallSize * sizeof(DTYPE_X);

        twiddleGmReal.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, twiddleOverallSize);
        dftPointer += twiddleOverallSize * sizeof(DTYPE_X);
        twiddleGmImag.SetGlobalBuffer((__gm__ DTYPE_X*)dftPointer, twiddleOverallSize);

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + inputOffset, copyLenIn);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y*)y + outputOffset, copyLenOut);
    }

    __aicore__ inline void Compute()
    {
        CooleyTukeyAlgorithm();
    }

    __aicore__ inline void Process()
    {
        if (g_coreType == AIV && (coreIdx >= coreNum || subIdx != 0)) {
            return;
        }

        Compute();
    }

    __aicore__ inline LocalTensor<DTYPE_X> AllocTmpTensor(const uint32_t& size)
    {
        const uint32_t sizeUB = RoundUpBlock(size);
        curBufPos += sizeUB;
        return workspaceBuf.Get<DTYPE_X>(curBufPos)[curBufPos - sizeUB];
    }

    __aicore__ inline void FreeTmpTensor(const uint32_t& size)
    {
        // AllocTmpTensor 按 32B 对齐推进栈顶，释放必须采用相同粒度，避免跨作用域残留和非对齐后续 buffer。
        curBufPos -= RoundUpBlock(size);
    }

    // GM structured as follows: 0 R1 I1 R2 I2 R3...

    // Tier 1 拆分：GM→UB 搬运 + 同步（与 UB 内变换解耦）
    __aicore__ inline void LoadInputToUb(GlobalTensor<DTYPE_X> matmulTmps, LocalTensor<DTYPE_X>& resTensor,
                                         const uint32_t& sizePadded)
    {
        // 单流读取实虚交错输入，避免 mask pattern 的两次移位读取
        // 输入 matmulTmps[1..] = [R1, I1, R2, I2, ...]（sizePadded 个）
        DataCopyPad(resTensor, matmulTmps[1], DataCopyExtParams{1, (uint32_t)(sizePadded * sizeof(DTYPE_X)), 0, 0, 0},
                    DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    }

    __aicore__ inline void InverseInputFromUb(LocalTensor<DTYPE_X>& srcTensor, LocalTensor<DTYPE_X>& dstTensor,
                                              LocalTensor<DTYPE_X>& tmpTensor, const uint32_t& sizePadded,
                                              const bool& negative_imag = false)
    {
        Rfft1DInverseInputUbSimt((__ubuf__ float*)srcTensor.GetPhyAddr(), (__ubuf__ float*)dstTensor.GetPhyAddr(),
                                 sizePadded / COMPLEX, negative_imag);
        PipeBarrier<PIPE_V>();
    }

    // GM→UB 搬运 + UB 内变换
    __aicore__ inline void InverseInput(GlobalTensor<DTYPE_X> matmulTmps, LocalTensor<DTYPE_X>& resTensor,
                                        LocalTensor<DTYPE_X>& tmpTensor, const uint32_t& sizePadded,
                                        const bool& negative_imag = false)
    {
        LoadInputToUb(matmulTmps, resTensor, sizePadded);
        InverseInputFromUb(resTensor, resTensor, tmpTensor, sizePadded, negative_imag);
    }

private:
    const uint32_t* factors = &(tilingData->factors[0]);
    const uint8_t& isBluestein = tilingData->isBluestein;
    const int32_t& fftLength = isBluestein ? tilingData->lengthPad : tilingData->length;
    const int32_t& outLength = isBluestein ? tilingData->lengthPad : tilingData->outLength;
    const uint32_t& batchesPerCore = isBluestein ? BATCHES_PER_CORE_BLUESTEIN : tilingData->batchesPerCore;
    const uint32_t& leftOverBatches = isBluestein ? LEFT_OVER_BATCHES_BLUESTEIN : tilingData->leftOverBatches;
    const uint32_t& tmpLenPerBatch = tilingData->tmpLenPerBatch;
    const uint32_t& tailSize = tilingData->tailSize;

    const uint32_t& dftRealOverallSize = tilingData->dftRealOverallSize;
    const uint32_t& dftImagOverallSize = tilingData->dftImagOverallSize;
    const uint32_t& twiddleOverallSize = tilingData->twiddleOverallSize;
    const uint32_t& fftMatrOverallSize = tilingData->fftMatrOverallSize;

    const uint32_t* dftRealOffsets = &(tilingData->dftRealOffsets[0]);
    const uint32_t* dftImagOffsets = &(tilingData->dftImagOffsets[0]);
    const uint32_t* twiddleOffsets = &(tilingData->twiddleOffsets[0]);

    TBuf<TPosition::VECCALC> workspaceBuf;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;

    GlobalTensor<DTYPE_X> dftGmReal;
    GlobalTensor<DTYPE_X> dftGmImag;

    GlobalTensor<DTYPE_X> twiddleGmReal;
    GlobalTensor<DTYPE_X> twiddleGmImag;

    const uint32_t coreIdx = GetLogicalCoreIdx();
    const uint32_t subIdx = GetSubBlockIdx();
    const uint32_t coreNum = GetBlockNum();

    const uint8_t isLarge = (fftLength == MAX_FFT_LEN);

    const uint32_t batchesCurCore = batchesPerCore + (coreIdx < leftOverBatches);
    const uint32_t batchesOffset = coreIdx * batchesPerCore + (coreIdx < leftOverBatches ? coreIdx : leftOverBatches);
    const uint32_t inputOffset = batchesOffset * ((isBluestein + 1) * fftLength + isBluestein * BLOCK_LEN_FP32);
    const uint32_t outputOffset = batchesOffset * (COMPLEX * outLength + isBluestein * BLOCK_LEN_FP32);
    const uint32_t copyLenIn = (isBluestein + 1) * fftLength * batchesCurCore;
    const uint32_t copyLenOut = COMPLEX * outLength * batchesCurCore;

    __aicore__ inline void FirstIterCalc(const uint32_t& curRadix, uint32_t curBatch)
    {
        if (isBluestein) {
            if (curRadix != 0) {
                matmulObj1.SetOrgShape(fftLength / curRadix, COMPLEX * curRadix, COMPLEX * curRadix);
                matmulObj1.SetSingleShape(fftLength / curRadix, COMPLEX * curRadix, COMPLEX * curRadix);
            }
        }

        matmulObj1.SetTensorA(xGm[curBatch * fftLength], true);
        matmulObj1.SetTensorB(dftGmReal, false);
        matmulObj1.IterateAll(matmulTmps[1]);
    }

    __aicore__ inline void LastIterFirstStep(GlobalTensor<DTYPE_X>& twiddleTensorRe,
                                             GlobalTensor<DTYPE_X>& twiddleTensorIm, const uint32_t curRadix,
                                             const uint32_t prevRadices, const uint32_t curSize,
                                             const uint32_t firstSize)
    {
        const uint32_t innerIters = COMPLEX - !isLarge;
        const uint32_t partSize = RoundDownBlock(ubLen / 4, 64);

        LocalTensor<DTYPE_X> srcUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> dstUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> twiddleRealUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> twiddleImagUb = AllocTmpTensor(partSize);

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

        PipeBarrier<PIPE_ALL>();
        for (uint32_t inner = 0; inner < innerIters; ++inner) {
            for (uint32_t radixIdx = 0; radixIdx < curRadix; ++radixIdx) {
                for (uint32_t partOffset = 0; partOffset < curSize; partOffset += partSize) {
                    const uint32_t count = (curSize - partOffset < partSize) ? curSize - partOffset : partSize;
                    const uint32_t offset = inner * curRadix * prevRadices + radixIdx * curSize + partOffset;

                    DataCopyPad(srcUb, matmulTmps[1U + offset],
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                    DataCopyPad(twiddleRealUb, twiddleTensorRe[offset],
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                    DataCopyPad(twiddleImagUb, twiddleTensorIm[offset],
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                    Rfft1DComplexMulUbSimt((__ubuf__ float*)srcUb.GetPhyAddr(), (__ubuf__ float*)dstUb.GetPhyAddr(),
                                           (__ubuf__ float*)twiddleRealUb.GetPhyAddr(),
                                           (__ubuf__ float*)twiddleImagUb.GetPhyAddr(), count / COMPLEX);

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    DataCopyPad(matmulTmps[1U + offset], dstUb,
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});

                    if (!isBluestein && tailSize != 0U && partOffset < tailSize &&
                        (!isLarge || (radixIdx & 1U) == 0U)) {
                        const uint32_t tailCount = (count < tailSize - partOffset) ? count : tailSize - partOffset;
                        uint32_t tailOffset = 1U + firstSize + partOffset;
                        if (!isLarge) {
                            tailOffset += radixIdx * tailSize;
                        } else {
                            tailOffset += (radixIdx / 2U) * tailSize + inner * (curRadix / 2U) * tailSize;
                        }
                        DataCopyPad(matmulTmps[tailOffset], dstUb,
                                    DataCopyExtParams{1, static_cast<uint32_t>(tailCount * sizeof(DTYPE_X)), 0, 0, 0});
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        FreeTmpTensor(4 * partSize);
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }

    __aicore__ inline void LastIterSecondStep(GlobalTensor<DTYPE_X>& curYGm, GlobalTensor<DTYPE_X>& dftTensorReal,
                                              GlobalTensor<DTYPE_X>& dftTensorImag,
                                              LocalTensor<DTYPE_X>& matmulPaddedResTensor,
                                              LocalTensor<DTYPE_X>& tmpTensor2, const uint32_t curRadix,
                                              const uint32_t halfCurRadix, const uint32_t trueCurSize,
                                              const uint32_t elsToCopy, const uint32_t elsToPadCopy,
                                              const uint32_t imagOffset, const uint32_t trueCurSizePadded,
                                              const uint32_t firstSize, DataCopyExtParams copyPadParams)
    {
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));

        if (!isBluestein) {
            matmulObj3.SetOrgShape(1, tailSize, curRadix);
            matmulObj3.SetSingleShape(1, tailSize, curRadix);

            matmulObj3.SetTensorA(dftTensorReal[halfCurRadix * curRadix], false);
            matmulObj3.SetTensorB(matmulTmps[1 + firstSize], false);
            matmulObj3.IterateAll<false>(curYGm[halfCurRadix * trueCurSize]);
        }

        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        for (uint32_t i = 0; i < curRadix; i++) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

            InverseInput(matmulTmps[i * trueCurSize], matmulPaddedResTensor, tmpTensor2, trueCurSizePadded, true);

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

            DataCopyPad(matmulTmps[imagOffset + i * trueCurSize], matmulPaddedResTensor,
                        DataCopyExtParams{1, (uint32_t)(trueCurSize * sizeof(DTYPE_X)), 0, 0, 0});
            if (!isBluestein) {
                if (elsToCopy) {
                    DataCopyPad(matmulTmps[imagOffset + firstSize + i * tailSize], matmulPaddedResTensor,
                                DataCopyExtParams{1, (uint32_t)(elsToCopy * sizeof(DTYPE_X)), 0, 0, 0});
                }
                if (elsToPadCopy) {
                    DataCopyPad(matmulTmps[imagOffset + firstSize + i * tailSize + elsToCopy],
                                matmulPaddedResTensor[elsToCopy], copyPadParams);
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

        if (!isBluestein) {
            matmulObj3.SetTensorA(dftTensorImag[halfCurRadix * curRadix], false);
            matmulObj3.SetTensorB(matmulTmps[imagOffset + firstSize], false);
            matmulObj3.IterateAll<false>(curYGm[halfCurRadix * trueCurSize], true);
        }
        PipeBarrier<PIPE_ALL>();

        if (!isBluestein) {
            matmulObj3.SetOrgShape(halfCurRadix, trueCurSize, curRadix);
            matmulObj3.SetSingleShape(halfCurRadix, trueCurSize, curRadix);
        } else {
            matmulObj3.SetOrgShape(curRadix, trueCurSize, curRadix);
            matmulObj3.SetSingleShape(curRadix, trueCurSize, curRadix);
        }

        matmulObj3.SetTensorA(dftTensorReal, false);
        matmulObj3.SetTensorB(matmulTmps[1], false);
        matmulObj3.IterateAll(curYGm);
        PipeBarrier<PIPE_ALL>();

        matmulObj3.SetTensorA(dftTensorImag, false);
        matmulObj3.SetTensorB(matmulTmps[imagOffset], false);
        matmulObj3.IterateAll(curYGm, true);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void IntermediateIterFirstStep(const uint32_t prevRadices, const uint32_t nextRadices,
                                                     const uint32_t firstSize, const uint32_t curRadix)
    {
        const uint32_t trueCurSize = COMPLEX * curRadix * prevRadices;

        event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

        const uint32_t rowFloats = prevRadices * COMPLEX;
        const uint32_t rowBytes = rowFloats * sizeof(DTYPE_X);
        const uint32_t tmpSize = curRadix * RoundUpBlock(rowFloats);
        LocalTensor<DTYPE_X> tmpMoveTensor = AllocTmpTensor(tmpSize);

        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        for (uint32_t i = 0; i < nextRadices; i++) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            if (rowFloats % BLOCK_LEN_FP32 == 0) {
                DataCopyExtParams copyInfo = {(uint16_t)curRadix, rowBytes, (int64_t)((nextRadices - 1) * rowBytes),
                                              (int64_t)0, 0};
                DataCopyPad(tmpMoveTensor, matmulTmps[1 + i * rowFloats], copyInfo,
                            DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            } else {
                for (uint32_t j = 0; j < curRadix; ++j) {
                    DataCopyPad(
                        tmpMoveTensor[j * RoundUpBlock(rowFloats)], matmulTmps[1 + (i + j * nextRadices) * rowFloats],
                        DataCopyExtParams{1, rowBytes, 0, 0, 0}, DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                }
            }

            event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
            SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
            WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);

            if (rowFloats % BLOCK_LEN_FP32 == 0) {
                DataCopyPad(matmulTmps[1 + firstSize + i * trueCurSize], tmpMoveTensor,
                            DataCopyExtParams{1, (uint32_t)(trueCurSize * sizeof(DTYPE_X)), 0, 0, 0});
            } else {
                for (uint32_t j = 0; j < curRadix; ++j) {
                    DataCopyPad(matmulTmps[1 + firstSize + i * trueCurSize + j * rowFloats],
                                tmpMoveTensor[j * RoundUpBlock(rowFloats)], DataCopyExtParams{1, rowBytes, 0, 0, 0});
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        FreeTmpTensor(tmpSize);
    }

    __aicore__ inline void IntermediateIterSecondStep(GlobalTensor<DTYPE_X>& twiddleTensorRe,
                                                      GlobalTensor<DTYPE_X>& twiddleTensorIm,
                                                      const uint32_t prevRadices, const uint32_t nextRadices,
                                                      const uint32_t firstSize, const uint32_t curRadix)
    {
        const uint32_t curSize = curRadix * (COMPLEX - isLarge) * prevRadices;
        const uint32_t trueCurSize = COMPLEX * curRadix * prevRadices;
        const uint32_t innerIters = COMPLEX - !isLarge;
        const uint32_t partSize = RoundDownBlock(ubLen / 4, 64);
        // 非 large 且单 part 时，twiddleOffset 不依赖 outer，可在整个 outer 循环期间复用 UB。
        const bool reuseTwiddle = !isLarge && curSize <= partSize;

        LocalTensor<DTYPE_X> srcUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> dstUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> twiddleRealUb = AllocTmpTensor(partSize);
        LocalTensor<DTYPE_X> twiddleImagUb = AllocTmpTensor(partSize);

        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        if (reuseTwiddle) {
            DataCopyPad(twiddleRealUb, twiddleTensorRe[0],
                        DataCopyExtParams{1, static_cast<uint32_t>(curSize * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
            DataCopyPad(twiddleImagUb, twiddleTensorIm[0],
                        DataCopyExtParams{1, static_cast<uint32_t>(curSize * sizeof(DTYPE_X)), 0, 0, 0},
                        DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
        }
        for (uint32_t outer = 0; outer < nextRadices; ++outer) {
            for (uint32_t inner = 0; inner < innerIters; ++inner) {
                for (uint32_t partOffset = 0; partOffset < curSize; partOffset += partSize) {
                    const uint32_t count = (curSize - partOffset < partSize) ? curSize - partOffset : partSize;
                    const uint32_t innerOffset = inner * curSize;
                    const uint32_t srcOffset = 1U + firstSize + innerOffset + outer * trueCurSize + partOffset;
                    const uint32_t dstOffset = 1U + innerOffset + outer * trueCurSize + partOffset;
                    const uint32_t twiddleOffset = innerOffset + partOffset;

                    DataCopyPad(srcUb, matmulTmps[srcOffset],
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                    if (!reuseTwiddle) {
                        DataCopyPad(twiddleRealUb, twiddleTensorRe[twiddleOffset],
                                    DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                    DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                        DataCopyPad(twiddleImagUb, twiddleTensorIm[twiddleOffset],
                                    DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0},
                                    DataCopyPadExtParams<DTYPE_X>{false, 0, 0, 0.f});
                    }
                    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

                    Rfft1DComplexMulUbSimt((__ubuf__ float*)srcUb.GetPhyAddr(), (__ubuf__ float*)dstUb.GetPhyAddr(),
                                           (__ubuf__ float*)twiddleRealUb.GetPhyAddr(),
                                           (__ubuf__ float*)twiddleImagUb.GetPhyAddr(), count / COMPLEX);

                    SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
                    DataCopyPad(matmulTmps[dstOffset], dstUb,
                                DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(DTYPE_X)), 0, 0, 0});
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        FreeTmpTensor(4 * partSize);
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }

    __aicore__ inline void IntermediateIterThirdStep(GlobalTensor<DTYPE_X>& dftTensorReal,
                                                     GlobalTensor<DTYPE_X>& dftTensorImag, const uint32_t prevRadices,
                                                     const uint32_t nextRadices, const uint32_t firstSize,
                                                     const uint32_t curRadix)
    {
        const uint32_t trueCurSize = COMPLEX * curRadix * prevRadices;
        const uint32_t trueCurSizePadded = RoundUpBlock(trueCurSize + 1, 64);

        LocalTensor<DTYPE_X> matmulPaddedResTensor = AllocTmpTensor(trueCurSizePadded);
        LocalTensor<DTYPE_X> tmpTensor2 = AllocTmpTensor(trueCurSizePadded);

        event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

        for (uint32_t i = 0; i < nextRadices; i++) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            InverseInput(matmulTmps[i * trueCurSize], matmulPaddedResTensor, tmpTensor2, trueCurSizePadded, true);

            event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

            DataCopyPad(matmulTmps[1 + firstSize + i * trueCurSize], matmulPaddedResTensor,
                        DataCopyExtParams{1, static_cast<uint32_t>(trueCurSize * sizeof(DTYPE_X)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }

        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

        matmulObj2.SetTensorA(dftTensorReal, false);
        matmulObj2.SetTensorB(matmulTmps[1], false);
        matmulObj2.IterateBatch(matmulTmps[1], 1, nextRadices, false, curRadix * curRadix, trueCurSize, 0, false, 0);
        PipeBarrier<PIPE_ALL>();

        matmulObj2.SetTensorA(dftTensorImag, false);
        matmulObj2.SetTensorB(matmulTmps[1 + firstSize], false);
        matmulObj2.IterateBatch(matmulTmps[1], 1, nextRadices, false, curRadix * curRadix, trueCurSize, 0, false, 1);
        PipeBarrier<PIPE_ALL>();
        FreeTmpTensor(COMPLEX * trueCurSizePadded);
    }
    __aicore__ inline uint32_t CalculatePrevRadices(const uint32_t factors[], uint32_t curFactorIndex)
    {
        uint32_t prevRadices = 1;
        for (uint8_t i = 0; i < MAX_FACTORS_LEN; i++) {
            if (i < curFactorIndex) {
                prevRadices *= factors[i];
            }
        }
        return prevRadices;
    }

    __aicore__ inline uint32_t CalculateNextRadices(const uint32_t factors[], uint32_t curFactorIndex)
    {
        uint32_t nextRadices = 1;
        for (uint8_t i = 0; i < MAX_FACTORS_LEN; i++) {
            if (i > curFactorIndex) {
                nextRadices *= factors[i];
            }
        }
        return nextRadices;
    }

    // Current implementation of Cooley-Tukey algorithm uses only Vector unit
    __aicore__ inline void CooleyTukeyAlgorithm()
    {
        const uint32_t firstSize = factors[0] * 2 * RoundUpBlock(fftLength / factors[0]);

        for (uint32_t curBatch = 0; curBatch < batchesCurCore; ++curBatch) {
            for (uint8_t curFactorIndex = 0; curFactorIndex < MAX_FACTORS_LEN; curFactorIndex++) {
                const uint32_t& curRadix = factors[curFactorIndex];

                if (curRadix == 1) {
                    break;
                }

                uint32_t prevRadices = CalculatePrevRadices(factors, curFactorIndex);
                uint32_t nextRadices = CalculateNextRadices(factors, curFactorIndex);

                const bool firstIter = (curFactorIndex == 0);
                const bool lastIter = (nextRadices == 1);

                auto dftTensorReal = dftGmReal[dftRealOffsets[curFactorIndex]];
                auto dftTensorImag = dftGmImag[dftImagOffsets[curFactorIndex]];

                auto twiddleTensorRe = twiddleGmReal[twiddleOffsets[curFactorIndex]];
                auto twiddleTensorIm = twiddleGmImag[twiddleOffsets[curFactorIndex]];

                if (firstIter) {
                    FirstIterCalc(curRadix, curBatch);
                } else if (lastIter) {
                    const uint32_t curSize = (2 - isLarge) * prevRadices;
                    const uint32_t trueCurSize = 2 * prevRadices;
                    const uint32_t trueCurSizePadded = RoundUpBlock(trueCurSize + 1, 64);
                    const uint32_t halfCurRadix = curRadix / COMPLEX;
                    const uint32_t imagOffset = 1 + firstSize + curRadix * tailSize;

                    const uint32_t elsToCopy = RoundDownBlock(tailSize);
                    const uint32_t elsToPadCopy = tailSize - elsToCopy;

                    DataCopyExtParams copyPadParams{1, (uint32_t)(elsToPadCopy * sizeof(DTYPE_X)), 0, 0, 0};

                    LastIterFirstStep(twiddleTensorRe, twiddleTensorIm, curRadix, prevRadices, curSize, firstSize);

                    auto curYGm = yGm[curBatch * COMPLEX * outLength];
                    LocalTensor<DTYPE_X> matmulPaddedResTensor = AllocTmpTensor(trueCurSizePadded);
                    LocalTensor<DTYPE_X> tmpTensor2 = AllocTmpTensor(trueCurSizePadded);

                    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                    WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);

                    LastIterSecondStep(curYGm, dftTensorReal, dftTensorImag, matmulPaddedResTensor, tmpTensor2,
                                       curRadix, halfCurRadix, trueCurSize, elsToCopy, elsToPadCopy, imagOffset,
                                       trueCurSizePadded, firstSize, copyPadParams);

                    FreeTmpTensor(COMPLEX * trueCurSizePadded);
                } else {
                    IntermediateIterFirstStep(prevRadices, nextRadices, firstSize, curRadix);

                    IntermediateIterSecondStep(twiddleTensorRe, twiddleTensorIm, prevRadices, nextRadices, firstSize,
                                               curRadix);

                    IntermediateIterThirdStep(dftTensorReal, dftTensorImag, prevRadices, nextRadices, firstSize,
                                              curRadix);
                }
            }
        }
    }
};

} // namespace CustomRfft1D

#endif
