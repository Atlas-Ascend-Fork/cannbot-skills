/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_DFT_GEN_CORE_H
#define CUSTOM_RFFT1D_DFT_GEN_CORE_H

#include "kernel_operator.h"
#include "adv_api/math/sincos.h"
#include "adv_api/index/arithprogression.h"
#include "dft_gen_params.h"
#include "dft_gen_vf.h"

namespace CustomRfft1D {

using namespace AscendC;

class DftGenCore {
public:
    __aicore__ inline explicit DftGenCore(TPipe& pipe)
        : pipe(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR dft, const DftGenParams& params, uint32_t workerIdx, uint32_t workerCapacity)
    {
        td = &params;
        this->workerIdx = workerIdx;

        const uint32_t n = static_cast<uint32_t>(td->n);
        rows = n + DFT_GEN_ROW_PAD - n % DFT_GEN_ROW_PAD;
        cols = n + DFT_GEN_COL_PAD - n % DFT_GEN_COL_PAD;
        frequencies = n / 2 + 1;
        planFloats = rows * cols;

        const uint32_t maxWorkers = (workerCapacity < rows) ? workerCapacity : rows;
        if (maxWorkers > 0) {
            rowsPerCore = (rows + maxWorkers - 1) / maxWorkers;
            usedCoreNum = (rows + rowsPerCore - 1) / rowsPerCore;
            tailRows = rows - rowsPerCore * (usedCoreNum - 1);
        }

        dftGm.SetGlobalBuffer((__gm__ float*)dft, planFloats);

        const uint32_t rowPackFloats = cols + ROW_PACK_EXTRA;
        const uint32_t computeFloats = 4 * PLAN_TILE + SINCOS_TMP_FLOATS;
        pipe.InitBuffer(computeBuf, computeFloats * sizeof(float));
        pipe.InitBuffer(rowPackQue, 2, rowPackFloats * sizeof(float));
        pipe.InitBuffer(zeroQue, 1, rowPackFloats * sizeof(float));
        LocalTensor<float> all = computeBuf.Get<float>(computeFloats);

        angleUb = all[0 * PLAN_TILE];
        sinUb = all[1 * PLAN_TILE];
        cosUb = all[2 * PLAN_TILE];
        rampUb = all[3 * PLAN_TILE];
        sinCosTmpUb = all[4 * PLAN_TILE].ReinterpretCast<uint8_t>();

        Arange(rampUb, 0.0f, 1.0f, PLAN_TILE);
        zeroUb = zeroQue.AllocTensor<float>();
        Duplicate(zeroUb, 0.0f, rowPackFloats);
        zeroQue.EnQue(zeroUb);
        zeroUb = zeroQue.DeQue<float>();
    }

    __aicore__ inline void Process()
    {
        if (workerIdx >= usedCoreNum) {
            zeroQue.FreeTensor(zeroUb);
            return;
        }

        const uint32_t startRow = workerIdx * rowsPerCore;
        const uint32_t rowsThisCore = (workerIdx == usedCoreNum - 1) ? tailRows : rowsPerCore;
        const uint32_t endRow = startRow + rowsThisCore;

        ProcessNd(startRow, endRow);
        zeroQue.FreeTensor(zeroUb);
    }

private:
    static constexpr uint32_t PLAN_TILE = DFT_GEN_PLAN_TILE;
    static constexpr uint32_t SINCOS_TMP_FLOATS = DFT_GEN_SINCOS_TMP_FLOATS;
    static constexpr uint32_t ROW_PACK_EXTRA = DFT_GEN_ROW_PACK_EXTRA;
    static constexpr float PI = 3.14159265358979323846f;

    const DftGenParams* td;
    GlobalTensor<float> dftGm;
    TPipe& pipe;
    TBuf<TPosition::VECCALC> computeBuf;
    TQue<QuePosition::VECOUT, 1> rowPackQue;
    TQue<QuePosition::VECOUT, 1> zeroQue;
    LocalTensor<float> angleUb;
    LocalTensor<float> sinUb;
    LocalTensor<float> cosUb;
    LocalTensor<float> rampUb;
    LocalTensor<uint8_t> sinCosTmpUb;
    LocalTensor<float> rowPackUb;
    LocalTensor<float> zeroUb;
    uint32_t workerIdx = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t frequencies = 0;
    uint32_t planFloats = 0;
    uint32_t usedCoreNum = 0;
    uint32_t rowsPerCore = 0;
    uint32_t tailRows = 0;

    __aicore__ inline void ProcessNd(uint32_t startRow, uint32_t endRow)
    {
        const uint32_t validFloats = 2 * frequencies;
        const uint32_t packedFloats = static_cast<uint32_t>(td->n) * validFloats;
        const uint32_t tailFloats = planFloats - packedFloats;
        const uint32_t chunk = (tailFloats + usedCoreNum - 1) / usedCoreNum;
        const uint32_t start = packedFloats + workerIdx * chunk;
        const uint32_t count = (start < planFloats) ? ((planFloats - start < chunk) ? planFloats - start : chunk) : 0;
        if (count > 0) {
            ZeroRange(start, count);
        }
        for (uint32_t row = startRow; row < endRow; ++row) {
            if (row < static_cast<uint32_t>(td->n)) {
                rowPackUb = rowPackQue.AllocTensor<float>();
                GenerateRowValues(row);
                rowPackQue.EnQue(rowPackUb);
                rowPackUb = rowPackQue.DeQue<float>();
                CopyRowNd(row);
                rowPackQue.FreeTensor(rowPackUb);
            }
        }
    }

    __aicore__ inline void EvalWrapped(uint32_t i, uint32_t j0, uint32_t count, uint32_t n)
    {
        const float invN = 1.0f / static_cast<float>(n);
        const float scale = -2.0f * PI * invN;
        const uint32_t vecFloats = GetVecLen() / sizeof(float);
        const uint16_t repeatTimes = static_cast<uint16_t>((count + vecFloats - 1) / vecFloats);
        asc_vf_call<DftEvalWrappedVF>((__ubuf__ float*)angleUb.GetPhyAddr(), (__ubuf__ float*)rampUb.GetPhyAddr(),
                                      count, repeatTimes, static_cast<float>(i), static_cast<float>(j0), invN, scale,
                                      static_cast<float>(n));
        SinCos(sinUb, cosUb, angleUb, sinCosTmpUb, count);
    }

    __aicore__ inline void ClampTinyValues(uint32_t count)
    {
        const uint32_t vecFloats = GetVecLen() / sizeof(float);
        const uint16_t repeatTimes = static_cast<uint16_t>((count + vecFloats - 1) / vecFloats);
        asc_vf_call<DftClampTinyValuesVF>((__ubuf__ float*)sinUb.GetPhyAddr(), (__ubuf__ float*)cosUb.GetPhyAddr(),
                                          count, repeatTimes);
    }

    __aicore__ inline void ScaleAndPack(const LocalTensor<float>& dst, uint32_t dstOffset, uint32_t count,
                                        uint32_t calcCount)
    {
        const uint32_t vecFloats = GetVecLen() / sizeof(float);
        const uint16_t repeatTimes = static_cast<uint16_t>((calcCount + vecFloats - 1) / vecFloats);
        asc_vf_call<DftScaleAndPackVF>((__ubuf__ float*)dst.GetPhyAddr() + dstOffset,
                                       (__ubuf__ float*)cosUb.GetPhyAddr(), (__ubuf__ float*)sinUb.GetPhyAddr(),
                                       calcCount, count, td->normScale, repeatTimes);
    }

    __aicore__ inline void GenerateRowValues(uint32_t row)
    {
        const uint32_t n = static_cast<uint32_t>(td->n);
        const uint32_t numFrequencies = frequencies;
        for (uint32_t j = 0; j < numFrequencies; j += PLAN_TILE) {
            const uint32_t count = (numFrequencies - j < PLAN_TILE) ? numFrequencies - j : PLAN_TILE;
            const uint32_t calcCount = (count + 7) / 8 * 8;
            EvalWrapped(row, j, calcCount, n);
            ClampTinyValues(calcCount);
            ScaleAndPack(rowPackUb, 2 * j, count, calcCount);
        }
    }

    __aicore__ inline void CopyRowNd(uint32_t row)
    {
        const uint32_t validFloats = 2 * frequencies;
        DataCopyExtParams params{1, static_cast<uint32_t>(validFloats * sizeof(float)), 0, 0, 0};
        DataCopyPad(dftGm[static_cast<uint64_t>(row) * validFloats], rowPackUb, params);
    }

    __aicore__ inline void ZeroRange(uint32_t start, uint32_t count)
    {
        const uint32_t rowPackFloats = cols + ROW_PACK_EXTRA;
        for (uint32_t offset = 0; offset < count; offset += rowPackFloats) {
            const uint32_t cur = (count - offset < rowPackFloats) ? count - offset : rowPackFloats;
            DataCopyExtParams params{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
            DataCopyPad(dftGm[start + offset], zeroUb, params);
        }
    }
};

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_DFT_GEN_CORE_H
