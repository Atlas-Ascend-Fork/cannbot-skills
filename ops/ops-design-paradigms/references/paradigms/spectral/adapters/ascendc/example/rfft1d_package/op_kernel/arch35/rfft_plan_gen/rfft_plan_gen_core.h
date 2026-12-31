/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_CORE_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_CORE_H

#include "kernel_operator.h"
#include "rfft_plan_gen_params.h"
#include "rfft_plan_gen_chirp_simt.h"
#include "rfft_plan_gen_first_dft_simt.h"
#include "rfft_plan_gen_later_dft_simt.h"
#include "rfft_plan_gen_twiddle_simt.h"

namespace CustomRfft1D {

using namespace AscendC;

// CT/Bluestein plan 生成器；所有生成循环按独立输出区域跨核，无需核间数据依赖。
template <uint32_t PLAN_PATH>
class RfftPlanGenCore {
public:
    __aicore__ inline explicit RfftPlanGenCore(TPipe& pipe)
        : pipe(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR plan, GM_ADDR wrappedBeta, const RfftPlanGenParams& params, uint32_t workerIdx_,
                                uint32_t workerCapacity_)
    {
        td = &params;
        workerIdx = workerIdx_;
        workerCapacity = workerCapacity_;
        CalcPlanLayout();
        planGm.SetGlobalBuffer((__gm__ float*)plan, planFloats);
        // scratch 仅承载包装后的 beta 序列（2M floats），与 computeWorkspace 起始区域分阶段复用。
        scratchGm.SetGlobalBuffer((__gm__ float*)wrappedBeta, 2ULL * lengthPad);
        if constexpr (PLAN_PATH == RFFT_PLAN_PATH_BLUESTEIN) {
            pipe.InitBuffer(packQue, 2, 2 * RFFT_PLAN_ZERO_TILE * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        GenerateCtPlan();
        if constexpr (PLAN_PATH == RFFT_PLAN_PATH_BLUESTEIN) {
            GenerateBluesteinChirpPack();
        }
    }

private:
    const RfftPlanGenParams* td;
    TPipe& pipe;
    GlobalTensor<float> planGm;
    GlobalTensor<float> scratchGm;
    TQue<QuePosition::VECOUT, 2> packQue;
    uint32_t workerIdx = 0;
    uint32_t workerCapacity = 0;
    uint32_t lengthPad = 0;
    uint32_t planFloats = 0;
    uint32_t prevRadices[3] = {1, 1, 1};
    uint32_t dftRealOverallSize = 0;
    uint32_t dftImagOverallSize = 0;
    uint32_t twiddleOverallSize = 0;
    uint32_t fftMatrOverallSize = 0;
    uint32_t dftRealOffsets[3] = {0, 0, 0};
    uint32_t dftImagOffsets[3] = {0, 0, 0};
    uint32_t twiddleOffsets[3] = {0, 0, 0};

    // 从三个 radix 直算整数 Plan 布局；CT 的因子乘积为 n，Bluestein 的因子乘积为 lengthPad。
    __aicore__ inline void CalcPlanLayout()
    {
        lengthPad = td->factors[0] * td->factors[1] * td->factors[2];
        uint64_t prevFactors = 1;
        for (uint32_t stage = 0; stage < 3; ++stage) {
            const uint64_t curFactor = td->factors[stage];
            const uint64_t rowsNum =
                curFactor * (1 + static_cast<uint64_t>(stage == 0 && PLAN_PATH != RFFT_PLAN_PATH_COOLEY_TUKEY));
            const uint64_t colsNum = curFactor * (2 - static_cast<uint64_t>(stage != 0));
            const uint64_t dftCurSize = rowsNum * colsNum;
            const uint64_t twiddleCurSize = rowsNum * prevFactors * 2;
            prevRadices[stage] = static_cast<uint32_t>(prevFactors);

            if (stage != 0) {
                dftRealOffsets[stage] = dftRealOverallSize;
                dftImagOffsets[stage] = dftImagOverallSize;
                if (stage != 1) {
                    twiddleOffsets[stage] = twiddleOverallSize;
                }
            }
            dftRealOverallSize += static_cast<uint32_t>(dftCurSize);
            if (stage != 0) {
                dftImagOverallSize += static_cast<uint32_t>(dftCurSize);
                twiddleOverallSize += static_cast<uint32_t>(twiddleCurSize);
            }
            prevFactors *= curFactor;
        }

        fftMatrOverallSize = dftRealOverallSize + dftImagOverallSize + 2 * twiddleOverallSize;
        const uint32_t n = static_cast<uint32_t>(td->length);
        planFloats =
            PLAN_PATH == RFFT_PLAN_PATH_BLUESTEIN ? 2 * fftMatrOverallSize + 2 * n + 8 * lengthPad : fftMatrOverallSize;
    }

    // 使用 packQue 中的全零 buffer 清零 dst[offset]；worker 映射由调用方显式提供。
    __aicore__ inline void ZeroGmRange(GlobalTensor<float>& dst, uint64_t offset, uint32_t count)
    {
        LocalTensor<float> zero = packQue.AllocTensor<float>();
        Duplicate(zero, 0.0f, 2 * RFFT_PLAN_ZERO_TILE);
        packQue.EnQue(zero);
        zero = packQue.DeQue<float>();
        constexpr uint32_t zeroBlock = 2 * RFFT_PLAN_ZERO_TILE;
        const uint32_t blockNum = (count + zeroBlock - 1) / zeroBlock;
        for (uint32_t block = workerIdx; block < blockNum; block += workerCapacity) {
            const uint32_t done = block * zeroBlock;
            const uint32_t cur = (count - done < zeroBlock) ? count - done : zeroBlock;
            DataCopyPad(dst[offset + done], zero,
                        DataCopyExtParams{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0});
        }
        packQue.FreeTensor(zero);
    }

    __aicore__ inline void GenerateCtPlan()
    {
        constexpr bool bluestein = PLAN_PATH == RFFT_PLAN_PATH_BLUESTEIN;
        for (uint32_t stage = 0; stage < 3; ++stage) {
            const uint32_t radix = td->factors[stage];
            if (radix == 1) {
                continue;
            }
            if (stage == 0) {
                GenerateFirstDft(radix, bluestein);
            } else {
                GenerateLaterDft(stage, radix, bluestein);
                GenerateTwiddle(stage, radix, bluestein);
            }
        }
    }

    __aicore__ inline void GenerateFirstDft(uint32_t radix, bool bluestein)
    {
        const float invM = 1.0f / static_cast<float>(lengthPad);
        RfftPlanFirstDftSimtGenerate((__gm__ float*)planGm.GetPhyAddr(), radix, bluestein, dftRealOffsets[0],
                                     fftMatrOverallSize, td->normScale, invM, workerIdx, workerCapacity);
    }

    __aicore__ inline void GenerateLaterDft(uint32_t stage, uint32_t radix, bool bluestein)
    {
        const uint64_t realBase = dftRealOffsets[stage];
        const uint64_t imagBase = dftRealOverallSize + dftImagOffsets[stage];
        RfftPlanLaterDftSimtGenerate((__gm__ float*)planGm.GetPhyAddr(), radix, bluestein, realBase, imagBase,
                                     fftMatrOverallSize, workerIdx, workerCapacity);
    }

    __aicore__ inline void GenerateTwiddle(uint32_t stage, uint32_t radix, bool bluestein)
    {
        const uint64_t twRealBase = dftRealOverallSize + dftImagOverallSize + twiddleOffsets[stage];
        const uint64_t twImagBase = twRealBase + twiddleOverallSize;
        RfftPlanTwiddleSimtGenerate((__gm__ float*)planGm.GetPhyAddr(), radix, prevRadices[stage], bluestein,
                                    twRealBase, twImagBase, fftMatrOverallSize, workerIdx, workerCapacity);
    }

    // 生成 Bluestein 额外的 alpha、wrappedBeta 和 conjBeta chirp 系数；ctBeta 由后续主 Kernel 生成。
    __aicore__ inline void GenerateBluesteinChirpPack()
    {
        const uint32_t n = static_cast<uint32_t>(td->length);
        const uint32_t m = static_cast<uint32_t>(lengthPad);
        const uint32_t packSize = fftMatrOverallSize;
        const uint32_t tailBegin = m - n + 1;
        const uint64_t conjRealBase = 2ULL * packSize + 2ULL * n;
        const uint64_t conjImagBase = conjRealBase + 2ULL * m;
        const uint32_t gapFloats = 2 * (tailBegin - n);
        ZeroGmRange(planGm, conjRealBase + 2ULL * n, gapFloats);
        ZeroGmRange(planGm, conjImagBase + 2ULL * n, gapFloats);
        ZeroGmRange(scratchGm, 2ULL * n, gapFloats);
        ZeroGmRange(planGm, conjImagBase + 2ULL * m, 4 * m);
        RfftPlanChirpSimtGenerate((__gm__ float*)planGm.GetPhyAddr(), (__gm__ float*)scratchGm.GetPhyAddr(), n, m,
                                  tailBegin, packSize, workerIdx, workerCapacity);
    }
};

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_CORE_H
