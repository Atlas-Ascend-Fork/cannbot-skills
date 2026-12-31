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
 * \file custom_rfft1d_arch35.cpp
 * \brief CustomRfft1D kernel 入口（arch35 / Ascend 950）
 *
 * - 全局模板入口仅保留构建协议和 TilingData 获取，实际实现位于 CustomRfft1D::detail::Run；
 * - Host 通过 SetTilingKey(path) 选择模板实例，Kernel 使用 if constexpr 做编译期路径分发；
 * - FastDFT 保持 REGIST 先于 Init，CT/Bluestein 保持 Init 先于 REGIST；
 * - 三条路径共享设备侧 TCubeTiling 构造，Matmul 使用经典高阶 API。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matrix/matmul/matmul.h"
#include "lib/pad/kernel_operator_pad_intf.h"
#include "lib/matmul_intf.h"
#include "arch35/custom_rfft1d_tiling_data.h"
#include "arch35/custom_rfft1d_tiling_key.h"
#include "arch35/dft_gen.h"
#include "arch35/rfft_plan_gen.h"
#include "arch35/kernel_rfft_cooley_tukey.h"
#include "arch35/kernel_rfft_bluestein.h"
#include "arch35/kernel_rfft_fast_dft.h"

namespace CustomRfft1D {

using namespace AscendC;
using namespace matmul;

namespace detail {

constexpr uint16_t PLAN_READY_FLAG = 7;

template <uint32_t FFT_PATH>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, CustomRfft1DTilingData& tilingData)
{
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);
    GM_ADDR planAddr = userWorkspace;
    GM_ADDR computeWorkspace = userWorkspace + tilingData.planAlignedBytes;
    TPipe pipe;

    if (g_coreType == AIV) {
        if constexpr (FFT_PATH == FFT_PATH_FAST_DFT) {
            const DftGenParams params{tilingData.length, tilingData.planNormScale};
            DftInvoke(pipe, planAddr, params, static_cast<uint32_t>(GetBlockIdx()),
                      static_cast<uint32_t>(GetBlockNum() * GetTaskRatio()));
        } else {
            RfftPlanGenParams params;
            params.length = tilingData.length;
            params.normScale = tilingData.planNormScale;
            for (uint32_t stage = 0; stage < 3; ++stage) {
                params.factors[stage] = tilingData.factors[stage];
            }
            constexpr uint32_t planPath =
                FFT_PATH == FFT_PATH_BLUESTEIN ? RFFT_PLAN_PATH_BLUESTEIN : RFFT_PLAN_PATH_COOLEY_TUKEY;
            RfftPlanInvoke<planPath>(pipe, planAddr, computeWorkspace, params, static_cast<uint32_t>(GetBlockIdx()),
                                     static_cast<uint32_t>(GetBlockNum() * GetTaskRatio()));
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 所有 worker（包括未参与生成的 AIV）都到达这里，随后 AIC/AIV 共同消费 plan。
    SyncAll<false>();
    pipe.Reset();

    if constexpr (FFT_PATH == FFT_PATH_FAST_DFT) {
        KernelRfftFastDFT op(pipe, tilingData.length, tilingData.batchesPerCore, tilingData.leftOverBatches,
                             tilingData.dftRealOverallSize);
        const uint32_t modeLength = 2 * (tilingData.length / 2 + 1);
        auto t1 = PrepareTiling(op.batchesPerCoreCeil, modeLength, tilingData.length);
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.matmulObj, (void*)&t1);
        op.Init(x, planAddr, y);
        op.Process();
    } else if constexpr (FFT_PATH == FFT_PATH_COOLEY_TUKEY) {
        KernelRfftCooleyTukey op(pipe, &tilingData);
        auto t1 =
            PrepareTiling1(tilingData.length / tilingData.factors[0], tilingData.factors[0] * 2, tilingData.factors[0]);
        auto t2 = PrepareTiling2(tilingData.factors[1], tilingData.factors[0] * 2, tilingData.factors[1],
                                 tilingData.factors[2]);
        auto t3 = PrepareTiling3(tilingData.factors[2] / 2, (tilingData.length / tilingData.factors[2]) * 2,
                                 tilingData.factors[2]);

        op.Init(x, planAddr, y, computeWorkspace);
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.matmulObj1, (void*)&t1, op.matmulObj2, (void*)&t2,
                          op.matmulObj3, (void*)&t3);
        op.Process();
    } else {
        KernelRfftBluestein op(pipe, &tilingData);
        auto t1 = PrepareTiling4(tilingData.lengthPad / tilingData.factors[0], tilingData.factors[0] * 2,
                                 2 * tilingData.factors[0]);
        auto t2 = PrepareTiling5(tilingData.factors[1], tilingData.factors[0] * 2, tilingData.factors[1],
                                 tilingData.factors[2]);
        auto t3 = PrepareTiling6(tilingData.factors[2], (tilingData.lengthPad / tilingData.factors[2]) * 2,
                                 tilingData.factors[2]);

        op.Init(x, planAddr, y, computeWorkspace);
        REGIST_MATMUL_OBJ(&op.ct.pipe, GetSysWorkSpacePtr(), op.ct.matmulObj1, (void*)&t1, op.ct.matmulObj2, (void*)&t2,
                          op.ct.matmulObj3, (void*)&t3);
        op.GenerateCtBeta(computeWorkspace);
        if (g_coreType == AIC) {
            CrossCoreSetFlag<0, PIPE_FIX>(PLAN_READY_FLAG);
        } else {
            CrossCoreSetFlag<0, PIPE_MTE3>(PLAN_READY_FLAG);
        }
        CrossCoreWaitFlag<0>(PLAN_READY_FLAG);
        op.Process();
    }
}

} // namespace detail
} // namespace CustomRfft1D

template <uint32_t FFT_PATH>
__global__ __aicore__ void custom_rfft1_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (::GetSysWorkSpacePtr() == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(CustomRfft1DTilingData);
    GET_TILING_DATA_WITH_STRUCT(CustomRfft1DTilingData, tilingData, tiling);
    CustomRfft1D::detail::Run<FFT_PATH>(x, y, workspace, tilingData);
}
