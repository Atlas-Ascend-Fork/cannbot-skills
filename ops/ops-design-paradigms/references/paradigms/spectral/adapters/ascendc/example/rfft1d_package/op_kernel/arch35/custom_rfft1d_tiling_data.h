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
 * \file custom_rfft1d_tiling_data.h
 * \brief CustomRfft1D TilingData 结构体（host / kernel 共用）
 *
 * 仅保留当前活跃字段；ubSize 由 Host 从运行期平台接口查询可用量后传入，
 * 是 Kernel 的唯一 UB 预算来源。末尾为内部 plan 对齐与归一化字段。
 */

#ifndef CUSTOM_RFFT1D_TILING_DATA_H
#define CUSTOM_RFFT1D_TILING_DATA_H

#include <cstdint>

struct CustomRfft1DTilingData {
    int32_t length = 0;
    uint8_t isBluestein = 0;
    int32_t lengthPad = 0;
    uint32_t factors[3] = {0, 0, 0};
    int32_t outLength = 0;
    uint32_t tailSize = 0;

    uint32_t batchesPerCore = 0;
    uint32_t leftOverBatches = 0;

    uint32_t tmpLenPerBatch = 0;
    uint32_t matmulTmpsSize = 0;

    uint32_t dftRealOverallSize = 0;
    uint32_t dftImagOverallSize = 0;
    uint32_t twiddleOverallSize = 0;
    uint32_t fftMatrOverallSize = 0;
    uint32_t dftRealOffsets[3] = {0, 0, 0};
    uint32_t dftImagOffsets[3] = {0, 0, 0};
    uint32_t twiddleOffsets[3] = {0, 0, 0};

    /* Kernel UB 预算：Host 从运行期平台接口查询可用量后下发，Kernel 消费同一口径。 */
    uint32_t ubSize = 0;

    /* Kernel 内置 plan：位于 user workspace 起始处，后接对齐后的原计算 workspace。 */
    uint32_t planAlignedBytes = 0;
    float planNormScale = 1.0f;
    float planInvNormScale = 1.0f;
};

static_assert(sizeof(CustomRfft1DTilingData) == 116, "CustomRfft1DTilingData ABI size must remain 116 bytes");

#endif // CUSTOM_RFFT1D_TILING_DATA_H
