/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_DFT_GEN_TILING_H
#define CUSTOM_RFFT1D_DFT_GEN_TILING_H

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../../op_kernel/arch35/dft_gen/dft_gen_params.h"

namespace optiling {

struct DftGenResult : CustomRfft1D::DftGenParams {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t frequencies = 0;
    uint32_t planFloats = 0;
    uint32_t blockDim = 0;
    uint32_t rowsPerCore = 0;
    uint32_t tailRows = 0;
    uint64_t planAlignedBytes = 0;
    uint64_t requiredUbBytes = 0;
    uint32_t coreNumNeed = 0;
    int32_t errCode = 0;
};

// 纯 Host 计算，不依赖 TilingContext；调用方负责填充自己的 TilingData 和设置 BlockDim。
inline DftGenResult DftGenTilingCompute(int64_t n, int64_t norm, uint32_t availableAivNum, uint64_t ubBudget)
{
    DftGenResult result;
    if (n < 1 || n > static_cast<int64_t>(CustomRfft1D::DFT_GEN_MAX_LENGTH)) {
        result.errCode = -1;
        return result;
    }
    if (norm < 1 || norm > 3) {
        result.errCode = -2;
        return result;
    }
    if (availableAivNum == 0) {
        result.errCode = -4;
        return result;
    }

    result.n = static_cast<int32_t>(n);
    result.rows = static_cast<uint32_t>(n) + CustomRfft1D::DFT_GEN_ROW_PAD -
                  static_cast<uint32_t>(n) % CustomRfft1D::DFT_GEN_ROW_PAD;
    result.cols = static_cast<uint32_t>(n) + CustomRfft1D::DFT_GEN_COL_PAD -
                  static_cast<uint32_t>(n) % CustomRfft1D::DFT_GEN_COL_PAD;
    result.frequencies = static_cast<uint32_t>(n) / 2 + 1;
    result.planFloats = result.rows * result.cols;

    const double normScale = norm == 1 ? 1.0 :
                             norm == 2 ? 1.0 / static_cast<double>(n) :
                                         1.0 / std::sqrt(static_cast<double>(n));
    result.normScale = static_cast<float>(normScale);

    const uint32_t maxBlockDim = std::min<uint32_t>(availableAivNum, result.rows);
    result.rowsPerCore = (result.rows + maxBlockDim - 1) / maxBlockDim;
    result.blockDim = (result.rows + result.rowsPerCore - 1) / result.rowsPerCore;
    result.tailRows = result.rows - result.rowsPerCore * (result.blockDim - 1);
    result.coreNumNeed = result.blockDim;

    const uint64_t planBytes = static_cast<uint64_t>(result.planFloats) * sizeof(float);
    result.planAlignedBytes = (planBytes + 511) / 512 * 512;

    const uint64_t rowPackFloats = result.cols + CustomRfft1D::DFT_GEN_ROW_PACK_EXTRA;
    result.requiredUbBytes =
        (4 * CustomRfft1D::DFT_GEN_PLAN_TILE + CustomRfft1D::DFT_GEN_SINCOS_TMP_FLOATS + 3 * rowPackFloats) *
        sizeof(float);
    if (result.requiredUbBytes > ubBudget) {
        result.errCode = -5;
    }
    return result;
}

} // namespace optiling

#endif // CUSTOM_RFFT1D_DFT_GEN_TILING_H
