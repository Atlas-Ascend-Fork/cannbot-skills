/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_DFT_GEN_PARAMS_H
#define CUSTOM_RFFT1D_DFT_GEN_PARAMS_H

#include <cstdint>

namespace CustomRfft1D {

constexpr uint32_t DFT_GEN_MAX_LENGTH = 4096;
constexpr uint32_t DFT_GEN_ROW_PAD = 16;
constexpr uint32_t DFT_GEN_COL_PAD = 8;
constexpr uint32_t DFT_GEN_PLAN_TILE = 2048;
constexpr uint32_t DFT_GEN_SINCOS_TMP_BYTES = 32 + 8 * DFT_GEN_PLAN_TILE;
constexpr uint32_t DFT_GEN_SINCOS_TMP_FLOATS = DFT_GEN_SINCOS_TMP_BYTES / sizeof(float);
constexpr uint32_t DFT_GEN_ROW_PACK_EXTRA = 136;

struct DftGenParams {
    int32_t n = 0;
    float normScale = 1.0f;
};

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_DFT_GEN_PARAMS_H
