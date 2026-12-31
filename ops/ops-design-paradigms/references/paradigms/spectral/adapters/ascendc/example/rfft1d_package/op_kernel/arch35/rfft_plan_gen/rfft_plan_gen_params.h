/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_PARAMS_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_PARAMS_H

#include <cstdint>

namespace CustomRfft1D {

constexpr uint32_t RFFT_PLAN_PATH_COOLEY_TUKEY = 1;
constexpr uint32_t RFFT_PLAN_PATH_BLUESTEIN = 2;

constexpr float RFFT_PLAN_CLAMP_THRESHOLD = 5.0e-7f;
constexpr uint32_t RFFT_PLAN_FIRST_DFT_SIMT_THREADS = 256;
constexpr uint32_t RFFT_PLAN_LATER_DFT_SIMT_THREADS = 256;
constexpr uint32_t RFFT_PLAN_TWIDDLE_SIMT_THREADS = 256;
constexpr uint32_t RFFT_PLAN_CHIRP_SIMT_THREADS = 512;
constexpr uint32_t RFFT_PLAN_ZERO_TILE = 1024;

// 中立公共参数；调用方负责从自己的 TilingData 拷贝字段。
struct RfftPlanGenParams {
    int32_t length = 0;
    uint32_t factors[3] = {1, 1, 1};
    float normScale = 1.0f;
};

} // namespace CustomRfft1D

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_PARAMS_H
