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
 * \file custom_rfft1d_tiling.h
 * \brief CustomRfft1D host tiling arch35 公共声明
 */

#ifndef CUSTOM_RFFT1D_TILING_H
#define CUSTOM_RFFT1D_TILING_H

#include <cstdint>

namespace optiling {

/* 平台编译信息（TilingParse 从平台填充；kernel 侧 UB 预算消费 ubSize） */
struct CustomRfft1DCompileInfo {
    int64_t coreNum = 0; // 逻辑 AI Core 组数（GetCoreNumAic）
    uint64_t aivNum = 0; // AIV 核数（GetCoreNumAiv）
    uint64_t ubSize = 0; // 运行期可用 UB 字节数（平台接口查询）
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t l1Size = 0;
    uint64_t libApiWorkSpaceSize = 0; // 运行期系统段 workspace（GetLibApiWorkSpaceSize）
};

/* ── 设计常量 ── */
constexpr uint32_t MAX_FACTORS_LEN = 3;
constexpr uint32_t COMPLEX_PART = 2;
constexpr uint32_t SIZE_PER_BATCH_MULTIPLIER = 4;
constexpr uint32_t BYTES_ALIGN = 8;
constexpr uint32_t ROW_PAD = 16;
constexpr uint32_t COL_PAD = 8;
constexpr uint32_t TWIDDLE_MATRICES_AMOUNT = 2;
constexpr uint32_t DFT_BORDER_VALUE = 4096; // FastDFT / 内部 plan 生成路径分界
constexpr int64_t RFFT_MAX_LENGTH = 262144; // 示例支持的最大信号长度

/* ── TPL path 模板实参（与 custom_rfft1d_tiling_key.h UI_LIST 下标一致）── */
constexpr uint64_t FFT_PATH_FAST_DFT = 0;     // length <= 4096：直接 DFT matmul
constexpr uint64_t FFT_PATH_COOLEY_TUKEY = 1; // 可分解长序列：3 级混合基数
constexpr uint64_t FFT_PATH_BLUESTEIN = 2;    // 不利长度：chirp-z

/* TPL 单 uint 参数（path，2 bit）位编码：tilingKey = path 下标 */
constexpr uint64_t EncodeTilingKeyDirect(const uint64_t pathVal)
{
    return pathVal;
}

} // namespace optiling

#endif // CUSTOM_RFFT1D_TILING_H
