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
 * \file custom_rfft1d_tiling_key.h
 * \brief CustomRfft1D TilingKey 模板参数声明（ASCENDC_TPL_ARGS_DECL 模板编程）
 *
 * path 单 uint 参数（2 bit）做编译期路径分发；dtype 由编译期注入，当前仅 float32；
 * 示例目标为 Ascend 950 的 MIX_AIC_1_2（1:2）配置。
 */

#ifndef CUSTOM_RFFT1D_TILING_KEY_H
#define CUSTOM_RFFT1D_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "custom_rfft1d_tiling_data.h"

/* path：算法路径（与 op_host/arch35/custom_rfft1d_tiling.h 宏值一致） */
#define FFT_PATH_FAST_DFT 0     /* length <= 4096：直接 DFT matmul */
#define FFT_PATH_COOLEY_TUKEY 1 /* 可分解长序列：3 级混合基数 */
#define FFT_PATH_BLUESTEIN 2    /* 不利长度：chirp-z */

ASCENDC_TPL_ARGS_DECL(CustomRfft1D, ASCENDC_TPL_UINT_DECL(path, 2, ASCENDC_TPL_UI_LIST, FFT_PATH_FAST_DFT,
                                                          FFT_PATH_COOLEY_TUKEY, FFT_PATH_BLUESTEIN));

/* 每行一个 TilingKey 实例：示例目标 kernel_type 为 MIX_AIC_1_2（950 1C:2V），
 * path 取 UI_LIST_value（宏值与下标一致），TilingData 结构体同构。 */
#define CUSTOM_RFFT1D_TPL_ARGS_SEL(pathVal) \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2), \
                         ASCENDC_TPL_UINT_SEL(path, ASCENDC_TPL_UI_LIST, pathVal), \
                         ASCENDC_TPL_TILING_STRUCT_SEL(CustomRfft1DTilingData))

ASCENDC_TPL_SEL(CUSTOM_RFFT1D_TPL_ARGS_SEL(FFT_PATH_FAST_DFT), CUSTOM_RFFT1D_TPL_ARGS_SEL(FFT_PATH_COOLEY_TUKEY),
                CUSTOM_RFFT1D_TPL_ARGS_SEL(FFT_PATH_BLUESTEIN));

#endif // CUSTOM_RFFT1D_TILING_KEY_H
