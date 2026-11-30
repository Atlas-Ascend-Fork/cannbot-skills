/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if defined(__NPU_COMPILER_INTERNAL_PURE_SIMT__)
#error "reduce.h cannot be used with compile flag --enable-simt enabled."
#endif

#if !defined(__ASCENDC_INCLUDE_INTERNAL_HEADERS__)
#define __ASCENDC_INCLUDE_INTERNAL_HEADERS__
#define __UNDEF_ASCENDC_INCLUDE_INTERNAL_HEADERS_REDUCE_H__
#endif

#ifndef LIB_REDUCE_REDUCE_H
#define LIB_REDUCE_REDUCE_H

#if ASCENDC_CPU_DEBUG
#include "../../../impl/basic_api/kernel_log.h"
#include <type_traits>
#endif

namespace AscendC {
#pragma begin_pipe(V)
/* !
 * \brief This function calculates the mean of all elements in the input tensor based on the reduction pattern.
 *
 * \note support data type: float
 *
 * \tparam [in] T, data type
 * \tparam [in] pattern, reduce pattern of input tensor, each character is a dimension
 * \tparam [in] isReuseSource, whether allows API to modify source data, usually for performance reason
 * \param [in] srcTensor, input LocalTensor
 * \param [in] sharedTmpBuffer, input local temporary Tensor
 * \param [in] srcShape, actual shape used to reduce information of input tensor, its dim must be matched with pattern
 * \param [in] srcInnerPad, whether the last axis of input tensor is padded to 32B aligned up.
 * \param [out] dstTensor, output LocalTensor
 */
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceMean(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                 const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t srcShape[],
                                 bool srcInnerPad)
{
    // Only for AI Vector Core.
    if ASCEND_IS_AIC {
        return;
    }
#if defined(__NPU_ARCH__) && \
    (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 5102 || \
     __NPU_ARCH__ == 5162 || __NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113)
    Internal::ReduceMeanImpl<T, pattern, isReuseSource>(dstTensor, srcTensor, sharedTmpBuffer, srcShape, srcInnerPad);
#endif
}

/* !
 * \brief This function calculates the mean of all elements in the input tensor based on the reduction pattern.
 *
 * \note support data type: float
 *
 * \tparam [in] T, data type
 * \tparam [in] pattern, reduce pattern of input tensor, each character is a dimension
 * \tparam [in] isReuseSource, whether allows API to modify source data, usually for performance reason
 * \param [in] srcTensor, input LocalTensor
 * \param [in] srcShape, actual shape used to reduce information of input tensor, its dim must be matched with pattern
 * \param [in] srcInnerPad, whether the last axis of input tensor is padded to 32B aligned up.
 * \param [out] dstTensor, output LocalTensor
 */
template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceMean(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                 const uint32_t srcShape[], bool srcInnerPad)
{
    if ASCEND_IS_AIC {
        return;
    }
#if defined(__NPU_ARCH__) && \
    (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 5102 || \
     __NPU_ARCH__ == 5162 || __NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113)
    LocalTensor<uint8_t> sharedTmpBuffer;
    bool ans = PopStackBuffer<uint8_t, TPosition::LCM>(sharedTmpBuffer);
    ASCENDC_ASSERT((ans), { KERNEL_LOG(KERNEL_ERROR, "PopStackBuffer Error!"); });
    ReduceMean<T, pattern, isReuseSource>(dstTensor, srcTensor, sharedTmpBuffer, srcShape, srcInnerPad);
#endif
}

#pragma end_pipe
} // namespace AscendC
#endif // LIB_REDUCE_REDUCE_H

#if defined(__UNDEF_ASCENDC_INCLUDE_INTERNAL_HEADERS_REDUCE_H__)
#undef __ASCENDC_INCLUDE_INTERNAL_HEADERS__
#undef __UNDEF_ASCENDC_INCLUDE_INTERNAL_HEADERS_REDUCE_H__
#endif
