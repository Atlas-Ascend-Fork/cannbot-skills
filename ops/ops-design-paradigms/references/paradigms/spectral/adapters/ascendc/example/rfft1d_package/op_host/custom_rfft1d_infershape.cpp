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
 * \file custom_rfft1d_infershape.cpp
 * \brief CustomRfft1D 形状推导：y = (..., ⌊n/2⌋+1, 2)（R/I interleaved 实张量）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4CustomRfft1D(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(xShape->IsScalar(), OP_LOGE(context, "scalar x is not supported"), return ge::GRAPH_FAILED);

    const auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t n = *attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(n < 1 || n > 262144, OP_LOGE(context, "n should be in [1, 262144]"), return ge::GRAPH_FAILED);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // y = x.shape[:-1] + (n//2+1, 2)，末维 2 为 R/I interleaved
    *yShape = *xShape;
    yShape->SetDimNum(xShape->GetDimNum() + 1);
    yShape->SetDim(xShape->GetDimNum() - 1, n / 2 + 1);
    yShape->SetDim(xShape->GetDimNum(), 2);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CustomRfft1D).InferShape(InferShape4CustomRfft1D);

} // namespace ops
