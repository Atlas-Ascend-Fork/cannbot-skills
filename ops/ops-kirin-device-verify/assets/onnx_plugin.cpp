/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// C++ ONNX plugin template: map an ONNX node type onto a CANN custom operator.
//
// Source (official sample, keep in sync):
//   https://gitcode.com/cann/cann-recipes-harmony-infer/tree/master/ops/ascendc/src/add_custom/framework/onnx_plugin
//
// Build via framework/onnx_plugin/CMakeLists.txt (with google=ascend_private,
// intf_pub, graph) so the vendor package installs it to:
//   ${VENDOR_DIR}/framework/onnx/libcust_onnx_parsers.so
//
// Multiple origin types go into one std::vector<ge::AscendString>; the
// initializer_list overload is deprecated in register.h.

#include "register/register.h"

namespace domi {
Status ParseParams(const ge::Operator& src, ge::Operator& dst)
{
    // Attribute-less operator: nothing to copy. For an operator with attributes,
    // read them from src (e.g. GetAttr) and write them onto dst (SetAttr).
    (void)src;
    (void)dst;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("<OpPascal>")
    .FrameworkType(ONNX)
    .OriginOpType(std::vector<ge::AscendString>{"ai.onnx::<opset>::<OnnxNodeType>"})
    .ParseParamsByOperatorFn(ParseParams);
} // namespace domi
