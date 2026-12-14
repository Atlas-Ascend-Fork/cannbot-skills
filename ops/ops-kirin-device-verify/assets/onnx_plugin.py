# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Python ONNX plugin template: map an ONNX node type onto a CANN custom operator.

Place this file (after renaming the source/target/opsets) as a direct child of
one of the ASCEND_CUSTOM_OPP_PATH entries - either inside the vendor directory or
in a separate directory joined with ':'.

Only the ONNX route needs it; the singleop route does not.
"""

from ge.onnx_plugin import onnx_plugin


@onnx_plugin(
    source="<OnnxNodeType>",
    domain="ai.onnx",
    opsets=[11],  # 按目标算子 ONNX opset 版本替换（如 [11] 或 [11, 13]）
    target="<OpPascal>",
).parse_operator
def parse_params(source, target):
    # Attribute-less operator: nothing to copy. For attributes, read them from
    # the source node and write them onto the target operator.
    return None
