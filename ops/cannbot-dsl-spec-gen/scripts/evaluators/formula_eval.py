# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""formula 相关共享辅助（供 stages.py 使用）。

历史 Stage 7（formula smoke eval）已随动态执行层移除；本模块保留两个被
shape_closure / dtype_closure 复用的构件：
  * FormulaError —— 带 (code, message) 的异常，供 findings 发射；
  * _gen_tensor   —— 按 dtype/shape 生成确定性小张量（含窄 dtype 的
    stand-in 容器映射），供 stage 3 校验边界/极端 case 样本域可物化性。
"""

from __future__ import annotations


class FormulaError(Exception):
    """Raised by the sandbox; carries (code, message) for finding emission."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _gen_tensor(np, shape: tuple, dtype: str, seed: int):
    """Generate a small tensor with the given dtype + shape, deterministic seed.

    Stand-in 套路（numpy 没有原生类型时的兼容方案）：
      * bfloat16 → 用 float32 容器（值范围一致，精度差异由 tolerance 兜底）
      * fp8_e4m3fn / fp8_e5m2 / fp8_e8m0 / hifloat8 → 用 float16 容器
      * fp4_e2m1 / fp4_e1m2 → 用 float16 容器，clamp ±6（fp4 仅 16 个有效值）
      * complex32 → complex64 容器
      * int4 → int8 容器，clamp [-8, 7]
      * uint4 → uint8 容器，clamp [0, 15]
      * uint1 → uint8 容器，clamp [0, 1]

    """
    rng = np.random.default_rng(seed)
    # 窄浮点 stand-in（fp16 容器；具体 dtype 真实表示由后端处理）
    if dtype in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0", "hifloat8"):
        return rng.standard_normal(size=shape).astype("float16")
    if dtype in ("float4_e2m1", "float4_e1m2"):
        return (rng.standard_normal(size=shape) * 2.0).clip(-6.0, 6.0).astype("float16")
    if dtype.startswith("float") or dtype == "bfloat16":
        np_dtype = "float32" if dtype == "bfloat16" else dtype
        return rng.standard_normal(size=shape).astype(np_dtype)
    if dtype.startswith("complex"):
        # complex32 没有 numpy 原生，用 complex64 容器
        np_dtype = "complex128" if dtype == "complex128" else "complex64"
        return (
            rng.standard_normal(size=shape) + 1j * rng.standard_normal(size=shape)
        ).astype(np_dtype)
    if dtype == "bool":
        return rng.integers(0, 2, size=shape).astype("bool")
    if dtype == "uint1":
        return rng.integers(0, 2, size=shape).astype("uint8")
    if dtype == "int4":
        return rng.integers(-8, 8, size=shape).astype("int8")
    if dtype == "uint4":
        return rng.integers(0, 16, size=shape).astype("uint8")
    if dtype.startswith("int") or dtype.startswith("uint"):
        return rng.integers(-8, 8, size=shape).astype(dtype)
    raise FormulaError(
        "formula_unsupported_dtype",
        f"暂不支持 dtype: {dtype!r}",
    )
