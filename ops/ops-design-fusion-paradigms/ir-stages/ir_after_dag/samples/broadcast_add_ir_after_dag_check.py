#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""broadcast_add_ir_after_dag 算子特定校验（gate_lib 反例驱动）"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(_HERE, "..", "..", "..", "common")
sys.path.insert(0, _COMMON)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from gate_lib import GateSet, Parts, Verdict

import numpy as np
import broadcast_add_ir_after_dag as ir

globals().update({k: v for k, v in vars(ir).items() if not k.startswith("__")})


# ---- 输入构造 ----
def make_inputs(shapes=((4, 1), (1, 8), (8,)), dtype=np.float32):
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shapes[0]).astype(dtype)
    b = rng.standard_normal(shapes[1]).astype(dtype)
    c = rng.standard_normal(shapes[2]).astype(dtype)
    return a, b, c


def _golden(a, b, c):
    return a + b + c


def _dag_no_c(a, b, c):
    ab = a + b
    y = ab
    return y


# ---- 校验（gate_lib 反例驱动）----
def check():
    a, b, c = make_inputs()
    parts = Parts(a=a, b=b, c=c, dag=broadcast_add_dag)
    gates = GateSet("broadcast_add ir_after_dag", parts)

    @gates.gate(
        "GOLDEN",
        inputs=("dag",),
        covers=("GOLDEN",),
        must_catch=[
            ("丢掉第三个输入 c", lambda p: p.mutate("dag", lambda _: _dag_no_c))
        ],
    )
    def golden(p):
        errs = []
        for dtype in (np.float16, np.float32, np.float64):
            for shapes in [
                ((2, 1, 1), (1, 3, 4), (4,)),
                ((4, 1), (1, 8), (8,)),
                ((5,), (5,), (5,)),
            ]:
                a, b, c = make_inputs(shapes, dtype)
                y = p.dag(a, b, c)
                g = _golden(a, b, c)
                if not np.allclose(y, g, rtol=1e-2, atol=1e-4):
                    errs.append((shapes, dtype))
        a0 = np.zeros((4, 1), dtype=np.float32)
        b0 = np.zeros((1, 8), dtype=np.float32)
        c0 = np.zeros((8,), dtype=np.float32)
        y0 = p.dag(a0, b0, c0)
        if not np.all(np.isfinite(y0)):
            errs.append(("病态全零",))
        return Verdict(bool(not errs), evidence={"errs": errs})

    gates.require_coverage(("GOLDEN",))
    ok = gates.run(exit_on_finish=False)
    assert ok, "gate_lib 反例驱动校验未通过"


if __name__ == "__main__":
    check()
