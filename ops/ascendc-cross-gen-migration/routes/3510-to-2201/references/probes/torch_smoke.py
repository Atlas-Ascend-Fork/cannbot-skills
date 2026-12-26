# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Transport and timing self-test only. Both functions use framework primitives."""

import json
import torch
import torch_npu
from torch_reference import measure, tensor_bytes, verify_device


def eager(x, w, b):
    return torch.relu(torch.add(torch.mm(x, w), b))


def alternative(x, w, b):
    return torch.relu(torch.addmm(b, x, w))


def main():
    torch.npu.set_device(0)
    verify_device(torch.npu)
    g = torch.Generator().manual_seed(413)
    out = {}
    for dtype in (torch.float16, torch.bfloat16):
        cpu = [
            torch.randint(-2, 3, shape, generator=g).to(dtype)
            for shape in ((64, 128), (128, 64), (64,))
        ]
        args = tuple(t.npu() for t in cpu)
        assert all(tensor_bytes(x) == tensor_bytes(y) for x, y in zip(cpu, args))
        expected = eager(*(t.float() for t in cpu)).to(dtype)

        def validate(result):
            return (
                result.device.type == "npu"
                and result.dtype == dtype
                and torch.equal(result.cpu(), expected)
            )

        fixed = measure(eager, None, args, {"seed": 413}, validate)
        result = measure(eager, alternative, args, {"seed": 413}, validate)
        if any(result[k] != v for k, v in fixed.items()):
            raise RuntimeError("reference changed")
        out[str(dtype)] = result
    print(json.dumps({"torch_npu": str(torch_npu.__version__), "cases": out}))


if __name__ == "__main__":
    main()
