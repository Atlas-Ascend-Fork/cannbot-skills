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
"""通用端到端计时探针（A2/A5 通用）。

用法（在目标算子的直调脚本里）：
    from perf_probe import measure

    def call():
        return my_op(...)          # 一次完整算子调用；H2D/D2H 是否计入需在报告注明

    print(measure(call, warmup=10, iters=30))

协议：
- 每次迭代后同步一次（torch.npu.synchronize()），避免异步排队把耗时摊薄；
- 先 warmup 再计时；
- 端到端结果仅供诊断，正式性能按两端设备计时及阶段 5 判据复算；
- 记录环境：CANN 版本 / NpuArch / device id / 单卡负载；
- 本探针只给端到端时延，不替代 msprof 的 kernel 级归因。
"""

import statistics
import time

import torch
import torch_npu  # noqa: F401  注册 PrivateUse1


def measure(call, warmup=10, iters=30):
    import os

    if os.environ.get("MIGRATION_DEADLINE_EPOCH") or os.environ.get("RUN_DIR"):
        from pathlib import Path
        from cycle import protect

        protect(Path(os.environ["RUN_DIR"]))
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    p90 = samples[min(len(samples) - 1, int(len(samples) * 0.9))]
    return {
        "median_us": round(statistics.median(samples), 1),
        "min_us": round(min(samples), 1),
        "mean_us": round(statistics.mean(samples), 1),
        "p90_us": round(p90, 1),
        "n": len(samples),
    }


if __name__ == "__main__":
    print(__doc__)
