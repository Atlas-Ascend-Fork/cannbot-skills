#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Measure PyTorch CPU oracle/comparison latency across OpenMP thread counts."""

import json
import os
import statistics
import time

import torch


def bench_once(x, ref):
    t0 = time.perf_counter()
    vals, _ = torch.sort(x, dim=-1, descending=True, stable=True)
    diff = (vals - ref).abs()
    tol = torch.maximum(ref.abs() * (2.0**-9), torch.tensor(2.0**-9))
    _ = (diff <= tol).float().mean().item()
    return (time.perf_counter() - t0) * 1000.0


def main():
    default_threads = torch.get_num_threads()
    g = torch.Generator().manual_seed(413)
    x = torch.randn(1024, 2048, generator=g, dtype=torch.float32)
    ref, _ = torch.sort(x, dim=-1, descending=True, stable=True)
    ref = ref + 1e-4

    candidates = [t for t in (1, 4, 8, 16, 32, 64) if t < default_threads]
    candidates.append(default_threads)
    rows = []
    for t in candidates:
        torch.set_num_threads(t)
        for _ in range(3):
            bench_once(x, ref)
        samples = [bench_once(x, ref) for _ in range(10)]
        rows.append(
            {
                "threads": t,
                "median_ms": round(statistics.median(samples), 2),
                "min_ms": round(min(samples), 2),
                "max_ms": round(max(samples), 2),
            }
        )
    print(
        json.dumps(
            {
                "cpu_count": os.cpu_count(),
                "default_threads": default_threads,
                "torch": str(torch.__version__),
                "shape": [1024, 2048],
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
