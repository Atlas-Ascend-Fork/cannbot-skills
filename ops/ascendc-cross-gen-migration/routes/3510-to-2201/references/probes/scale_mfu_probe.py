#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Demonstrate how workload scale and wave alignment affect Event MFU vs Device MFU on Ascend 910B."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from derive_target_spec import derive_rates  # noqa: E402
from torch_reference import verify_device  # noqa: E402

CASES = [
    ("small_64x2048x2048", 64, 2048, 2048),
    ("short_256x2048x2048", 256, 2048, 2048),
    ("mid_tail_1000x2048", 1000, 2048, 2048),
    ("mid_bal_1280x2048", 1280, 2048, 2048),
    ("long_4096x2048x2048", 4096, 2048, 2048),
    ("long_8192x2048x2048", 8192, 2048, 2048),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=("event", "profile"),
        default="event",
        help="'event' measures same-stream NPU events; 'profile' runs fixed loops for msprof",
    )
    args = ap.parse_args()

    torch.npu.set_device(0)
    dev_name = verify_device(torch.npu)
    spec = derive_rates(dev_name)
    peak = spec["rates"]["cube:fp16"]

    g = torch.Generator().manual_seed(413)
    stream = torch.npu.current_stream()
    rows = []
    for cid, m, n, k in CASES:
        a = (
            (torch.rand((m, k), generator=g, dtype=torch.float32) - 0.5)
            .to(torch.float16)
            .npu()
        )
        b = (
            (torch.rand((k, n), generator=g, dtype=torch.float32) - 0.5)
            .to(torch.float16)
            .npu()
        )
        flops = 2.0 * m * n * k
        if args.mode == "profile":
            for _ in range(15):
                _ = torch.mm(a, b)
            torch.npu.synchronize()
            continue
        for _ in range(10):
            _ = torch.mm(a, b)
        torch.npu.synchronize()
        samples_us = []
        for _ in range(10):
            _ = torch.mm(a, b)
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record(stream)
            _ = torch.mm(a, b)
            e.record(stream)
            e.synchronize()
            samples_us.append(s.elapsed_time(e) * 1000.0)
        med_us = statistics.median(samples_us)
        mfu = flops * 1e6 / (med_us * peak)
        rows.append(
            {
                "id": cid,
                "M": m,
                "N": n,
                "K": k,
                "useful_flops": int(flops),
                "event_median_us": round(med_us, 2),
                "event_mfu": round(mfu, 4),
                "samples_us": [round(x, 2) for x in samples_us],
            }
        )
    if args.mode == "event":
        print(
            json.dumps(
                {"device": dev_name, "peak_fp16_flops": peak, "rows": rows}, indent=2
            )
        )


if __name__ == "__main__":
    main()
