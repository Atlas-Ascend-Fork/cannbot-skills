#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Measure L2-resident vs out-of-L2 HBM copy bandwidth ceiling on Ascend 910B."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from torch_reference import verify_device  # noqa: E402

# Buffer sizes in MiB (each copy moves 2 * size bytes: read src + write dst).
# 32/64 MiB stay inside L2 cache on typical 910B devices; 256-1024 MiB spill to HBM.
SIZES_MIB = [32, 64, 256, 512, 1024]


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
    stream = torch.npu.current_stream()

    rows = []
    for mib in SIZES_MIB:
        n_el = (mib * 1024 * 1024) // 2  # bfloat16 = 2 bytes/element
        src = torch.ones(n_el, dtype=torch.bfloat16, device="npu")
        dst = torch.empty_like(src)
        bytes_moved = 2 * n_el * 2  # read src + write dst
        if args.mode == "profile":
            for _ in range(15):
                dst.copy_(src)
            torch.npu.synchronize()
            del src, dst
            torch.npu.empty_cache()
            continue
        for _ in range(10):
            dst.copy_(src)
        torch.npu.synchronize()
        samples_us = []
        for _ in range(10):
            dst.copy_(src)  # warmup in pair
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record(stream)
            dst.copy_(src)
            e.record(stream)
            e.synchronize()
            samples_us.append(s.elapsed_time(e) * 1000.0)
        med_us = statistics.median(samples_us)
        bw_gbs = (bytes_moved / (med_us * 1e-6)) / 1e9
        rows.append(
            {
                "id": f"copy_{mib}MiB",
                "buffer_mib": mib,
                "bytes_moved": bytes_moved,
                "event_median_us": round(med_us, 2),
                "event_bw_gbs": round(bw_gbs, 2),
                "samples_us": [round(x, 2) for x in samples_us],
            }
        )
        del src, dst
        torch.npu.empty_cache()
    if args.mode == "event":
        print(
            json.dumps(
                {"device": dev_name, "dtype": "bfloat16", "rows": rows}, indent=2
            )
        )


if __name__ == "__main__":
    main()
