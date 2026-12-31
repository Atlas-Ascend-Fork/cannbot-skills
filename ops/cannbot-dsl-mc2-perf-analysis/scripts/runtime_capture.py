# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Injected on the Python side only. Persist one raw file per invocation."""

import json
import os
import uuid
from pathlib import Path


def invoke(obj, method, *args, **kwargs):
    import torch

    root = Path(os.environ["CF_RAW"])
    plan = json.loads((root / "plan.json").read_text())
    rank = int(os.environ.get("RANK", "0"))
    call = uuid.uuid4().hex
    sites = [s for s in plan["sites"] if s["side"] != "k"]
    sizes = []
    for s in sites:
        attr = s["bounds"].split(".")
        if attr[0] == "self":
            size = obj
            for component in attr[1:]:
                size = getattr(size, component)
        else:
            size = int(attr[0])
        sizes.append(int(size))
    if not sizes or min(sizes) < 0 or max(sizes) > plan["capacity"]:
        raise ValueError("insufficient tile capacity")
    if len(set(sizes)) != 1:
        raise ValueError("different engine tile bounds require explicit probes")
    first = next(a for a in args if isinstance(a, torch.Tensor))
    trace = torch.full(plan["shape"], -1, dtype=torch.int64, device=first.device)
    result = getattr(obj, method)(*args, trace, **kwargs)
    data = dict(
        rank=rank,
        launch=call,
        device=str(first.device),
        tiles=max(sizes),
        rows=trace.cpu().tolist(),
    )
    (root / (call + ".raw")).write_text(json.dumps(data))
    return result
