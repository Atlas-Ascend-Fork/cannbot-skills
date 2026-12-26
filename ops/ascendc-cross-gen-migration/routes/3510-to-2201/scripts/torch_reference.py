# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Measure an eager composition and the migrated call on one NPU stream."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess


def require_910b(device):
    """Reject architecture aliases and non-B devices even when the plan claims arch 2201."""
    if not isinstance(device, str) or not re.fullmatch(
        r"Ascend910B(?:1|2C?|3|4)", device
    ):
        raise ValueError("Torch benchmark requires a concrete Ascend 910B SKU")
    return device


def verify_device(npu):
    """Check both the actual runtime device and its physical model before invoking either function."""
    device = require_910b(npu.get_device_name(npu.current_device()))
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if (
        not re.fullmatch(r"[0-9]+", visible)
        or npu.current_device() != 0
        or npu.device_count() != 1
    ):
        raise ValueError(
            "select exactly one physical 910B card with ASCEND_RT_VISIBLE_DEVICES"
        )
    info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
    match = re.search(
        r"(?m)^\|[ \t]*"
        + re.escape(visible)
        + r"[ \t]+(910B[1-4]C?)[ \t]+\|?[ \t]*OK\b",
        info,
    )
    if not match or "Ascend" + match.group(1) != device:
        raise ValueError(
            "physical device and runtime 910B SKU differ or are unavailable"
        )
    return device


def tensor_bytes(tensor):
    """Preserve the real dtype bits, including BF16, without a NumPy BF16 cast."""
    import torch

    return (
        tensor.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )


def input_digest(args, params):
    h = hashlib.sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode())
    for t in args:
        h.update(json.dumps([str(t.dtype), list(t.shape), list(t.stride())]).encode())
        h.update(tensor_bytes(t))
    return h.hexdigest()


def measure(reference, candidate, args, params, validate):
    """validate(result) checks every enabled output against an independent oracle."""
    import torch
    import torch_npu
    from torch.utils._python_dispatch import TorchDispatchMode

    if (
        reference is candidate
        or not args
        or not all(x.device.type == "npu" for x in args)
    ):
        raise ValueError("need distinct callables and device-resident inputs")
    if (
        len({x.device for x in args}) != 1
        or args[0].device.index != torch.npu.current_device()
    ):
        raise ValueError("wrong device")
    device = verify_device(torch.npu)
    ops = []

    def _trace_dispatch(self, func, types, args=(), kwargs=None):
        ops.append(str(func))
        return func(*args, **(kwargs or {}))

    trace_cls = type(
        "Trace", (TorchDispatchMode,), {"__torch_dispatch__": _trace_dispatch}
    )

    def invoke(fn):
        result = fn(*args)
        torch.npu.synchronize()
        if validate(result) is not True:
            raise ValueError("reference or migrated output differs from oracle")

    def time_one(fn):
        # Immediate 1x on-stream pre-warm prevents prior CPU validate() D2H stalls from
        # cold-penalizing short (<500 us) kernels while keeping strict alternating fairness.
        fn(*args)
        torch.npu.synchronize()
        start = torch.npu.Event(enable_timing=True)
        stop = torch.npu.Event(enable_timing=True)
        start.record()
        result = fn(*args)
        stop.record()
        stop.synchronize()
        elapsed = start.elapsed_time(stop) * 1000
        if not elapsed > 0 or validate(result) is not True:
            raise ValueError("invalid timing or output")
        return elapsed

    key = input_digest(args, params)
    with torch.no_grad():
        with trace_cls():
            result = reference(*args)
        if len(ops) < 2 or not all(op.startswith("aten.") for op in ops):
            raise ValueError("use an eager decomposition into ATen primitives")
        ok = validate(result)
        if ok is not True:
            raise ValueError(
                f"invalid reference (validate returned {ok!r}; check oracle semantics, "
                "dtype tolerance, and input scale / FP16 ULP vs max_abs cap)"
            )
        meta = dict(
            input_sha256=key,
            ops=ops,
            torch=str(torch.__version__),
            device=device,
            torch_npu=str(torch_npu.__version__),
            reference_sha256=hashlib.sha256(
                Path(inspect.getfile(reference)).read_bytes()
            ).hexdigest(),
        )
        if candidate is None:
            if input_digest(args, params) != key:
                raise ValueError("reference changed input")
            return meta
        invoke(candidate)
        samples = []
        for i in range(10):
            order = [("torch", reference), ("migrated", candidate)]
            if i % 2:
                order.reverse()
            for _, fn in order:
                invoke(fn)
            for role, fn in order:
                samples.append(dict(group=i, role=role, us=time_one(fn)))
    if input_digest(args, params) != key:
        raise ValueError("benchmark changed input")
    return dict(meta, samples=samples)
