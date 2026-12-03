#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# 【驱动模板】单 case 构建 + 仿真预算自定时(triton-simulator-optimizer 采集加速, 规范见 ../driver-acceleration.md)
# 使用前必读:
#   1. 前提约束: task 必须提供 get_input_case(idx)(每 case 独立播种, 与全量构建逐字节一致;
#      接入闸门=torch.equal 双路对拍 PASS)。task 侧模板见 rain_fusion_attention_task_case_interface.py
#   2. SIM_BUDGET_S 只统计 kernel 仿真(forward 前起算, 到点自发 SIGINT 走部分保存通路);
#      collect.sh --timeout 退化为兜底(建议放大到 900s)
#   3. round_meta 必须记录改造点/对拍结论/指纹影响/完整性判定(见规范 §5)
# 可选: 策略 B 收缩时填写 OVERRIDES(格式同 select_sim_case 生成的驱动); 策略 A 置空列表
# 环境变量: SIM_BUDGET_S(默认180) / VALIDATE=1(装发射钩子复验 kernel 集合与 launch_count)
import importlib.util
import os
import signal
import threading

import torch

# ---- 按算子填写 ----
TASK = "/path/to/<op>.py"  # 任务模块(提供 get_input_case / get_input_groups)
IMPL = "/path/to/<op>_generated.py"  # 被测实现(ModelNew)
CASE_IDX = 16  # 典型 case(1-based, 来自 sim_selection 中位选择)
KERNEL = "<kernel_fn_name>"
SIM_BUDGET_S = int(os.environ.get("SIM_BUDGET_S", "180"))
VALIDATE = os.environ.get("VALIDATE", "0") == "1"
OVERRIDES = []  # 策略 B: [(input_idx, dim|None, value), ...]; 策略 A: []

_RECORDS = None


def _apply_overrides(inputs):
    """口径与 select_sim_case 生成的 shrunk 驱动一致: 浮点随机重建/非浮点截取原值/attr 整体替换。"""
    if not OVERRIDES:
        return inputs
    outs = []
    for i, x in enumerate(inputs):
        reps = [(dim, val) for (ii, dim, val) in OVERRIDES if ii == i]
        attr_rep = next((val for (dim, val) in reps if dim is None), None)
        if attr_rep is not None:
            outs.append(attr_rep)
            continue
        if isinstance(x, torch.Tensor):
            shape = list(x.shape)
            for dim, val in reps:
                if dim is not None and dim < len(shape):
                    shape[dim] = val
            if shape != list(x.shape):
                if x.is_floating_point():
                    x = torch.empty(shape, dtype=x.dtype).normal_(0, 0.1)
                elif all(val <= x.shape[dim] for (dim, val) in reps if dim is not None):
                    idx = [slice(None)] * len(shape)
                    for dim, val in reps:
                        if dim is not None:
                            idx[dim] = slice(0, val)
                    x = x[tuple(idx)].contiguous()
                else:
                    x = torch.empty(shape, dtype=x.dtype)
        outs.append(x)
    return outs


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _move(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev)
    if isinstance(x, list):
        return [_move(i, dev) for i in x]
    if isinstance(x, tuple):
        return tuple(_move(i, dev) for i in x)
    return x


def _install_validate_hook():
    import triton.runtime.jit as triton_jit

    orig = triton_jit.JITFunction.run

    def patched(self, *args, grid, warmup=False, **kw):
        if not warmup and _RECORDS is not None:
            grids = _RECORDS.setdefault("__grids__", {}).setdefault(
                self.fn.__name__, []
            )
            if len(grids) < 4:
                grids.append(list(grid) if not callable(grid) else "<callable>")
            cnt = _RECORDS.setdefault("__counts__", {})
            cnt[self.fn.__name__] = cnt.get(self.fn.__name__, 0) + 1
        return orig(self, *args, grid=grid, warmup=warmup, **kw)

    triton_jit.JITFunction.run = patched


def main():
    torch.manual_seed(0)
    try:
        torch.npu.manual_seed(0)
    except Exception:
        pass
    task = _load(TASK, "sim_case_task")
    impl = _load(IMPL, "sim_case_impl")
    import torch_npu  # noqa: F401

    dev = torch.device("npu")
    inputs = task.get_input_case(CASE_IDX)  # 单 case 构建(核心加速点)
    inputs = _apply_overrides(inputs)
    inputs = [_move(x, dev) for x in inputs]
    model = impl.ModelNew().to(dev)

    if VALIDATE:
        global _RECORDS
        _RECORDS = {}
        _install_validate_hook()

    def _fire():
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Timer(SIM_BUDGET_S, _fire)
    timer.daemon = True
    timer.start()  # 仿真预算起点 = forward 前
    try:
        with torch.no_grad():
            out = model(*inputs)
        torch.npu.synchronize()
        print(
            "OUTPUT_SHAPE",
            tuple(out.shape) if hasattr(out, "shape") else "",
            flush=True,
        )
        print("DONE", flush=True)
    finally:
        timer.cancel()
    if VALIDATE:
        ks = _RECORDS.get("__counts__", {})
        print(
            f"VALIDATE kernels={sorted(ks)} counts={ks} grids={_RECORDS.get('__grids__')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
