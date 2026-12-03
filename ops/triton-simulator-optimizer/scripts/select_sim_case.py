#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""典型 case 选择与策略 B 收缩复验：为每条 dispatch 路径（kernel）选定真实典型 case。

供 triton-simulator-optimizer「采集流程」步骤 3 使用：
- 基础模式：对每个 kernel 取其触发 case 集合中 **工作量中位数** 的 case（用户确认策略），
  生成原样真实 case 驱动脚本 sim_case__<kernel>.py（策略 A 直接仿真）。
- 策略 B 模式（--shrink-spec）：按 Agent 编写的收缩规格生成缩小副本驱动
  sim_case_shrunk__<kernel>.py，并**强制复验**：缩小几何下 kernel 集合与各 kernel
  launch_count 必须与源 case 完全一致，否则记 shrunk_rejected 不予采纳。

用法:
    # 基础：全部路径 / 指定 kernel / 钉死 case
    python3 select_sim_case.py --matrix sim_dispatch_matrix.json \
        --impl <generated.py> --task <op.py> --output-dir <workdir> \
        [--paths all|k1,k2] [--case 12] [--kernels k1,k2,k3]

    # 策略 B：收缩规格（Agent 依据 dispatch_probe 捕获的 grid/arg_shapes 编写）
    # spec: {"<kernel>": {"case_idx": 12,
    #                     "overrides": [{"input": 0, "dim": 1, "value": 128}, ...]}}
    #     input = 输入序号（0-based，对应 forward 位置参数），dim = 张量轴，value = 新值
    python3 select_sim_case.py ... --shrink-spec shrink_spec.json [--kernel-shrink <k>]

收缩原则（Agent 编写 spec 时遵守，脚本机械校验）:
    冻结单个迭代工作量（dtype、head_dim、BLOCK 相关参数、≤128 的维度、attr 路径参数），
    只收缩 program 数与迭代次数（>128 的大维度）；
    复验不通过 = 缩小副本改变语义，禁止采纳。

固化格式：sim_dispatch_matrix.json 的 cases 不含 workload 字段——本脚本在选择阶段
依 task 模块重算各 case 的 workload（summarize_workload）作为中位选择依据。
"""

import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dispatch_probe import (  # noqa: E402
    install_launch_hook,
    load_module,
    move_to_device,
    op_name_from_path,
    probe_one_case,
    resolve_input_groups,
    summarize_workload,
)


# ---------------------------------------------------------------- 选择逻辑


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_hash(kernel_spec: dict) -> str:
    """语义 spec 指纹（case_idx + overrides；注释类字段不参与）。"""
    payload = json.dumps(
        {
            "case_idx": kernel_spec.get("case_idx"),
            "overrides": kernel_spec.get("overrides"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def pick_median_case(triggering: list) -> dict:
    """触发 case 集合中按 total_numel 取中位数（偶数取较小者；平局取 case_idx 小者）。"""
    ranked = sorted(
        triggering, key=lambda c: (c["workload"].get("total_numel") or 0, c["case_idx"])
    )
    return ranked[(len(ranked) - 1) // 2]


def build_selection(matrix: dict, universe, pinned_case=None, paths=None) -> dict:
    """为每个 kernel 选定典型 case，返回选择记录。"""
    cases = {c["case_idx"]: c for c in matrix["cases"]}
    kernels_in_matrix = sorted(
        {k for c in matrix["cases"] for k in c.get("kernels", {})}
    )
    if universe:
        kernel_list = [k for k in universe if k in set(kernels_in_matrix)] + [
            k for k in universe if k not in set(kernels_in_matrix)
        ]
    else:
        kernel_list = kernels_in_matrix
    if paths and paths != ["all"]:
        want = set(paths)
        kernel_list = [k for k in kernel_list if k in want]

    selection = {}
    for k in kernel_list:
        triggering = [
            c
            for c in matrix["cases"]
            if c.get("ok")
            and c.get("kernels", {}).get(k, {}).get("launch_count", 0) > 0
        ]
        if not triggering:
            selection[k] = {
                "strategy": "none",
                "source": None,
                "dispatch_path": [],
                "triggered_cases": [],
                "sim_mode": None,
                "shrunk": None,
                "driver": None,
                "driver_shrunk": None,
                "active_driver": None,
                "status": "untriggered",
            }
            continue
        if pinned_case is not None:
            src = cases.get(pinned_case)
            if src is None:
                raise ValueError(f"--case {pinned_case} 不在探测矩阵中")
            if (
                not src.get("ok")
                or src.get("kernels", {}).get(k, {}).get("launch_count", 0) <= 0
            ):
                raise ValueError(
                    f"--case {pinned_case} 未成功触发目标 kernel {k}，拒绝生成该路径的采集选择"
                )
            strategy = "pinned"
        else:
            src = pick_median_case(triggering)
            strategy = "median"
        selection[k] = {
            "strategy": strategy,
            "source": {"case_idx": src["case_idx"], "workload": src["workload"]},
            "dispatch_path": src["dispatch_path"],
            "triggered_cases": [c["case_idx"] for c in triggering],
            "sim_mode": "real",
            "shrunk": None,
            "driver": None,
            "driver_shrunk": None,
            "active_driver": "real",
            "status": "ready",
        }
    return selection


# ---------------------------------------------------------------- 驱动脚本生成

_DRIVER_TEMPLATE = """#!/usr/bin/env python3
# triton-simulator-optimizer 典型 case 驱动（select_sim_case.py 自动生成，勿手工编辑）
# kernel: {kernel}
# source: case_idx={case_idx}, strategy={strategy}, total_numel={total_numel}
# dispatch_path: {dispatch_path}
{shrunk_note}import importlib.util

import torch

TASK = r"{task}"
IMPL = r"{impl}"
CASE_IDX = {case_idx}
{overrides_block}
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
{construct_block}{override_call}    inputs = [_move(x, dev) for x in inputs]
    model = impl.ModelNew().to(dev)
    with torch.no_grad():
        out = model(*inputs)
    torch.npu.synchronize()
    print("OUTPUT_SHAPE", tuple(out.shape) if hasattr(out, "shape") else "")
    print("DONE")


if __name__ == "__main__":
    main()
"""

_APPLY_OVERRIDES_BLOCK = """
# 策略 B：缩小副本——只收缩 program 数/迭代次数（大维度），单迭代工作量参数冻结
# (input_idx, dim, new_value)；dim=None 表示整体替换该入参（feature_shape 等联动 attr）
OVERRIDES = {overrides}


def _apply_overrides(inputs):
    outs = []
    for i, x in enumerate(inputs):
        reps = [(dim, val) for (ii, dim, val) in OVERRIDES if ii == i]
        attr_rep = next((val for (dim, val) in reps if dim is None), None)
        if attr_rep is not None:
            outs.append(attr_rep)
            continue
        if isinstance(x, torch.Tensor):
            shape = list(x.shape)
            for (dim, val) in reps:
                if dim is not None and dim < len(shape):
                    shape[dim] = val
            if shape != list(x.shape):
                # 数值不影响 kernel dispatch（dispatch 由 shape/attr 决定）。
                # 浮点张量:随机重建即可;非浮点（bool/int 掩码类）:缩维时截取原值——
                # normal_ 对 Bool 未实现,且随机值会改变 bits 驱动的指令混合（语义漂移）
                if x.is_floating_point():
                    x = torch.empty(shape, dtype=x.dtype).normal_(0, 0.1)
                elif all(val <= x.shape[dim] for (dim, val) in reps if dim is not None):
                    idx = [slice(None)] * len(shape)
                    for (dim, val) in reps:
                        if dim is not None:
                            idx[dim] = slice(0, val)
                    x = x[tuple(idx)].contiguous()
                else:
                    x = torch.empty(shape, dtype=x.dtype)
        outs.append(x)
    return outs

"""

_REAL_APPLY_BLOCK = "\n"

_REAL_CONSTRUCT_BLOCK_ACCEL = """    if hasattr(task, "get_input_case"):
        inputs = task.get_input_case(CASE_IDX)   # 单 case 构建(driver-acceleration.md 方法一; 须过对拍闸门)
    elif hasattr(task, "get_input_groups"):
        inputs = task.get_input_groups()[CASE_IDX - 1]
    else:
        inputs = task.get_inputs()
"""

_REAL_CONSTRUCT_BLOCK_LEGACY = """    if hasattr(task, "get_input_groups"):
        inputs = task.get_input_groups()[CASE_IDX - 1]
    else:
        inputs = task.get_inputs()
"""

_REAL_CONSTRUCT_BLOCK = _REAL_CONSTRUCT_BLOCK_ACCEL  # 缺省加速; 闸门 FAIL 时 _render_driver(accel=False) 回退 LEGACY

_CPU_CONSTRUCT_BLOCK = """    # 采集态构建优化（--cpu-construct）: 构建期 randn 改在 CPU 完成，仅选中 case 搬运到 NPU。
    # 语义依据: 数值不影响 dispatch（dispatch 由 shape/attr 决定），CPU 随机流重建是安全的
    # （与策略 B 的 normal_ 重建同一契约）；采集态下每个 kernel launch 都带逐指令统计开销，
    # 多 case 任务构建期的大量 randn 发射会吃满采集窗口，此举消除该固定大头。
    _real_randn = torch.randn
    def _cpu_randn(*a, **kw):
        kw["device"] = "cpu"
        return _real_randn(*a, **kw)
    torch.randn = _cpu_randn
    if hasattr(task, "get_input_case"):
        inputs = task.get_input_case(CASE_IDX)   # 单 case 构建(get_input_case 天然 CPU 构建)
    elif hasattr(task, "get_input_groups"):
        inputs = task.get_input_groups()[CASE_IDX - 1]
    else:
        inputs = task.get_inputs()
    torch.randn = _real_randn
"""

_CPU_CONSTRUCT_BLOCK_LEGACY = """    _real_randn = torch.randn
    def _cpu_randn(*a, **kw):
        kw["device"] = "cpu"
        return _real_randn(*a, **kw)
    torch.randn = _cpu_randn
    if hasattr(task, "get_input_groups"):
        inputs = task.get_input_groups()[CASE_IDX - 1]
    else:
        inputs = task.get_inputs()
    torch.randn = _real_randn
"""


def _render_driver(
    kernel,
    src_case_idx,
    strategy,
    workload,
    dispatch_path,
    task,
    impl,
    shrunk=None,
    cpu_construct=False,
    accel=False,
) -> str:
    overrides = []
    apply_block = _REAL_APPLY_BLOCK
    override_call = ""
    shrunk_note = ""
    if accel:
        # accel: get_input_case 构建天然在 CPU, 无需 randn 重定向
        construct_block = _REAL_CONSTRUCT_BLOCK_ACCEL
    else:
        construct_block = (
            _CPU_CONSTRUCT_BLOCK_LEGACY
            if cpu_construct
            else _REAL_CONSTRUCT_BLOCK_LEGACY
        )
    if cpu_construct:
        shrunk_note += "# CONSTRUCT: cpu（构建期 randn 在 CPU 完成，仅选中 case 上 NPU；数值重建安全）\n"
    if shrunk is not None:
        overrides = shrunk
        apply_block = _APPLY_OVERRIDES_BLOCK.format(overrides=overrides)
        override_call = "    inputs = _apply_overrides(inputs)\n"
        shrunk_note += "# MODE: shrunk（策略 B 缩小副本，须复验通过后使用）\n"
    return _DRIVER_TEMPLATE.format(
        kernel=kernel,
        case_idx=src_case_idx,
        strategy=strategy,
        total_numel=workload.get("total_numel"),
        dispatch_path=dispatch_path,
        shrunk_note=shrunk_note,
        task=task,
        impl=impl,
        overrides_block=apply_block,
        override_call=override_call,
        construct_block=construct_block,
    )


# ---------------------------------------------------------------- 策略 B：收缩 + 复验


def build_shrunk_inputs(task_module, case_idx: int, overrides: list) -> list:
    """按 overrides 克隆源 case 入参。

    overrides 兼容两种形态：
      - tensor 维收缩: {"input": i, "dim": d, "value": v} 或 (i, d, v) tuple
      - attr 整体替换: {"input": i, "value": v}（无 dim 键；用于 feature_shape 等
        与 N 联动的标量/列表参数，dim=None）
    """

    def _ov(ov, key, pos):
        return ov[key] if isinstance(ov, dict) else ov[pos]

    def _has_dim(ov):
        return (
            (ov.get("dim") is not None) if isinstance(ov, dict) else (ov[1] is not None)
        )

    groups = resolve_input_groups(task_module)
    inputs = list(groups[case_idx - 1])
    outs = []
    for i, x in enumerate(inputs):
        attr_rep = next(
            (ov for ov in overrides if _ov(ov, "input", 0) == i and not _has_dim(ov)),
            None,
        )
        if attr_rep is not None:
            outs.append(_ov(attr_rep, "value", 2))
            continue
        if isinstance(x, torch.Tensor):
            shape = list(x.shape)
            for ov in overrides:
                if (
                    _has_dim(ov)
                    and _ov(ov, "input", 0) == i
                    and _ov(ov, "dim", 1) < len(shape)
                ):
                    shape[_ov(ov, "dim", 1)] = _ov(ov, "value", 2)
            if shape != list(x.shape):
                # 浮点:随机重建;非浮点(bool/int 掩码):缩维截取原值——normal_ 对 Bool
                # 未实现,且随机值会改变 bits 驱动的指令混合(语义漂移)
                if x.is_floating_point():
                    x = torch.empty(shape, dtype=x.dtype).normal_(0, 0.1)
                elif all(
                    _ov(ov, "value", 2) <= x.shape[_ov(ov, "dim", 1)]
                    for ov in overrides
                    if _has_dim(ov)
                    and _ov(ov, "input", 0) == i
                    and _ov(ov, "dim", 1) < len(x.shape)
                ):
                    idx = [slice(None)] * len(shape)
                    for ov in overrides:
                        if (
                            _has_dim(ov)
                            and _ov(ov, "input", 0) == i
                            and _ov(ov, "dim", 1) < len(shape)
                        ):
                            idx[_ov(ov, "dim", 1)] = slice(0, _ov(ov, "value", 2))
                    x = x[tuple(idx)].contiguous()
                else:
                    x = torch.empty(shape, dtype=x.dtype)
        outs.append(x)
    return outs


def verify_shrunk(
    task_path, impl_path, case_idx, overrides, source_kernels, device
) -> dict:
    """复验缩小几何：kernel 集合与各 kernel launch_count 必须与源 case 完全一致。"""
    if device.type.startswith("npu"):
        import torch_npu  # noqa: F401

    task_module = load_module(task_path, "shrink_verify_task")
    impl_module = load_module(impl_path, "shrink_verify_impl")
    shrunk_inputs = build_shrunk_inputs(task_module, case_idx, overrides)

    restore = install_launch_hook()
    try:
        shrunk_kernels = probe_one_case(impl_module, shrunk_inputs, device)
    finally:
        restore()

    src_set = {k: v["launch_count"] for k, v in source_kernels.items()}
    shr_set = {k: v["launch_count"] for k, v in shrunk_kernels.items()}
    verified = src_set == shr_set
    detail = {"source": src_set, "shrunk": shr_set}
    if not verified:
        missing = sorted(set(src_set) - set(shr_set))
        extra = sorted(set(shr_set) - set(src_set))
        changed = sorted(
            k for k in set(src_set) & set(shr_set) if src_set[k] != shr_set[k]
        )
        reason_parts = []
        if missing:
            reason_parts.append(f"kernel 缺失: {missing}")
        if extra:
            reason_parts.append(f"kernel 新增(路径改变): {extra}")
        if changed:
            reason_parts.append(
                f"launch_count 变化: {[(k, src_set[k], shr_set[k]) for k in changed]}"
            )
        detail["reject_reason"] = "；".join(reason_parts) or "kernel 集合/计数不一致"
    return {"verified": verified, "shrunk_kernels": shrunk_kernels, **detail}


# ---------------------------------------------------------------- 主流程


def main() -> int:
    p = argparse.ArgumentParser(description="典型 case 选择（中位数）+ 策略 B 收缩复验")
    p.add_argument(
        "--matrix",
        required=True,
        help="dispatch_probe.py 产出的 sim_dispatch_matrix.json",
    )
    p.add_argument("--impl", required=True, help="被测实现文件 (.py)")
    p.add_argument("--task", required=True, help="任务文件 (.py)")
    p.add_argument(
        "--output-dir", required=True, help="驱动脚本与 sim_selection.json 的落盘目录"
    )
    p.add_argument(
        "--paths",
        default="all",
        help="all（首轮完整交付默认）或逗号分隔名单（仅补建既有全量状态表的驱动）",
    )
    p.add_argument(
        "--case",
        type=int,
        default=None,
        help="钉死 case 序号（1-based）；该 case 必须成功触发目标 kernel，否则拒绝",
    )
    p.add_argument(
        "--kernels",
        default=None,
        help="kernel 全集（逗号分隔，来自 dispatch_kernel_enumerate.py；缺省取矩阵并集）",
    )
    p.add_argument(
        "--shrink-spec", default=None, help="策略 B 收缩规格 JSON（结构见脚本头注释）"
    )
    p.add_argument(
        "--kernel-shrink",
        default=None,
        help="只对指定 kernel 应用收缩（缺省处理 spec 中全部）",
    )
    p.add_argument("--device", default="npu", help="复验设备（默认 npu）")
    p.add_argument(
        "--cpu-construct",
        action="store_true",
        help="驱动脚本构建期 randn 改在 CPU 完成（仅选中 case 搬运 NPU）。采集态下每个 "
        "kernel launch 都带逐指令统计开销，多 case 任务的构建期 randn 发射会吃满采集窗口；"
        "数值可安全重建（dispatch 由 shape/attr 决定，与策略 B 重建同一契约）",
    )
    args = p.parse_args()

    with open(args.matrix, encoding="utf-8") as f:
        matrix = json.load(f)

    # 矩阵 cases 固化不含 workload 字段——选择所需工作量依据由 task 模块重算
    # （与探测同约定：get_input_groups() 顺序 + 1-based case 序号；仅读 shape/dtype，与 seed 无关）
    task_module = load_module(args.task, "sim_select_task")
    groups = resolve_input_groups(task_module)
    for c in matrix["cases"]:
        if 1 <= c["case_idx"] <= len(groups):
            c["workload"] = summarize_workload(groups[c["case_idx"] - 1])

    universe = (
        [k.strip() for k in args.kernels.split(",") if k.strip()]
        if args.kernels
        else None
    )
    paths = (
        [k.strip() for k in args.paths.split(",") if k.strip()]
        if args.paths
        else ["all"]
    )

    selection_path = os.path.join(args.output_dir, "sim_selection.json")
    if args.case is not None:
        # pinned 参数每次都必须重新验证，不能因旧 selection 存在而绕过触发门禁。
        selection = build_selection(
            matrix, universe, pinned_case=args.case, paths=paths
        )
    elif os.path.exists(selection_path):
        with open(selection_path, encoding="utf-8") as f:
            selection = json.load(f)["kernels"]
    else:
        selection = build_selection(
            matrix, universe, pinned_case=args.case, paths=paths
        )

    os.makedirs(args.output_dir, exist_ok=True)

    # 输入加速接口闸门(driver-acceleration.md 方法一, 强制): get_input_case 与
    # 全量构建取[idx-1]逐张量逐字节对拍, PASS 才允许驱动走单 case 构建;
    # FAIL/异常/接口缺失 → 回退 LEGACY 全量构建并如实记录。
    import time as _time

    task_module = load_module(os.path.abspath(args.task), "select_sim_case_gate_task")
    for k, rec in selection.items():
        if rec["status"] != "ready":
            continue
        idx = rec["source"]["case_idx"]
        g = {"verdict": "not_applicable", "case_idx": idx}
        if hasattr(task_module, "get_input_case"):
            try:
                _t0 = _time.time()
                fast = task_module.get_input_case(idx)
                legacy = resolve_input_groups(task_module)[idx - 1]
                ok = len(legacy) == len(fast)
                fields = []
                for i, (a, b) in enumerate(zip(legacy, fast)):
                    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
                        eq = (
                            isinstance(a, torch.Tensor)
                            and isinstance(b, torch.Tensor)
                            and a.dtype == b.dtype
                            and a.shape == b.shape
                            and torch.equal(a.cpu(), b.cpu())
                        )
                    else:
                        eq = a == b
                    ok = ok and bool(eq)
                    fields.append("[%d]%s" % (i, "P" if eq else "F"))
                g = {
                    "verdict": "PASS" if ok else "FAIL",
                    "case_idx": idx,
                    "fields": fields,
                    "seconds": round(_time.time() - _t0, 2),
                }
            except Exception as e:
                g = {
                    "verdict": "error",
                    "case_idx": idx,
                    "reason": "%s: %s" % (type(e).__name__, e),
                }
        rec["input_case_gate"] = g
        print(
            "[gate] %s: get_input_case 对拍 %s %s%s%s"
            % (
                k,
                g["verdict"],
                " ".join(g.get("fields", [])),
                (" (%.2fs)" % g["seconds"]) if "seconds" in g else "",
                (" reason=" + g["reason"]) if "reason" in g else "",
            )
        )

    # 生成真实 case 驱动（策略 A）
    for k, rec in selection.items():
        if rec["status"] != "ready":
            continue
        driver = os.path.join(args.output_dir, f"sim_case__{k}.py")
        with open(driver, "w", encoding="utf-8") as f:
            f.write(
                _render_driver(
                    k,
                    rec["source"]["case_idx"],
                    rec["strategy"],
                    rec["source"]["workload"],
                    rec["dispatch_path"],
                    os.path.abspath(args.task),
                    os.path.abspath(args.impl),
                    cpu_construct=args.cpu_construct,
                    accel=rec.get("input_case_gate", {}).get("verdict") == "PASS",
                )
            )
        rec["driver"] = os.path.basename(driver)

    # 策略 B：收缩 + 复验
    # spec 复用约定：--shrink-spec 缺省时自动复用 output-dir 下已有 shrink_spec.json——
    # 复用 → 缩小规模一致，数据可跨轮对比；新建/变更 spec → 该轮数据与历史轮不具备对比性
    # （build_sim_index 按 spec_hash 标注 comparability）
    shrink_spec_path = args.shrink_spec
    spec_source = "explicit"
    if shrink_spec_path is None:
        default_spec = os.path.join(args.output_dir, "shrink_spec.json")
        if os.path.exists(default_spec):
            shrink_spec_path = default_spec
            spec_source = "reused"
            print(
                f"[i] 未指定 --shrink-spec，复用已有收缩规格 {default_spec}（规模一致，可跨轮对比）"
            )
    if shrink_spec_path:
        with open(shrink_spec_path, encoding="utf-8") as f:
            spec = json.load(f)
        if spec_source == "explicit":
            print(
                f"[i] 使用新收缩规格 {shrink_spec_path}——"
                f"若与历史轮 spec 不同，该轮数据与历史轮不具备对比性",
                file=sys.stderr,
            )
        device = torch.device(args.device)
        cases_by_idx = {c["case_idx"]: c for c in matrix["cases"]}
        targets = [args.kernel_shrink] if args.kernel_shrink else list(spec.keys())
        for k in targets:
            if k not in selection or selection[k]["status"] != "ready":
                print(
                    f"[WARN] kernel {k} 不在 ready 选择集中，跳过收缩", file=sys.stderr
                )
                continue
            rec = selection[k]
            item = spec.get(k)
            if item is None:
                print(f"[WARN] shrink_spec 中没有 {k}，跳过", file=sys.stderr)
                continue
            case_idx = item.get("case_idx", rec["source"]["case_idx"])
            overrides = []
            for override in item["overrides"]:
                dim = None if override.get("dim") is None else int(override["dim"])
                overrides.append((int(override["input"]), dim, override["value"]))
            src_case = cases_by_idx[case_idx]
            try:
                verdict = verify_shrunk(
                    args.task,
                    args.impl,
                    case_idx,
                    overrides,
                    src_case["kernels"],
                    device,
                )
            except (
                Exception
            ) as e:  # 编译失败/NPU 异常等 → 记 rejection，不中断其余 kernel
                verdict = {
                    "verified": False,
                    "reject_reason": f"{type(e).__name__}: {e}",
                }
            shrunk_driver = os.path.join(args.output_dir, f"sim_case_shrunk__{k}.py")
            with open(shrunk_driver, "w", encoding="utf-8") as f:
                f.write(
                    _render_driver(
                        k,
                        case_idx,
                        f"{rec['strategy']}+shrunk",
                        src_case["workload"],
                        rec["dispatch_path"],
                        os.path.abspath(args.task),
                        os.path.abspath(args.impl),
                        shrunk=overrides,
                        cpu_construct=args.cpu_construct,
                        accel=rec.get("input_case_gate", {}).get("verdict") == "PASS",
                    )
                )
            try:
                shrunk_workload = summarize_workload(
                    build_shrunk_inputs(task_module, case_idx, overrides)
                )
            except Exception as e:
                shrunk_workload = {"error": f"{type(e).__name__}: {e}"}
            rec["shrunk"] = {
                "case_idx": case_idx,
                "spec": item,
                "spec_source": spec_source,
                "spec_hash": spec_hash(item),
                "verified": verdict["verified"],
                "kernel_comparison": {
                    kk: verdict[kk] for kk in ("source", "shrunk") if kk in verdict
                },
                "reject_reason": verdict.get("reject_reason"),
                "workload": shrunk_workload,
                "driver": os.path.basename(shrunk_driver),
            }
            rec["driver_shrunk"] = os.path.basename(shrunk_driver)
            if verdict["verified"]:
                rec["active_driver"] = "shrunk"
                print(f"[✓] {k}: 收缩复验通过，采纳缩小副本")
            else:
                rec["active_driver"] = "real"  # 复验不通过 → 回退真实 case，如实记录
                print(
                    f"[✗] {k}: 收缩复验失败（{verdict.get('reject_reason')}），回退真实 case",
                    file=sys.stderr,
                )

    with open(selection_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "op": op_name_from_path(args.task),
                "matrix": os.path.abspath(args.matrix),
                "impl": os.path.abspath(args.impl),
                "task": os.path.abspath(args.task),
                "impl_sha256": sha256_file(os.path.abspath(args.impl)),
                "task_sha256": sha256_file(os.path.abspath(args.task)),
                "task_json_sha256": (matrix.get("probe_env") or {}).get(
                    "task_json_sha256"
                ),
                "kernels": selection,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")

    ready = sum(1 for r in selection.values() if r["status"] == "ready")
    print(
        f"\n[完成] kernels={len(selection)}（ready={ready}, untriggered={len(selection) - ready}），"
        f"选择记录已写入 {selection_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
