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
"""真实 case 执行路径探测：记录每个测试 case 的 forward() 实际发射了哪些 @triton.jit kernel。

供 triton-simulator-optimizer「采集流程」步骤 2 使用：在真实 NPU 上逐 case 跑一次被测实现，
用 JITFunction.run 钩子记录每次 kernel 发射（函数名 / grid / 入参 shape 摘要），
产出 case × kernel 的 dispatch 矩阵（sim_dispatch_matrix.json），作为
「典型 case 选择」与「策略 B 收缩复验」的数据依据。

固化格式：矩阵 cases 仅含 case_idx / kernels / dispatch_path / ok / error，
**不含 workload 字段**——典型 case 选择所需的工作量依据由 select_sim_case.py
在选择时依 task 模块重算（本模块的 summarize_workload 即其共享实现）。

用法:
    python3 dispatch_probe.py --impl <generated.py> --task <op.py> \
        --output sim_dispatch_matrix.json [--case 1,2,3] [--device npu]

跨轮矩阵复用（roundsN 轮次约定）:
    第 1 轮（rounds1）必须真实全量探测，矩阵内嵌 impl/task/多 case 同名 JSON、器件和
    CANN 指纹。第 N 轮（N>1）传 --reuse-from <rounds1>/sim_dispatch_matrix.json：
    仅指纹一致且旧矩阵完整、逐 case 成功才复用（拷贝并留痕 probe_reuse 块）；JSON 缺失/变化、
    指纹未知/不一致、部分或失败矩阵均自动回落全新全量探测。

约定（与 triton-op-verifier 保持一致）:
    - 多 case 任务: task 模块提供 get_input_groups()（同名 .json 须与其同目录），case 序号
      = JSONL 行号（1-based）；单 case 任务回落 get_inputs()。
    - 加载前 torch.manual_seed(0) + torch.npu.manual_seed(0)，保证张量与 verify/benchmark 一致。
    - impl 侧实例化 ModelNew，输入递归搬运到 NPU，标量/None 原样传递。
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cann_env import cann_version_tag  # noqa: E402

import torch  # noqa: E402

# 每 kernel 记录的 grid / arg_shapes 样本上限（防止 dispatch_matrix.json 膨胀）
_MAX_SAMPLES_PER_KERNEL = 4

_RECORDER = None  # 当前 case 的发射记录器（list），None 表示钩子静默


# ---------------------------------------------------------------- 工具函数


def load_module(path: str, name: str):
    """按路径加载 python 模块（多 case 任务要求 .json 与其同目录，路径即上下文）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def move_to_device(x, device):
    """递归搬运输入到目标设备；标量/None/dict 原样返回（对齐 _common_utils.move_to_device）。"""
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, list):
        return [move_to_device(i, device) for i in x]
    if isinstance(x, tuple):
        return tuple(move_to_device(i, device) for i in x)
    return x


def describe_input(x) -> dict:
    """输入描述（对齐 triton-op-verifier _common_utils.describe_input 的输出形态）。"""
    if isinstance(x, torch.Tensor):
        return {"type": "tensor", "shape": list(x.shape), "dtype": str(x.dtype)}
    return {"type": "scalar", "value": repr(x)}


def resolve_input_groups(task_module) -> list:
    """解析 case 输入组：优先 get_input_groups()，回落 get_inputs()（对齐 verify.py 约定）。"""
    if hasattr(task_module, "get_input_groups"):
        groups = task_module.get_input_groups()
        return list(groups)
    if hasattr(task_module, "get_inputs"):
        return [task_module.get_inputs()]
    raise AttributeError("任务模块必须提供 get_inputs() 或 get_input_groups() 方法")


def summarize_workload(inputs: list) -> dict:
    """从一组输入提取 workload 描述：input_desc / batch_size / seq_len / dtype / total_numel。

    共享实现：dispatch_probe 自身不再落盘 workload（矩阵 cases 固化不含该字段），
    select_sim_case.py 选择阶段 import 本函数依 task 模块重算。
    """
    tensors = [x for x in inputs if isinstance(x, torch.Tensor)]
    batch_size = seq_len = None
    for t in tensors:
        if t.dim() >= 2:
            batch_size, seq_len = int(t.shape[0]), int(t.shape[1])
            break
    return {
        "input_desc": [describe_input(x) for x in inputs],
        "batch_size": batch_size,
        "seq_len": seq_len,
        "dtype": str(tensors[0].dtype).replace("torch.", "") if tensors else None,
        "total_numel": int(sum(t.numel() for t in tensors)),
    }


# ---------------------------------------------------------------- 发射钩子


def install_launch_hook():
    """monkeypatch JITFunction.run，记录每次非 warmup 的 kernel 发射。返回还原函数。

    - `fn[grid](...)` 的唯一入口是 KernelInterface.__getitem__ → JITFunction.run，
      autotune 亦汇入 run；triton-ascend 未覆写 run，钩子可覆盖全部标准发射。
    - 幂等：重复安装返回上一个还原函数（不叠加补丁）。
    """
    import triton.runtime.jit as triton_jit

    orig_run = triton_jit.JITFunction.run

    def _patched_run(self, *args, grid, warmup=False, **kwargs):
        if not warmup and _RECORDER is not None:
            _record_launch(_RECORDER, self.fn.__name__, grid, args)
        return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)

    triton_jit.JITFunction.run = _patched_run

    def restore():
        triton_jit.JITFunction.run = orig_run

    return restore


def _record_launch(records: list, fn_name: str, grid, args):
    grids = records.setdefault("__grids__", {}).setdefault(fn_name, [])
    if len(grids) < _MAX_SAMPLES_PER_KERNEL:
        grids.append(list(grid) if not callable(grid) else "<callable>")
    shapes = records.setdefault("__arg_shapes__", {}).setdefault(fn_name, [])
    if len(shapes) < _MAX_SAMPLES_PER_KERNEL:
        shapes.append([list(a.shape) for a in args if isinstance(a, torch.Tensor)])
    counts = records.setdefault("__counts__", {})
    counts[fn_name] = counts.get(fn_name, 0) + 1


def probe_one_case(impl_module, inputs: list, device) -> dict:
    """对单个 case 跑一次 forward，返回 {kernel: {launch_count, grids, arg_shapes}}。"""
    global _RECORDER
    model = impl_module.ModelNew().to(device)
    moved = [move_to_device(x, device) for x in inputs]
    records = {}
    _RECORDER = records
    try:
        with torch.no_grad():
            model(*moved)
        torch.npu.synchronize()
    finally:
        _RECORDER = None
    counts = records.get("__counts__", {})
    grids = records.get("__grids__", {})
    shapes = records.get("__arg_shapes__", {})
    kernels = {}
    for name, c in counts.items():
        kernels[name] = {
            "launch_count": c,
            "grids": grids.get(name, []),
            "arg_shapes": shapes.get(name, []),
        }
    return kernels


# ---------------------------------------------------------------- 探测环境指纹与跨轮复用

_ENV_CMP_KEYS = (
    "impl_sha256",
    "task_sha256",
    "task_json_sha256",
    "device_name",
    "cann_version",
)


def _sha256_file(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_cann_version() -> str:
    """CANN 版本指纹：与 collect.sh / build_sim_index.py 同一实现（见 cann_env）。"""
    return cann_version_tag()


def _task_json_fingerprint(task_path: str) -> str | None:
    """同名 JSON 是多 case 输入的一部分；多 case 缺文件时指纹未知，禁止复用。

    纯 get_inputs() 单 case 任务没有 JSON 依赖，用明确的 not-applicable 哨兵，
    避免把合法单 case 与“多 case 但 JSON 丢失”混为一谈。旧矩阵没有该键时，
    try_reuse_matrix 的 unknown 检查会保守拒绝复用。
    """
    import ast
    import os

    json_path = os.path.splitext(os.path.abspath(task_path))[0] + ".json"
    if os.path.isfile(json_path):
        return _sha256_file(json_path)
    try:
        with open(task_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=task_path)
        has_groups = any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == "get_input_groups"
            for n in ast.walk(tree)
        )
    except (OSError, SyntaxError):
        return None
    return None if has_groups else "not-applicable"


def detect_probe_env(impl_path: str, task_path: str) -> dict:
    """探测环境指纹：impl/task/同名 JSON + 器件 + CANN 工具链。

    指纹一致 ⇔ dispatch 矩阵可跨轮复用（dispatch 由 shape/attr/代码路径决定,与数值无关）。
    probed_at 仅记录探测时间,不参与一致性比较。
    """
    import time

    device_name = "unknown"
    try:
        import torch_npu  # noqa: F401

        try:
            device_name = torch.npu.get_device_name(0)
        except Exception:
            device_name = str(torch.npu.get_device_properties(0))
    except Exception:
        pass
    return {
        "impl_sha256": _sha256_file(impl_path),
        "task_sha256": _sha256_file(task_path),
        "task_json_sha256": _task_json_fingerprint(task_path),
        "device_name": device_name,
        "cann_version": _detect_cann_version(),
        "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def matrix_reuse_errors(matrix: dict) -> list[str]:
    """只有全量且逐 case 成功的真实探测矩阵才可跨轮复用。"""
    if not isinstance(matrix, dict):
        return ["矩阵顶层不是对象"]
    total = matrix.get("total_cases")
    probed = matrix.get("probed_cases")
    cases = matrix.get("cases")
    errors = []
    if not isinstance(total, int) or isinstance(total, bool) or total < 1:
        errors.append("total_cases 缺失或不是正整数")
    if not isinstance(cases, list):
        errors.append("cases 缺失或不是数组")
        return errors
    if isinstance(total, int) and not isinstance(total, bool) and len(cases) != total:
        errors.append(f"case 数不完整: cases={len(cases)} total_cases={total}")
    if probed != len(cases) or (isinstance(total, int) and probed != total):
        errors.append(f"probed_cases 不完整: {probed!r}")
    indices = [c.get("case_idx") for c in cases if isinstance(c, dict)]
    valid_indices = len(indices) == len(cases) and all(
        isinstance(i, int) and not isinstance(i, bool) for i in indices
    )
    if not valid_indices or sorted(indices) != list(range(1, len(cases) + 1)):
        errors.append("case_idx 不是连续的 1..total_cases")
    failed = [
        c.get("case_idx")
        for c in cases
        if not isinstance(c, dict) or c.get("ok") is not True
    ]
    if failed:
        errors.append(f"存在失败/未成功探测 case: {failed}")
    return errors


def try_reuse_matrix(
    prev_path: str, output: str, impl_path: str, task_path: str
) -> bool:
    """--reuse-from：上一轮矩阵存在且探测指纹一致 → 直接复用（拷贝到 output 并留痕
    probe_reuse 块），跳过真实探测并打印日志；指纹缺失/不一致（版本或器件/环境变化）→
    返回 False，由调用方回落全新探测。指纹未知（旧格式矩阵/器件未识别）一律不复用。
    """
    import os
    import shutil
    import time

    if not os.path.isfile(prev_path):
        print(f"[reuse] 指定矩阵不存在: {prev_path} → 执行全新探测")
        return False
    try:
        with open(prev_path, encoding="utf-8") as f:
            prev = json.load(f)
    except Exception as e:
        print(f"[reuse] 指定矩阵不可解析（{type(e).__name__}: {e}）→ 执行全新探测")
        return False
    completeness_errors = matrix_reuse_errors(prev)
    if completeness_errors:
        print("[reuse] 旧矩阵不完整或存在失败 case，不可复用 → 执行全新探测")
        for error in completeness_errors:
            print(f"  - {error}")
        return False
    prev_env = prev.get("probe_env") or {}
    cur = detect_probe_env(impl_path, task_path)
    unknown = [
        k
        for k in _ENV_CMP_KEYS
        if not prev_env.get(k) or prev_env.get(k) == "unknown" or cur[k] == "unknown"
    ]
    diffs = [
        f"{k}: prev={prev_env.get(k)} cur={cur[k]}"
        for k in _ENV_CMP_KEYS
        if k not in unknown and prev_env.get(k) != cur[k]
    ]
    if unknown or diffs:
        print("[reuse] 指纹不一致，不可复用 → 执行全新探测")
        if unknown:
            print(
                f"  - 指纹缺失或未知: {','.join(unknown)}（旧格式矩阵或器件未识别，保守不复用）"
            )
        for d in diffs:
            print(f"  - {d}")
        return False
    reused = dict(prev)
    reused["probe_reuse"] = {
        "reused_from": os.path.abspath(prev_path),
        "reused_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "matched_env": {k: cur[k] for k in _ENV_CMP_KEYS},
        "original_probed_at": prev_env.get("probed_at"),
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(reused, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"[reuse] 探测指纹一致（impl/task/同名JSON sha256、器件、CANN 均匹配），复用矩阵: {prev_path}"
    )
    print(
        f"[reuse] 原始探测时间 probed_at={prev_env.get('probed_at')}；本轮跳过真实探测（步骤 2 省时）"
    )
    print(f"[reuse] 已写入 {output}（内嵌 probe_reuse 溯源块）")
    return True


# ---------------------------------------------------------------- 主流程


def probe_all(
    task_path: str,
    impl_path: str,
    output: str,
    only_cases=None,
    device_str: str = "npu",
) -> dict:
    device = torch.device(device_str)
    if device_str.startswith("npu"):
        import torch_npu  # noqa: F401  确保后端注册

    op_name = op_name_from_path(task_path)
    task_module = load_module(task_path, f"{op_name}_task_probe")
    impl_module = load_module(impl_path, f"{op_name}_impl_probe")

    # 与 verify.py 一致：构建 case 前固定随机种子，保证张量可复现
    torch.manual_seed(0)
    if (
        device_str.startswith("npu")
        and hasattr(torch, "npu")
        and hasattr(torch.npu, "manual_seed")
    ):
        torch.npu.manual_seed(0)
    groups = resolve_input_groups(task_module)

    restore = install_launch_hook()
    cases = []
    try:
        total = len(groups)
        for idx, inputs in enumerate(groups, start=1):
            if only_cases and idx not in only_cases:
                continue
            entry = {
                "case_idx": idx,
                # 固化格式：cases 不落盘 workload（选择时由 select_sim_case.py 依 task 重算）
                "kernels": {},
                "dispatch_path": [],
                "ok": False,
                "error": None,
            }
            try:
                kernels = probe_one_case(impl_module, inputs, device)
                entry["kernels"] = kernels
                entry["dispatch_path"] = sorted(kernels.keys())
                entry["ok"] = bool(kernels)
                if not kernels:
                    entry["error"] = (
                        "forward 成功但未捕获到任何 kernel 发射（LibEntry/缓存发射可能绕过钩子），请人工核查"
                    )
            except Exception as e:  # 单 case 失败不中断整体探测
                entry["error"] = f"{type(e).__name__}: {e}"
            cases.append(entry)
            status = (
                "✓"
                if entry["ok"]
                else ("未触发?" if entry["error"] is None else "error")
            )
            print(f"  case {idx}/{total}: {status} kernels={entry['dispatch_path']}")
    finally:
        restore()

    result = {
        "op": op_name,
        "impl": impl_path,
        "task": task_path,
        "total_cases": len(groups),
        "probed_cases": len(cases),
        "probe_env": detect_probe_env(impl_path, task_path),
        "cases": cases,
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    ok_n = sum(1 for c in cases if c["ok"])
    print(f"\n[完成] 探测 {len(cases)}/{total} case，成功 {ok_n}，矩阵已写入 {output}")
    return result


def op_name_from_path(path: str) -> str:
    import os

    return os.path.splitext(os.path.basename(path))[0]


def parse_case_list(s: str):
    return {int(x) for x in s.split(",") if x.strip()}


def main() -> int:
    p = argparse.ArgumentParser(
        description="真实 case 执行路径探测（case × kernel dispatch 矩阵）"
    )
    p.add_argument("--impl", required=True, help="被测实现文件 (.py, 含 ModelNew)")
    p.add_argument(
        "--task",
        required=True,
        help="任务文件 (.py, 含 get_inputs/get_input_groups，多 case 时同名 .json 同目录)",
    )
    p.add_argument(
        "--output",
        required=True,
        help="dispatch 矩阵输出路径 (sim_dispatch_matrix.json)",
    )
    p.add_argument(
        "--case",
        default=None,
        help="只探测指定 case（逗号分隔 1-based 序号），缺省全量",
    )
    p.add_argument("--device", default="npu", help="探测设备（默认 npu）")
    p.add_argument(
        "--reuse-from",
        default=None,
        help="上一轮矩阵路径（如 ../rounds1/sim_dispatch_matrix.json）：探测指纹一致时"
        "直接复用并留痕,跳过真实探测；指纹缺失/不一致自动回落全新探测（rounds1 不传）",
    )
    args = p.parse_args()

    if args.reuse_from and try_reuse_matrix(
        args.reuse_from, args.output, args.impl, args.task
    ):
        return 0
    only = parse_case_list(args.case) if args.case else None
    result = probe_all(
        args.task, args.impl, args.output, only_cases=only, device_str=args.device
    )
    # 全部 case 都失败视为探测失败（B 类：环境/基础设施问题）
    if result["probed_cases"] and all(not c["ok"] for c in result["cases"]):
        print(
            "[ERROR] 所有 case 探测失败（首个错误见矩阵 cases[0].error）",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
