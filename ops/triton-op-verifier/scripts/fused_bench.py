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

"""融合/分布式算子的多进程性能运行器（取代旧版单进程性能脚本）。

计时协议按既有生态基线 ``PerformanceRunner``：warmup 后固定 iterations，逐次
``all_reduce`` 取该轮最慢 rank，统计 min/mean/median/p95；加速比
``speedup = baseline median / candidate median``，几何平均汇总。

    torchrun --nproc_per_node=$W scripts/fused_bench.py \
        --op_name 0_MegaMoEBackward --verify_dir <work_dir> \
        --output <perf_result.json>

W=1 时可直接 ``python`` 启动；前向默认 ``npu_event``、反向默认 ``host_wall``，
均可用 ``--clock`` 覆盖。``--check-launch-count`` 另起一次 profiler，不参与计时。
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass

import dist_contract
import fused_common
from benchmark import _geomean_speedup, classify_speedup
from check_launch_path import PERF_TOLERANCE

HARNESS_NAME = "fused"
FLOOR_BASE = 1.0
KERNEL_NAMES_ATTR = "DIST_KERNEL_NAMES"
CLOCK_CHOICES = ("npu_event", "host_wall")
REDUCTION_TO_TORCH = {
    "rank_max": "MAX",
    "rank_min": "MIN",
    # PyTorch 的 ReduceOp 没有 MEAN，均值用 AVG（各 rank 等权）
    "rank_mean": "AVG",
}


@dataclass(frozen=True)
class TimingSpec:
    """一次计时运行的协议参数；与既有基线 ``TimingSpec`` 同构。"""

    warmup: int = 5
    iterations: int = 50
    clock: str = "host_wall"
    reduction: str = "rank_max"

    def __post_init__(self):
        if self.warmup < 0:
            raise ValueError("warmup 必须为非负数")
        if self.iterations <= 0:
            raise ValueError("iterations 必须为正整数")
        if self.clock not in CLOCK_CHOICES:
            raise ValueError(f"clock 必须是 {CLOCK_CHOICES} 之一")
        if self.reduction not in REDUCTION_TO_TORCH:
            raise ValueError(f"reduction 必须是 {tuple(REDUCTION_TO_TORCH)} 之一")

    def as_dict(self) -> dict:
        return {
            "warmup": self.warmup,
            "iterations": self.iterations,
            "clock": self.clock,
            "reduction": self.reduction,
        }


def summarize_samples(samples_ms, *, round_for_display: bool = False) -> dict:
    """把逐次样本压成 min/max/mean/median/p95（ms），规则同既有基线统计口径。

    ``round_for_display=False`` 时保留未舍入的原始值：加速比与达标线判定必须
    用原始中位数，先舍入到 0.001 ms 会把 0.9298 的比值洗成 1.0。
    """
    values = tuple(float(value) for value in samples_ms)
    if not values:
        raise ValueError("至少需要一个计时样本")
    ordered = sorted(values)
    raw = {
        "min": ordered[0],
        "max": ordered[-1],
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": ordered[(len(ordered) * 95 + 99) // 100 - 1],
    }
    if round_for_display:
        return {key: round(value, 3) for key, value in raw.items()}
    return raw


def rounded_stats(stats) -> dict:
    """只用于展示的 3 位小数版本。"""
    return {key: round(float(value), 3) for key, value in stats.items()}


class TimingRunner:
    """反复调用同一可调用对象，并按协议做跨 rank 归约。"""

    def __init__(self, spec: TimingSpec, *, device, group, synchronize=None,
                 device_synchronize=None, event_factory=None, stream_factory=None,
                 timer=time.perf_counter):
        self.spec = spec
        self.device = device
        self.group = group
        self._synchronize = synchronize or self._default_synchronize
        self._device_synchronize = device_synchronize or self._default_device_synchronize
        self._event_factory = event_factory or self._default_event_factory
        self._stream_factory = stream_factory or self._default_stream_factory
        self._timer = timer

    def _default_synchronize(self):

        self._default_device_synchronize()
        self.group.barrier()
        self._default_device_synchronize()

    def _default_device_synchronize(self):
        import torch

        torch.npu.synchronize(self.device)

    def _default_event_factory(self):
        import torch

        return torch.npu.Event(enable_timing=True)

    def _default_stream_factory(self):
        import torch

        return torch.npu.current_stream(self.device)

    def _rank_reduce(self, value_ms: float) -> float:
        import torch

        if self.group.get_world_size() == 1:
            return float(value_ms)
        tensor = torch.tensor([value_ms], dtype=torch.float32, device=self.device)
        op_name = REDUCTION_TO_TORCH[self.spec.reduction]
        self.group.all_reduce(tensor, op=getattr(torch.distributed.ReduceOp, op_name))
        return float(tensor.item())

    def reduce_launch_count(self, value: int) -> float:
        """kernel 启动计数按各 rank 最大值归约，不受计时策略影响。"""
        import torch

        if self.group.get_world_size() == 1:
            return float(value)
        tensor = torch.tensor([float(value)], dtype=torch.float32, device=self.device)
        self.group.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
        return float(tensor.item())

    def measure(self, fn) -> dict:
        if self.spec.clock == "host_wall":
            return self._measure_host_wall(fn)
        return self._measure_npu_events(fn)

    def _measure_host_wall(self, fn) -> dict:
        for _ in range(self.spec.warmup):
            fn()
        self._synchronize()
        samples = []
        local_samples = []
        for _ in range(self.spec.iterations):
            # 每轮计时起点都做同步 + barrier，避免各 rank 起跑时差被计入耗时
            self._synchronize()
            start = self._timer()
            fn()
            self._device_synchronize()
            elapsed_ms = (self._timer() - start) * 1000.0
            local_samples.append(elapsed_ms)
            samples.append(self._rank_reduce(elapsed_ms))
        return {
            "samples_ms": samples,
            "local_samples_ms": local_samples,
            "stats": rounded_stats(summarize_samples(samples)),
            "local_stats": rounded_stats(summarize_samples(local_samples)),
            "raw_stats": summarize_samples(samples),
            "raw_local_stats": summarize_samples(local_samples),
        }

    def _measure_npu_events(self, fn) -> dict:
        for _ in range(self.spec.warmup):
            fn()
        self._synchronize()
        samples = []
        local_samples = []
        for _ in range(self.spec.iterations):
            self._synchronize()
            start = self._event_factory()
            end = self._event_factory()
            stream = self._stream_factory()
            start.record(stream)
            fn()
            end.record(stream)
            end.synchronize()
            elapsed_ms = float(start.elapsed_time(end))
            local_samples.append(elapsed_ms)
            samples.append(self._rank_reduce(elapsed_ms))
        return {
            "samples_ms": samples,
            "local_samples_ms": local_samples,
            "stats": rounded_stats(summarize_samples(samples)),
            "local_stats": rounded_stats(summarize_samples(local_samples)),
            "raw_stats": summarize_samples(samples),
            "raw_local_stats": summarize_samples(local_samples),
        }


def _kernel_csv_candidates(profile_dir: str) -> list[str]:
    found = []
    for root, _dirs, files in os.walk(profile_dir):
        if "kernel_details.csv" in files:
            found.append(os.path.join(root, "kernel_details.csv"))
    return found


def count_kernel_launches(csv_path: str, kernel_names) -> int:
    """统计 ``kernel_details.csv`` 中名字命中实现符号的行数。"""
    if not kernel_names:
        raise ValueError("kernel_names 不能为空")
    count = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("Name", "")
            if any(symbol in name for symbol in kernel_names):
                count += 1
    return count


def kernel_names_for(module) -> tuple[str, ...]:
    names = getattr(module, KERNEL_NAMES_ATTR, None)
    if not isinstance(names, (list, tuple)) or not names:
        raise RuntimeError(
            f"实现模块需提供 {KERNEL_NAMES_ATTR}（kernel 符号名列表）才能做运行时 launch 计数"
        )
    if not all(isinstance(name, str) and name for name in names):
        raise RuntimeError(f"{KERNEL_NAMES_ATTR} 的元素必须是非空字符串")
    return tuple(names)


def _profile_kernel_launches(fn, profile_dir: str) -> str:
    import shutil

    import torch_npu

    # 每次采集都清掉上一次的残留文件，避免历史 csv 被误当成本次结果。
    if os.path.isdir(profile_dir):
        for entry in os.listdir(profile_dir):
            path = os.path.join(profile_dir, entry)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    os.makedirs(profile_dir, exist_ok=True)
    activities = [
        torch_npu.profiler.ProfilerActivity.CPU,
        torch_npu.profiler.ProfilerActivity.NPU,
    ]
    handler = torch_npu.profiler.tensorboard_trace_handler(profile_dir)
    with torch_npu.profiler.profile(activities=activities, on_trace_ready=handler):
        fn()
    candidates = _kernel_csv_candidates(profile_dir)
    if not candidates:
        raise RuntimeError(f"profiler 未在 {profile_dir} 下生成 kernel_details.csv")
    return max(candidates)


def _geomean_positive(values) -> float | None:
    positive = [float(value) for value in values if value is not None and value > 0]
    if not positive:
        return None
    return round(math.exp(sum(math.log(value) for value in positive) / len(positive)), 4)


def _case_speedup(baseline_stats: dict, candidate_stats: dict):
    baseline = baseline_stats["median"]
    candidate = candidate_stats["median"]
    if candidate == 0:
        return float("inf") if baseline > 0 else None
    return baseline / candidate


def _bind_calls(model, inputs):
    def call():
        return model(*fused_common.clone_inputs(inputs))

    return call


def run_bench(args, group, device, base_mod, impl_mod, test_cfg) -> tuple[dict, dict]:
    """逐 case 计时并汇总；返回 (结果 dict, 状态 dict)。

    状态 dict 含 ``failed`` / ``contract_conflict`` / ``launch_mismatch``，
    由 ``main`` 映射到退出码。
    """
    import torch

    spec = TimingSpec(
        warmup=args.warmup if args.warmup is not None else test_cfg["perf"]["warmup"],
        iterations=args.iterations if args.iterations is not None else test_cfg["perf"]["iterations"],
        clock=args.clock or test_cfg["perf"]["clock"],
        reduction=test_cfg["perf"]["reduction"],
    )
    runner = TimingRunner(spec, device=device, group=group)
    target_speedup = test_cfg["perf"]["target_speedup"]
    threshold_source = test_cfg["perf"]["threshold_source"]
    floor = round(FLOOR_BASE * (1.0 - PERF_TOLERANCE), 6)

    cases = fused_common.load_task_cases(base_mod)
    idxs = fused_common.parse_cases(args.cases, len(cases))
    if not idxs:
        raise RuntimeError(f"--cases 未选中任何用例（共 {len(cases)} 例）")
    base_model, impl_model = fused_common.load_models(base_mod, impl_mod)

    per_shape = []
    aborted = False
    launch_evidence = []
    # 契约/门禁的 case 编号从 1 开始（check_launch_path 按 1..N 校验）；
    # 用户输入与内部索引仍按 0 起算。
    for zero_idx in idxs:
        case_idx = zero_idx + 1
        if aborted:
            per_shape.append({
                "case_idx": case_idx,
                "status": "skipped",
                "framework": None,
                "implementation": None,
                "implementation_stats": None,
                "per_rank": [],
                "speedup_vs_torch": None,
                "launch_count": None,
                "error_type": "Skipped",
                "error_msg": "前序 case 失败，后续 case 未执行",
            })
            continue
        entry = {
            "case_idx": case_idx,
            "status": "pass",
            "framework": None,
            "implementation": None,
            "implementation_stats": None,
            "per_rank": [],
            "speedup_vs_torch": None,
            "launch_count": None,
            "error_type": "",
            "error_msg": "",
        }
        try:
            with torch.no_grad():
                inputs = fused_common.move_to_device(cases[zero_idx], device)
                impl_timing = runner.measure(_bind_calls(impl_model, inputs))
                fw_timing = runner.measure(_bind_calls(base_model, inputs))
                if args.check_launch_count:
                    # 逐 case 采集：不同 shape 可能走不同的启动路径，只记首个用例会漏检
                    names = kernel_names_for(impl_mod)
                    # 按本次运行、case 与 rank 隔离采集目录：同一目录残留的
                    # 历史 kernel_details.csv 不能参与本次计数。
                    profile_dir = os.path.join(
                        os.path.dirname(os.path.abspath(
                            args.output or os.path.join(args.verify_dir, "perf_result.json")
                        )),
                        "fused_bench_prof",
                        f"case{case_idx}_rank{group.get_rank()}",
                    )
                    launch_csv = _profile_kernel_launches(
                        _bind_calls(impl_model, inputs), profile_dir)
                    local_count = count_kernel_launches(launch_csv, names)
                    # 计数一律取各 rank 最大值：复用计时归约策略时 rank_min 会把
                    # 两个 rank 的 1 次 / 3 次启动看成 1 次而放行。
                    rank_max_count = int(runner.reduce_launch_count(local_count))
                    # 未命中统计只在本地计数：各 rank 的有效性也要同步汇总，
                    # 否则主 rank 有计数、从 rank 未命中时主 rank 仍会写 PASS。
                    gathered_counts = [None] * group.get_world_size()
                    group.all_gather_object(
                        gathered_counts,
                        {"local_count": local_count},
                    )
                    all_valid = all(
                        item.get("local_count", 0) > 0 for item in gathered_counts
                    )
                    entry["launch_count"] = rank_max_count
                    launch_evidence.append(
                        {
                            "case_idx": case_idx,
                            "local_count": local_count,
                            "rank_max_count": rank_max_count,
                            "all_valid": all_valid,
                            "rank_local_counts": [
                                item.get("local_count") for item in gathered_counts
                            ],
                        }
                    )
            per_rank = [None] * group.get_world_size()
            group.all_gather_object(
                per_rank,
                {"rank": group.get_rank(),
                 "mean_ms": impl_timing["local_stats"]["mean"]},
            )
            entry["implementation_stats"] = impl_timing["stats"]
            entry["framework"] = {"avg_latency_ms": fw_timing["stats"]["median"]}
            entry["implementation"] = {"avg_latency_ms": impl_timing["stats"]["median"]}
            entry["per_rank"] = per_rank
            entry["speedup_vs_torch"] = _case_speedup(
                fw_timing["raw_stats"], impl_timing["raw_stats"]
            )
        except Exception as exc:  # noqa: BLE001 - 任意异常都需转成可汇总状态
            entry["status"] = "fail"
            entry["error_type"] = type(exc).__name__
            entry["error_msg"] = str(exc)
            aborted = True
        per_shape.append(entry)

    status_names = [entry["status"] for entry in per_shape]
    passed = sum(1 for name in status_names if name == "pass")
    failed = len(status_names) - passed

    valid = []
    nan_indices, inf_indices, zero_indices, negative_indices, none_indices = [], [], [], [], []
    for entry in per_shape:
        if entry["status"] != "pass":
            continue
        category = classify_speedup(entry["speedup_vs_torch"])
        if category == "valid":
            valid.append(entry["speedup_vs_torch"])
        elif category == "nan":
            nan_indices.append(entry["case_idx"])
        elif category == "inf":
            inf_indices.append(entry["case_idx"])
        elif category == "zero":
            zero_indices.append(entry["case_idx"])
        elif category == "negative":
            negative_indices.append(entry["case_idx"])
        else:
            none_indices.append(entry["case_idx"])

    overall = _geomean_speedup(valid)
    target_reached = overall is not None and overall >= target_speedup
    contract_conflict = False
    conflict_reason = ""
    if args.stage == "multi_kernel":
        worst = min(valid) if valid else None
        if worst is None or worst < floor or (overall is not None and overall < floor):
            contract_conflict = True
            conflict_reason = (
                f"multi_kernel 版本未达融合入口下限 {floor}"
                f"（worst={worst}, geomean={overall}）"
            )

    launch_mismatch = False
    allowed_launches = test_cfg["launch"]["max_kernel_launches"]
    if args.check_launch_count:
        if allowed_launches is None:
            launch_mismatch = True
            conflict_reason = conflict_reason or "未声明 test.launch.max_kernel_launches"
        else:
            # 逐 case 判定：任一 case 的启动数超限即失败；完全没命中
            # DIST_KERNEL_NAMES 的 case 说明没有有效计数证据，同样判失败。
            for evidence in launch_evidence:
                if not evidence.get("all_valid", evidence["local_count"] > 0):
                    launch_mismatch = True
                    conflict_reason = conflict_reason or (
                        f"case {evidence['case_idx']}: profiler 中未命中 DIST_KERNEL_NAMES，"
                        "缺少有效 launch 计数证据"
                    )
                elif evidence["rank_max_count"] > allowed_launches:
                    launch_mismatch = True
                    conflict_reason = conflict_reason or (
                        f"case {evidence['case_idx']}: launch_count="
                        f"{evidence['rank_max_count']} 超过 max_kernel_launches={allowed_launches}"
                    )

    framework_latency = _geomean_positive(
        entry["framework"]["avg_latency_ms"] for entry in per_shape
        if entry["status"] == "pass" and entry["framework"])
    implementation_latency = _geomean_positive(
        entry["implementation"]["avg_latency_ms"] for entry in per_shape
        if entry["status"] == "pass" and entry["implementation"])

    # launch 检查失败与 multi_kernel 下限失败一样属于契约冲突：批跑侧只看
    # contract_conflict 判 PASS/FAIL，必须与退出码保持同一语义。
    contract_conflict = contract_conflict or launch_mismatch
    result = {
        "op_name": args.op_name,
        "harness": test_cfg["harness"] or HARNESS_NAME,
        "accuracy_standard": "n/a",
        "world_size": group.get_world_size(),
        "warmup": spec.warmup,
        "iterations": spec.iterations,
        "timing": {"clock": spec.clock, "reduction": spec.reduction},
        "thresholds": {
            "target_speedup": target_speedup,
            "threshold_source": threshold_source,
            "floor": floor,
            "perf_tolerance": PERF_TOLERANCE,
            "target_reached": target_reached,
        },
        "total_cases": len(per_shape),
        "passed_cases": passed,
        "failed_cases": failed,
        "nan_indices": nan_indices,
        "inf_indices": inf_indices,
        "zero_indices": zero_indices,
        "negative_indices": negative_indices,
        "none_indices": none_indices,
        "framework": {"avg_latency_ms": framework_latency},
        "implementation": {"avg_latency_ms": implementation_latency},
        "speedup_vs_torch": overall,
        "per_shape_results": per_shape,
        "contract_conflict": contract_conflict,
        "contract_conflict_reason": conflict_reason,
        "implementation_sha256": fused_common.module_sha256(impl_mod),
        "golden_device_used": "npu",
    }
    state = {
        "failed": failed > 0,
        "contract_conflict": contract_conflict,
        "launch_mismatch": launch_mismatch,
    }
    return result, state


def main() -> int:
    parser = argparse.ArgumentParser(description="融合/分布式算子多进程性能运行器")
    parser.add_argument("--op_name", required=True, help="算子（任务）名，不含 _torch 后缀")
    parser.add_argument("--verify_dir", required=True, help="验证工作目录")
    parser.add_argument("--impl-name", "--triton_impl_name", dest="impl_name",
                        default=fused_common.DEFAULT_IMPL_NAME,
                        help="实现模块名后缀（默认 triton_ascend_impl）")
    parser.add_argument("--cases", default="all", help="用例下标，如 0-13 / 0,3,5")
    parser.add_argument("--clock", choices=CLOCK_CHOICES, default=None,
                        help="覆盖 _dist.json 的计时时钟")
    parser.add_argument("--warmup", type=int, default=None, help="覆盖预热次数")
    parser.add_argument("--iterations", type=int, default=None, help="覆盖计时轮数")
    parser.add_argument("--stage", choices=("multi_kernel", "fused", "final"),
                        default="fused", help="当前交付阶段，multi_kernel 受融合入口下限约束")
    parser.add_argument("--check-launch-count", action="store_true",
                        help="另起一次 profiler 校验 kernel 启动次数")
    parser.add_argument("--output", default=None, help="结果 JSON 输出路径")
    args = parser.parse_args()

    verify_dir = os.path.abspath(args.verify_dir)
    launched_by_torchrun = "RANK" in os.environ and "LOCAL_RANK" in os.environ

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    contract = None
    dist_path = None
    if launched_by_torchrun:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(local_rank)
        device = f"npu:{local_rank}"
        world_size = int(os.environ["WORLD_SIZE"])
        # 先读任务契约再建进程组：backend / env 白名单只在契约里声明，
        # 先 init 会让 lccl 与 HCCL_CONNECT_TIMEOUT 等设置完全失效。
        contract, dist_path = fused_common.resolve_contract(
            verify_dir, args.op_name, world_size)
        fused_common.apply_contract_env(contract)
        backend = contract.backend if contract.backend in ("hccl", "lccl") else "hccl"
        os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "600")
        dist.init_process_group(backend=backend)
        group = fused_common.DistGroup(dist)
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_size != 1:
            print("[fused_bench] 未检测到 RANK/LOCAL_RANK，仅支持 W=1 直接运行", file=sys.stderr)
            return 2
        torch.npu.set_device(0)
        group = fused_common.SingleRankGroup()
        device = "npu:0"

    try:
        if contract is None:
            contract, dist_path = fused_common.resolve_contract(
                verify_dir, args.op_name, group.get_world_size())
        test_cfg = dist_contract.resolve_test_config(contract)
        base_mod = fused_common.import_module(verify_dir, f"{args.op_name}_torch")
        impl_mod = fused_common.import_module(verify_dir, f"{args.op_name}_{args.impl_name}")
        result, state = run_bench(args, group, device, base_mod, impl_mod, test_cfg)
    except Exception as exc:  # noqa: BLE001 - 启动期失败需要给出明确退出码
        print(f"[fused_bench] 启动失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if launched_by_torchrun:
            dist.destroy_process_group()
        return 2

    if group.get_rank() == 0:
        out_path = args.output or os.path.join(verify_dir, "perf_result.json")
        fused_common.apply_task_binding(verify_dir, args.op_name, result)
        fused_common.write_json(out_path, result)
        print(f"[fused_bench] {args.op_name}: "
              f"{result['passed_cases']}/{result['total_cases']} measured, "
              f"speedup_vs_torch={result['speedup_vs_torch']} "
              f"(clock={result['timing']['clock']}, contract={os.path.basename(dist_path)})")
        for entry in result["per_shape_results"]:
            if entry["status"] != "pass":
                print(f"[fused_bench]   case {entry['case_idx']} {entry['status']}: "
                      f"{entry['error_msg']}")
        print(f"[fused_bench] 结果写入 {out_path}")

    exit_code = 0
    if state["contract_conflict"] or state["launch_mismatch"]:
        print(f"[fused_bench] 契约冲突: {result['contract_conflict_reason']}", file=sys.stderr)
        exit_code = 2
    elif state["failed"]:
        exit_code = 1

    if launched_by_torchrun:
        dist.destroy_process_group()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
