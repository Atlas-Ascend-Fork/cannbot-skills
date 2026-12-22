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

"""融合/分布式算子的多进程精度运行器（取代旧版单进程精度脚本）。

测试方法按既有分布式验证协议（逐 rank 造数与运行、跨 rank 聚合、任一 rank 失败即停），
精度阈值照 triton-op-generator（``accuracy.py`` 的 eco 标准，任务不可覆盖）。

    torchrun --nproc_per_node=$W scripts/fused_verify.py \
        --op_name 0_MegaMoEForward --verify_dir <work_dir> \
        --impl-name triton_ascend_impl --cases all --output verify_result.json

    # 多卡链路自检：金标与实现同源
    torchrun --nproc_per_node=$W scripts/fused_verify.py \
        --op_name 0_MegaMoEForward --verify_dir <work_dir> --self-check --cases 0

W=1 时可直接 ``python`` 启动，此时不初始化进程组，聚合函数退化为本地空操作。
"""

import argparse
import os
import sys
import traceback

import dist_contract
import fused_common
from accuracy import compare_tensor

HARNESS_NAME = "fused"
ACCURACY_STANDARD = "eco-open-source"


_SingleRankGroup = fused_common.SingleRankGroup


def _as_float(value) -> float:
    return float(value) if value is not None else 0.0


def _to_python_list(value) -> list:
    """把 tensor / 标量 / 列表统一成可 picklable 的 Python 列表。"""
    if hasattr(value, "detach"):
        return value.detach().cpu().reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _invariant_stats(impl_mod, base_mod):
    """不变量所需的数据由任务模块提供（数据，不是判定代码）。"""
    for mod in (impl_mod, base_mod):
        fn = getattr(mod, "get_dist_invariants", None)
        if callable(fn):
            stats = fn()
            if isinstance(stats, dict):
                return stats, None
            return None, f"get_dist_invariants() 应返回 dict，收到 {type(stats).__name__}"
    return None, "任务模块缺少 get_dist_invariants()，无法计算路由类不变量"


def _check_outputs_finite(outputs) -> list[str]:
    import torch

    errors = []
    for index, out in enumerate(outputs):
        if (hasattr(out, "is_floating_point") and out.is_floating_point()
                and not bool(torch.isfinite(out).all().item())):
            errors.append(f"out[{index}] 含 NaN/Inf")
    return errors


def _check_counts_sum(stats, errors):
    counts = stats.get("send_counts")
    num_tokens = stats.get("num_tokens")
    top_k = stats.get("top_k")
    if counts is None or num_tokens is None or top_k is None:
        errors.append(
            "counts_sum 需要 get_dist_invariants() 提供 send_counts/num_tokens/top_k"
        )
        return
    total = sum(float(x) for x in _to_python_list(counts))
    expected = float(_to_python_list(num_tokens)[0]) * float(_to_python_list(top_k)[0])
    if total != expected:
        errors.append(f"counts_sum 违反: sum(send_counts)={total} != num_tokens*top_k={expected}")


def _check_counts_all_ranks_equal(stats, errors, group, world_size, stats_error=None):
    """各 rank 先对齐“有没有 counts”，再一起进集合调用。

    任一 rank 缺席时若各自提前 return，剩下的 rank 会进不到 all_gather_object，
    集合操作两侧不匹配；缺 counts 的 rank 也要参与这次调用，缺齐后统一报错。
    """
    counts = stats.get("send_counts", stats.get("counts")) if stats else None
    local = {
        "has_counts": counts is not None,
        "counts": None if counts is None else _to_python_list(counts),
    }
    gathered = [None] * world_size
    group.all_gather_object(gathered, local)
    missing = [rank for rank, item in enumerate(gathered) if not item.get("has_counts")]
    if missing:
        errors.append(
            "counts_all_ranks_equal 需要 get_dist_invariants() 提供 send_counts 或 counts"
            f"（缺失 rank: {missing}" + (f"，{stats_error}" if stats_error else "") + "）"
        )
        return
    first = gathered[0]["counts"]
    for rank, item in enumerate(gathered[1:], start=1):
        if item["counts"] != first:
            errors.append(
                f"counts_all_ranks_equal 违反: rank0={first} rank{rank}={item['counts']}"
            )


def check_invariants(names, outputs, impl_mod, base_mod, group, world_size) -> list[str]:
    """按 ``_dist.json.test.invariants`` 的命名枚举执行固定判定集合。"""
    if not names:
        return []
    errors = []
    stats = None
    stats_error = None
    routing_names = {"counts_sum", "counts_all_ranks_equal"}
    if routing_names.intersection(names):
        stats, stats_error = _invariant_stats(impl_mod, base_mod)
        if stats_error:
            errors.append(stats_error)
    for name in names:
        if name == "outputs_finite":
            errors.extend(_check_outputs_finite(outputs))
        elif name == "counts_sum" and stats is not None:
            _check_counts_sum(stats, errors)
        elif name == "counts_all_ranks_equal":
            # 集合调用必须全 rank 执行：stats 为 None 的 rank 也要进 gather
            # 对齐“有没有 counts”，否则该 rank 跳过本次 gather 直接进入状态
            # 汇总，与其余 rank 的 counts gather 形成乱序集合调用（实测 rank1
            # 抛 KeyError: status、rank0 Connection closed）。
            _check_counts_all_ranks_equal(
                stats, errors, group, world_size, stats_error
            )
    return errors


def _compare_outputs(out_base, out_impl, roles):
    """逐输出比对；返回 (ok, max_abs, matched_ratio, errors)。"""
    if len(out_base) != len(out_impl):
        return False, float("inf"), 0.0, [
            f"输出个数不一致: golden={len(out_base)} impl={len(out_impl)}"
        ]
    worst = 0.0
    min_ratio = 1.0
    errors = []
    for index, (golden, actual) in enumerate(zip(out_base, out_impl)):
        role = roles[index] if index < len(roles) else "float"
        result = compare_tensor(golden, actual, role=role)
        worst = max(worst, _as_float(result.max_abs_error))
        min_ratio = min(min_ratio, _as_float(result.matched_ratio))
        if not result.ok:
            errors.append(f"out[{index}](role={role},dtype={result.dtype}): {result.error}")
    return not errors, worst, min_ratio, errors


def run_verify(args, group, device, base_mod, impl_mod, test_cfg) -> tuple[dict, bool]:
    """逐 case 执行并跨 rank 汇总；返回 (结果 dict, 是否全部通过)。"""
    import torch

    world_size = group.get_world_size()

    cases = fused_common.load_task_cases(base_mod)
    total = len(cases)
    idxs = fused_common.parse_cases(args.cases, total)
    if not idxs:
        raise RuntimeError(f"--cases 未选中任何用例（共 {total} 例）")

    base_model, impl_model = fused_common.load_models(base_mod, impl_mod)
    outputs_declared = test_cfg["accuracy"]["outputs"]
    invariants = test_cfg["invariants"]

    merged = []
    aborted = False
    # 契约/门禁的 case 编号从 1 开始（check_launch_path 按 1..N 校验）；
    # 用户输入与内部索引仍按 0 起算。
    for zero_idx in idxs:
        case_idx = zero_idx + 1
        if aborted:
            merged.append({
                "case_idx": case_idx, "status": "SKIPPED", "max_abs": None,
                "matched_ratio": None, "per_rank": [],
                "error": "前序 case 在某个 rank 失败，后续 case 未执行",
            })
            continue

        local = {
            "case_idx": case_idx, "status": "PASS", "max_abs": 0.0,
            "matched_ratio": 1.0, "error": "", "ready": True,
        }
        try:
            inputs = fused_common.move_to_device(cases[zero_idx], device)
            with torch.no_grad():
                out_base = fused_common.as_output_list(
                    base_model(*fused_common.clone_inputs(inputs)))
                out_impl = fused_common.as_output_list(
                    impl_model(*fused_common.clone_inputs(inputs)))
            roles = fused_common.resolve_output_roles(outputs_declared, len(out_impl))
            ok, worst, min_ratio, errors = _compare_outputs(out_base, out_impl, roles)
            local["max_abs"] = worst
            local["matched_ratio"] = min_ratio
            if not ok:
                local["status"] = "FAIL"
                local["error"] = "; ".join(errors)
        except Exception as exc:  # noqa: BLE001 - 任意异常都需转成可汇总状态
            local["status"] = "ERROR"
            local["error"] = f"{type(exc).__name__}: {exc}"
            local["traceback"] = traceback.format_exc(limit=3)
            local["ready"] = False

        # 不变量里的集合调用（counts_all_ranks_equal）要求所有 rank 同时进入，
        # 先做一次无集合通信的状态汇总：任一 rank 在 forward 前失败，
        # 所有 rank 一起跳过集合不变量，避免其余 rank 卡在 all_gather 里。
        pre_gathered = [None] * world_size
        group.all_gather_object(pre_gathered, {"ready": local["ready"]})
        if local["ready"] and all(item.get("ready") for item in pre_gathered):
            try:
                inv_errors = check_invariants(
                    invariants, out_impl, impl_mod, base_mod, group, world_size)
            except Exception as exc:  # noqa: BLE001
                inv_errors = [f"{type(exc).__name__}: {exc}"]
            if inv_errors:
                local["status"] = "FAIL"
                local["error"] = "; ".join(
                    x for x in (local.get("error", ""), *inv_errors) if x
                )
        elif local["ready"]:
            local["status"] = "ERROR"
            local["error"] = (local.get("error") or "") + "; 其他 rank 未完成前向，跳过集合不变量"

        # 每个 case 后同步一次：任一 rank 失败则全 rank 停止后续 case，
        # 避免继续发起不匹配的集合调用而挂死（失败即停语义）。
        gathered = [None] * world_size
        group.all_gather_object(gathered, local)
        statuses = {item["status"] for item in gathered}
        case_max = max(_as_float(item.get("max_abs")) for item in gathered)
        case_ratio = min(
            _as_float(item.get("matched_ratio"))
            if item.get("matched_ratio") is not None else 0.0
            for item in gathered
        )
        rank_status = "PASS" if statuses == {"PASS"} else (
            "ERROR" if "ERROR" in statuses else "FAIL"
        )
        case_error = ""
        if rank_status != "PASS":
            case_error = "; ".join(
                f"rank{rank}={item['status']}: {item.get('error', '')}"
                for rank, item in enumerate(gathered) if item["status"] != "PASS"
            )
        merged.append({
            "case_idx": case_idx,
            "status": rank_status,
            "max_abs": case_max,
            "matched_ratio": case_ratio,
            "per_rank": [
                {
                    "rank": rank,
                    "status": item["status"],
                    "max_abs": item.get("max_abs"),
                    "matched_ratio": item.get("matched_ratio"),
                    "error": item.get("error", ""),
                }
                for rank, item in enumerate(gathered)
            ],
            "error": case_error,
        })
        if rank_status != "PASS":
            aborted = True

    passed = sum(1 for case in merged if case["status"] == "PASS")
    failures = [
        {"case_idx": case["case_idx"], "status": case["status"], "error": case.get("error", "")}
        for case in merged
        if case["status"] != "PASS"
    ]
    result = {
        "op_name": args.op_name,
        "mode": "verify",
        "harness": test_cfg["harness"] or HARNESS_NAME,
        "accuracy_standard": ACCURACY_STANDARD,
        "world_size": group.get_world_size(),
        "total_cases": len(merged),
        "passed_cases": passed,
        "failed_cases": len(merged) - passed,
        "failures": failures,
        "cases": merged,
        "implementation_sha256": fused_common.module_sha256(impl_mod),
        "golden_device_used": "npu",
    }
    ok = passed == len(merged) and len(merged) > 0
    return result, ok


def _resolve_contract(verify_dir, op_name, world_size):
    return fused_common.resolve_contract(verify_dir, op_name, world_size)


def main() -> int:
    parser = argparse.ArgumentParser(description="融合/分布式算子多进程精度运行器")
    parser.add_argument("--op_name", required=True, help="算子（任务）名，不含 _torch 后缀")
    parser.add_argument("--verify_dir", required=True, help="验证工作目录")
    parser.add_argument("--impl-name", "--triton_impl_name", dest="impl_name",
                        default=fused_common.DEFAULT_IMPL_NAME,
                        help="实现模块名后缀（默认 triton_ascend_impl）")
    parser.add_argument("--cases", default="all", help="用例下标，如 0-13 / 0,3,5")
    parser.add_argument("--self-check", action="store_true",
                        help="金标与实现同源，只验证多卡链路")
    parser.add_argument("--output", default=None, help="结果 JSON 输出路径")
    args = parser.parse_args()

    verify_dir = os.path.abspath(args.verify_dir)
    launched_by_torchrun = "RANK" in os.environ and "LOCAL_RANK" in os.environ

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    if launched_by_torchrun:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(local_rank)
        device = f"npu:{local_rank}"
        world_size = int(os.environ["WORLD_SIZE"])
        # 先读任务契约再建进程组：backend / env 白名单只在契约里声明，
        # 先 init 会让 lccl 与 HCCL_CONNECT_TIMEOUT 等设置完全失效。
        contract, dist_path = _resolve_contract(verify_dir, args.op_name, world_size)
        fused_common.apply_contract_env(contract)
        backend = contract.backend if contract.backend in ("hccl", "lccl") else "hccl"
        os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "600")
        dist.init_process_group(backend=backend)
        group = fused_common.DistGroup(dist)
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_size != 1:
            print("[fused_verify] 未检测到 RANK/LOCAL_RANK，仅支持 W=1 直接运行", file=sys.stderr)
            return 2
        torch.npu.set_device(0)
        group = _SingleRankGroup()
        device = "npu:0"

    try:
        if not launched_by_torchrun:
            contract, dist_path = _resolve_contract(
                verify_dir, args.op_name, group.get_world_size()
            )
        test_cfg = dist_contract.resolve_test_config(contract)
        base_mod = fused_common.import_module(verify_dir, f"{args.op_name}_torch")
        impl_mod = base_mod if args.self_check else fused_common.import_module(
            verify_dir, f"{args.op_name}_{args.impl_name}")
        result, ok = run_verify(args, group, device, base_mod, impl_mod, test_cfg)
    except Exception as exc:  # noqa: BLE001 - 启动期失败需要给出明确退出码
        print(f"[fused_verify] 启动失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        if launched_by_torchrun:
            dist.destroy_process_group()
        return 2

    if group.get_rank() == 0:
        out_path = args.output or os.path.join(verify_dir, "verify_result.json")
        if not args.self_check:
            fused_common.apply_task_binding(verify_dir, args.op_name, result)
        fused_common.write_json(out_path, result)
        print(f"[fused_verify] {args.op_name}: "
              f"{result['passed_cases']}/{result['total_cases']} PASS "
              f"(world_size={result['world_size']}, contract={os.path.basename(dist_path)})")
        for case in result["failures"][:10]:
            print(f"[fused_verify]   case {case['case_idx']} {case['status']}: {case['error']}")
        print(f"[fused_verify] 结果写入 {out_path}")

    if launched_by_torchrun:
        dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
