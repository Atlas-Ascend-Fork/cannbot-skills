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
"""Triton 性能分析统一入口；实现按固定流程收拢在五个 *_ops.py 模块。"""

import importlib
from pathlib import Path
import subprocess
import sys


SCRIPTS_DIR = Path(__file__).resolve().parent

# 命令：(实现模块或 Bash 文件, 入口函数, 描述)。None 表示 Bash 文件。
COMMANDS = {
    "collect": {
        "target": (
            "board_ops",
            "select_analysis_target_main",
            "C0 选择 case 与目标 kernel",
        ),
        "board": ("board_ops", "parse_board_main", "C1 解析上板 msprof CSV"),
        "roofline": (
            "board_ops",
            "board_roofline_main",
            "C1 上板 Roofline 原始建议（仅展示）",
        ),
        "side-issues": (
            "board_ops",
            "board_side_issues_main",
            "C1 判定负载、Bank、L2 等附带问题",
        ),
        "soc": ("board_ops", "detect_soc_main", "探测 SOC 型号"),
        "chip-spec": ("board_ops", "chip_spec_main", "输出本机 pipe 带宽与算力规格"),
        "ir-replay": ("board_ops", "ir_replay_main", "C2 同指纹 IR 重放与 pass diff"),
    },
    "trace": {
        "analyze": (
            "trace_ops",
            "trace_analyze_main",
            "A1+A2 ratio/busy/overlap/bubble_gap 统一分析",
        ),
        "wait": ("trace_ops", "trace_wait_main", "WAIT_FLAG 等待链解剖"),
        "blocking": (
            "trace_ops",
            "blocking_point_analysis_main",
            "阻塞点定位与源码映射",
        ),
        "dual-pipeline": ("trace_ops", "dual_pipeline_check_main", "双流水生效性检查"),
        "rvec-idu": (
            "trace_ops",
            "rvec_idu_anatomy_main",
            "A5 RVec IDU_BLOCK 阻塞归因",
        ),
    },
    "sketch": {
        "traffic": (
            "sketch_ops",
            "variable_traffic_account_main",
            "A3 IR 搬运量与语义必需量冗余判定",
        ),
        "model": ("sketch_ops", "pipe_time_model_main", "A3 理论时间模型与草图机械闸"),
        "audit": ("sketch_ops", "resource_audit_main", "A4 CSV 资源审计与忙时每核速率"),
        "peak-gap": ("sketch_ops", "peak_gap_table_main", "A4 逐 pipe 峰值缺口对拍"),
    },
    "ir": {
        "locate": ("ir_ops", "ir_loc_resolver_main", "A5 IR 位置解析与标量降级归类"),
        "dual-buffer": ("ir_ops", "dual_buffer_vars_main", "变量级双缓冲判定"),
        "last-pass": ("ir_ops", "last_pass_inventory_main", "last_pass IR 结构清单"),
        "read-duplication": (
            "ir_ops",
            "ir_read_duplication_audit_main",
            "IR 重复读审计",
        ),
        "diff-pass": ("diff_pass.sh", None, "pass 前后 IR diff"),
        "variants": ("ir_ops", "find_variants_main", "辨认 Triton 编译变体"),
    },
    "archive": {
        "check": ("archive_ops", "check_archive_main", "校验一主两子报告与采集归档"),
        "import-simulator": (
            "archive_ops",
            "import_simulator_main",
            "整轮交接 Simulator 采集并登记指纹",
        ),
    },
}


def print_help(group=None):
    """打印统一入口或指定功能组的帮助。"""
    if group is None:
        print("用法：python3 profiling.py <功能组> <命令> [参数...]\n")
        print("功能组：")
        for name, commands in COMMANDS.items():
            print(f"  {name:<10} {len(commands)} 个命令")
        print("\n使用 'python3 profiling.py <功能组> --help' 查看命令。")
        return

    print(f"用法：python3 profiling.py {group} <命令> [参数...]\n")
    print("命令：")
    for name, (_, _, description) in COMMANDS[group].items():
        print(f"  {name:<18} {description}")
    print(f"\n参数由子命令定义：python3 profiling.py {group} <命令> --help")


def run_command(group, action, args):
    """调用分类模块中的原参数契约入口。"""
    module_name, function_name, _ = COMMANDS[group][action]
    if function_name is None:
        return subprocess.run(
            ["bash", str(SCRIPTS_DIR / module_name), *args]
        ).returncode

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    function = getattr(importlib.import_module(module_name), function_name)
    old_argv = sys.argv
    sys.argv = [f"{Path(sys.argv[0]).name} {group} {action}", *args]
    try:
        result = function()
    finally:
        sys.argv = old_argv
    return 0 if result is None else result


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        print_help()
        return 0

    group = args[0]
    if group not in COMMANDS:
        print(f"未知功能组：{group}", file=sys.stderr)
        print_help()
        return 2

    if len(args) == 1 or args[1] in {"-h", "--help", "help"}:
        print_help(group)
        return 0

    action = args[1]
    if action not in COMMANDS[group]:
        print(f"未知命令：{group} {action}", file=sys.stderr)
        print_help(group)
        return 2

    return run_command(group, action, args[2:])


if __name__ == "__main__":
    raise SystemExit(main())
