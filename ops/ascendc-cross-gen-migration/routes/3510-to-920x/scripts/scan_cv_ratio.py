#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""MIX CV 1:2→1:1 适配扫描器：识别算子的核型声明点、9201/9202 守卫、host 核数假设。

用法:
  python scan_cv_ratio.py <op_dir>              # 单算子（含 op_kernel/op_host 的目录）
  python scan_cv_ratio.py <repo>                # 整仓扫描，输出算子级全量触点清单
输出: 触点清单（按 cv11-adaptation-patterns.md 判定流程 信号组织），供 migration_plan.md 的 CV11 小节使用。
kind 标签: [decl]=核型/模板声明, [preproc]=预处理指令(#if/#define/#include 等),
           [comment]=注释, [ref]=普通代码引用, [other_arch]=910B/310 等无关架构分支。
"""

import re
import sys
from pathlib import Path

SIGNALS = {
    "kernel_type_12": re.compile(r"KERNEL_TYPE_MIX_AIC_1_2|ASCENDC_TPL_MIX_AIC_1_2"),
    "kernel_type_11": re.compile(r"KERNEL_TYPE_MIX_AIC_1_1|ASCENDC_TPL_MIX_AIC_1_1"),
    "auto_macro": re.compile(r"ASCENDC_TPL_MIX_AIC_AUTO"),
    "arch_guard": re.compile(
        r"__NPU_ARCH__\s*==\s*(9201|9202|3510)|__CCE_AICORE__\s*(==|!=)\s*(310|920)"
        r"|__DAV_920R[12]|DAV_920[12]\b"
    ),
    "a220_guard": re.compile(r"__CCE_AICORE__\s*==\s*220"),  # 910B，与 960 无关
    # 真正的 310（3003/3113）；Ascend950 的 __CCE_AICORE__==310 属于 arch_guard
    "a310_guard": re.compile(r"__NPU_ARCH__\s*==\s*(3003|3113)"),
    "core_num": re.compile(
        r"GetCoreNumAic|GetCoreNumAiv|GetCurNpuArch|aivNum|aicNum|blockDim"
    ),
    "pair_ratio": re.compile(
        r"aivNumRatio|AIV_AIC_RATIO|AIC_AIV_RATIO|AivNumPerAic|GetAswWindowLen|usedCoreNum"
    ),
    "sync": re.compile(
        r"CrossCoreSetFlag|CrossCoreWaitFlag|SetFlag<|WaitFlag<|AIC_SYNC_AIV|VEC[01]_FLAG"
    ),
    "scheduler": re.compile(r"StreamK|ASW|resplit|Blaze|CMCT", re.I),
}
DECL_PAT = re.compile(
    r"KERNEL_TASK_TYPE(_DEFAULT)?\s*\([^)]*KERNEL_TYPE_MIX_AIC_[0-9_]+\s*\)"
)
CPP_COMMENT = re.compile(
    r"^\s*(//|\*\s|\*$)"
)  # 仅 C/C++ 注释；'#' 是预处理指令，不得当注释
PREPROC = re.compile(r"^\s*#")


def classify(name: str, line: str) -> str:
    if name in ("a220_guard", "a310_guard"):
        return "other_arch"
    if CPP_COMMENT.match(line):
        return "comment"  # 注释行永不为 decl，即使正文提到 ASCENDC_TPL 常量
    if DECL_PAT.search(line):
        return "decl"
    if (
        name in ("kernel_type_12", "kernel_type_11", "auto_macro")
        and "ASCENDC_TPL" in line
    ):
        return "decl"
    if PREPROC.match(line):
        return "preproc"
    return "ref"


def scan_file(path: Path):
    hits = []
    try:
        for i, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for name, pat in SIGNALS.items():
                if pat.search(line):
                    hits.append((i, name, classify(name, line), line.strip()[:150]))
    except OSError:
        pass
    return hits


def main():
    if len(sys.argv) < 2:
        print("usage: scan_cv_ratio.py <op_dir | repo_root>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    if not root.is_dir():
        print(f"error: {root} 不存在或不是目录", file=sys.stderr)
        return 2
    if (root / "op_kernel").is_dir():
        ops = [root / "op_kernel"]
    else:
        ops = [
            p
            for p in root.glob("*/*/op_kernel")
            if p.is_dir() and not any(part in ("tests", "examples") for part in p.parts)
        ]
    if not ops:
        print(f"error: {root} 下未找到算子目录（含 op_kernel 的目录）", file=sys.stderr)
        return 2
    hit_ops = 0
    for kdir in ops:
        opdir = kdir.parent
        agg: dict[str, list] = {}
        for f in list(opdir.glob("op_kernel/**/*.[ch]*")) + list(
            opdir.glob("op_host/**/*.[ch]*")
        ):
            if "/tests/" in str(f) or "/examples/" in str(f):
                continue
            for i, name, kind, text in scan_file(f):
                agg.setdefault(name, []).append(
                    f"{f.relative_to(opdir)}:{i} [{kind}] {text}"
                )
        if not any(
            k in agg for k in ("kernel_type_12", "kernel_type_11", "auto_macro")
        ):
            continue
        hit_ops += 1
        print(f"\n===== {opdir} =====")
        for name in (
            "kernel_type_12",
            "kernel_type_11",
            "auto_macro",
            "arch_guard",
            "a220_guard",
            "a310_guard",
            "core_num",
            "pair_ratio",
            "sync",
            "scheduler",
        ):
            for h in agg.get(name, []):
                print(f"  {name:14s} {h}")
    print(f"\nscan done: {len(ops)} ops scanned, {hit_ops} ops with cv-ratio signals")
    if not hit_ops:
        print("warn: 无核型相关信号——本专项可能不适用（转 3510-to-920x 主路线）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
