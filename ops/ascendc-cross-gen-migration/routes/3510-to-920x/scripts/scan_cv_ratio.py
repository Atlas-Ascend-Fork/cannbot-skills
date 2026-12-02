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
PREPROC = re.compile(r"^\s*#")


def strip_comments(line: str, in_block: bool) -> tuple[str, bool]:
    """剥离 // 与 /* */ 注释，返回 (代码部分, 行尾是否仍在块注释中)。

    跳过字符串/字符字面量（含反斜杠转义），避免字面量内的 // 或 /* 被误认。
    """
    out = []
    quote = ""
    i = 0
    while i < len(line):
        ch = line[i]
        if in_block:
            end = line.find("*/", i)
            if end < 0:
                return "".join(out), True
            i = end + 2
            in_block = False
            continue
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < len(line):
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if line.startswith("//", i):
            return "".join(out), False
        if line.startswith("/*", i):
            in_block = True
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_block


def classify(name: str, code: str) -> str:
    if name in ("a220_guard", "a310_guard"):
        return "other_arch"
    if DECL_PAT.search(code):
        return "decl"
    if (
        name in ("kernel_type_12", "kernel_type_11", "auto_macro")
        and "ASCENDC_TPL" in code
    ):
        return "decl"
    if PREPROC.match(code):
        return "preproc"
    return "ref"


def scan_file(path: Path):
    hits = []
    try:
        in_block = False
        for i, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            code, in_block = strip_comments(line, in_block)
            for name, pat in SIGNALS.items():
                if pat.search(line):
                    # 命中的信号不在代码部分 => 只在注释中，统一标 comment
                    kind = classify(name, code) if pat.search(code) else "comment"
                    hits.append((i, name, kind, line.strip()[:150]))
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
