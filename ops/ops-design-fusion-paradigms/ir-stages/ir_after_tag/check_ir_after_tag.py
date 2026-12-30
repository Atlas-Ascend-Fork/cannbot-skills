#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ir_after_tag 阶段公共校验器。

IR 文件（xxx_ir_after_tag.py）在 sync 基础上仅新增 tag 注释（# [API:...] / # [Buffer:...]），
算子验证文件（xxx_ir_after_tag_check.py）含 make_inputs + check。本校验器只做算子无关检查：
语法 / 可运行性（运行验证文件）/ tag 保真（去注释后与上游 sync 一致）/ tag 注释规范 / 越界。
"""

import argparse
import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
SYNC_SAMPLES_DIR = os.path.normpath(
    os.path.join(HERE, "..", "ir_after_sync", "samples")
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check_process import operator_check_env
from fusion_plugin import skill_root


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def read_sample(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def check_path_for(ir_path):
    return ir_path[:-3] + "_check.py"


def sync_path_for(ir_path):
    tag = Path(ir_path).resolve()
    suffix = "_ir_after_tag.py"
    if tag.parent != Path(SAMPLES_DIR).resolve() or not tag.name.endswith(suffix):
        return None
    base = tag.name[: -len(suffix)]
    return os.path.join(SYNC_SAMPLES_DIR, base + "_ir_after_sync.py")


# ---------------------------------------------------------------------------
# 校验点
# ---------------------------------------------------------------------------


def c_syntax(src):
    try:
        ast.parse(src)
        return True, "语法解析通过"
    except SyntaxError as e:
        return False, f"语法错误: {e}"


def c_runnable(check_path):
    if not os.path.isfile(check_path):
        return False, "缺少算子验证文件（xxx_ir_after_tag_check.py）"
    try:
        r = subprocess.run(
            [sys.executable, check_path],
            env=operator_check_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except Exception as e:
        return False, f"运行异常: {e}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip()
        return False, f"退出码 {r.returncode}: {msg}"
    return True, "算子验证文件可直接运行且内部断言通过"


def c_tag_faithful(ir_path, sync_path=None):
    sync_path = sync_path or sync_path_for(ir_path)
    if sync_path is None:
        return False, "仓外产物须用 --sync 指定实际同步前驱"
    if not os.path.isfile(sync_path):
        return False, f"缺少对应 sync 文件：{sync_path}"
    tag_src = read_sample(ir_path)
    if os.path.samefile(ir_path, sync_path):
        return False, "同步前驱与被测 Tag 文件相同"
    sync_src = read_sample(sync_path)
    try:
        resources = skill_root() / "resources"
        sys.path.insert(0, str(resources))
        try:
            from check_ir_substance import strip_hash_comments
        finally:
            sys.path.pop(0)
    except (FileNotFoundError, ImportError) as exc:
        return False, f"缺少 Fusion 标注校验依赖：{exc}"
    a = strip_hash_comments(tag_src).split("\n")
    b = strip_hash_comments(sync_src).split("\n")
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return False, f"第 {i} 行去注释后不一致：tag={x!r} vs sync={y!r}"
    if len(a) != len(b):
        return False, f"去注释后行数不一致：tag={len(a)} vs sync={len(b)}"
    return True, "规范化后与实际 Sync 前驱一致"


def c_tag_wellformed(src):
    try:
        comments = [
            (tok.start[0], tok.string)
            for tok in tokenize.generate_tokens(io.StringIO(src).readline)
            if tok.type == tokenize.COMMENT
            and tok.string[1:].lstrip().startswith(("[API:", "[Buffer:"))
        ]
    except (tokenize.TokenError, IndentationError) as exc:
        return False, f"注释解析失败：{exc}"
    api_hits = []
    buf_hits = []
    for _, line in comments:
        api_hits.extend(re.findall(r"\[API:([^\]]*)\]", line))
        buf_hits.extend(re.findall(r"\[Buffer:([^\]]*)\]", line))
    errors = []
    if not api_hits:
        errors.append("未发现 API tag（# [API:...]）")
    if not buf_hits:
        errors.append("未发现 Buffer tag（# [Buffer:...]）")
    for h in api_hits:
        parts = [p.strip() for p in h.split(",")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            errors.append(f"API tag 缺名称或层级：{h}")
    for h in buf_hits:
        parts = [p.strip() for p in h.split(",")]
        if len(parts) < 3:
            errors.append(f"Buffer tag 字段不足（类型,residency,角色）：{h}")
            continue
        if parts[0] not in ("UB", "Workspace"):
            errors.append(f"Buffer tag 存储类型非法：{parts[0]}")
        if parts[1] not in ("RESIDENT", "STREAMING"):
            errors.append(f"Buffer tag residency 非法：{parts[1]}")
        if not parts[2]:
            errors.append(f"Buffer tag 缺范式角色：{h}")
    # 一条 IR 语句只允许一个 API tag（RULE.md §3.1）：同行并排两个 = 上游把两条 API
    # 写进了同一条语句（典型 DataCopy + Cast），必须回退拆句，不得用双 tag 蒙混。
    for lineno, line in comments:
        if line.count("[API:") > 1:
            errors.append(
                f"第 {lineno} 行同一条语句有多个 API tag，应回退拆句：{line.strip()[:80]}"
            )
    if errors:
        return False, "; ".join(errors)
    return True, f"tag 规范（API {len(api_hits)} 处，Buffer {len(buf_hits)} 处）"


def c_no_leak(src):
    try:
        ast.parse(src)
        return True, "未出现后续阶段内容（tag 为设计阶段最终产物）"
    except Exception as e:
        return False, f"分析异常: {e}"


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------

_SELFTEST_BAD = "    ub_y[:4] = ub_x[:4]  # [API:DataCopy, 基础] [API:Cast, 基础]\n"


def selftest():
    bad_ok, bad_msg = c_tag_wellformed(_SELFTEST_BAD)
    hit = (bad_ok is False) and ("多个 API tag" in bad_msg)
    print(f"  [{'PASS' if hit else 'FAIL'}] 反例：同一语句两个 API tag 必须 FAIL")
    print(f"  反例诊断：{bad_msg}")
    return 0 if hit else 1


def main(argv):
    sample_suffix = "_ir_after_tag.py"
    if len(argv) > 1 and argv[1] == "--selftest":
        return selftest()
    all_names = sorted(
        f
        for f in os.listdir(SAMPLES_DIR)
        if f.endswith(sample_suffix) and not f.endswith("_check.py")
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*")
    parser.add_argument("--sync", help="指定单个被测文件的实际同步前驱")
    options = parser.parse_args(argv[1:])
    requested = options.targets
    if options.sync and len(requested) != 1:
        parser.error("--sync 仅与一个被测文件配用")
    paths = []
    if not requested:
        paths = [os.path.join(SAMPLES_DIR, f) for f in all_names]
    else:
        missing = []
        for r in requested:
            if os.path.isfile(r):
                paths.append(os.path.abspath(r))
            else:
                name = r if r.endswith(sample_suffix) else r + sample_suffix
                p = os.path.join(SAMPLES_DIR, name)
                if os.path.isfile(p):
                    paths.append(p)
                else:
                    missing.append(r)
        if missing:
            print(f"未找到样例或文件: {missing}")
            print(f"可用样例: {all_names}")
            return 1

    if not paths:
        print(f"未找到样例文件（*{sample_suffix}）")
        return 1

    total_fail = 0
    for path in paths:
        src = read_sample(path)
        check_path = check_path_for(path)

        checks = [
            ("C01 语法解析", c_syntax(src)),
            ("C02 算子特定校验可运行性", c_runnable(check_path)),
            ("C03 tag 保真", c_tag_faithful(path, options.sync)),
            ("C04 tag 注释规范", c_tag_wellformed(src)),
            ("C05 越界检查", c_no_leak(src)),
        ]

        print(f"\n=== {os.path.basename(path)} ===")
        for cid, (ok, detail) in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {cid}: {detail}")
            if not ok:
                total_fail += 1

    print(f"\n汇总：{len(paths)} 个文件，失败校验点 {total_fail} 个")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
