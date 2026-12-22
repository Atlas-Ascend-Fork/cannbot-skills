#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从随附脚本和文档提取实际使用的 OpModel 导入项，检查当前环境。"""

import argparse
import ast
from collections import defaultdict
from importlib import import_module, metadata, util
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def requirements():
    uses = defaultdict(set)

    def record(name, path):
        if name.startswith("accel_model."):
            uses[name].add(str(path.relative_to(ROOT)))

    for folder in ("scripts", "assets/examples", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    for alias in node.names:
                        record(f"{node.module}:{alias.name}", path)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        record(alias.name, path)

    # 文档片段可能含省略号或参数占位符，只检查完整的导入语句及模块命令。
    for path in sorted((ROOT / "references").rglob("*.md")):
        doc = path.read_text(encoding="utf-8")
        for name in re.findall(r"\s-m (accel_model(?:\.\w+)+)", doc):
            record(name, path)
        for match in re.finditer(
            r"^from (accel_model\.[\w.]+) import ([\w, ]+)$", doc, re.M
        ):
            for item in match[2].split(","):
                if item.strip():
                    record(f"{match[1]}:{item.split()[0]}", path)
    return uses


def graph_commands():
    """同名模块在不同发行包中可能提供不同的实验与回放选项。"""
    flags = ("--experiment", "--replay-pipeline", "--apply-domain-policy")
    try:
        result = subprocess.run(
            [sys.executable, "-IB", "-m", "accel_model.app.cli.graph_search", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc), missing=list(flags))
    if result.returncode:
        return dict(error=result.stderr.strip()[-500:], missing=list(flags))
    options = set(re.findall(r"--[\w-]+", result.stdout))
    return dict(missing=[flag for flag in flags if flag not in options])


def inspect_interfaces():
    uses = requirements()
    missing = {}
    for requirement, paths in sorted(uses.items()):
        name, _, attr = requirement.partition(":")
        try:
            module = import_module(name)
            if attr:
                getattr(module, attr)
        except Exception as exc:
            missing[requirement] = {
                "error": f"{type(exc).__name__}: {exc}",
                "uses": sorted(paths),
            }
    try:
        version = metadata.version("opmodel")
    except metadata.PackageNotFoundError:
        version = None
    spec = util.find_spec("accel_model")
    return dict(
        version=version,
        python=sys.version.split()[0],
        origin=spec.origin if spec else None,
        checked=len(uses),
        missing=missing,
        graph_search=graph_commands() if spec else {"error": "accel_model missing"},
        optional_z3=util.find_spec("z3") is not None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="只列所需接口与调用位置，无须安装 OpModel"
    )
    args = parser.parse_args()
    if args.list:
        result = {name: sorted(paths) for name, paths in requirements().items()}
    else:
        result = inspect_interfaces()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if not args.list and (
        not result["version"]
        or result["missing"]
        or result["graph_search"].get("missing")
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
