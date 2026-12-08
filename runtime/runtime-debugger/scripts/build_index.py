#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""代码符号索引：用 universal-ctags 为代码目录生成 tags 索引（C/C++ 符号 + 行号）。

定位函数/类/结构体/宏的定义时，先在 tags 里 grep 符号名直接拿到 文件:行号
再精读，避免对整个大型代码仓做全量扫描——对 CANN Runtime/TSCH 这类大型
C/C++ 工程尤其省时省 token。

ctags 未安装时优雅跳过（打印提示并以退出码 0 返回），不阻断后续分析。
零第三方依赖，纯标准库。

用法：
    python build_index.py <代码目录> [--ctags CTAGS_BIN] [--timeout 秒]

示例：
    python build_index.py /path/to/cann/runtime
    # 生成 /path/to/cann/runtime/tags

tags 为 TSV 格式：符号名<TAB>所在文件<TAB>定位<TAB>类型 line:行号
查询示例：grep -P "^rtMalloc\t" /path/to/cann/runtime/tags
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def build_index(code_dir: Path, ctags_bin: str = "ctags", timeout: int = 1800) -> int:
    """生成 tags。返回 0 成功 / 1 失败 / 2 ctags 不可用（跳过，按成功对待）。"""
    if not code_dir.is_dir():
        print(f"[error] 不是目录：{code_dir}", file=sys.stderr)
        return 1

    resolved = shutil.which(ctags_bin) or (
        ctags_bin if Path(ctags_bin).is_file() else None
    )
    if not resolved:
        print(
            f"[skip] 未找到 ctags（--ctags={ctags_bin}）；跳过索引，分析仍可进行。\n"
            f"       安装：Linux `yum/apt install universal-ctags`，"
            f"Windows `winget install --id UniversalCtags.Ctags -e`"
        )
        return 2

    try:
        proc = subprocess.run(
            [resolved, "-R", "--languages=C,C++", "--fields=+n", "-f", "tags", "."],
            cwd=str(code_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"[fail] ctags 超时（>{timeout}s）：{code_dir}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"[fail] 执行 ctags 出错：{e}", file=sys.stderr)
        return 1

    if proc.returncode == 0:
        tags = code_dir / "tags"
        size = tags.stat().st_size if tags.exists() else 0
        print(f"[done] 已生成 {tags}（{size} bytes）")
        return 0
    print(
        f"[fail] ctags 退出码 {proc.returncode}：{proc.stderr.strip()[:300]}",
        file=sys.stderr,
    )
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="为代码目录生成 ctags 符号索引")
    ap.add_argument("code_dir", help="要建索引的代码目录")
    ap.add_argument("--ctags", default="ctags", help="ctags 可执行文件（默认 ctags）")
    ap.add_argument("--timeout", type=int, default=1800, help="超时秒数（默认 1800）")
    args = ap.parse_args()

    rc = build_index(Path(args.code_dir).resolve(), args.ctags, args.timeout)
    # ctags 不可用（2）按"跳过、不阻断"处理，返回 0
    return 0 if rc in (0, 2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
