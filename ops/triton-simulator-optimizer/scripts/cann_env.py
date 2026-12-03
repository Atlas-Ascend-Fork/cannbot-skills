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
"""CANN 安装定位与版本指纹的唯一实现。

`collect.sh`（写 capture_status）、`dispatch_probe.py`（写矩阵）与 `build_sim_index.py`
（写 sim_index）都记录 `cann_version`，跨轮 comparability 直接比对它。三处若口径不同，
会出现「同一环境被判不可比」或「不同 CANN 被判可比」。

统一规则：
1. 优先 `ASCEND_HOME_PATH`，显式路径无效时不静默回落到另一安装；
2. 根目录解析软链，版本指纹取安装元数据的内容哈希，不取目录名或绝对路径；
3. 无安装元数据、元数据不可读或无法识别版本时返回 `unknown`，禁止跨轮复用。
"""

import argparse
import glob
import hashlib
import os
from pathlib import Path
import re


FINGERPRINT_PREFIX = "cann-metadata-v1:"
_METADATA_PATHS = (
    "version.info",
    "compiler/version.info",
    "runtime/version.info",
    "opp/version.info",
    "ascend_toolkit_install.info",
    "ascend_all_cann_install.info",
)
_ARCH_METADATA = (
    "*-linux/version.info",
    "*-linux/ascend_toolkit_install.info",
    "*-linux/ascend_all_cann_install.info",
)
_VERSION_LINE = re.compile(rb"(?im)^[ \t]*version[ \t]*=[ \t]*[\"']?\d")


def _version_key(name: str):
    """自然序 key：数字段按整数比较（cann-9.2.0 < cann-9.10.0）。"""
    parts = []
    for chunk in name.replace("_", ".").replace("-", ".").split("."):
        if chunk.isdigit():
            parts.append((0, int(chunk), ""))
        else:
            parts.append((1, 0, chunk))
    return parts


def resolve_cann_home(env=None) -> str:
    """返回存在的 CANN 真实根目录；无效的显式路径不触发自动回落。"""
    source = os.environ if env is None else env
    home = (source.get("ASCEND_HOME_PATH") or "").strip()
    try:
        if not home:
            candidates = [
                path
                for path in glob.glob("/usr/local/Ascend/cann-*")
                if Path(path).is_dir()
            ]
            if not candidates:
                return ""
            home = max(candidates, key=lambda p: _version_key(os.path.basename(p)))
        resolved = Path(home).resolve(strict=True)
        return str(resolved) if resolved.is_dir() else ""
    except (OSError, RuntimeError):
        return ""


def cann_version_tag(env=None) -> str:
    """安装元数据指纹：包含版本及构建内容，同安装别名不影响结果。"""
    home = resolve_cann_home(env)
    if not home:
        return "unknown"
    root = Path(home)
    try:
        paths = {root / relative for relative in _METADATA_PATHS}
        for pattern in _ARCH_METADATA:
            paths.update(root.glob(pattern))
        digest = hashlib.sha256()
        identified = False
        for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
            if not path.exists() and not path.is_symlink():
                continue
            content = path.read_bytes()
            if not content.strip():
                return "unknown"
            identified = identified or bool(_VERSION_LINE.search(content))
            relative = path.relative_to(root).as_posix().encode("utf-8")
            # 路径只取包内相对位置；内容含 timestamp/构建字段，避免同版本号异构建碰撞。
            digest.update(len(relative).to_bytes(4, "big"))
            digest.update(relative)
            digest.update(hashlib.sha256(content).digest())
    except OSError:
        return "unknown"
    return FINGERPRINT_PREFIX + digest.hexdigest() if identified else "unknown"


def main():
    """共享 CLI：供 shell 解析安装目录和读取版本指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolve-home", action="store_true", help="输出存在的真实安装目录"
    )
    parser.add_argument("--home", help="显式指定安装目录；无效路径返回 unknown")
    args = parser.parse_args()
    if args.home is not None and not args.home.strip():
        print("" if args.resolve_home else "unknown")
        return
    env = None if args.home is None else {"ASCEND_HOME_PATH": args.home}
    print(resolve_cann_home(env) if args.resolve_home else cann_version_tag(env))


if __name__ == "__main__":
    main()
