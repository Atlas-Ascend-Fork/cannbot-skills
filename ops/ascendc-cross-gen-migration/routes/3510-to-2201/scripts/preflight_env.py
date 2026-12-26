#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""环境预检：CANN、Python 依赖、构建工具与 vendor 库。

用法：
    python3 scripts/preflight_env.py [--json] [--runner aclnn|pytest] [--strict]

输出：
    - 每项检查的状态与建议；
    - 末尾 BLOCKING 列表（为空表示没有硬性缺失）；
    - --json 时输出机器可读结果。

--workdir 会在指定目录创建并清理临时目录以验证重命名，不修改系统环境。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _cmd(name: str) -> str | None:
    return shutil.which(name)


def _module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _env(name: str) -> str | None:
    v = os.environ.get(name)
    return v if v else None


def check(
    runner="aclnn", installed=False, modules=(), workdir=None, expected_opp=None
) -> dict:
    rows = []

    def add(item: str, ok: bool, detail: str, fix: str = ""):
        rows.append({"item": item, "ok": ok, "detail": detail, "fix": fix})

    # CANN
    cann_home = _env("ASCEND_HOME_PATH") or _env("ASCEND_TOOLKIT_HOME")
    add(
        "CANN toolkit",
        bool(cann_home and os.path.isdir(cann_home)),
        cann_home or "ASCEND_HOME_PATH/ASCEND_TOOLKIT_HOME 未设置",
        "source <cann>/set_env.sh",
    )
    add(
        "ASCEND_OPP_PATH",
        os.path.isdir(_env("ASCEND_OPP_PATH") or ""),
        _env("ASCEND_OPP_PATH") or "未设置",
        "source <cann>/set_env.sh",
    )

    # build tools
    if expected_opp:
        same = os.path.realpath(expected_opp) == os.path.realpath(
            _env("ASCEND_OPP_PATH") or ""
        )
        add("OPP 路径复核", same, str(expected_opp), "检查 SDK 重载是否重置了隔离目录")
    if workdir:
        try:
            with tempfile.TemporaryDirectory(dir=workdir) as tmp:
                source = Path(tmp) / "stage"
                target = Path(tmp) / "cache"
                source.mkdir()
                target.mkdir()
                (source / "item").mkdir()
                (source / "item").rename(target / "item")
            add("跨目录重命名", True, str(workdir))
        except OSError as exc:
            add(
                "跨目录重命名",
                False,
                str(exc),
                "检查沙箱权限和解包目录，或预置可核验的离线依赖",
            )
    for cmd in ("cmake", "cpack", "bash", "flock", "timeout", "sha256sum"):
        p = _cmd(cmd)
        add(f"命令 {cmd}", bool(p), p or "未找到", "安装或加入 PATH")

    # python modules
    mods = {
        "torch": "PyTorch（跑仓库 pytest 时必需）",
        "torch_npu": "torch_npu（NPU 侧 API/测试）",
        "pytest": "pytest（仓库用例）",
        "pandas": "pandas（部分用例的数据表格）",
        "numpy": "numpy（直调 harness 必需）",
        "tensorflow": "tensorflow（按实际测试依赖选用）",
        "ml_dtypes": "ml_dtypes（实际使用 bf16 时验证数值语义）",
    }
    required = {"numpy"} | set(modules)
    if runner == "pytest":
        required.update(("torch", "torch_npu", "pytest"))
    for m in modules:
        mods.setdefault(m, "本次测试指定依赖")
    for m, why in mods.items():
        ok = _module(m)
        add(
            f"Python 模块 {m}",
            ok,
            why if ok else f"缺失：{why}",
            "检查选用的解释器和兼容的离线依赖，核对真实数值映射",
        )

    # vendor library
    vendor = _env("ASCEND_CUSTOM_OPP_PATH") or ""
    libs = []
    if installed:
        for entry in vendor.split(os.pathsep):
            lib = Path(entry) / "op_api/lib/libcust_opapi.so"
            if entry and lib.is_file():
                libs.append(str(lib))
    add(
        "vendor libcust_opapi.so",
        not installed or len(libs) == 1,
        "构建前跳过" if not installed else ", ".join(libs) or "未找到",
        "source <vendor>/bin/set_env.bash 或设置 LD_LIBRARY_PATH",
    )

    # optional npu-smi
    smi = _cmd("npu-smi")
    add("npu-smi", bool(smi), smi or "未找到（无 NPU 时可忽略）", "确认设备驱动")

    cpus = os.cpu_count() or 1
    omp = _env("OMP_NUM_THREADS")
    add(
        "CPU 校验线程",
        cpus < 64 or bool(omp),
        f"{cpus} 核（OMP_NUM_THREADS={omp or '未设'}）"
        + (
            "；高核数宿主机跑 PyTorch CPU 标杆建议设 OMP_NUM_THREADS=8 或 torch.set_num_threads(8~16) 防 OpenMP 竞争超时"
            if cpus >= 64 and not omp
            else ""
        ),
        "export OMP_NUM_THREADS=8",
    )
    pip_iso = _env("PIP_NO_BUILD_ISOLATION")
    pip_trap = pip_iso in ("1", "true", "True", "yes")
    add(
        "离线 pip 隔离配置",
        not pip_trap,
        (
            "检测到 PIP_NO_BUILD_ISOLATION=1（pip 布尔反转：1 表示启用隔离！离线禁用须设为 0 或配 PIP_NO_INDEX=1 + PIP_FIND_LINKS）"
            if pip_trap
            else (
                f"PIP_NO_BUILD_ISOLATION={pip_iso}"
                if pip_iso
                else "未设置（离线遇 pip wheel 阻塞时设 PIP_NO_BUILD_ISOLATION=0）"
            )
        ),
        "export PIP_NO_BUILD_ISOLATION=0",
    )

    bisheng_bin = _cmd("bisheng")
    if bisheng_bin:
        try:
            proc = subprocess.run(
                [bisheng_bin, "-x", "c++", "-fsyntax-only", "-"],
                input="#include <cstdint>\n#include <cstdlib>\nint main(){return 0;}\n",
                text=True,
                capture_output=True,
                timeout=10,
            )
            cxx_ok = proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            cxx_ok = False
        cxx_fix = "检查 C++ 标准库头文件"
        cxx_detail = "OK"
        if not cxx_ok:
            cands = (
                sorted(Path("/usr/include/c++").glob("*"))
                if Path("/usr/include/c++").is_dir()
                else []
            )
            good = [p for p in cands if (p / "cstdint").is_file()]
            if good:
                ver = good[-1].name
                arch_inc = f"/usr/include/aarch64-linux-gnu/c++/{ver}"
                cpath_val = (
                    f"{good[-1]}:{arch_inc}"
                    if Path(arch_inc).is_dir()
                    else str(good[-1])
                )
                cxx_fix = f"export CPATH={cpath_val}${{CPATH:+:$CPATH}}"
                cxx_detail = f"bisheng 找不到 <cstdint>（常见于宿主存在残缺高版本 GCC 目录）；建议 {cxx_fix}"
            else:
                cxx_detail = "bisheng 找不到 <cstdint>/<cstdlib>；检查 libstdc++-dev 安装或 CPATH"
        add("bisheng C++ 头文件", cxx_ok, cxx_detail, cxx_fix)
    optional = {
        "npu-smi",
        "CPU 校验线程",
        "离线 pip 隔离配置",
        "bisheng C++ 头文件",
    } | {f"Python 模块 {m}" for m in mods if m not in required}
    blocking = [r["item"] for r in rows if not r["ok"] and r["item"] not in optional]
    return {"runner": runner, "rows": rows, "blocking": blocking}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 2 on a blocking check")
    ap.add_argument("--runner", choices=("aclnn", "pytest"), default="aclnn")
    ap.add_argument("--installed", action="store_true")
    ap.add_argument("--require", action="append", default=[], metavar="MODULE")
    ap.add_argument(
        "--workdir", type=Path, help="test temporary cross-directory rename here"
    )
    ap.add_argument("--expected-opp", type=Path)
    args = ap.parse_args()
    res = check(
        args.runner, args.installed, args.require, args.workdir, args.expected_opp
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("| 检查项 | 状态 | 说明/建议 |")
        print("|---|---|---|")
        for r in res["rows"]:
            print(f"| {r['item']} | {'OK' if r['ok'] else 'MISSING'} | {r['detail']} |")
        print()
        if res["blocking"]:
            print("BLOCKING:", ", ".join(res["blocking"]))
        else:
            print("BLOCKING: none")
    return 2 if args.strict and res["blocking"] else 0


if __name__ == "__main__":
    sys.exit(main())
