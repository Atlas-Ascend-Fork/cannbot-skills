#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从现有 wheel 和本地依赖目录验收只读 Skill，产物保存在指定的新目录。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read_only(root):
    for path in (root, *root.rglob("*")):
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", type=Path, required=True, help="已打包的可信 opmodel wheel"
    )
    parser.add_argument(
        "--wheelhouse", type=Path, required=True, help="离线依赖目录，含 pytest 及依赖"
    )
    parser.add_argument("--work", type=Path, required=True, help="Skill 以外的新目录")
    args = parser.parse_args()
    wheel = args.wheel.resolve()
    packages = args.wheelhouse.resolve()
    work = args.work.resolve()
    if (
        not wheel.is_file()
        or not wheel.name.lower().startswith("opmodel-")
        or wheel.suffix != ".whl"
    ):
        parser.error("请指定已有的 opmodel wheel 文件")
    if not packages.is_dir():
        parser.error("找不到 wheelhouse")
    if work.exists() or work.is_relative_to(ROOT) or work.is_relative_to("/tmp"):
        parser.error("--work 必须是 Skill 和系统临时目录以外的新目录")
    work.mkdir(parents=True)
    home, temp, project = work / "home", work / "scratch", work / "project"
    for directory in (home, temp, project):
        directory.mkdir()
    skill = work / "ops-opmodel-toolkit"
    shutil.copytree(
        ROOT,
        skill,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git"),
    )
    read_only(skill)
    envdir = work / "venv"
    python = envdir / "bin/python"
    env = dict(
        PATH=f"{python.parent}:/usr/bin:/bin",
        HOME=str(home),
        LANG="C.UTF-8",
        TMPDIR=str(temp),
        TEMP=str(temp),
        TMP=str(temp),
        PYTHONDONTWRITEBYTECODE="1",
        OPMODEL_SKILL_DIR=str(skill),
        OPMODEL_WORKSPACE=str(project),
        PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        wheel=wheel.name,
        sha256=digest,
        python=platform.python_version(),
        platform=platform.platform(),
        status="running",
        checks={},
    )
    output = work / "acceptance.json"

    def run(name, *args):
        log = work / (name + ".log")
        with log.open("w") as stream:
            result = subprocess.run(
                args, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        print(name, result.returncode, log, flush=True)
        report["checks"][name] = dict(exit_code=result.returncode, log=log.name)
        if result.returncode:
            report["status"] = "failed"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return result.returncode == 0

    if not run("venv", sys.executable, "-IB", "-m", "venv", envdir):
        return 1
    pip = [python, "-IB", "-m", "pip", "--isolated", "--no-cache-dir"]
    if not run(
        "install",
        *pip,
        "install",
        "--no-index",
        "--only-binary=:all:",
        "--find-links",
        packages,
        wheel,
        "pytest",
    ):
        return 1
    run("dependencies", *pip, "check")
    run("versions", *pip, "freeze")
    run("smoke", python, "-IB", skill / "tests/smoke.py", "--work", work / "smoke")
    run(
        "pytest",
        python,
        "-IB",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-q",
        "--tb=short",
        skill / "tests",
    )
    if report["status"] == "running":
        report["status"] = "passed"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Report:", output)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
