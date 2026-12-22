# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""独立目录下的接口清单、只读安装、静态与调度验证。"""

import ast
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/new_operator"
EXAMPLES = ROOT / "assets/examples"


def run(script, *args, ok=True, stdin=None):
    proc = subprocess.run(
        [sys.executable, "-IB", script, *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def test_relocated_readonly_skill(tmp_path, monkeypatch):
    install = tmp_path / "安装目录" / "toolkit"
    project = tmp_path / "用户目录" / "project"
    project.mkdir(parents=True)
    monkeypatch.chdir(project)
    monkeypatch.setenv("OPMODEL_WORKSPACE", str(project))
    monkeypatch.setenv("OPMODEL_SKILL_DIR", str(install))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    shutil.copytree(
        ROOT, install, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    paths = [install, *install.rglob("*")]
    try:
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        script = install / "scripts"
        uses = json.loads(run(script / "check_interfaces.py", "--list"))
        assert "accel_model.app.case.native_case:run_native_case" in uses
        assert (
            "accel_model.optimize.graph.global_search.search_runner:search_joint_vf"
            in uses
        )
        design = script / "new_operator/validate_design.py"
        run(design, "init", "plan", "--semantics", "-", stdin="输出等于两个输入之和")
        template = install / "assets/templates/design/contract.yaml"
        assert Path("plan/contract.yaml").read_bytes() == template.read_bytes()
        run(design, "init", tmp_path / "outside", ok=False)
        assert not (tmp_path / "outside").exists()
        case = install / "assets/examples/lower-bound/copy.yaml"
        result = json.loads(run(script / "lower_bound/estimate.py", case))
        assert result["lower_bound_cycles"] > 0
        run(script / "new_operator/validate.py", install / "assets/examples/matmul")
        assert set(install.rglob("*")) == set(paths[1:])
    finally:
        for path in paths:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def test_offline_interface_inventory(tmp_path):
    # -S 排除当前环境的第三方包，打包前也能列出导入契约。
    script = ROOT / "scripts/check_interfaces.py"
    cmd = [sys.executable, "-ISB", script]
    inventory = json.loads(subprocess.check_output([*cmd, "--list"], text=True))
    absent = subprocess.run(cmd, capture_output=True, text=True)
    assert absent.returncode == 1
    report = json.loads(absent.stdout)
    assert report["version"] is None and report["checked"] == len(inventory)
    assert report["missing"]["accel_model.app.cli.graph_search"]["uses"]


@pytest.mark.parametrize("model", ["matmul", "physical"])
def test_dag_and_missing_definition(tmp_path, copy_example, model):
    directory = tmp_path / "model"
    copy_example(EXAMPLES / model, directory)
    assert "PASS" in run(SCRIPTS / "validate.py", directory)
    dag = directory / "definition/dag.yaml"
    dag.unlink()
    assert "dag.yaml" in run(SCRIPTS / "validate.py", directory, ok=False)


def test_physical_bindings_are_stage_local(tmp_path, copy_example):
    directory = tmp_path / "model"
    copy_example(EXAMPLES / "physical", directory)
    dag = directory / "definition/dag.yaml"
    # rows 是 Cube 程序的绑定。Vector 不能引用这个名字。
    assert "vf_cycles" in dag.read_text()
    dag.write_text(dag.read_text().replace("vf_cycles", "rows"))
    assert "rows" in run(SCRIPTS / "validate.py", directory, ok=False)


def test_verify_workload_against_independent_counts(tmp_path):
    model = EXAMPLES / "matmul"
    scenarios = model / "scenarios.yaml"
    result = run(SCRIPTS / "verify.py", model, "--scenarios", scenarios)
    assert "PASS: two" in result and "PASS: trace_first_event" in result
    assert list(tmp_path.glob("verify-*/trace.json"))
    cases = yaml.safe_load(scenarios.read_text())
    cases[-1]["overrides"]["num_groups"] += 1
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cases))
    assert "FAIL" in run(SCRIPTS / "verify.py", model, "--scenarios", bad, ok=False)


def test_vf_example_full_and_tail(tmp_path):
    for n in (1, 64):
        out = tmp_path / f"vf-{n}"
        run(SCRIPTS / "prepare_vf_example.py", "--output", out, "--elements", str(n))
        request = json.loads((out / "code.json").read_text())
        assert request["invocation"]["shape"] == [n, 1]
        assert request["invocation"]["ub_offsets"]["y@0"] == max(32, n * 4)
        assert (out / "input.cpp").is_file() and not (out / "device.o").exists()
        run(
            SCRIPTS / "prepare_vf_example.py",
            "--output",
            out,
            "--elements",
            str(n),
            ok=False,
        )


def test_packaged_examples_and_documentation(tmp_path):
    # 入口可从任意用户目录运行。语法检查不执行含用户变量的文档片段。
    for file in (ROOT / "assets").rglob("*.yaml"):
        assert isinstance(yaml.safe_load(file.read_text()), (dict, list)), file
    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for relative in re.findall(r"\$OPMODEL_SKILL_DIR/([\w./-]+)", text):
            resource = (ROOT / relative).resolve()
            assert resource.is_relative_to(ROOT) and resource.exists(), (path, relative)
        for lang, block in re.findall(
            r"^```(bash|python|yaml)\n(.*?)^```", text, re.M | re.S
        ):
            if lang == "yaml":
                yaml.safe_load(block)
            elif lang == "python":
                ast.parse(block, filename=str(path))
            else:
                result = subprocess.run(
                    ["bash", "-n"], input=block, capture_output=True, text=True
                )
                assert result.returncode == 0, (path, result.stderr)
