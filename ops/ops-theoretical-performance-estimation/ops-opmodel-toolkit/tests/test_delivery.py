# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""核对阶段设计、正式声明和最终交付，仿真使用随附 MatMul 示例。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from test_design import approve, data, populate


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
COMPARE = SCRIPTS / "new_operator/check_consistency.py"
DELIVER = SCRIPTS / "shared/validate_delivery.py"


def call(script, *args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-B", script, *args], capture_output=True, text=True
    )
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


@pytest.fixture
def model(root):
    populate(root, data())
    approve(root)
    operator = root.parent / "model"
    (operator / "definition").mkdir(parents=True)
    (operator / "optimize").mkdir()
    stages = ["mean", "center"]
    files = dict(
        semantic=dict(
            tensors=[
                dict(name=n, dtype="fp32", role=r, shape=["N"])
                for n, r in [("x", "input"), ("y", "output")]
            ],
            operations=[dict(name=s) for s in stages],
            outputs=[dict(tensor="y", version=0)],
        ),
        workload=dict(parameters=dict(required=["N"], defaults={})),
        split=dict(task_space=dict(axes=[dict(name="n")])),
        operator=dict(
            hardware="device",
            run=dict(split_strategy=dict(rule="round")),
            params=dict(tile=2),
            buffers=[dict(name="temp", mem="UB", bytes=4, slots=1)],
            pipeline=dict(
                phases=[stages],
                dataflow=[
                    {
                        "from": "mean",
                        "to": "center",
                        "output": "m",
                        "input": "m",
                        "offset": 0,
                    }
                ],
            ),
        ),
        dag=dict(
            task_graph=dict(
                nodes=stages,
                edges=[{"from": "mean", "to": "center", "value": "m"}],
                implementation={s: [s] for s in stages},
            ),
            kernels={
                s: dict(body=[dict(loop=dict(body=[dict(vec={})]))]) for s in stages
            },
        ),
        costs=dict(source="test"),
        search=dict(budget=dict(max_candidates=3)),
    )
    for name, obj in files.items():
        path = (
            operator
            / ("optimize" if name == "search" else "definition")
            / (name + ".yaml")
        )
        path.write_text(yaml.safe_dump(obj))
    return operator


def test_compare_approved_template(root, model):
    assert "七文件" in call(COMPARE, root, model, "--template", "serial")
    assert "--template" in call(COMPARE, root, model, ok=False)
    (model / "definition/split.yaml").unlink()
    assert "split.yaml" in call(COMPARE, root, model, "--template", "serial", ok=False)


@pytest.mark.parametrize(
    "file,replace,reason",
    [
        ("semantic", lambda d: d["tensors"][0].update(dtype="fp16"), "x.dtype"),
        ("semantic", lambda d: d.update(outputs=[]), "语义输出"),
        ("workload", lambda d: d["parameters"].update(required=["M"]), "workload"),
        ("split", lambda d: d["task_space"]["axes"][0].update(name="other"), "axes"),
        ("operator", lambda d: d.update(hardware="changed"), "hardware"),
        ("operator", lambda d: d["params"].update(tile=5), "params.tile"),
        ("operator", lambda d: d["buffers"][0].update(slots=2), "temp.slots"),
        ("operator", lambda d: d["pipeline"]["dataflow"][0].update(offset=1), "偏移"),
        ("dag", lambda d: d["task_graph"].update(edges=[]), "任务图依赖"),
        (
            "dag",
            lambda d: d["task_graph"]["edges"][0].update(value="wrong"),
            "任务图依赖",
        ),
        (
            "dag",
            lambda d: d["kernels"]["center"].update(body=[dict(move={})]),
            "instructions",
        ),
        ("costs", lambda d: d.update(source="changed"), "source"),
        ("search", lambda d: d["budget"].update(max_candidates=9), "max_candidates"),
    ],
)
def test_mismatched_model(root, model, file, replace, reason):
    path = model / ("optimize" if file == "search" else "definition") / (file + ".yaml")
    obj = yaml.safe_load(path.read_text())
    replace(obj)
    path.write_text(yaml.safe_dump(obj))
    assert reason in call(COMPARE, root, model, "--template", "parallel", ok=False)


def document():
    # 合成交付，避免把真实算子或历史设计作为技能的运行依赖。
    lines = ["# 合成设计", "## 0. 交接结论", "部分可实现，平台组合仍需补证。"]
    counts = [4, 6, 3, 4, 0, 4]
    for chapter, sub in enumerate(counts, 1):
        lines.extend([f"## {chapter}. 范围", "保留算术和最终写回。"])
        for section in range(1, sub + 1):
            lines.append(f"### {chapter}.{section} 本节")
            lines.append("按核分配并检查有效宽度。")
            if (chapter, section) == (1, 2):
                lines += [
                    "| case_id | 输入 | 方案 | 边界 | 证据 |",
                    "|---|---|---|---|---|",
                    "| tail | 完整输入 | 基线 | 末块 | 未运行 |",
                ]
            if (chapter, section) == (2, 6):
                lines += ["~~~text", "取有效元素再写回", "~~~"]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "before,after,reason",
    [
        ("### 2.4 本节", "", "2.4"),
        ("### 4.1 本节", "### 4.2 本节", "4.1"),
        ("部分可实现", "TBD", "交接结论"),
        ("保留算术和最终写回。", "[材料](missing.md)", "缺少链接"),
        ("保留算术和最终写回。", "[原案](../%2Etmp/input.yaml)", "临时材料"),
        ("保留算术和最终写回。", "[正文](#不存在)", "无对应章节"),
        ("保留算术和最终写回。", "{稳定标识}", "占位符"),
        ("~~~text\n取有效元素再写回\n~~~", "只有阶段名", "伪代码"),
        ("### 6.4 本节\n按核分配并检查有效宽度。", "### 6.4 本节", "6.4"),
    ],
)
def test_reject_incomplete_delivery(tmp_path, before, after, reason):
    doc = tmp_path / "DESIGN.md"
    doc.write_text(document().replace(before, after))
    assert reason in call(DELIVER, doc, ok=False)


def test_conclusion_row_takes_precedence_over_status_explanations(tmp_path):
    path = tmp_path / "DESIGN.md"
    path.write_text(
        document().replace(
            "部分可实现，平台组合仍需补证。",
            "| 交接结论 | 部分可实现 |\n可开始实现与待补充设计含义不同。",
        )
    )
    assert "交付结构检查通过" in call(DELIVER, path)


def test_overview_cross_checks_cases_and_templates(tmp_path):
    index = tmp_path / "DESIGN.md"
    detail = tmp_path / "designs/primary/DESIGN.md"
    detail.parent.mkdir(parents=True)
    detail.write_text(document())
    overview = """# 多模板设计
## 范围与交接结论
部分可实现，保留缺口。
## 实现模板索引
| template_id 与修订 | 设计 | 差异 | VF | 范围 | 覆盖 case_id | 状态 |
|---|---|---|---|---|---|---|
| primary@1 | [实现](designs/primary/DESIGN.md) | 基线 | 无 | 给定输入 | tail | 待补证 |
## 分派与覆盖
只处理登记的输入。
## case 到设计与证据的映射
| case_id | 输入 | 分派 | 参数 | 证据 | 状态 |
|---|---|---|---|---|---|
| tail | 已知 | 规则 primary@1 | 保留 | 仿真 | 待核对 |
## 分派与回退
由调用方选择。
## 修订与交付核对
依据登记的输入核对。
"""
    index.write_text(overview)
    assert "未对照模型" in call(DELIVER, index)
    index.write_text(overview.replace("规则 primary@1", "规则 primary@2"))
    assert "未映射" in call(DELIVER, index, ok=False)
    index.write_text(overview)
    detail.write_text(document().replace("| tail |", "| different |"))
    assert "覆盖表" in call(DELIVER, index, ok=False)


def native_design(shape):
    """为独立夹具写出预期，不从待验的七文件反向填表。"""
    model = data()
    model["contract"] = dict(
        title="矩阵乘法",
        hardware=None,
        tolerance=None,
        rules=[],
        interface=[
            dict(name=n, role=r, shape=s, dtype="bf16", layout="连续")
            for n, r, s in [
                ("A", "input", "[M, K]"),
                ("B", "input", "[K, N]"),
                ("C", "output", "[M, N]"),
            ]
        ],
        steps=[
            dict(
                result="C",
                reads=["A", "B"],
                formula="sum(A[i,k]*B[k,j], k)",
                precision="fp32",
                rounding="累加完成后转换为 bf16",
            )
        ],
        checks=[
            dict(kind=k, input=x, expected=y, at="C")
            for k, x, y in [
                ("small", "[1,2] 乘 [2,3] 的列向量", "8"),
                ("boundary", "[0] 乘 [5]", "0"),
                ("counterexample", "[1,-1] 乘 [3,2] 的列向量", "1"),
            ]
        ],
    )
    model["candidates"]["candidates"] = [
        dict(
            model["candidates"]["candidates"][0],
            algorithm="分块矩阵乘法",
            storage="片上面板",
        )
    ]
    model["candidates"]["single_reason"] = "对照给定夹具的固定声明"
    model["topology"] = dict(
        stages=[dict(id="C1", steps=["C"], reads=["A", "B"], writes=["C"], after=[])],
        cross_task=[],
    )
    profile = "ascend_950DT"
    model["partition"] = dict(
        hardware=profile,
        strategy="greedy",
        axes=["m", "n"],
        params=dict(Mb=128, Nb=128, Kb=256),
        mapping="输出块分核",
        tail="按剩余截断",
        cases=[
            dict(
                id="tile",
                shape=shape,
                workers=1,
                outputs=dict(C=128**2),
                writes=[dict(target="C", owner=0, begin=0, end=128**2)],
            )
        ],
    )
    sizes = [
        ("a_l1", "L1", 65536),
        ("b_l1", "L1", 65536),
        ("l0a_c1", "L0A", 32768),
        ("l0b_c1", "L0B", 32768),
        ("l0c_c1", "L0C", 65536),
        ("o_ub", "UB", 32768),
    ]
    model["storage"] = dict(
        basis="按 128 方块及 K 面板推导，实际容量由加载与运行核对",
        pools=[
            dict(id=p, mem=p, capacity_bytes=None)
            for p in ("L1", "L0A", "L0B", "L0C", "UB")
        ],
        buffers=[
            dict(
                name=n,
                model_buffer=n,
                pool=p,
                bytes=b,
                align=32,
                slots=2,
                versions=[
                    dict(value=n, slot=0, producer="C1", consumers=["C1"], release="C1")
                ],
            )
            for n, p, b in sizes
        ],
    )
    model["execution"] = dict(
        stages=[
            dict(
                id="C1",
                operations=["gemm"],
                instructions=["move"] * 4 + ["mmad", "move", "move"],
                wait_for=[],
                schedule="K 循环累加",
                publish="完整 K 后搬出",
                cost="硬件模型",
                vfs=[],
            )
        ],
        outputs=[dict(name="C", writer="C1", extent="M*N")],
        bindings=dict(costs={"source": profile}, search={"budget.max_candidates": 96}),
    )
    return model


def test_real_native_binding_and_stale_snapshot(tmp_path, copy_example, root):
    from accel_model.app.case.native_case import run_native_case
    from accel_model.model.case.operator_bundle import load_operator_bundle

    op = tmp_path / "candidate"
    for name in ("definition", "optimize"):
        copy_example(ROOT / "assets/examples/matmul" / name, op / name)
    run = tmp_path / "raw"
    shape = dict(M=128, N=128, K=256)
    populate(
        root, native_design(shape), source="C 是 A 和 B 的矩阵乘积，累加后转换为 bf16"
    )
    approve(root)
    assert "七文件声明对照完成" in call(COMPARE, root, op)
    load_operator_bundle(op, workload_overrides=shape)
    report = run_native_case(op, shape=shape, output_dir=run)
    args = ["--operator-dir", op, "--case-id", "tile", "--run-dir", run]
    block = call(DELIVER, "--print-binding", *args)
    assert str(report["total_cycles"]) in block
    doc = tmp_path / "DESIGN.md"
    doc.write_text(document().replace("| tail |", "| tile |") + block)
    assert "已对照指定绑定" in call(DELIVER, doc, *args)
    params = run / "params.json"
    original = params.read_text()
    altered = json.loads(original)
    altered["effective_params"]["Mb"] = 17
    params.write_text(json.dumps(altered))
    assert "绑定不符" in call(DELIVER, doc, *args, ok=False)
    params.write_text(original)
    costs = op / "definition/costs.yaml"
    costs.write_text(costs.read_text() + "\n# 新修订\n")
    assert "绑定不符" in call(DELIVER, doc, *args, ok=False)
