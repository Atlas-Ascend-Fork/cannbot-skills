# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""独立设计材料的阶段检查，使用临时构造的有限任务和写域。"""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/new_operator/validate_design.py"
spec = importlib.util.spec_from_file_location("new_operator_design", SCRIPT)
design = importlib.util.module_from_spec(spec)
spec.loader.exec_module(design)


def run(*args, ok=True):
    result = subprocess.run(
        [sys.executable, "-B", SCRIPT, *args], text=True, capture_output=True
    )
    assert (result.returncode == 0) == ok, result.stdout + result.stderr
    return result.stdout + result.stderr


def candidate(name, role):
    return dict(
        id=name,
        role=role,
        algorithm="逐行归约",
        dataflow="输入到输出",
        parallelism=name,
        reuse="单次读取",
        storage="一行",
        dependency="等待总和",
        applicability="有界输入",
        benefit="减少搬入",
        added_cost="分核",
        risk="末块不满",
        excluded=None,
    )


def data():
    port = dict(shape="[N]", dtype="fp32", layout="连续")
    step = dict(precision="fp32", rounding="不提前转换")
    c = dict(
        title="中心化",
        hardware=None,
        tolerance=None,
        rules=[],
        interface=[
            dict(name="x", role="input", **port),
            dict(name="y", role="output", **port),
        ],
        steps=[
            dict(result="m", reads=["x"], formula="sum(x)/N", **step),
            dict(result="y", reads=["x", "m"], formula="x[i]-m", **step),
        ],
        checks=[
            dict(kind=kind, input=inputs, expected=expected, at="y")
            for kind, inputs, expected in [
                ("small", "1、3", "-1、1"),
                ("boundary", "2", "0"),
                ("counterexample", "1、2", "-0.5、0.5"),
            ]
        ],
    )
    variants = dict(
        single_reason=None,
        candidates=[
            candidate("serial", "baseline"),
            candidate("parallel", "alternative"),
        ],
    )
    topology = dict(
        stages=[
            dict(id="mean", steps=["m"], reads=["x"], writes=["m"], after=[]),
            dict(id="center", steps=["y"], reads=["x", "m"], writes=["y"], after=[]),
        ],
        cross_task=[],
    )
    part = dict(
        hardware="device",
        strategy="round",
        axes=["n"],
        params=dict(tile=2),
        mapping="线性分派",
        tail="截断最后一片",
        cases=[
            dict(
                id="tail",
                shape=dict(N=3),
                workers=2,
                outputs=dict(y=3),
                writes=[
                    dict(target="y", owner=0, begin=0, end=2),
                    dict(target="y", owner=1, begin=2, end=3),
                ],
            )
        ],
    )
    memory = dict(
        basis="可用空间",
        pools=[dict(id="p", mem="UB", capacity_bytes=32)],
        buffers=[
            dict(
                name="tmp",
                model_buffer="temp",
                pool="p",
                bytes=4,
                align=32,
                slots=1,
                versions=[
                    dict(
                        value="m",
                        slot=0,
                        producer="mean",
                        consumers=["center"],
                        release="center",
                    )
                ],
            )
        ],
    )
    stages = []
    for node in topology["stages"]:
        vf = dict(
            name=node["id"],
            steps=node["steps"],
            axis="N",
            precision="fp32",
            rounding="保持",
            write="有效元素",
            calls="每片一次",
            cost="待编译复评",
        )
        stages.append(
            dict(
                id=node["id"],
                operations=[node["id"]],
                instructions=["vec"],
                wait_for=node["after"] or (["mean"] if node["id"] == "center" else []),
                schedule="按序",
                publish="写完发布",
                cost="调用估计",
                vfs=[vf],
            )
        )
    execution = dict(
        stages=stages,
        outputs=[dict(name="y", writer="center", extent="[0,N)")],
        bindings=dict(costs={"source": "test"}, search={"budget.max_candidates": 3}),
    )
    return dict(
        zip(
            design.STAGES, [c, variants, topology, part, memory, execution], strict=True
        )
    )


def populate(root, model, source="y 等于 x 减去均值"):
    design.initialize(root, source)
    for name in design.STAGES[:2]:
        design.save(root / (name + ".yaml"), model[name])
    design.prepare(root)
    for folder in (root / "templates").iterdir():
        for name in design.STAGES[2:]:
            design.save(folder / (name + ".yaml"), model[name])


def approve(root):
    _, manifest = design.inspect_plan(root)
    design.review(root, manifest)
    form = design.read(root / "review-form.yaml")
    for entry in form.values():
        entry.update(
            decision="accept",
            semantics="完整依赖",
            numeric="手算非对称输入",
            ownership="末块单写者",
            storage="最后读完释放",
            limits="只核查所列输入",
        )
    design.save(root / "review.yaml", form)
    return form


def test_init_prepare_and_check_incrementally(root):
    source = root.parent / "source.txt"
    source.write_text("y 等于 x 减去均值")
    run("init", root, "--semantics", source)
    run("init", root, "--semantics", source, ok=False)
    assert "title" in run("check", root, "--stage", "contract", ok=False)
    model = data()
    for name in design.STAGES[:2]:
        assert design.read(root / (name + ".yaml")).keys() == model[name].keys()
        design.save(root / (name + ".yaml"), model[name])
        run("check", root, "--stage", name)
    run("prepare", root)
    folder = root / "templates/parallel"
    for name in design.STAGES[2:]:
        path = folder / (name + ".yaml")
        assert design.read(path).keys() == model[name].keys()
        design.save(path, model[name])
        run("check", root, "--template", "parallel", "--stage", name)
    run("prepare", root)
    assert design.read(folder / "storage.yaml") == model["storage"]
    assert "serial/topology" in run("review", root, ok=False)


def test_local_invalidation_and_rejection(root):
    populate(root, data())
    run("review", root)
    assert "review.yaml" in run("check", root, ok=False)
    form = approve(root)
    run("check", root, "--stage", "all")
    path = root / "templates/parallel/partition.yaml"
    design.save(path, design.read(path) | dict(mapping="更改分派"))
    assert "已失效" in run("check", root, ok=False)
    assert "partition" in run("status", root)
    run("check", root, "--template", "serial")
    run("review", root)
    fresh = design.read(root / "review-form.yaml")
    assert fresh["serial"] == form["serial"]
    assert fresh["parallel"]["decision"] == "pending"
    fresh["parallel"]["decision"] = "revise"
    design.save(root / "review.yaml", fresh)
    assert "尚未接受" in run("check", root, ok=False)
    (root / "semantics.txt").write_text("更新过的原始语义")
    assert "已失效" in run("check", root, "--template", "serial", ok=False)


@pytest.mark.parametrize(
    "stage,change,reason",
    [
        ("contract", lambda d: d.update(tolerance="虚构"), "原文"),
        ("contract", lambda d: d["steps"][0].update(reads=["y"]), "未知项"),
        ("contract", lambda d: d["steps"][0].update(rounding=None), "rounding"),
        ("contract", lambda d: d["checks"].pop(), "counterexample"),
        ("candidates", lambda d: d["candidates"][1].update(id="../escape"), "路径"),
        (
            "candidates",
            lambda d: d["candidates"][1].update(parallelism="serial"),
            "重复",
        ),
        ("candidates", lambda d: d["candidates"].pop(), "single_reason"),
        ("topology", lambda d: d["stages"][0].update(after=["center"]), "未知项"),
        ("topology", lambda d: d["stages"][1].update(reads=["x"]), "无消费者"),
        ("topology", lambda d: d["stages"][1].update(writes=["m"]), "多个写者"),
        ("partition", lambda d: d["cases"][0]["writes"][1].update(begin=1), "重叠"),
        ("partition", lambda d: d["cases"][0]["writes"][1].update(end=4), "越界"),
        ("partition", lambda d: d["cases"][0]["writes"].pop(), "遗漏"),
        ("partition", lambda d: d["cases"][0]["writes"][1].update(owner=2), "核号"),
        ("storage", lambda d: d["pools"][0].update(capacity_bytes=31), "超容量"),
        (
            "storage",
            lambda d: d["buffers"][0]["versions"][0].update(release="mean"),
            "提前释放",
        ),
        ("storage", lambda d: d["buffers"][0]["versions"][0].update(slot=1), "槽"),
        ("execution", lambda d: d["stages"][0].update(vfs=[]), "vfs"),
        (
            "execution",
            lambda d: d["stages"][0]["vfs"][0].update(steps=["y"]),
            "VF.steps",
        ),
        ("execution", lambda d: d["stages"][1].update(wait_for=[]), "等待关系"),
        ("execution", lambda d: d["outputs"][0].update(writer="mean"), "写者"),
        ("execution", lambda d: d["bindings"].pop("search"), "bindings"),
    ],
)
def test_reject_bad_stage(root, stage, change, reason):
    model = data()
    populate(root, model)
    change(model[stage])
    path = root if stage in design.STAGES[:2] else root / "templates/serial"
    design.save(path / (stage + ".yaml"), model[stage])
    with pytest.raises(ValueError, match=stage + ".*" + reason):
        design.inspect_plan(root, stage)


def test_alias_collision_and_empty_write_domain(root):
    model = data()
    case = model["partition"]["cases"][0]
    case.update(outputs={"y": 0}, writes=[])
    populate(root, model)
    design.inspect_plan(root)
    memory = model["storage"]
    versions = memory["buffers"][0]["versions"]
    versions.append(
        dict(
            value="local",
            slot=0,
            producer="center",
            consumers=["center"],
            release="center",
        )
    )
    design.save(root / "templates/serial/storage.yaml", memory)
    with pytest.raises(ValueError, match="提前覆盖"):
        design.inspect_plan(root)


def test_no_links_or_duplicate_keys(root):
    design.initialize(root, "输入")
    source = root / "contract.yaml"
    source.write_text("title: a\ntitle: b\n")
    with pytest.raises(ValueError, match="重复键"):
        design.inspect_plan(root)
    source.unlink()
    source.symlink_to(root / "semantics.txt")
    with pytest.raises(ValueError, match="链接"):
        design.inspect_plan(root)
    with pytest.raises(ValueError, match="工作区"):
        design.plan_dir(ROOT / "design-work")


def test_design_rejects_python_specific_yaml_tags(tmp_path):
    source = tmp_path / "contract.yaml"
    source.write_text("shape: !!python/tuple [1, 2]\n", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        design.read(source)
