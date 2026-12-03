# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Small real documents and projects used by scoped workflow tests."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_workflow import new_template, new_workflow
from workflow_io import receipt


def table(headers, rows):
    return (
        "| "
        + " | ".join(headers)
        + " |\n|"
        + "---|" * len(headers)
        + "\n"
        + "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows)
    )


def branch_state(stage="validation", count=2):
    data = new_workflow("atlas_a2_a3", schema_version=2)
    data.update(stage="template_execution", implementation_language="catlass_cpp")
    data["plan"] = {"record": "docs/design.md", "files": {"docs/design.md": "0" * 64}}
    data["evidence"]["interface"] = {
        "record": "docs/api.md",
        "files": {"docs/api.md": "0" * 64},
    }
    # fmt: off
    data["templates"] = {
        f"T{i:02}": dict(new_template(), stage=stage)
        for i in range(1, count + 1)
    }
    # fmt: on
    return data


def formal(template="T01", latency=12, target=10, *, stage=None):
    text = f"# {template} 验证\n\n## 本轮范围与证据绑定\n"
    labels = [
        "接口、标杆及 definition、精度策略",
        "设计、源码、构建",
        "公共组件",
        "架构、语言、环境",
        "用例与配置",
        "冻结目标与采样",
    ]
    text += table(
        ["绑定项", "版本与指纹", "证据"], [(v, "v1", "evidence.json") for v in labels]
    )
    quick = "\n## 04 快速精度验证\n" + table(
        ["Stage", "设计一致性与实现映射", "构建/运行", "快速精度", "结论", "证据"],
        [
            (
                template + "/S0",
                "device stage to kernel v1",
                "PASS",
                "PASS",
                "PASS",
                "quick.json",
            )
        ],
    )
    if stage == "implementation":
        return text + quick
    if stage is None:  # v2 stored quick and formal results together.
        text += quick
    text += "\n## V1 全量验收\n" + table(
        ["覆盖项", "输入", "用例", "预期/实际命中", "功能与精度", "证据"],
        [
            (
                "合法范围和边界",
                "shape=32",
                "C01",
                template + "/" + template,
                "PASS",
                "precision.json",
            )
        ],
    )
    text += "\n## V2 性能验收\n" + table(
        ["用例 ID", "冻结目标", "完整调用", "采样证据", "达标结论"],
        [
            (
                "C01",
                f"{target} us",
                "host + kernel",
                "timing.json",
                "PASS" if latency <= target else "未达标",
            )
        ],
    )
    text += "\n" + table(
        ["用例 ID", "5 次采样值及中位数(us)", "目标(us)", "波动与证据"],
        [("C01", ", ".join([str(latency)] * 6), str(target), "stable: timing.json")],
    )
    return text.replace("C01", "C" + template[1:])


def plan(ids=("T01", "T02")):
    text = "# 模板总入口\n\n## 模板划分依据\n"
    text += "Stage 与计算依赖、任务划分、数据与空间、流水与同步逐项比较。\n"
    text += "选择规则：按互斥 shape 范围选择。\n完整覆盖依据：区间覆盖冻结接口。\n唯一选择依据：互斥阈值。\n边界行为：shape=32 属于小形状分支。\n"
    text += table(
        ["模板 ID", "支持范围", "选择规则", "设计文档"],
        [(i, f"range-{i}", f"unique-{i}", f"[{i}](design/{i}.md)") for i in ids],
    )
    return text


def project(root, state=None, *, staged=False):
    data = state or branch_state()
    api = "docs/api.md"
    entry = "docs/design.md"
    names = [
        api,
        "reference/reference.py",
        "reference/definition.json",
        "reference/precision-policy.json",
        "src/kernel.cpp",
        "build/kernel.bin",
        "test/environment.json",
        "test/cases.json",
        "test/targets.json",
    ]
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("version-1\n", encoding="utf-8")
    if "interface" in data["evidence"]:
        data["evidence"]["interface"] = receipt(root, api)
    owners = data["templates"] or {"T01": {}, "T02": {}}
    cases = {key: ["C" + key[1:]] for key in owners}
    (root / "test/cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (root / "test/targets.json").write_text(
        json.dumps({k: {ids[0]: 10} for k, ids in cases.items()}), encoding="utf-8"
    )
    for key in data["templates"]:
        p = root / f"docs/design/{key}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(key, encoding="utf-8")
    inventory = plan(tuple(data["templates"]))
    (root / entry).write_text(inventory, encoding="utf-8")
    data["plan"] = receipt(root, entry, [api])
    return data


def measured_implementation(root, template, *, staged=True, latency=12):
    """An implementation record with an independent run file for the current source."""
    import json

    from workflow_io import digest

    source = root / "src/kernel.cpp"
    source.write_text("int GetWorkspaceSize() { return 2 * 4096; }\n", encoding="utf-8")
    run = f"test/{template}-stage.json"
    sizes = {"S=65/user_workspace_B": 8192, "S=129/user_workspace_B": 8192}
    (root / run).write_text(
        json.dumps(
            {
                "stage": f"{template}/S0",
                "build": "build/kernel.bin",
                "files": {
                    "src/kernel.cpp": digest(source),
                    "build/kernel.bin": digest(root / "build/kernel.bin"),
                },
                "observed": sizes,
            }
        ),
        encoding="utf-8",
    )
    original = formal(
        template, latency=latency, stage="implementation" if staged else None
    )
    old_headers = [
        "Stage",
        "设计一致性与实现映射",
        "构建/运行",
        "快速精度",
        "结论",
        "证据",
    ]
    original_table = table(
        old_headers,
        [
            (
                template + "/S0",
                "device stage to kernel v1",
                "PASS",
                "PASS",
                "PASS",
                "quick.json",
            )
        ],
    )
    return original.replace(
        original_table,
        table(
            [*old_headers, "设计预期", "实测记录"],
            [
                (
                    template + "/S0",
                    "src/kernel.cpp#GetWorkspaceSize",
                    "PASS",
                    "PASS",
                    "PASS",
                    "设计#5. 用户额外 workspace",
                    json.dumps(sizes),
                    run,
                )
            ],
        ),
    )


def binding_request(root, text=None, name="docs/validation/T01.md"):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text or formal(), encoding="utf-8")
    return {
        "record": name,
        "bindings": {
            "source": ["src/kernel.cpp"],
            "build": ["build/kernel.bin"],
            "environment": ["test/environment.json"],
            "cases": ["test/cases.json"],
            "targets": ["test/targets.json"],
            "dependencies": [],
        },
    }


def task(kind="candidate"):
    return {
        "kind": kind,
        "id": "round-1",
        "record": "docs/optimization/T01.md",
        "round": "R01",
        "candidate": "C01",
    }
