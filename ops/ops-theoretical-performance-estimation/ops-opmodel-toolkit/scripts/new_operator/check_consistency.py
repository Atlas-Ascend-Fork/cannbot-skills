#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""把已复核的设计与正式七文件逐项对照。只检查声明，不执行算子或求值表达式。"""

import argparse
import sys
from pathlib import Path

import yaml

# 隔离模式下也仅从本脚本所在目录读取配套的检查器。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_design as design
from validate_design import at, require


def compare(label, expected, actual):
    require(
        design.digest(expected) == design.digest(actual),
        f"{label} 不一致，设计为 {expected!r}，正式模型为 {actual!r}",
    )


def bundle(root):
    result = {}
    for key in design.DEFINITIONS:
        path = (
            root / ("optimize" if key == "search" else "definition") / (key + ".yaml")
        )
        with at(path.name):
            require(not path.parent.is_symlink(), "子目录不能是链接")
            result[key] = design.read(path)
            require(isinstance(result[key], dict), "需要 YAML 对象")
    return result


def leaf_kinds(body):
    """按声明顺序展开静态位置，保留两个分支，不按迭代次数重复。"""
    for item in body:
        if "loop" in item or "if" in item:
            block = item.get("loop", item.get("if"))
            for label in ("body", "then", "else"):
                yield from leaf_kinds(block.get(label, []))
        else:
            require(len(item) == 1, "无法识别指令种类，请核对 kernels")
            yield next(iter(item))


def value_at(node, path):
    for part in path.split("."):
        if isinstance(node, list) and part.isdecimal() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise ValueError(f"无字段 {path}")
    return node


def semantic(plan, formal):
    tensors = {t["name"]: t for t in formal["tensors"]}
    require(len(tensors) == len(formal["tensors"]), "语义张量重复")
    ports = plan["contract"]["interface"]
    compare(
        "语义接口",
        sorted(p["name"] for p in ports if p["role"] != "param"),
        sorted(
            n for n, t in tensors.items() if t["role"] in ("input", "output", "state")
        ),
    )
    compare(
        "语义输出",
        sorted(p["name"] for p in ports if p["role"] == "output"),
        sorted(t["tensor"] for t in formal["outputs"]),
    )
    for port in ports:
        name = port["name"]
        if port["role"] == "param":
            continue
        require(name in tensors, f"语义张量缺少 {name}，投影接口需要单独复核")
        tensor = tensors[name]
        for key in ("role", "dtype"):
            compare(name + "." + key, port[key], tensor[key])
        shape = port["shape"].strip()
        if shape.startswith("[") and shape.endswith("]") and "(" not in shape:
            compare(
                name + ".shape",
                [s.strip() for s in shape[1:-1].split(",") if s.strip()],
                [str(s) for s in tensor["shape"]],
            )
        else:
            print(f"{name}.shape 需结合实际形状和语义绑定复核")
    expected = []
    for stage in plan["execution"]["stages"]:
        expected.extend(stage["operations"])
    compare(
        "语义操作覆盖",
        sorted(expected),
        sorted(t["name"] for t in formal["operations"]),
    )


def mapping(plan, files):
    declaration = plan["partition"]
    op = files["operator"]
    compare("hardware", declaration["hardware"], op["hardware"])
    compare(
        "split_strategy.rule",
        declaration["strategy"],
        op["run"]["split_strategy"]["rule"],
    )
    for key, expected in declaration["params"].items():
        compare("operator.params." + key, expected, op["params"][key])
    axes = [x["name"] for x in files["split"]["task_space"]["axes"]]
    compare("split.task_space.axes", declaration["axes"], axes)
    parameters = files["workload"]["parameters"]
    required = set(parameters.get("required", []))
    defaults = set(parameters.get("defaults", {}))
    for case in declaration["cases"]:
        provided = set(case["shape"])
        require(
            required <= provided | defaults and provided <= required | defaults,
            f"{case['id']} 的输入未匹配 workload.parameters",
        )


def buffers(plan, operator):
    storage = plan["storage"]
    pools = {p["id"]: p["mem"] for p in storage["pools"]}
    declared = {b["name"]: b for b in operator.get("buffers", [])}
    linked = {
        b["model_buffer"]: b
        for b in storage["buffers"]
        if b["model_buffer"] is not None
    }
    compare("operator.buffers", sorted(linked), sorted(declared))
    for name, row in linked.items():
        target = declared[name]
        compare(name + ".mem", pools[row["pool"]], target["mem"])
        for key in ("slots", "bytes", "physical_bytes"):
            if key not in target:
                continue
            value = target[key]
            if isinstance(value, str):
                value = operator.get("params", {}).get(value, value)
            if type(value) is int:
                expected = row["slots"] if key == "slots" else row["bytes"]
                compare(name + "." + key, expected, value)
            else:
                print(f"{name}.{key} 是表达式，须结合实际参数及存储账本复核")


def dependencies(topology, edges, dataflow):
    """任务图记录传递的值，dataflow 另核实生产者与消费者的任务距离。"""
    declared = {(e["from"], e["to"], e["value"]) for e in edges}
    sources = {}
    for stage in topology["stages"]:
        for value in stage["writes"]:
            sources[value] = stage["id"]
    waits = set()
    for stage in topology["stages"]:
        dst = stage["id"]
        for value in stage["reads"]:
            if value in sources:
                src = sources[value]
                require(
                    (src, dst, value) in declared,
                    f"缺少任务图依赖 {src} → {dst} 的值 {value}",
                )
                waits.add((src, dst, 0))
        waits.update((src, dst, 0) for src in stage["after"])
    for edge in topology["cross_task"]:
        waits.add((edge["producer"], edge["consumer"], edge["offset"]))
    flow = {(e["from"], e["to"], e.get("offset", 0)) for e in dataflow}
    compare("pipeline.dataflow 阶段与任务偏移", sorted(waits), sorted(flow))


def instructions(plan, files):
    dag = files["dag"]
    graph = dag["task_graph"]
    stages = plan["execution"]["stages"]
    ids = sorted(row["id"] for row in stages)
    compare("task_graph.nodes", ids, sorted(graph["nodes"]))
    phases = files["operator"]["pipeline"]["phases"]
    compare("pipeline.phases", ids, sorted(name for phase in phases for name in phase))
    compare(
        "task_graph.implementation",
        {s["id"]: s["operations"] for s in stages},
        graph["implementation"],
    )
    for stage in stages:
        name = stage["id"]
        actual = list(leaf_kinds(dag["kernels"][name]["body"]))
        compare(name + ".instructions", stage["instructions"], actual)
    dependencies(
        plan["topology"],
        graph["edges"],
        files["operator"]["pipeline"].get("dataflow", []),
    )


def check(plan, files):
    with at("contract → semantic.yaml"):
        semantic(plan, files["semantic"])
    with at("partition → operator/workload/split"):
        mapping(plan, files)
    with at("storage → operator.buffers"):
        buffers(plan, files["operator"])
    with at("topology/execution → dag/operator"):
        instructions(plan, files)
    for file, checks in plan["execution"]["bindings"].items():
        with at("execution.bindings → " + file + ".yaml"):
            for path, expected in checks.items():
                compare(path, expected, value_at(files[file], path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=design.plan_dir)
    cli.add_argument("operator", type=design.safe_path)
    cli.add_argument("--template", help="有多个活动模板时指定固定模型对应的 ID")
    args = cli.parse_args()
    plans, manifest = design.inspect_plan(args.plan, selected=args.template)
    require(len(plans) == 1, "请用 --template 选择要核对的模板")
    design.audit(args.plan, manifest, args.template)
    key, plan = next(iter(plans.items()))
    check(plan, bundle(args.operator))
    print(key, "七文件声明对照完成。另做 D2、分核与运行验收。")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ) as exc:
        sys.exit("一致性检查失败。" + str(exc))
