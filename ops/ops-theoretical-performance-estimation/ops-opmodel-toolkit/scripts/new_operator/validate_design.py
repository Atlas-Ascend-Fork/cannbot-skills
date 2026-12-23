#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""为 new-operator 准备和分阶段检查临时设计，不修改正式模型。"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import yaml


SKILL = Path(__file__).resolve().parents[2]
TEMPLATES = SKILL / "assets/templates/design"
STAGES = ("contract", "candidates", "topology", "partition", "storage", "execution")
REVIEW = ("semantics", "numeric", "ownership", "storage", "limits")
DEFINITIONS = ("semantic", "workload", "split", "operator", "dag", "costs", "search")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def at(label):
    try:
        yield
    except (ValueError, KeyError, TypeError, yaml.YAMLError, OSError) as exc:
        raise ValueError(f"{label} → {exc}") from exc


def safe_path(path):
    path = Path(os.path.abspath(path))
    require(not path.is_relative_to("/tmp"), "禁止使用系统临时目录")
    resolved = path.resolve()
    require(not resolved.is_relative_to("/tmp"), "禁止使用指向系统临时目录的链接")
    return resolved


def plan_dir(path):
    workspace = os.environ.get("OPMODEL_WORKSPACE")
    require(workspace, "请设置 OPMODEL_WORKSPACE 指向用户工作区")
    base = safe_path(workspace)
    path = Path(os.path.abspath(path))
    require(
        safe_path(path) == path
        and path != base
        and path.is_relative_to(base)
        and not path.is_relative_to(SKILL),
        "设计目录必须是用户工作区下的独立目录，不能位于 Skill 中或经过软链接",
    )
    return path


class UniqueLoader(yaml.SafeLoader):
    """禁止静默覆盖同名键。"""

    def construct_mapping(self, node, deep=False):
        data = super().construct_mapping(node, deep)
        require(
            len(data) == len(node.value),
            f"第 {node.start_mark.line + 1} 行附近有重复键",
        )
        return data


def read(path):
    require(not path.is_symlink(), f"材料不能是软链接 {path.name}")
    loader = UniqueLoader(path.read_text(encoding="utf-8"))
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def digest(data):
    return sha256(
        json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def fields(obj, keys):
    keys = set(keys.split())
    require(isinstance(obj, dict), "需要对象")
    missing = sorted(keys - obj.keys())
    extra = sorted(str(k) for k in obj.keys() - keys)
    require(not missing and not extra, f"缺少字段 {missing}，多余字段 {extra}")


def text(value, key):
    require(
        isinstance(value, str)
        and value.strip().lower() not in ("", "todo", "tbd", "null", "略", "..."),
        f"{key} 需填写具体文本",
    )
    return value


def number(value, key, minimum=1):
    require(
        type(value) is int and value >= minimum, f"{key} 需要不小于 {minimum} 的整数"
    )
    return value


def rows(value, name, keys, *, unique=None, empty=False):
    require(
        isinstance(value, list) and (empty or value),
        f"{name} 需要{'数组' if empty else '非空数组'}",
    )
    seen = set()
    for i, item in enumerate(value):
        with at(f"{name}[{i}]"):
            fields(item, keys)
            if unique:
                key = text(item[unique], unique)
                require(
                    key == key.strip() and key not in seen,
                    f"{unique} 重复或含首尾空格 {key}",
                )
                seen.add(key)
            yield item


def names(values, key, *, allowed=None):
    require(isinstance(values, list), f"{key} 需要名字列表")
    result = {text(v, key) for v in values}
    require(len(result) == len(values), f"{key} 有重复项")
    if allowed is not None:
        require(result <= allowed, f"{key} 引用了未知项 {sorted(result - allowed)}")
    return result


def contract(data, source):
    fields(data, "title interface steps rules checks hardware tolerance")
    text(data["title"], "title")
    for key in ("hardware", "tolerance"):
        if data[key] is not None:
            require(text(data[key], key) in source, f"{key} 必须引用语义原文或为 null")
    inputs, outputs = set(), set()
    for port in rows(
        data["interface"], "interface", "name role shape dtype layout", unique="name"
    ):
        for key in ("shape", "dtype", "layout"):
            text(port[key], key)
        require(port["role"] in ("input", "output", "param"), "接口角色无效")
        (outputs if port["role"] == "output" else inputs).add(port["name"])
    require(outputs, "至少需要一个输出")
    ready, used, steps = inputs.copy(), set(), set()
    for step in rows(
        data["steps"],
        "steps",
        "result reads formula precision rounding",
        unique="result",
    ):
        result = step["result"]
        require(result not in ready, f"{result} 重复定义，状态更新需另建版本")
        used.update(names(step["reads"], result + ".reads", allowed=ready))
        for key in ("formula", "precision", "rounding"):
            text(step[key], result + "." + key)
        ready.add(result)
        steps.add(result)
    require(outputs <= steps, f"缺少输出 {sorted(outputs - steps)}")
    require(
        ready <= outputs | used,
        f"未使用的输入或中间量 {sorted(ready - outputs - used)}",
    )
    for rule in rows(
        data["rules"], "rules", "topic rule probe", unique="topic", empty=True
    ):
        text(rule["rule"], "rule")
        text(rule["probe"], "probe")
    kinds = {"small", "boundary", "counterexample"}
    for case in rows(data["checks"], "checks", "kind input expected at"):
        require(case["kind"] in ("small", "boundary", "counterexample"), "未知检查类型")
        kinds.discard(case["kind"])
        text(case["input"], "input")
        text(case["expected"], "expected")
        require(case["at"] in steps, "检查定位点 at 必须是 result")
    require(not kinds, f"缺少检查 {sorted(kinds)}")
    return inputs, outputs, steps


def candidates(data):
    fields(data, "single_reason candidates")
    details = "algorithm dataflow parallelism reuse storage dependency applicability benefit added_cost risk"
    active, variants, baselines = {}, set(), []
    for row in rows(
        data["candidates"], "candidates", "id role excluded " + details, unique="id"
    ):
        key = row["id"]
        require(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", key), f"模板 ID 不能作路径 {key}"
        )
        for name in details.split():
            text(row[name], name)
        require(
            row["role"] in ("baseline", "alternative"),
            "role 只能是 baseline 或 alternative",
        )
        if row["role"] == "baseline":
            baselines.append(key)
            require(row["excluded"] is None, "固定基线不能排除")
        identity = tuple(row[k].strip() for k in details.split()[:6])
        require(identity not in variants, f"候选 {key} 重复，核对实际结构差异")
        variants.add(identity)
        if row["excluded"] is not None:
            text(row["excluded"], "excluded")
        else:
            active[key] = row
    require(len(baselines) == 1, "需要唯一固定基线")
    if len(data["candidates"]) == 1 or data["single_reason"] is not None:
        text(data["single_reason"], "single_reason")
    return active


def topology(data, interface):
    fields(data, "stages cross_task")
    inputs, outputs, steps = interface
    producers, consumers, parents = {}, defaultdict(set), {}
    covered = set()
    for stage in rows(
        data["stages"], "stages", "id steps reads writes after", unique="id"
    ):
        key = stage["id"]
        covered.update(names(stage["steps"], "steps", allowed=steps))
        deps = names(stage["after"], "after", allowed=parents.keys())
        for value in names(stage["reads"], "reads", allowed=inputs | producers.keys()):
            consumers[value].add(key)
            if value in producers:
                deps.add(producers[value])
        for value in names(stage["writes"], "writes"):
            require(
                value not in inputs and value not in producers,
                f"{value} 有多个写者，需区分版本",
            )
            producers[value] = key
        parents[key] = deps
    require(steps <= covered, f"步骤未映射 {sorted(steps - covered)}")
    require(
        outputs <= producers.keys(), f"输出无写者 {sorted(outputs - producers.keys())}"
    )
    cross = defaultdict(set)
    for edge in rows(
        data["cross_task"],
        "cross_task",
        "producer consumer value offset initial",
        empty=True,
    ):
        value = text(edge["value"], "value")
        require(
            value in producers
            and producers[value] == edge["producer"]
            and edge["consumer"] in parents,
            "跨任务边的生产者或消费者无效",
        )
        number(edge["offset"], "offset")
        text(edge["initial"], "initial")
        cross[value].add(edge["consumer"])
    unused = (inputs | producers.keys()) - outputs - consumers.keys() - cross.keys()
    require(not unused, f"无消费者的输入或中间量 {sorted(unused)}")
    return parents, producers, consumers, cross


def partition(data, outputs):
    fields(data, "hardware strategy axes params mapping tail cases")
    for key in ("hardware", "strategy", "mapping", "tail"):
        text(data[key], key)
    names(data["axes"], "axes")
    require(isinstance(data["params"], dict), "params 需要参数字典")
    for case in rows(
        data["cases"], "cases", "id shape workers outputs writes", unique="id"
    ):
        require(isinstance(case["shape"], dict), "shape 需要总输入字典")
        workers = number(case["workers"], "workers")
        sizes = case["outputs"]
        require(
            isinstance(sizes, dict) and sizes.keys() == outputs, "写域必须覆盖全部输出"
        )
        intervals = defaultdict(list)
        for write in rows(
            case["writes"], "writes", "target owner begin end", empty=True
        ):
            target = write["target"]
            require(target in outputs, "未知输出写域")
            require(number(write["owner"], "owner", 0) < workers, "写者核号越界")
            start = number(write["begin"], "begin", 0)
            end = number(write["end"], "end")
            require(
                start < end <= number(sizes[target], target, 0),
                f"{target} 写入越界或空区间",
            )
            intervals[target].append((start, end))
        for name, size in sizes.items():
            cursor = 0
            for start, end in sorted(intervals[name]):
                require(
                    start == cursor,
                    f"{case['id']} 的 {name} 写域在 {min(start, cursor)} 重叠或遗漏",
                )
                cursor = end
            require(cursor == number(size, name, 0), f"{case['id']} 的 {name} 尾块遗漏")


def storage(data, graph):
    fields(data, "basis pools buffers")
    text(data["basis"], "basis")
    parents, producers, consumers, cross = graph
    before = {}
    for stage, deps in parents.items():
        before[stage] = deps.union(*(before[d] for d in deps))
    capacity, total, pending = {}, defaultdict(int), []
    for pool in rows(
        data["pools"], "pools", "id mem capacity_bytes", unique="id", empty=True
    ):
        text(pool["mem"], "mem")
        limit = pool["capacity_bytes"]
        if limit is None:
            pending.append(pool["id"] + " 可用容量待核对")
        else:
            number(limit, "capacity_bytes", 0)
        capacity[pool["id"]] = limit
    covered, bound = set(), set()
    keys = "name model_buffer pool bytes align slots versions"
    for buffer in rows(data["buffers"], "buffers", keys, unique="name", empty=True):
        pool, binding = buffer["pool"], buffer["model_buffer"]
        require(pool in capacity, f"未定义物理池 {pool}")
        if binding is not None:
            require(text(binding, "model_buffer") not in bound, f"重复分配 {binding}")
            bound.add(binding)
        size = number(buffer["bytes"], "bytes")
        align = number(buffer["align"], "align")
        slots = number(buffer["slots"], "slots")
        total[pool] += ((size + align - 1) // align) * align * slots
        # 使用依赖偏序，不能把列表顺序当作跨流水的完成保证。
        released = {}
        for v in rows(
            buffer["versions"], "versions", "value slot producer consumers release"
        ):
            value = text(v["value"], "value")
            slot = number(v["slot"], "slot", 0)
            start, end = v["producer"], v["release"]
            require(
                slot < slots and start in parents and end in parents,
                f"{value} 槽或阶段无效",
            )
            readers = names(v["consumers"], "consumers", allowed=parents.keys())
            require(readers, f"{value} 缺少末读者")
            if value in producers:
                local = consumers.get(value, set())
                remote = cross.get(value, set())
                require(
                    start == producers[value] and local | remote <= readers,
                    f"{value} 生产者不符或遗漏消费者",
                )
                # 跨任务读者的代次由实际任务与同步协议决定，不把它视为本任务的前驱。
                readers -= remote - local
                covered.add(value)
            else:
                require(
                    readers == {start} and end == start,
                    f"{value} 不是已声明的跨阶段值或阶段内部临时量",
                )
            require(
                all(
                    (r == start or start in before[r])
                    and (r == end or r in before[end])
                    for r in readers
                ),
                f"{value} 未证实就绪或提前释放",
            )
            if slot in released:
                require(
                    released[slot] in before[start],
                    f"{buffer['name']} 槽 {slot} 可能提前覆盖",
                )
            released[slot] = end
    missing = (producers.keys() & (consumers.keys() | cross.keys())) - covered
    require(not missing, f"跨阶段值未绑定存储 {sorted(missing)}")
    for pool, used in total.items():
        limit = capacity[pool]
        require(
            limit is None or used <= limit, f"{pool} 对齐后超容量 {used} > {limit} B"
        )
    return pending


def execution(data, interface, graph, stage_steps):
    fields(data, "stages outputs bindings")
    parents, producers, _, _ = graph
    _, outputs, _ = interface
    seen, operations = set(), set()
    keys = "id operations instructions wait_for schedule publish cost vfs"
    for stage in rows(data["stages"], "stages", keys, unique="id"):
        key = stage["id"]
        require(key in parents, f"未知 stage {key}")
        seen.add(key)
        ops = names(stage["operations"], "operations")
        require(not operations.intersection(ops), "语义操作重复映射")
        operations.update(ops)
        require(
            names(stage["wait_for"], "wait_for") == parents[key],
            f"{key} 等待关系与拓扑不一致",
        )
        for k in ("schedule", "publish", "cost"):
            text(stage[k], k)
        instr = stage["instructions"]
        require(isinstance(instr, list) and instr, f"{key} 缺少指令")
        for op in instr:
            text(op, "instruction")
        vf_keys = "name steps axis precision rounding write calls cost"
        for vf in rows(
            stage["vfs"], "vfs", vf_keys, unique="name", empty="vec" not in instr
        ):
            require(
                names(vf["steps"], "VF.steps", allowed=stage_steps[key]),
                "VF 未绑定本阶段的语义步骤",
            )
            for k in ("axis", "precision", "rounding", "write", "calls", "cost"):
                text(vf[k], k)
    require(seen == parents.keys(), f"遗漏 stage {sorted(parents.keys() - seen)}")
    targets = set()
    for row in rows(data["outputs"], "outputs", "name writer extent", unique="name"):
        name = row["name"]
        require(
            name in outputs and producers[name] == row["writer"],
            f"{name} 输出写者不一致",
        )
        text(row["extent"], "extent")
        targets.add(name)
    require(targets == outputs, "输出写域不完整")
    bindings = data["bindings"]
    require(
        isinstance(bindings, dict)
        and {"costs", "search"} <= bindings.keys() <= set(DEFINITIONS),
        "bindings 至少需覆盖 costs 和 search",
    )
    for key, checks in bindings.items():
        require(isinstance(checks, dict) and checks, f"{key} 缺少预期字段")
        for path in checks:
            text(path, "字段路径")


def initialize(root, source):
    root.mkdir(parents=True, exist_ok=False)
    (root / "semantics.txt").write_text(source, encoding="utf-8")
    for stage in STAGES[:2]:
        name = stage + ".yaml"
        (root / name).write_bytes((TEMPLATES / name).read_bytes())


def shared(root, stop):
    with at("contract"):
        original = root / "semantics.txt"
        require(not original.is_symlink(), "原文不能是链接")
        source = text(original.read_text(encoding="utf-8"), "semantics.txt")
        data = read(root / "contract.yaml")
        interface = contract(data, source)
    if stop == "contract":
        return data, interface, {}, digest([source, data])
    with at("candidates"):
        active = candidates(read(root / "candidates.yaml"))
    return data, interface, active, digest([source, data])


def folder(root, key):
    path = root / "templates" / key
    require(
        not path.parent.is_symlink() and not path.is_symlink(), "模板目录不能是链接"
    )
    return path


def prepare(root):
    _, _, active, _ = shared(root, "candidates")
    for key in active:
        path = folder(root, key)
        path.mkdir(parents=True, exist_ok=True)
        for stage in STAGES[2:]:
            dest = path / (stage + ".yaml")
            if not dest.exists() and not dest.is_symlink():
                dest.write_bytes((TEMPLATES / dest.name).read_bytes())


def inspect_plan(root, stage="all", selected=None):
    data, interface, active, base = shared(root, stage)
    if stage in STAGES[:2]:
        require(not selected, "共享材料不需要指定模板")
        return {}, {}
    if selected:
        require(selected in active, f"未知或已排除的模板 {selected}")
    plans, manifest = {}, {}
    for key, item in active.items():
        if selected and key != selected:
            continue
        path = folder(root, key)
        plan = plans[key] = dict(contract=data, candidate=item)
        hashes = manifest[key] = dict(contract=base, candidates=digest(item))
        for name in STAGES[2:]:
            with at(f"{key}/{name}"):
                doc = plan[name] = read(path / (name + ".yaml"))
                if name == "topology":
                    graph = topology(doc, interface)
                    if doc["cross_task"]:
                        print(f"{key} 跨任务的初始化、代次、末读和覆盖需要运行验证")
                elif name == "partition":
                    partition(doc, interface[1])
                elif name == "storage":
                    for note in storage(doc, graph):
                        print(f"{key} 待复核 {note}")
                else:
                    stage_steps = {
                        row["id"]: set(row["steps"])
                        for row in plan["topology"]["stages"]
                    }
                    execution(doc, interface, graph, stage_steps)
                hashes[name] = digest(doc)
            if name == stage:
                break
    return plans, manifest


def save(path, value):
    require(not path.is_symlink(), f"不能覆盖链接 {path}")
    path.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False)
        if path.suffix == ".yaml"
        else json.dumps(value, indent=2) + "\n",
        encoding="utf-8",
    )


def review(root, manifest):
    # 未变更模板保留已有结论。旧复核表留在原位，复核者确认后才替换。
    previous = root / "review.yaml"
    existing = read(previous) if previous.exists() else {}
    require(isinstance(existing, dict), "review.yaml 应按模板组织")
    form = {}
    for key, hashes in manifest.items():
        stamp = digest(hashes)
        old = existing.get(key)
        form[key] = (
            old
            if isinstance(old, dict) and old.get("fingerprint") == stamp
            else dict(fingerprint=stamp, decision="pending", **dict.fromkeys(REVIEW))
        )
    save(root / "manifest.json", manifest)
    save(root / "review-form.yaml", form)


def audit(root, manifest, selected=None):
    require(
        (root / "review.yaml").is_file(),
        "缺少 review.yaml，请执行 review 并填写独立复核表",
    )
    record = read(root / "review.yaml")
    require(isinstance(record, dict), "缺少复核记录")
    if not selected:
        require(record.keys() == manifest.keys(), "复核模板集合变化，请重新执行 review")
    for key, hashes in manifest.items():
        with at(key + "/review"):
            entry = record.get(key)
            fields(entry, "fingerprint decision " + " ".join(REVIEW))
            require(
                entry["fingerprint"] == digest(hashes),
                "复核已失效，执行 status 定位变化",
            )
            require(entry["decision"] == "accept", "尚未接受设计，请按复核意见修订")
            for topic in REVIEW:
                text(entry[topic], topic)


def status(root, manifest):
    previous = read(root / "manifest.json")
    for key in sorted(previous.keys() | manifest.keys()):
        if key not in manifest:
            print(key, "已移除或排除，不能沿用旧结论")
            continue
        old = previous.get(key, {})
        changes = [s for s in STAGES if manifest[key][s] != old.get(s)]
        if changes:
            print(key, "变化", ", ".join(changes), "请从该阶段向后复核", changes[0])
        else:
            print(key, "材料未变化，接受状态以 check --stage all 为准")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for action in ("init", "prepare", "check", "review", "status"):
        sub = actions.add_parser(action)
        sub.add_argument("plan", type=plan_dir)
        if action == "init":
            sub.add_argument(
                "--semantics", help="语义原文文件，- 表示标准输入，缺省生成空白输入"
            )
        if action == "check":
            sub.add_argument("--stage", choices=(*STAGES, "all"), default="all")
            sub.add_argument("--template", help="只检查指定的活动模板")
    args = cli.parse_args()
    if args.action == "init":
        source = ""
        if args.semantics:
            source = (
                sys.stdin.read()
                if args.semantics == "-"
                else safe_path(args.semantics).read_text(encoding="utf-8")
            )
            text(source, "原始语义")
        initialize(args.plan, source)
    elif args.action == "prepare":
        prepare(args.plan)
    elif args.action == "check":
        _, manifest = inspect_plan(args.plan, args.stage, args.template)
        if args.stage == "all":
            audit(args.plan, manifest, args.template)
        print("设计检查通过", args.stage, *manifest)
    else:
        _, manifest = inspect_plan(args.plan)
        if args.action == "review":
            review(args.plan, manifest)
            print("请独立复核并将 review-form.yaml 填写为 review.yaml")
        else:
            status(args.plan, manifest)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, TypeError, KeyError, yaml.YAMLError) as exc:
        sys.exit("设计检查失败。" + str(exc))
