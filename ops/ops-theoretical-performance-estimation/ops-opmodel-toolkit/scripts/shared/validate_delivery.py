#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""只读检查 DESIGN.md、模板与用例索引，可选对照选定七文件和全核运行记录。"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

import yaml


TEMPLATES = Path(__file__).resolve().parents[2] / "assets/templates"
NUMBER = re.compile(r"^#{2,3} +(\d+(?:\.\d+)?)\.? +", re.M)
LINK = re.compile(r'(?<!\\)\[[^\]\n]*\]\((<[^>\n]+>|[^)\s]+)(?:\s+"[^"]*")?\)')
MARKER = "json opmodel-handoff"
CONCLUSIONS = ("可开始实现", "部分可实现", "待补充设计")


def require(value, message):
    if not value:
        raise ValueError(message)


def path_to(value):
    path = Path(os.path.abspath(value))
    require(not path.is_relative_to("/tmp"), "禁止访问系统临时目录")
    path = path.resolve()
    require(not path.is_relative_to("/tmp"), "禁止指向系统临时目录的链接")
    return path


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "记录存在重复键")
    return data


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def binding(operator, case_id, run=None):
    """绑定真实文件字节。运行期参数与固定声明分开，不能从后者推断本次执行。"""
    files = {}
    for name in ("operator", "semantic", "dag", "workload", "split", "costs", "search"):
        file = (
            operator
            / ("optimize" if name == "search" else "definition")
            / (name + ".yaml")
        )
        require(path_to(file) == file, f"快照须为独立文件 {file}")
        files[name] = sha256(file.read_bytes()).hexdigest()
    op = yaml.safe_load(
        (operator / "definition/operator.yaml").read_text(encoding="utf-8")
    )
    result = dict(
        case_id=case_id,
        model_sha256=digest(files),
        hardware=op["hardware"],
        declared_params=op.get("params", {}),
    )
    if run is not None:

        def load(name):
            return json.loads(
                path_to(run / name).read_text(encoding="utf-8"),
                object_pairs_hook=unique,
            )

        report, params, assignment = (
            load("result.json"),
            load("params.json"),
            load("assignment.json"),
        )
        require(
            path_to(report["operator"]) == operator
            and path_to(report["output"]) == run,
            "运行记录未指向本次选定模型及输出目录",
        )
        cycles = report["total_cycles"]
        require(
            type(cycles) in (int, float) and math.isfinite(cycles) and cycles > 0,
            "无效的全核周期",
        )
        if "case_shape" in params:
            require(
                params["case_shape"] == report["case_shape"],
                "运行参数与结果的 case 不一致",
            )
        result.update(
            case_shape=report["case_shape"],
            total_cycles=cycles,
            effective_params=params.get("effective_params", params),
            assignment_sha256=digest(assignment),
        )
    return result


def markdown(doc):
    """分离围栏，示例中的标题和链接不会成为正文证据。"""
    lines, blocks, code = [], [], []
    fence, info = None, ""
    for line in doc.splitlines():
        if fence:
            if re.fullmatch(
                r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line
            ):
                body = "\n".join(code).strip()
                if info == MARKER:
                    blocks.append(json.loads(body, object_pairs_hook=unique))
                elif body:
                    lines.append("[代码段]")
                fence = None
            else:
                code.append(line)
            continue
        start = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if start:
            fence, info, code = start[1], start[2].strip(), []
        else:
            lines.append(line)
    require(not fence, "存在未闭合的代码围栏")
    return "\n".join(lines), blocks


def local_link(doc, raw):
    target = urlsplit(raw.strip("<>"))
    if target.scheme in ("http", "https", "mailto"):
        return None
    require(
        not target.scheme and not target.netloc, f"请改用交付目录中的相对链接 {raw}"
    )
    relative = Path(unquote(target.path))
    require(
        not relative.is_absolute() and ".tmp" not in relative.parts,
        f"交付引用不可依赖本机绝对路径或临时材料 {raw}",
    )
    dest = path_to(doc.parent / relative) if target.path else doc
    require(dest.exists(), f"{doc.name} 缺少链接目标 {raw}")
    if target.fragment and dest.suffix.lower() == ".md":
        body = dest.read_text(encoding="utf-8")
        headings = re.findall(r"^#{1,6}\s+(.+)$", body, re.M)
        anchors = set()
        for heading in headings:
            slug = re.sub(r"[^\w -]", "", heading.lower())
            anchors.add(slug.replace(" ", "-"))
        anchors.update(re.findall(r'<a\s+(?:id|name)=["\x27]([^"\x27]+)', body))
        require(unquote(target.fragment) in anchors, f"无对应章节 {raw}")
    return dest


def table(body, first_column):
    """按既有总览和模板的第一列表头定位覆盖表。"""
    found = False
    for line in body.splitlines():
        if not line.strip().startswith("|"):
            if found:
                break
            continue
        cells = [
            c.strip().strip("`")
            for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))
        ]
        if not found:
            found = cells[0].startswith(first_column)
        elif not re.fullmatch(":?-+:?", cells[0]):
            yield cells


def records(body):
    cases = {}
    for row in table(body, "case_id"):
        require(
            len(row) >= 5 and row[0] and row[0] not in cases,
            f"用例索引缺项或重复 {row[0]}",
        )
        cases[row[0]] = row
    return cases


def sections(body, overview):
    template = "design-overview.md" if overview else "design.md"
    reference = (TEMPLATES / template).read_text(encoding="utf-8")
    pattern = re.compile(r"^## (.+)$", re.M) if overview else NUMBER
    required = pattern.findall(reference)
    markers = list(pattern.finditer(body))
    keys = [m[1] for m in markers]
    for key in required:
        require(keys.count(key) == 1, f"章节 {key} 缺失或重复")
    # 父章节可由其下的小节承载，叶子章节必须有正文、表格记录或伪代码。
    parts = {}
    for i, match in enumerate(markers):
        stop = markers[i + 1].start() if i + 1 < len(markers) else len(body)
        start = match.start()
        content = body[start:stop].partition("\n")[2].strip()
        key = match[1]
        parts[key] = content
        if key not in required or any(k.startswith(key + ".") for k in required):
            continue
        rows = [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.startswith(("#", ">"))
        ]
        meaningful = [
            r
            for j, r in enumerate(rows)
            if not r.startswith("|")
            or (
                j >= 2
                and rows[j - 2].startswith("|")
                and not re.fullmatch(r"[\s|:-]+", r)
            )
        ]
        require(
            meaningful and content not in ("不适用", "略", "待定", "未提供"),
            f"章节 {key} 缺少正文或依据",
        )
    intro = parts[required[0]]
    # 原模板还解释了三种状态的含义。存在结论行时只从这一行取值。
    decisions = re.findall(r"^\s*\|\s*交接结论\s*\|([^\n|]+)\|", intro, re.M)
    require(
        len(decisions) <= 1
        and sum(word in (decisions or [intro])[0] for word in CONCLUSIONS) == 1,
        "交接结论需要明确且唯一",
    )
    placeholders = re.findall(r"\{[^{}\n]*[\u4e00-\u9fff][^{}\n]*\}", reference)
    require(
        not any(item in body for item in placeholders), "文档包含未填写的模板占位符"
    )
    if not overview:
        require(
            "[代码段]" in parts["2.6"]
            or re.search(r"^\s*1[.)、] ", parts["2.6"], re.M),
            "§2.6 缺少完整执行伪代码或有序步骤",
        )


def inspect(path, *, child=False):
    require(path.is_file(), f"缺少设计文档 {path}")
    body, blocks = markdown(path.read_text(encoding="utf-8"))
    overview = "## 实现模板索引" in body.splitlines()
    require(not (overview and child), "模板链接必须指向独立实现设计")
    sections(body, overview)
    require(
        not re.search(r"\b(?:TODO|TBD)\b|\{\{[a-zA-Z_]+\}\}|\{算子名称\}", body, re.I),
        "文档包含未填写的占位符",
    )
    for link in LINK.finditer(body):
        local_link(path, link[1])
    cases = records(body)
    if not overview:
        bound = {}
        for row in blocks:
            key = row["case_id"]
            require(key in cases and key not in bound, f"绑定 case 缺失或重复 {key}")
            bound[key] = row
        return cases, bound

    require(cases, "总览缺少 case 到设计的映射")
    templates, targets = {}, set()
    for row in table(body, "template_id"):
        token = row[0]
        require(
            re.fullmatch(r"[^\s@]+@[^\s@]+", token)
            and token not in templates
            and len(row) >= 7,
            f"模板索引缺少修订或重复 {token}",
        )
        link = LINK.search(row[1])
        require(link, f"{token} 缺少模板设计链接")
        target = local_link(path, link[1])
        require(
            target and target.name == "DESIGN.md" and target != path,
            f"{token} 需指向本地 DESIGN.md",
        )
        require(target not in targets, f"{token} 与其他模板指向同一设计文档")
        targets.add(target)
        child_cases = inspect(target, child=True)[0]
        declared = (
            set()
            if row[5] in ("无", "—")
            else set(filter(None, re.split(r"[,，、\s]+", row[5])))
        )
        require(
            declared == child_cases.keys() and declared <= cases.keys(),
            f"{token} 的 case 覆盖表不符",
        )
        templates[token] = declared
    require(templates, "总览缺少实现模板")
    for case_id, row in cases.items():
        if any(word in row[2] for word in ("待决", "未评价", "不支持", "未覆盖")):
            continue
        selected = row[2].split()[-1] if row[2] else ""
        require(
            case_id in templates.get(selected, ()),
            f"{case_id} 未映射到已登记的模板修订",
        )
    return cases, {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "document", type=path_to, nargs="?", help="单模板 DESIGN.md 或多模板总览"
    )
    cli.add_argument("--operator-dir", type=path_to, help="本次选定的固定七文件模型")
    cli.add_argument("--run-dir", type=path_to, help="同一模型的原生全核运行目录")
    cli.add_argument("--case-id", help="正文覆盖表中的 case_id")
    cli.add_argument(
        "--print-binding", action="store_true", help="打印可嵌入该模板正文的对照记录"
    )
    args = cli.parse_args()
    if args.operator_dir:
        require(args.case_id, "请指定 --case-id")
        expected = binding(args.operator_dir, args.case_id, args.run_dir)
        if args.print_binding:
            fence = "```"
            print(fence + MARKER)
            print(json.dumps(expected, ensure_ascii=False, indent=2, allow_nan=False))
            print(fence)
            return
    else:
        require(
            not (args.run_dir or args.case_id or args.print_binding),
            "对照模型需要 --operator-dir",
        )
    require(args.document, "请指定 DESIGN.md")
    _, bound = inspect(args.document)
    if args.operator_dir:
        require(
            args.case_id in bound and digest(bound[args.case_id]) == digest(expected),
            "正文中的模型或运行绑定不符，请核对选定候选和有效参数",
        )
    print(
        "交付结构检查通过。",
        "已对照指定绑定。" if args.operator_dir else "未对照模型绑定。",
        "自由文本的语义与可实施性仍需独立复核。",
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        sys.exit("交付检查失败。" + str(exc))
