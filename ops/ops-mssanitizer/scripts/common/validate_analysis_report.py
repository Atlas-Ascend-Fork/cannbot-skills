#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the structure and links of an mssanitizer Markdown report."""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "assets/mssanitizer-alert-result-analysis-report.md"
)
FENCE = re.compile(r"^```[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
GROUP = "现象与触发条件"
CATEGORIES = {
    "算子缺陷": ("算子问题",),
    "工具误报": ("工具误报",),
    "无法复现": ("无法复现",),
}
SUMMARY_ID = re.compile(r'<a id="summary-(\d+)"></a> \[\1\]\(#analysis-\1\)')
ANALYSIS_ID = r'^<a id="analysis-(\d+)"></a>[ \t]*\n\n#### 问题 \1 (.+)\n'
ERROR_START = re.compile(r"^[ \t]*(?:=+[ \t]+)?(?:\[E\].*?)?ERROR:", re.M)
BLOCK_REF = re.compile(r"代码块\x00(\d+)\x00")


def cells(line):
    return [v.strip() for v in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def tables(text):
    return [
        block.splitlines()
        for block in re.findall(r"(?:^\|.*\|[ \t]*(?:\n|$))+", text, re.M)
    ]


def check_table(lines, model, label, errors, summary=False):
    header = cells(model[0])
    if len(lines) < 3 or cells(lines[0]) != header:
        errors.append(f"{label} 缺失或表头不符，应为 {model[0]}")
        return []
    sep = cells(lines[1])
    if len(sep) != len(header) or not all(re.fullmatch(r":?-{3,}:?", v) for v in sep):
        errors.append(f"{label} 表格分隔行错误")
    rows = [cells(line) for line in lines[2:]]
    if not summary and [r[0] for r in rows] != [cells(line)[0] for line in model[2:]]:
        errors.append(
            f"{label} 字段缺失或顺序错误，应为 "
            + "、".join(cells(x)[0] for x in model[2:])
        )
    for i, row in enumerate(rows, 1):
        if len(row) != len(header) or not all(row):
            errors.append(f"{label} 第 {i} 行列数错误或有空值")
    return rows


def check_alert(record, label, errors):
    """Validate the original diagnostic, accounting for detector-specific fields."""
    header, _, context = record.strip().partition("\n")
    if not ERROR_START.match(header) or not context.strip("= \t\n"):
        errors.append(f"{label} 代表告警需以 ERROR 开头并保留多行原文")
        return
    required = {}
    if re.search(r"LeakCheck|memory leak|illegal free", header, re.I):
        required["分配或释放地址"] = r"\b0x[0-9a-f]+\b"
        required["分配或释放上下文"] = r"allocated|code in|serialNo|#0\s+\S+"
    elif "nearest allocation" in context:
        required["访问范围"] = (
            r"Access to 0x[0-9a-f]+.*nearest allocation at 0x[0-9a-f]+"
        )
    elif re.search(r"\bhazard\b|Race detected", header, re.I):
        check_conflict(context, label, errors)
    else:
        required["block"] = r"\bblock\s+(?:ai[cv]\()?\d+"
        required["调用栈或原始源码位置"] = r"#0\s+\S+|code in (?:<unknown>|\S+:\d+)"
        required["serialNo"] = r"\bserialNo\s*:\s*\d+"
        if re.search(r"\b(read|write|misaligned access)\b", header, re.I):
            required["访问地址"] = r"\bat (?:address )?0x[0-9a-f]+\b"
            if not re.search(r"\bsize\s+\d+", header, re.I):
                errors.append(f"{label} 代表告警缺少访问大小")
    for field, pattern in required.items():
        if not re.search(pattern, context, re.I):
            errors.append(f"{label} 代表告警缺少{field}")


def check_conflict(context, label, errors):
    """Check each side independently, including SIMT records that identify threads."""
    accesses = re.split(
        r"(?=^[^\n]*\b(?:Read|Write)\b[^\n]*\bblock\b)", context, flags=re.M | re.I
    )[1:]
    if len(accesses) != 2:
        errors.append(f"{label} 竞争告警需保留冲突双方的读写和 block")
        return
    for access in accesses:
        line = access.splitlines()[0]
        if not re.search(r"\b0x[0-9a-f]+\b.*\bblock\s+(?:ai[cv]\()?\d+", line, re.I):
            errors.append(f"{label} 竞争访问缺少地址或 block 编号")
        if not re.search(r"\bserialNo\s*:\s*\d+|\bThread\s*\(\d+", line, re.I):
            errors.append(f"{label} 竞争访问缺少 serialNo 或线程编号")
        if not re.search(r"#0\s+\S+", access) and not re.search(
            r"<unknown>|\S+:\d+:\d+", line
        ):
            errors.append(f"{label} 竞争访问缺少调用栈或原始源码位置")


def check_representative(body, section, has_errors, blocks, label, errors):
    """Only a fenced record under the representative field can substantiate a positive count."""
    alerts = [
        blocks[key]
        for key in BLOCK_REF.findall(body)
        if ERROR_START.search(blocks[key])
    ]
    count = len(ERROR_START.findall(body)) + sum(
        len(ERROR_START.findall(block)) for block in alerts
    )
    if not has_errors:
        if count:
            errors.append(f"{label} 摘要为 0 条 ERROR，正文却包含告警")
        return
    field = section.partition("- **代表告警**。")[2].partition("- **执行实例**。")[0]
    if (
        count != 1
        or not alerts
        or not any(blocks[key] == alerts[0] for key in BLOCK_REF.findall(field))
    ):
        errors.append(f"{label} 请在代表告警字段用代码块保留恰好一条完整 ERROR")
        return
    check_alert(alerts[0], label, errors)


def check_group(body, verdict, label, models, errors, has_errors, blocks):
    parts = re.split(r"^##### (.+)$", body, flags=re.M)
    if parts[0].strip() or parts[1::2] != [GROUP, verdict]:
        errors.append(f"{label} 摘要归因「{verdict}」与分析小节不符或归因无效")
        return
    check_representative(body, parts[2], has_errors, blocks, label, errors)
    for name, section in zip(parts[1::2], parts[2::2]):
        fields = re.findall(r"^- \*\*(.+?)\*\*", models[name], re.M)
        actual = re.findall(
            r"^- \*\*(.+?)\*\*。[ \t]*(?:\n(?=代码块))?(.+)$", section, re.M
        )
        if [key for key, value in actual if value.strip()] != fields:
            errors.append(f"{label} {name} 需按顺序填写 " + "、".join(fields))
        if name == "工具误报":
            check_table(
                next(iter(tables(section)), []), tables(models[name])[0], label, errors
            )


def category_sections(text, label, errors):
    parts = re.split(r"^### (.+)$", text, flags=re.M)
    names = parts[1::2]
    if names != [name for name in CATEGORIES if name in names]:
        errors.append(
            f"{label}分组应按「算子缺陷」「工具误报」「无法复现」排列，每组只出现一次"
        )
    return {name: body for name, body in zip(names, parts[2::2]) if name in CATEGORIES}


def check_problem_layout(summary, analysis, summary_models, fields, errors, blocks):
    summary_sections = category_sections(summary, "摘要", errors)
    analysis_sections = category_sections(analysis, "第 3 节", errors)
    if not summary_sections or list(summary_sections) != list(analysis_sections):
        errors.append("摘要与第 3 节应使用相同分组")
    rows = []
    for category, summary_body in summary_sections.items():
        label = f"摘要「{category}」"
        summary_tables = tables(summary_body)
        if len(summary_tables) != 1:
            errors.append(f"{label}应有一张问题表")
        model = summary_models[category]
        category_rows = check_table(
            next(iter(summary_tables), []), model, label, errors, True
        )
        expected = []
        for row in category_rows:
            if len(row) != len(cells(model[0])):
                continue
            match = SUMMARY_ID.fullmatch(row[0])
            title, delimiter, count = row[1].rpartition("，")
            if (
                not match
                or not title.strip()
                or not delimiter
                or not re.fullmatch(r"\d+ 条 ERROR", count)
            ):
                errors.append(
                    f"{label}需填写问题编号、摘要锚点、分析链接及「问题标题，N 条 ERROR」"
                )
                continue
            number = match[1]
            title_link = re.fullmatch(r"\[(.+)\]\(#analysis-(\d+)\)", title)
            if title_link:
                if title_link[2] != number:
                    errors.append(f"问题 {number} 的标题链接指向其他问题")
                title = title_link[1]
            if row[2] not in CATEGORIES[category]:
                errors.append(f"问题 {number} 的归因与「{category}」分组不符")
                continue
            rows.append([number, *row[1:]])
            expected.append((number, title, row[2], int(count.split()[0]) > 0))

        content = analysis_sections.get(category, "")
        pieces = re.split(ANALYSIS_ID, content, flags=re.M)
        actual = list(zip(pieces[1::3], pieces[2::3], pieces[3::3]))
        if pieces[0].strip() or [(n, t) for n, t, _ in actual] != [
            item[:2] for item in expected
        ]:
            errors.append(f"第 3 节「{category}」的问题编号、标题和顺序须与摘要一致")
            continue
        for (number, _, body), (_, _, verdict, has_errors) in zip(actual, expected):
            lines = body.strip().splitlines(keepends=True)
            back = f"[返回摘要中的问题 {number}](#summary-{number})"
            if not lines or lines[0].strip() != back:
                errors.append(f"问题 {number} 缺少指向对应摘要行的返回链接")
            check_group(
                "".join(lines[1:]).lstrip(),
                verdict,
                f"问题 {number}",
                fields,
                errors,
                has_errors,
                blocks,
            )

    for prefix in ("summary", "analysis"):
        anchor_ids = re.findall(rf'<a id="{prefix}-(\d+)"></a>', summary + analysis)
        if sorted(anchor_ids) != sorted(row[0] for row in rows):
            errors.append(f"{prefix} 锚点须与问题编号逐一对应且唯一")
    if not rows or {row[0] for row in rows} != {
        str(i) for i in range(1, len(rows) + 1)
    }:
        errors.append("问题编号应唯一且从 1 连续分配")


def validate_structure(report, directory):
    template = TEMPLATE.read_text(encoding="utf-8")
    errors = []
    text = re.sub(r"<!--.*?-->", "", report, flags=re.S)
    for placeholder in re.findall(r"<(?!/?a(?:\s|>))[^<>\n]+>", template):
        if placeholder in text:
            errors.append("未替换占位符 " + placeholder[:32])
    blocks = {}

    def save_block(match):
        if not match[1].strip():
            return ""
        key = str(len(blocks))
        blocks[key] = match[1]
        return f"代码块\x00{key}\x00"

    # Mask Markdown syntax inside logs, retaining the original text for per-group checks.
    text = FENCE.sub(save_block, text.replace("\x00", ""))
    for link in re.findall(r"\]\(([^)\n]*)\)", text):
        if link.startswith("#") or re.match(r"[a-zA-Z][\w+.-]*:", link):
            continue
        path = unquote(link.split("#")[0].strip("<>"))
        path = re.sub(r":\d+(?::\d+)?$", "", path)
        if not path or not (directory / Path(path).expanduser()).exists():
            errors.append(f"本地链接不存在 {link}")
    headings = re.findall(r"^#{1,2} .+$", template, re.M)
    if re.findall(r"^#{1,2} .+$", text, re.M) != headings:
        return errors + ["标题或章节顺序不符，应为 " + " / ".join(headings)]
    _, summary, env, analysis = re.split(r"^## .+$", text, flags=re.M)
    models = tables(template)
    before, _, after = env.partition("**原始复现命令**")
    check_table(next(iter(tables(before)), []), models[3], "复现环境", errors)
    check_table(next(iter(tables(after)), []), models[4], "原始材料", errors)
    if not after.lstrip().startswith("代码块"):
        errors.append("缺少原始复现命令或命令代码块为空")
    sections = re.split(r"^##### (.+)$", template, flags=re.M)
    fields = dict(zip(sections[1::2], sections[2::2]))
    check_problem_layout(
        summary, analysis, dict(zip(CATEGORIES, models[:3])), fields, errors, blocks
    )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = args.report.read_text(encoding="utf-8")
        errors = validate_structure(report, args.report.parent)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print("报告格式校验通过，请人工复核分组和证据。")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
