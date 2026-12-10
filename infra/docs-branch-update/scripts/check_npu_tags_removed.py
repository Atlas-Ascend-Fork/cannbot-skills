#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""检查指定目录下需要排除的 NPU 标签是否已被 remove_npu_tags.py 完全删除。

待检查的排除标签从 ditaval JSON 文件读取 (手动指定, 如 tests/ditaval.json):
取其中 action 为 exclude 的项的 val 作为检查目标 (val 支持逗号分隔的多类型)。
复用 remove_npu_tags.py 的标签起始正则与文件收集逻辑 (直接导入该模块, 保证
检查口径与删除逻辑一致), 递归扫描目标目录下全部 .md 文件, 检查残留的
<!-- npu="..." idN --> 起始标签的类型列表中是否仍含有排除标签:
- 整块应删未删、混合列表改写不彻底 (仍含排除类型)、嵌套子块未删均可检出;
- 纯 include 类型的标签块不计入 (remove_npu_tags 本就不处理)。

结果输出到 stdout: 已完全删除输出 true (退出码 0); 存在残留输出 false
(退出码 1) 并同步输出未完全删除标签的清单 (文件:行号 起始标签 残留类型);
参数/环境错误退出码 2。

用法:
    python3 check_npu_tags_removed.py <ditaval.json> [-d <目录|文件>]
"""

import argparse
import json
import os
import sys

# 复用 remove_npu_tags.py 的标签正则与文件收集、update_links.py 的 git 工具,
# 保证检查口径与删除逻辑一致
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remove_npu_tags as rt
import update_links as ul


def load_excluded_types(json_path):
    """从 ditaval JSON 读取 action=exclude 的 val 项, 得到待检查的排除标签列表;
    val 支持逗号分隔的多类型, 按出现顺序去重。
    文件缺失、JSON 格式错误、缺少 npu 列表或无 exclude 项时返回 None。
    """
    try:
        with open(json_path, 'r', encoding='utf-8-sig') as handle:
            data = json.load(handle)
    except Exception:
        return None
    items = data.get('npu') if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    excluded = []
    for item in items:
        if not isinstance(item, dict) or item.get('action') != 'exclude':
            continue
        val = item.get('val')
        if not isinstance(val, str):
            continue
        for part in val.split(','):
            part = part.strip()
            if part and part not in excluded:
                excluded.append(part)
    return excluded or None


def display_path(path, base):
    """相对目标根 base 的展示路径; 跨盘等无法取相对路径时回退绝对路径。"""
    try:
        return os.path.relpath(path, base).replace(os.sep, '/')
    except ValueError:
        return os.path.abspath(path).replace(os.sep, '/')


def byte_line_no(data, offset):
    """返回字节偏移 offset 所在的行号 (1 起)。"""
    return data.count(b'\n', 0, offset) + 1


def main():
    parser = argparse.ArgumentParser(
        description='检查需要排除的 NPU 标签是否已被完全删除: 排除标签取自 ditaval JSON '
                    '中 action=exclude 的 val 项, 输出 true 或 false, '
                    'false 时同步输出未完全删除标签清单')
    parser.add_argument('json', metavar='JSON',
                        help='ditaval JSON 文件 (如 tests/ditaval.json), '
                             '取 action=exclude 的 val 项为检查目标')
    parser.add_argument('-d', '--dir', metavar='DIR', default=None,
                        help='目标目录 (递归全部 .md) 或单个 .md 文件 (默认: <仓库根>/docs/zh)')
    args = parser.parse_args()

    excluded = load_excluded_types(args.json)
    if excluded is None:
        sys.stderr.write('[ERROR] 无法从 {0} 读取排除标签 (文件不存在、JSON 格式错误、'
                         '缺少 npu 列表或无 exclude 项)\n'.format(args.json))
        sys.exit(2)
    excluded_set = set(excluded)

    target = args.dir
    if not target:
        repo_root = ul.run_git(['git', 'rev-parse', '--show-toplevel'])
        target = os.path.join(repo_root, 'docs', 'zh') if repo_root else os.path.join('docs', 'zh')
    if not os.path.exists(target):
        sys.stderr.write('[ERROR] 目标不存在: {0}\n'.format(target))
        sys.exit(2)
    if os.path.isfile(target) and os.path.splitext(target)[1].lower() != '.md':
        sys.stderr.write('[ERROR] 目标文件不是 .md 文件: {0}\n'.format(target))
        sys.exit(2)

    files = rt.collect_md_files(target)
    base = os.path.abspath(target)
    if os.path.isfile(base):
        base = os.path.dirname(base)
    sys.stderr.write('[INFO] 排除标签 ({0} 个): {1} | 扫描 {2} 个 .md 文件\n'.format(
        len(excluded), ','.join(excluded), len(files)))

    findings = []   # (相对路径, 行号, 起始标签原文, 残留类型)
    for path in files:
        with open(path, 'rb') as handle:
            data = handle.read()
        rel = display_path(path, base)
        for m in rt.NPU_START_TAG_RE.finditer(data):
            attr = m.group(1).decode('utf-8', 'replace')
            attr_types = dict.fromkeys(p.strip() for p in attr.split(','))
            hits = [t for t in attr_types if t in excluded_set]
            if hits:
                findings.append((rel, byte_line_no(data, m.start()),
                                 m.group(0).decode('utf-8', 'replace'), tuple(hits)))

    findings.sort(key=lambda item: (item[0], item[1], item[2]))
    if findings:
        print('false')
        print('')
        print('未完全删除标签清单 (共 {0} 处):'.format(len(findings)))
        for rel, line, tag, hits in findings:
            print('- {0}:{1} {2} (残留: {3})'.format(rel, line, tag, ', '.join(hits)))
        sys.exit(1)
    print('true')
    sys.exit(0)


if __name__ == '__main__':
    main()
