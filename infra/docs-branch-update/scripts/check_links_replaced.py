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
"""检查指定目录下的链接是否已被 update_links.py 完全替换。

以手动指定的 CANN 版本分支为入参, 复用 update_links.py 的替换规则表与分支
映射 (直接导入该模块, 保证检查口径与替换逻辑完全一致), 递归扫描目标目录下
全部 .md 文件, 检查各规则应替换的 master/latest 链接是否仍有残留:

- 无法映射版本号的规则 (分支不符合 X.Y.Z[-beta.N] 格式, 或中间位为 0 的 beta 分支
  探测上一个正式版本失败): 与 update_links 一致按"保持原样"处理, 不计为未替换,
  逐条列入 stdout 清单"保持原样、不计入检查的链接"部分, 并按规则以 [NOTE] 汇总
  处数 (stderr); 中间位为 0 的 beta 探测成功时与 update_links 一致按探测到的
  正式版本分组, 相关链接计入检查;
- Ascend/pytorch 规则与 update_links 相同: 仅在扫描到该类链接时才在线查询
  映射分支 (整个运行只查询一次)。查询失败属"本次未能检查"的运行级事件,
  不属于"保持原样"类别: 仅以单条 [NOTE] 汇总具体原因与处数 (stderr),
  不逐条列、不计入检查结果, 建议稍后重跑或人工确认;
- 分支为 master/main/HEAD 时拒绝执行 (与 update_links 一致)。

结果输出到 stdout: 完全替换输出 true (退出码 0); 存在残留输出 false
(退出码 1) 并同步输出未替换链接清单 (文件:行号 [规则] 链接 应替换为 X);
无法映射的规则链接在其后逐条列明 (不影响判定)。参数/环境错误退出码 2。

用法:
    python3 check_links_replaced.py <分支> [-d <目录|文件>]
"""

import argparse
import os
import sys

# 复用 update_links.py 的替换规则与分支映射, 保证与替换逻辑口径一致
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update_links as ul


def rule_expected(repl):
    """从替换模板提取期望的替换值 (去掉 \\g<1>/\\g<2> 组引用部分)。"""
    return repl.replace(b'\\g<1>', b'').replace(b'\\g<2>', b'')


def byte_line_no(data, offset):
    """返回字节偏移 offset 所在的行号 (1 起)。"""
    return data.count(b'\n', 0, offset) + 1


def display_path(path, base):
    """相对目标根 base 的展示路径; 跨盘等无法取相对路径时回退绝对路径。"""
    try:
        return os.path.relpath(path, base).replace(os.sep, '/')
    except ValueError:
        return os.path.abspath(path).replace(os.sep, '/')


# 各规则确定性映射失败 (与 update_links 口径一致) 的原因短语, 用于"保持原样"
# 清单分组头与 [NOTE] 汇总的展示
MAP_FAIL_REASONS = {
    'cann/pypto-gym': '无法映射上一正式版本',
    'Ascend': '无法映射 Ascend 分支',
    'pytorch仓': '无法映射 Ascend 分支',
    'hiascendPytorch': '无法映射 Ascend 分支',
    'hiascendTF': '无法映射 TF 文档版本',
}


def map_fail_detail(name, probe_reason):
    """映射失败原因短语: 静态 MAP_FAIL_REASONS 短语, 探测失败时附具体失败原因。"""
    detail = MAP_FAIL_REASONS.get(name, '无法映射目标版本号')
    if probe_reason:
        detail = ('{0}; 中间位为 0 的 beta 未能确定上一个正式版本: {1}'
                  .format(detail, probe_reason))
    return detail


def main():
    """入口: 解析分支与目标 -> 探测锚定 -> 复用 update_links 规则表扫描残留的
    master/latest 链接 -> 输出 true/false 与未替换清单 (退出码 0/1)。
    """
    parser = argparse.ArgumentParser(
        description='检查 update_links.py 应替换的 master/latest 链接是否已完全替换: '
                    '输出 true 或 false, false 时同步输出未替换链接清单; '
                    '无法映射的规则链接逐条列入"保持原样"部分 (不影响判定)')
    parser.add_argument('branch', metavar='BRANCH',
                        help='CANN 版本分支 (如 9.3.0-beta.1), 手动指定')
    parser.add_argument('-d', '--dir', metavar='DIR', default=None,
                        help='目标目录 (递归全部 .md) 或单个 .md 文件 (默认: <仓库根>/docs/zh)')
    args = parser.parse_args()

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

    branch = args.branch
    if branch in ('master', 'main', 'HEAD'):
        sys.stderr.write("[ERROR] 分支为 '{0}', 链接替换检查无意义, "
                          '请指定版本分支\n'.format(branch))
        sys.exit(2)

    # 探测锚定与 update_links 一致: 目标所在 git 仓 (中间位为 0 的 beta 分支的
    # 上一个正式版本探测)
    ul.set_probe_repo(target)
    link_rules, ascend_branch = ul.build_link_rules(branch)
    # 中间位为 0 的 beta 探测失败的具体原因 (None = 未触发探测或探测成功):
    # 存在时附入 [NOTE] 与"保持原样"分组原因, 与 update_links 的告警口径一致
    probe_reason = ul.PREV_RELEASE_STATE['reason']
    files = ul.collect_md_files(target)
    base = os.path.abspath(target)
    if os.path.isfile(base):
        base = os.path.dirname(base)
    sys.stderr.write('[INFO] 分支 {0}, 扫描 {1} 个 .md 文件\n'.format(branch, len(files)))

    warnings = []
    findings = []   # (相对路径, 行号, 规则名, 匹配文本, 期望替换值): 计入判定的残留
    skipped = []    # (相对路径, 行号, 规则名, 匹配文本): 映射失败, 保持原样、不计入检查
    unchecked_count = 0    # pytorch 在线查询失败, 本次未能检查的链接处数
    unchecked_reason = None

    for path in files:
        with open(path, 'rb') as handle:
            data = handle.read()
        rel = display_path(path, base)
        for name, pattern, repl in link_rules:
            hits = list(pattern.finditer(data))
            if not hits:
                continue
            if name == 'pytorch仓':
                if ascend_branch is None:
                    # 确定性映射失败: 保持原样、不计入检查, 逐条列入"保持原样"部分
                    for m in hits:
                        skipped.append((rel, byte_line_no(data, m.start()),
                                        name, m.group(0)))
                    continue
                repl = ul.get_pytorch_repl(ascend_branch, warnings)
                if repl is None:
                    # 在线查询失败属"本次未能检查"的运行级事件, 不属于"保持原样"
                    # 类别: 仅 [NOTE] 汇总具体原因与处数, 不逐条列、不计入检查结果
                    unchecked_count += len(hits)
                    unchecked_reason = (ul.PYTORCH_FETCH_STATE['reason']
                                        or 'Ascend/pytorch 映射分支未获取')
                    continue
            elif repl is None:
                # 确定性映射失败: 保持原样、不计入检查, 逐条列入"保持原样"部分
                for m in hits:
                    skipped.append((rel, byte_line_no(data, m.start()),
                                    name, m.group(0)))
                continue
            expected = rule_expected(repl)
            for m in hits:
                findings.append((rel, byte_line_no(data, m.start()),
                                 name, m.group(0), expected))

    # [NOTE] 汇总 (stderr): 映射失败的逐条清单在 stdout"保持原样"部分
    map_fail = {}
    for _, _, name, _ in skipped:
        map_fail[name] = map_fail.get(name, 0) + 1
    for name in sorted(map_fail):
        sys.stderr.write('[NOTE] 规则 {0} 无法映射 (分支 {1} {2}), {3} 处链接保持原样、'
                         '不计入检查结果, 详见清单"保持原样、不计入检查的链接"部分\n'
                         .format(name, branch,
                                 map_fail_detail(name, probe_reason),
                                 map_fail[name]))
    if unchecked_count:
        sys.stderr.write('[NOTE] 本次未能检查 {0} 处 pytorch仓 链接 (原因: {1}), '
                         '不计入检查结果, 建议稍后重跑或人工确认\n'
                         .format(unchecked_count, unchecked_reason))

    findings.sort(key=lambda item: (item[0], item[1], item[2]))
    print('false' if findings else 'true')
    if findings:
        print('')
        print('未替换链接清单 (共 {0} 处):'.format(len(findings)))
        for rel, line, name, text, expected in findings:
            print('- {0}:{1} [{2}] {3} (应替换为 {4})'.format(
                rel, line, name, text.decode('utf-8', 'replace'),
                expected.decode('utf-8', 'replace')))
    if skipped:
        skipped.sort(key=lambda item: (item[2], item[0], item[1]))
        print('')
        print('---- 保持原样、不计入检查的链接 (共 {0} 处) ----'.format(len(skipped)))
        current_rule = None
        for rel, line, name, text in skipped:
            if name != current_rule:
                current_rule = name
                print('[{0}] 原因: 分支 {1} {2}'.format(
                    name, branch, map_fail_detail(name, probe_reason)))
            print('- {0}:{1} [{2}] {3}'.format(
                rel, line, name, text.decode('utf-8', 'replace')))
    sys.exit(1 if findings else 0)


if __name__ == '__main__':
    main()
