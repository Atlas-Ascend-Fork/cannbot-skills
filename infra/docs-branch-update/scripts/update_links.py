#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""文档参考链接版本号更新: 按当前分支映射更新 gitcode.com 与 www.hiascend.com 链接中的版本号。

先按映射直接修改链接, 修改完成后对全部替换后链接 (去重) 在线校验: 替换目标为 404 的
链接逐处回退为原链接 (不保留无效修改), 修改清单中单独列明 404 回退明细 (链接列表与原因);
限流/不可达/跳过 (hiascend 为 SPA 站点) 不回退, 如实报告。
Ascend/pytorch 的映射分支从 Ascend/docs 仓 TorchNPU手册名称汇总表在线查询, 未获取时
(仓还未创建对应 md、表中无 pytorch 链接或分支号等) 该类链接不做替换、保持原样,
修改清单"未替换链接"部分逐条列明链接与具体原因。
中间位为 0 的 beta 分支 (如 10.0.0-beta.1, 跨大版本的首个 beta) 的分组映射: 同组
正式版本无法由 X.(Y-1).0 算术得出 (如 9.3.0 之后直接拉出 10.0.0-beta.1, 同组
应为 9.3.0 而非 9.9.0), 改为探测上一个存在的正式非 beta 版本 (git ls-remote
--heads origin, 锚定目标 -d 所在 git 仓; 失败回退本地远端跟踪分支, 整个运行只
探测一次): pypto-gym -> 9.3.0、Ascend -> 26.3.0、TF 文档 -> 930; 探测失败时
相关链接保持原样并在告警中列明原因。
直接修改文件并输出修改清单 (修改后可用 git diff 复查、git checkout 回退)。
未显式指定 --output 且本次存在净命中时, 修改清单默认写入当前仓库固定目录下带
时间戳后缀的新文件 <仓库根>/reports/docs-branch-update/update_links-<时间戳>.md
(每次运行生成新文件、不覆盖历史报告; 零命中的幂等重跑不生成报告文件, 清单仍打印
控制台; 无 git 仓时回退当前目录)。
全部处理采用字节级读写与替换, 保持文件原有编码(UTF-8/GBK)与行尾(LF/CRLF)不变。

用法:
    python3 update_links.py [-d <目录|文件>] [-b <版本分支>] [--output <清单文件>]
"""

import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# gitcode 规则的组织名匹配忽略大小写 (cann/CANN、Ascend/ascend 等写法均命中), 替换仅更新
# 版本段、保留链接原有组织名写法 (GitCode 组织名不区分大小写, 在线校验不受影响);
# 仓库名仍按规范写法匹配。
# 1. gitcode.com/cann 组织下仓库的 master -> 当前版本分支 (cann/cann-samples、cann/pypto-gym 仓库除外)
#    master 后加 (?![-\w.]) 边界: 仅匹配完整分支段, master-backup/masterDocs 等其他分支不受影响
CANN_LINK_PATTERN = re.compile(rb'(gitcode\.com/(?i:cann)/(?!cann-samples/)(?!pypto-gym/)'
                              rb'[\w.-]+/(?:blob|tree)/)master(?![\w.-])')
# 2. gitcode.com/cann/pypto-gym 仓库的 master -> 当前分支映射的上一个正式版本
#    (该仓无 beta 分支, beta 分支按分组规则映射到上一个 9.x.0, 如 9.3.0-beta.1 -> 9.2.0)
PYTO_GYM_PATTERN = re.compile(rb'(gitcode\.com/(?i:cann)/pypto-gym/(?:blob|tree)/)master(?![\w.-])')
# 3. gitcode.com/Ascend 组织下仓库的 master -> 当前 CANN 分支映射的 Ascend 分支
#    (Ascend/docs、Ascend/pytorch 仓库除外)
ASCEND_LINK_PATTERN = re.compile(rb'(gitcode\.com/(?i:ascend)/(?!docs/)(?!pytorch/)'
                                rb'[\w.-]+/(?:blob|tree)/)master(?![\w.-])')
# 4. gitcode.com/Ascend/pytorch 仓库的 master -> CommonTerms 手册名称汇总表第三列第一个
#    pytorch 链接的分支号 (懒加载, 仅当目标中存在该类链接时才在线查询)
PYTORCH_CODE_PATTERN = re.compile(rb'(gitcode\.com/(?i:ascend)/pytorch/(?:blob|tree)/)master(?![\w.-])')
# 5. www.hiascend.com CANN 社区版 (zh/en 文档路径同规则): latest -> 分支名删除 '.' 与 '-'
HIAS_CANN_PATTERN = re.compile(rb'(www\.hiascend\.com/document/detail/(?:zh|en)/CANNCommunityEdition/)latest(/)')
# 6. www.hiascend.com Pytorch (zh/en 文档路径同规则): latest -> Ascend 分支删除 '.'
HIAS_PYTORCH_PATTERN = re.compile(rb'(www\.hiascend\.com/document/detail/(?:zh|en)/Pytorch/)latest(/)')
# 7. www.hiascend.com TensorFlowCommunity (zh/en 文档路径同规则): latest -> 分组后的 9.x.0 删除 '.'
HIAS_TF_PATTERN = re.compile(rb'(www\.hiascend\.com/document/detail/(?:zh|en)/TensorFlowCommunity/)latest(/)')

CANN_VERSION_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)(-beta\.\d+)?$')
# 正式版本分支名 (无 beta 后缀), 用于远端探测上一个存在的正式版本
OFFICIAL_VERSION_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)$')
PYTORCH_TERMS_PATH = 'FrameworkPTAdapter/CommonTerms/{0} TorchNPU手册名称汇总.md'
# 分支字符集排除 ) " ' < >: Markdown 纯文本以空白/竖线收尾, HTML <a href="..."> 属性中
# 链接以引号与尖括号收尾, 均不应吃进分支号
PYTORCH_LINK_RE = re.compile(r"gitcode\.com/Ascend/pytorch/(?:blob|tree)/([^/\s)\"'<>]+)")

LINK_RULES = ('cann', 'cann/pypto-gym', 'Ascend', 'pytorch仓',
              'hiascendCANN', 'hiascendPytorch', 'hiascendTF')

# Ascend/pytorch 映射分支懒加载缓存: 整个运行过程只查询一次; reason 记录未获取的具体原因
PYTORCH_FETCH_STATE = {'fetched': False, 'repl': None, 'reason': None}

# 中间位为 0 的 beta 分支 (如 10.0.0-beta.1) 的同组正式版本 (上一个存在的正式非 beta
# 版本) 懒加载缓存: 整个运行只探测一次; reason 记录未获取的具体原因, 供告警引用
PREV_RELEASE_STATE = {'fetched': False, 'version': None, 'reason': None}

# 版本分支探测的锚定仓库 (目标 -d 所在的 git 仓顶层目录): 从非目标仓目录运行时,
# ls-remote origin 探测的必须是目标仓库的远端, 而非当前目录仓库的远端;
# 未设置 (None) 时回退当前目录所在仓
PROBE_REPO = [None]


def set_probe_repo(target):
    """锚定版本分支探测的仓库: 目标 (-d, 文件取其目录) 所在的 git 仓; 目标不在
    git 仓时回退当前目录所在仓 (均探测失败时 PROBE_REPO 保持 None, 探测命令
    按当前目录执行)。在 build_link_rules 之前调用 (main 与 check_links_replaced)。
    """
    anchor = target if os.path.isdir(target) else os.path.dirname(os.path.abspath(target))
    top = run_git(['git', '-C', anchor, 'rev-parse', '--show-toplevel'])
    PROBE_REPO[0] = top or run_git(['git', 'rev-parse', '--show-toplevel'])


# git 子进程调用约束: 超时秒数 (网络类命令如 ls-remote 可能因远端无响应或
# 凭据交互挂起, 必须有界)
GIT_TIMEOUT_SECONDS = 30


def run_git(args):
    """执行 git 命令, 返回去除首尾空白的输出; 失败或超时返回 None。

    stdin 接 DEVNULL 且置 GIT_TERMINAL_PROMPT=0, 防止 ls-remote 等网络类命令在
    需要凭据/无终端场景下交互挂起; 超时经现有异常兜底返回 None, 探测场景据此
    回退本地远端跟踪分支。
    """
    env = dict(os.environ)
    env['GIT_TERMINAL_PROMPT'] = '0'
    try:
        out = subprocess.check_output(args, stderr=subprocess.DEVNULL,
                                      stdin=subprocess.DEVNULL, env=env,
                                      timeout=GIT_TIMEOUT_SECONDS)
        return out.decode('utf-8', errors='replace').strip()
    except Exception:
        return None


def detect_branch(explicit):
    """解析版本分支: 优先使用显式指定, 否则自动获取当前 git 分支。"""
    branch = explicit
    if not branch:
        branch = run_git(['git', 'branch', '--show-current'])
        if not branch:
            branch = run_git(['git', 'rev-parse', '--abbrev-ref', 'HEAD'])
    return branch


def probe_git(args_suffix):
    """在探测锚定仓库 (PROBE_REPO, 未设置时当前目录所在仓) 执行 git 命令。"""
    if PROBE_REPO[0]:
        return run_git(['git', '-C', PROBE_REPO[0]] + args_suffix)
    return run_git(['git'] + args_suffix)


def fetch_prev_official_release(branch):
    """中间位为 0 的 beta 分支 (如 10.0.0-beta.1, 跨大版本的首个 beta) 的同组正式
    版本: 上一个存在的正式非 beta 版本。分组算术 X.(Y-1).0 在 Y=0 时越界、无法推导
    (如 9.3.0 之后直接拉出 10.0.0-beta.1, 同组应为 9.3.0 而非 9.9.0), 改为从远端
    分支列表确定: 取版本号小于当前分支的最大正式版本分支 (版本按 major/minor/patch
    数值比较, 如 9.10.0 > 9.9.0)。

    探测锚定 PROBE_REPO 指定的仓库 (目标 -d 所在 git 仓, 未设置时当前目录所在仓):
    git ls-remote --heads origin (远端权威) -> 本地远端跟踪分支 (远端不可达时的
    回退, 可能为过期数据)。返回 (版本 or None, 失败原因)。
    """
    match = CANN_VERSION_RE.match(branch)
    if not match:
        return None, '分支不符合版本号规则'
    current = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    output = probe_git(['ls-remote', '--heads', 'origin'])
    source = 'git ls-remote --heads origin'
    if not output:
        output = probe_git(['for-each-ref',
                            '--format=%(refname:short)', 'refs/remotes/origin'])
        source = '本地远端跟踪分支 (远端不可达, 可能为过期数据)'
    if not output:
        return None, '无法获取远端分支列表 (ls-remote 与本地远端跟踪分支均失败)'
    best = None
    for line in output.splitlines():
        ref = line.split('\t', 1)[1] if '\t' in line else line
        if ref.startswith('refs/heads/'):
            name = ref[len('refs/heads/'):]
        elif ref.startswith('origin/'):
            name = ref[len('origin/'):]
        else:
            continue
        version_match = OFFICIAL_VERSION_RE.match(name)
        if not version_match:
            continue
        version = (int(version_match.group(1)), int(version_match.group(2)),
                   int(version_match.group(3)))
        if version >= current:
            continue
        if best is None or version > best[0]:
            best = (version, name)
    if best is None:
        return None, '未找到早于当前分支的正式版本分支 (来源: {0})'.format(source)
    return best[1], None


def get_prev_official_release(branch):
    """(懒加载) 中间位为 0 的 beta 分支的同组正式版本 (上一个存在的正式非 beta
    版本), 整个运行只探测一次; 无法确定时返回 None, 原因缓存在
    PREV_RELEASE_STATE['reason'] 供告警引用。
    """
    if not PREV_RELEASE_STATE['fetched']:
        PREV_RELEASE_STATE['fetched'] = True
        version, reason = fetch_prev_official_release(branch)
        PREV_RELEASE_STATE['version'] = version
        PREV_RELEASE_STATE['reason'] = reason
    return PREV_RELEASE_STATE['version']


def branch_to_doc_version(branch):
    """hiascend CANN 社区版文档版本号: 分支名删除 '.' 与 '-'。例如 9.3.0-beta.1 -> 930beta1。"""
    return branch.replace('.', '').replace('-', '')


def cann_to_ascend_branch(branch):
    """CANN 分支映射为对应的 Ascend 分支:
    - 正式版 9.X.0        -> 26.X.0
    - 测试版 9.X.0-beta.N -> 26.(X-1).0
    即 9.x.0 与 9.(x+1).0-beta.* 对应同一 Ascend 分支 (例如 9.2.0 与
    9.3.0-beta.* 均对应 26.2.0)。中间位为 0 的 beta (如 10.0.0-beta.1, 跨大版本的
    首个 beta) 算术越界, 改按上一个存在的正式版本分组 (如 9.3.0 之后拉出
    10.0.0-beta.1 -> 同组 9.3.0 -> 26.3.0)。分支不符合版本号规则、或上一个
    正式版本无法确定时返回 None。
    """
    match = CANN_VERSION_RE.match(branch)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3))
    is_beta = match.group(4) is not None
    ascend_minor = minor - 1 if is_beta else minor
    if ascend_minor < 0:
        # 中间位为 0 的 beta: 同组正式版本跨大版本, 由上一个存在的正式版本确定;
        # 无法确定时返回 None, 相关链接保持原样
        grouped = get_prev_official_release(branch)
        if grouped is None:
            return None
        return cann_to_ascend_branch(grouped)
    return '{0}.{1}.{2}'.format(major + 17, ascend_minor, patch)


def branch_to_tf_version(branch):
    """hiascend TensorFlowCommunity 文档版本号: 当前分支 9.x.0 与 9.(x+1).0-beta.* 同组
    对应 TF 版本 9.x.0, 再删除 '.'。例如 9.3.0-beta.1 -> 9.2.0 -> 920。
    中间位为 0 的 beta (如 10.0.0-beta.1) 算术越界, 改按上一个存在的正式版本取
    (如 9.3.0 之后拉出 10.0.0-beta.1 -> 9.3.0 -> 930)。无法确定时返回 None。
    """
    match = CANN_VERSION_RE.match(branch)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    is_beta = match.group(4) is not None
    tf_minor = minor - 1 if is_beta else minor
    if tf_minor < 0:
        # 中间位为 0 的 beta: 同组正式版本跨大版本, 取上一个存在的正式版本
        grouped = get_prev_official_release(branch)
        if grouped is None:
            return None
        return grouped.replace('.', '')
    return '{0}.{1}.0'.format(major, tf_minor).replace('.', '')


def branch_to_prev_release(branch):
    """当前分支映射为上一个正式版本(保留版本号格式): beta 9.X.0-beta.N -> 9.(X-1).0,
    正式版 9.X.0 -> 9.X.0。例如 9.3.0-beta.1 -> 9.2.0, 9.2.0 -> 9.2.0。
    中间位为 0 的 beta (如 10.0.0-beta.1) 算术越界, 直接取上一个存在的正式版本
    (如 9.3.0 之后拉出 10.0.0-beta.1 -> 9.3.0)。
    用于无 beta 分支的仓(如 cann/pypto-gym)的链接映射。分支不符合版本号规则、
    或上一个正式版本无法确定时返回 None。
    """
    match = CANN_VERSION_RE.match(branch)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    is_beta = match.group(4) is not None
    ref_minor = minor - 1 if is_beta else minor
    if ref_minor < 0:
        # 中间位为 0 的 beta: 上一个正式版本跨大版本, 取上一个存在的正式版本
        return get_prev_official_release(branch)
    return '{0}.{1}.0'.format(major, ref_minor)


def fetch_pytorch_branch(ascend_branch):
    """从 Ascend/docs 仓 FrameworkPTAdapter/CommonTerms 下 '<Ascend分支> TorchNPU手册名称汇总.md'
    的表格第三列 (gitcode链接) 中, 取第一个 gitcode.com/Ascend/pytorch 链接的分支号。
    例如 Ascend 分支 26.2.0 -> v2.14.0-26.2.0。
    兼容 Markdown 管道表格与 HTML <table> 两种写法, Markdown 行优先, 未命中再按
    <tr>/<td|th> 结构解析 HTML 表格 (链接可为纯文本或 <a> 标签属性)。

    返回 (分支号, 失败原因): 失败时分支号为 None 并携带具体原因, 供修改清单"未替换链接"
    部分逐条列明 —— Ascend/docs 仓还未创建该 md (请等待创建)、md 表格中未找到
    Ascend/pytorch 链接或分支号、网络或服务不可用等。
    """
    if not ascend_branch:
        return None, '当前分支无法映射 Ascend 分支, 未查询 TorchNPU手册名称汇总'
    url = ('https://gitcode.com/api/v5/repos/Ascend/docs/contents/'
           + urllib.parse.quote(PYTORCH_TERMS_PATH.format(ascend_branch)) + '?ref=master')
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        response = urllib.request.urlopen(request, timeout=30)
        payload = json.loads(response.read().decode('utf-8'))
        text = base64.b64decode(payload['content']).decode('utf-8')
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None, ("Ascend/docs 仓还未创建 '{0} TorchNPU手册名称汇总.md', "
                          '请等待创建'.format(ascend_branch))
        return None, "获取 '{0} TorchNPU手册名称汇总.md' 失败 (HTTP {1})".format(
            ascend_branch, error.code)
    except Exception:
        return None, "获取 '{0} TorchNPU手册名称汇总.md' 失败 (网络或服务不可用)".format(
            ascend_branch)
    for line in text.splitlines():
        if not line.startswith('|'):
            continue
        cells = line.split('|')
        if len(cells) <= 3:
            continue
        match = PYTORCH_LINK_RE.search(cells[3])
        if match:
            return match.group(1), None
    # 汇总表为 HTML <table> 写法时, 按 <tr>/<td|th> 结构取每行第三列单元格,
    # 单元格内容 (含 <a> 标签属性中的链接) 搜索第一个 Ascend/pytorch 链接。
    for row in re.finditer(r'<tr\b[^>]*>(.*?)</tr\s*>', text, re.I | re.S):
        cells = re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]\s*>', row.group(1), re.I | re.S)
        if len(cells) < 3:
            continue
        match = PYTORCH_LINK_RE.search(cells[2])
        if match:
            return match.group(1), None
    return None, ("'{0} TorchNPU手册名称汇总.md' 表格第三列未找到 Ascend/pytorch "
                  '链接或分支号, 请检查该手册名称汇总表'.format(ascend_branch))


def get_pytorch_repl(ascend_branch, warnings):
    """懒加载并缓存 Ascend/pytorch 映射分支的替换模板。

    未获取时缓存具体原因 (供清单"未替换链接"部分列明) 并输出告警。
    """
    if not PYTORCH_FETCH_STATE['fetched']:
        PYTORCH_FETCH_STATE['fetched'] = True
        pytorch_branch, reason = fetch_pytorch_branch(ascend_branch)
        if pytorch_branch:
            PYTORCH_FETCH_STATE['repl'] = b'\\g<1>' + pytorch_branch.encode('utf-8')
        else:
            PYTORCH_FETCH_STATE['reason'] = reason
            warnings.append('规则 pytorch仓 映射未获取: {0}, 相关链接保持原样 '
                            '(见清单"未替换链接"部分)'.format(reason))
    return PYTORCH_FETCH_STATE['repl']


def build_link_rules(branch):
    """按分支构建链接替换规则表 [(规则名, 已编译模式, 替换模板 or None)]。

    替换模板使用 \\g<1>/\\g<2> 组引用; 为 None 表示该规则依赖的版本映射失败或需懒加载。
    """
    ascend_branch = cann_to_ascend_branch(branch)
    tf_version = branch_to_tf_version(branch)
    prev_release = branch_to_prev_release(branch)
    rules = [
        ('cann', CANN_LINK_PATTERN, b'\\g<1>' + branch.encode('utf-8')),
        ('cann/pypto-gym', PYTO_GYM_PATTERN,
         b'\\g<1>' + prev_release.encode('utf-8') if prev_release else None),
        ('Ascend', ASCEND_LINK_PATTERN,
         b'\\g<1>' + ascend_branch.encode('utf-8') if ascend_branch else None),
        ('pytorch仓', PYTORCH_CODE_PATTERN, None),  # 懒加载
        ('hiascendCANN', HIAS_CANN_PATTERN,
         b'\\g<1>' + branch_to_doc_version(branch).encode('utf-8') + b'\\g<2>'),
        ('hiascendPytorch', HIAS_PYTORCH_PATTERN,
         b'\\g<1>' + ascend_branch.replace('.', '').encode('utf-8') + b'\\g<2>'
         if ascend_branch else None),
        ('hiascendTF', HIAS_TF_PATTERN,
         b'\\g<1>' + tf_version.encode('utf-8') + b'\\g<2>' if tf_version else None),
    ]
    return rules, ascend_branch


def collect_md_files(target):
    """收集目标目录(递归)下的全部 .md 文件; 目标为单个文件时校验后缀。"""
    if os.path.isfile(target):
        if os.path.splitext(target)[1].lower() != '.md':
            sys.stderr.write('[ERROR] 目标文件不是 .md 文件: {0}\n'.format(target))
            sys.exit(1)
        return [target]
    files = []
    for root, _, names in os.walk(target):
        for name in names:
            if os.path.splitext(name)[1].lower() == '.md':
                files.append(os.path.join(root, name))
    files.sort()
    return files


def display_relpath(path):
    """相对当前目录的展示路径; Windows 跨盘符等无法取相对路径时回退绝对路径。"""
    try:
        return os.path.relpath(path)
    except ValueError:
        return os.path.abspath(path)


REPORT_RELPATH = ('reports', 'docs-branch-update')


def default_report_path(repo_root, name):
    """修改清单默认落盘位置: 当前仓库固定目录 (无 git 仓时回退当前目录), 文件名带
    本地时间戳后缀 (YYYYMMDD-HHMMSS, 同秒冲突时追加序号), 每次运行生成新文件、
    不覆盖历史报告, 例如 <仓库根>/reports/docs-branch-update/update_links-20261203-104512.md。
    """
    base = os.path.join(repo_root or os.getcwd(), *REPORT_RELPATH, name)
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    path = '{0}-{1}.md'.format(base, timestamp)
    sequence = 1
    while os.path.exists(path):
        path = '{0}-{1}-{2}.md'.format(base, timestamp, sequence)
        sequence += 1
    return path


def write_report(path, manifest, title):
    """将修改清单写入报告文件 (markdown 包装); 目录不存在时自动创建。

    写入失败仅告警不中断: 目标文件修改已生效, 清单仍完整打印在控制台。
    """
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(title + '\n\n```\n')
            handle.write(manifest)
            handle.write('\n```\n')
    except OSError as error:
        sys.stderr.write('[WARN] 修改清单写入 {0} 失败 ({1}), 清单见控制台输出\n'
                         .format(path, error))
        return
    print('')
    print('[INFO] 修改清单已写入: {0}'.format(path))


def exclude_report_paths(files, report_path, default_report):
    """从待处理文件列表中排除报告文件: 报告文件本身与固定位置报告目录下的
    历史报告, 避免被当作目标文档再次修改 (显式 --output 指到目标目录内时
    仅排除该文件, 不排除其所在目录)。
    """
    report_abs = os.path.abspath(report_path)
    report_dir = os.path.abspath(os.path.dirname(default_report)) + os.sep
    kept = []
    for path in files:
        absolute = os.path.abspath(path)
        if absolute != report_abs and not absolute.startswith(report_dir):
            kept.append(path)
    return kept


def process_file(path, branch, link_rules, ascend_branch, warnings):
    """处理单个文件的链接更新, 返回 (新数据, 是否有变化, 文件级统计)。不写回。"""
    with open(path, 'rb') as handle:
        original = handle.read()
    data = original
    stats = {'links': {}, 'link_pairs': {}, 'links_404': {},
             'links_kept': {}, 'kept_reasons': {}, 'checked_urls': set()}

    for name, pattern, repl in link_rules:
        if not pattern.search(data):
            continue
        if name == 'pytorch仓' and repl is None:
            # 懒加载: 仅当目标中实际存在该类链接时才在线查询 CommonTerms (运行级缓存)
            repl = get_pytorch_repl(ascend_branch, warnings)
            if repl is None:
                # 映射未获取 (如 Ascend/docs 仓还未创建对应手册名称汇总 md): 该类链接
                # 不做替换、保持原样, 逐处记录到 links_kept, 供清单"未替换链接"部分
                # 连同具体原因一起列明
                stats['kept_reasons'][name] = (PYTORCH_FETCH_STATE['reason']
                                               or 'Ascend/pytorch 映射分支未获取')
                for m in pattern.finditer(data):
                    before_full = extract_full_url(data, m.start(), m.end(),
                                                   m.group(0))
                    key = (name, before_full)
                    stats['links_kept'][key] = stats['links_kept'].get(key, 0) + 1
                continue
        elif repl is None:
            if PREV_RELEASE_STATE['reason'] is not None:
                warnings.append('规则 {0} 无法映射 (中间位为 0 的 beta 分支, 未能确定'
                                '上一个正式版本: {1}), 相关链接保持原样'
                                .format(name, PREV_RELEASE_STATE['reason']))
            else:
                warnings.append('规则 {0} 无法映射 (分支 {1} 不符合版本号规则), 相关链接保持原样'
                                .format(name, branch))
            continue
        count = 0
        for m in pattern.finditer(data):
            after = m.expand(repl)
            key = (name, m.group(0), after)
            stats['link_pairs'][key] = stats['link_pairs'].get(key, 0) + 1
            stats['checked_urls'].add(extract_full_url(data, m.start(), m.end(), after))
            count += 1
        if count:
            stats['links'][name] = stats['links'].get(name, 0) + count
            data = pattern.sub(repl, data)

    return data, data != original, stats


# =========================================================================================================
# 修改后链接有效性校验
# =========================================================================================================
# URL 向前识别的 scheme 前缀
URL_SCHEMES = (b'https://', b'http://')
# URL 终止字符: 空白 " ' < > | ` ] 以及非 ASCII 字节; ) 不直接终止,
# 按配对计数处理: 未配对的 ) 终止 URL (Markdown [text](url) 收尾),
# 路径内成对的 ( ) (如 docs/en/custom_APIs/cpp/(beta)xxx.md) 属于 URL 本体
URL_STOP_BYTES = b' \t\r\n"\'<>|`]'


def extract_full_url(data, match_start, match_end, replacement):
    """提取匹配所在的完整 URL, 返回替换后的完整 URL (bytes)。

    自匹配处向后扫描至链接终止字符, 向前识别 https:// 或 http:// 前缀;
    保留普通路径、查询串 (?...)、片段 (#...) 及 Markdown/HTML 包装的完整形态。
    括号按配对计数: 路径内成对的 ( ) (如 cpp/(beta)xxx.md) 属于 URL,
    未配对的 ) 视为 Markdown 收尾括号, 终止 URL。
    """
    end = match_end
    paren_depth = 0
    while end < len(data):
        byte = data[end]
        if byte in URL_STOP_BYTES or byte > 126 or byte < 33:
            break
        if byte == 0x29:
            # b')': 未配对时为 Markdown 收尾, 终止 URL; 配对内的 ) 属于 URL
            if paren_depth == 0:
                break
            paren_depth -= 1
        elif byte == 0x28:
            # b'(': 计入括号深度, 与其后的 ) 配对
            paren_depth += 1
        end += 1
    start = match_start
    for scheme in URL_SCHEMES:
        pos = match_start - len(scheme)
        if pos >= 0 and data[pos:match_start] == scheme:
            start = pos
            break
    return data[start:match_start] + replacement + data[match_end:end]


GITCODE_URL_RE = re.compile(
    r'https?://gitcode\.com/([\w.-]+)/([\w.-]+)/(?:blob|tree)/([^/?#\s]+)(?:[/?#]\S*)?')

# ---- WAF 突发限流防护: 全局限速 + 429/403 退避重试 ----
# 相邻请求起始的最小间隔 (秒), 全局生效, 约束 API 请求总速率不超过 ~10 req/s
REQUEST_MIN_INTERVAL = 0.1
# 429 最多重试次数, 退避时长为 1s/2s/4s 再加随机抖动
RATE_LIMIT_RETRIES = 3
# Retry-After 响应头的等待上限 (秒), 防止异常大的响应值阻塞整个校验
RATE_LIMIT_MAX_SLEEP = 30.0

_throttle_lock = threading.Lock()
_throttle_next_start = [0.0]


def throttle_request():
    """全局限速: 锁内预约本请求的起始时刻, 保证相邻请求起始间隔不小于
    REQUEST_MIN_INTERVAL; 等待在锁外 sleep, 不阻塞其他线程预约。
    """
    with _throttle_lock:
        now = time.monotonic()
        start = max(now, _throttle_next_start[0] + REQUEST_MIN_INTERVAL)
        _throttle_next_start[0] = start
    if start > now:
        time.sleep(start - now)


def retry_after_seconds(error):
    """解析 429 响应的 Retry-After 头 (仅支持秒数值): 无头或无法解析返回 None,
    交由指数退避兜底; 解析结果按 RATE_LIMIT_MAX_SLEEP 封顶。
    """
    if not error.headers:
        return None
    try:
        return max(0.0, min(float(error.headers.get('Retry-After', '')),
                            RATE_LIMIT_MAX_SLEEP))
    except ValueError:
        return None


def check_link(url):
    """校验单个修改后链接的有效性, 返回 (状态, 说明)。

    gitcode.com 链接通过 GitCode API 检查分支与路径是否存在 (200 -> 有效,
    404 -> 分支或路径不存在): 有路径时用 contents API, 无路径 (仓库根) 时
    contents API 不校验 ref, 改用 branches API 校验分支存在性;
    www.hiascend.com 为 SPA 站点, HTTP 状态不反映内容存在性, 跳过校验。
    无 scheme 前缀的 gitcode.com / www.hiascend.com 链接 (替换与 URL 提取均
    不强制 scheme), 补 https:// 前缀后按上述规则正常校验/跳过。

    每次 API 请求 (含重试) 均先经全局限速; 429 优先按 Retry-After 头等待,
    否则指数退避 (1s/2s/4s + 抖动) 重试, 耗尽报 '限流'; 403 (WAF 拦截页
    常见) 延迟重试一次, 仍失败按 '不可达' 处理。
    """
    text = url.decode('utf-8', errors='replace')
    if text.startswith('gitcode.com/') or text.startswith('www.hiascend.com/'):
        text = 'https://' + text
    if text.startswith('https://www.hiascend.com') or text.startswith('http://www.hiascend.com'):
        return ('跳过', 'hiascend 为 SPA 站点, HTTP 状态不反映内容存在性')
    match = GITCODE_URL_RE.match(text)
    if not match:
        return ('格式异常', '链接格式无法解析')
    org, repo, branch = match.group(1), match.group(2), match.group(3)
    rest = text[match.end(3):]
    for sep in ('#', '?'):
        rest = rest.split(sep, 1)[0]
    path = rest.lstrip('/')
    if path:
        api = ('https://gitcode.com/api/v5/repos/{0}/{1}/contents/{2}?ref={3}'.format(
            org, repo, urllib.parse.quote(path, safe='/%'), branch))
    else:
        api = 'https://gitcode.com/api/v5/repos/{0}/{1}/branches/{2}'.format(org, repo, branch)

    rate_limit_retries = 0
    forbidden_retried = False
    while True:
        try:
            request = urllib.request.Request(api, headers={'User-Agent': 'Mozilla/5.0'})
            throttle_request()
            response = urllib.request.urlopen(request, timeout=10)
            response.read(256)
            response.close()
            return ('OK', '')
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return ('404', '分支或路径不存在')
            if error.code == 429:
                if rate_limit_retries >= RATE_LIMIT_RETRIES:
                    return ('限流', '重试 {0} 次后仍 HTTP 429'.format(rate_limit_retries))
                delay = retry_after_seconds(error)
                if delay is None:
                    delay = (1 << rate_limit_retries) + random.uniform(0, 0.5)
                time.sleep(delay)
                rate_limit_retries += 1
                continue
            if error.code == 403 and not forbidden_retried:
                forbidden_retried = True
                time.sleep(1.0 + random.uniform(0, 0.5))
                continue
            return ('不可达', 'HTTP {0}'.format(error.code))
        except Exception as error:
            return ('不可达', str(error)[:60])


def check_all_links(urls):
    """并发校验全部唯一链接 (全局限速 + 限流退避重试), 返回 {url: (状态, 说明)},
    按链接排序保证输出稳定。
    """
    results = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_map = {url: executor.submit(check_link, url) for url in urls}
        for url in sorted(urls):
            results[url] = future_map[url].result()
    return results


def build_revert_info(pattern, repl):
    """推导规则的回退信息, 返回 (pivot, 版本字节) 或 (None, None) 表示不可回退。

    pivot 为原模式中的 master/latest 字面量 (替换时的被替换段); 版本取自替换模板
    \\g<1>版本(\\g<2>?) 的中段。回退模式 = 原模式中的 pivot 换成转义后的版本。
    """
    if repl is None:
        return None, None
    pivot = b'master' if b'master' in pattern.pattern else b'latest'
    lead = b'\\g<1>'
    if not repl.startswith(lead):
        return None, None
    tail = b'\\g<2>'
    version = repl[len(lead):-len(tail)] if repl.endswith(tail) else repl[len(lead):]
    if not version:
        return None, None
    return pivot, version


def revert_404_links(path, link_rules, blocked_404, stats):
    """回退文件中替换目标为 404 的链接, 返回 (新数据, 是否有变化)。不写回。

    以规则的反向模式 (原模式 pivot 换成转义后的替换版本) 定位替换后的链接, 逐处
    计算完整 URL: 命中 blocked_404 时回退为原链接 (\\g<1>pivot(\\g<2>?)), 该处从
    链接替换统计 (links / link_pairs) 移出并计入 links_404 (回退明细); 未命中的
    保持不变 —— 本来就指向该版本、未经本次替换的既有链接, 其完整 URL 不在候选
    集合中, 不会被回退。
    """
    with open(path, 'rb') as handle:
        data = handle.read()
    original = data
    for name, pattern, repl in link_rules:
        pivot, version = build_revert_info(pattern, repl)
        if pivot is None:
            continue
        revert_pattern = re.compile(pattern.pattern.replace(pivot, re.escape(version)))
        if not revert_pattern.search(data):
            continue
        back_tail = b'\\g<2>' if repl.endswith(b'\\g<2>') else b''
        back_repl = b'\\g<1>' + pivot + back_tail

        def back(match, name=name, back_repl=back_repl):
            after_full = extract_full_url(data, match.start(), match.end(),
                                          match.group(0))
            if after_full not in blocked_404:
                return match.group(0)
            before = match.expand(back_repl)
            before_full = extract_full_url(data, match.start(), match.end(), before)
            key404 = (name, before_full, after_full)
            stats['links_404'][key404] = stats['links_404'].get(key404, 0) + 1
            pair_key = (name, before, match.group(0))
            remaining = stats['link_pairs'].get(pair_key, 0) - 1
            if remaining > 0:
                stats['link_pairs'][pair_key] = remaining
            else:
                stats['link_pairs'].pop(pair_key, None)
            remaining_links = stats['links'].get(name, 0) - 1
            if remaining_links > 0:
                stats['links'][name] = remaining_links
            else:
                stats['links'].pop(name, None)
            return before

        data = revert_pattern.sub(back, data)
    return data, data != original


def render_link_check(results):
    """渲染链接有效性校验段落, 问题链接在前。"""
    if not results:
        return []
    order = {'404': 0, '格式异常': 1, '限流': 2, '不可达': 3, '跳过': 4, 'OK': 5}
    lines = ['', '---- 链接有效性校验 ({0} 个唯一链接) ----'.format(len(results))]
    sorted_results = sorted(results.items(), key=lambda item: (order.get(item[1][0], 9), item[0]))
    for url, (status, detail) in sorted_results:
        suffix = ' ({0})'.format(detail) if detail else ''
        lines.append('[{0}] {1}{2}'.format(status, url.decode('utf-8', errors='replace'), suffix))
    counts = {}
    for _, (status, _) in results.items():
        counts[status] = counts.get(status, 0) + 1
    lines.append('汇总: ' + ', '.join('{0} {1}'.format(k, v) for k, v in sorted(counts.items())))
    if '404' in counts:
        lines.append('[WARN] {0} 个链接替换后经校验为 404, 已回退为原链接 '
                     '(见"404 回退明细"), 请人工确认目标分支或路径'.format(counts['404']))
    if '限流' in counts:
        lines.append('[WARN] {0} 个链接因接口限流未能完成校验, 建议稍后重跑复查'
                     .format(counts['限流']))
    return lines


def render_manifest(target, branch, ascend_branch, file_stats, warnings):
    """渲染修改清单文本。"""
    lines = []
    lines.append('=' * 24 + ' 链接版本更新修改清单 ' + '=' * 24)
    lines.append('分支: {0}'.format(branch))
    extras = []
    if ascend_branch:
        extras.append('Ascend 分支: {0}'.format(ascend_branch))
    doc_version = branch_to_doc_version(branch)
    if doc_version:
        extras.append('文档版本号: {0}'.format(doc_version))
    tf_version = branch_to_tf_version(branch)
    if tf_version:
        extras.append('Pytorch 文档: {0} | TF 文档: {1}'
                      .format(ascend_branch.replace('.', '') if ascend_branch else '-',
                              tf_version))
    if extras:
        lines.append('  ' + ' | '.join(extras))
    lines.append('目标: {0}'.format(target))
    lines.append('')

    changed = [fs for fs in file_stats if fs[1]['links']]
    lines.append('---- 修改文件 ({0}) ----'.format(len(changed)))
    for path, stats in changed:
        reverted = sum(stats['links_404'].values())
        line = '{0}    链接更新: {1}'.format(
            path, ', '.join(
                '{0} {1}'.format(k, v)
                for k, v in sorted(stats['links'].items())))
        if reverted:
            line += ' | 404 回退: {0} 处'.format(reverted)
        lines.append(line)

    pair_counts = {}
    for _, stats in file_stats:
        for key, count in stats['link_pairs'].items():
            pair_counts[key] = pair_counts.get(key, 0) + count
    if pair_counts:
        lines.append('')
        lines.append('---- 链接替换明细 (去重) ----')
        for (name, before, after), count in sorted(pair_counts.items()):
            lines.append('[{0}] {1} -> {2} ({3} 处)'.format(
                name, before.decode('utf-8', errors='replace'),
                after.decode('utf-8', errors='replace'), count))

    reverted_counts = {}
    for _, stats in file_stats:
        for key, count in stats['links_404'].items():
            reverted_counts[key] = reverted_counts.get(key, 0) + count
    if reverted_counts:
        lines.append('')
        lines.append('---- 404 回退明细 (替换后无效, 已回退为原链接) ----')
        lines.append('原因: 替换后目标经在线校验为 404 (分支或路径不存在), '
                     '相应修改已回退, 文件中保持原链接。')
        for (name, before, after), count in sorted(reverted_counts.items()):
            lines.append('[{0}] {1} -> {2} (已回退, {3} 处)'.format(
                name, before.decode('utf-8', errors='replace'),
                after.decode('utf-8', errors='replace'), count))

    kept_counts = {}
    kept_reasons = {}
    for _, stats in file_stats:
        for key, count in stats['links_kept'].items():
            kept_counts[key] = kept_counts.get(key, 0) + count
        kept_reasons.update(stats['kept_reasons'])
    if kept_counts:
        lines.append('')
        lines.append('---- 未替换链接 (保持原样) ----')
        for name in sorted(set(rule for rule, _ in kept_counts)):
            lines.append('[{0}] 原因: {1}'.format(name, kept_reasons.get(name, '')))
            for (rule, before), count in sorted(kept_counts.items()):
                if rule == name:
                    lines.append('  {0} ({1} 处)'.format(
                        before.decode('utf-8', errors='replace'), count))

    lines.append('')
    lines.append('---- 汇总 ----')
    total_links = sum(sum(s['links'].values()) for _, s in file_stats)
    total_reverted = sum(sum(s['links_404'].values()) for _, s in file_stats)
    total_kept = sum(sum(s['links_kept'].values()) for _, s in file_stats)
    if total_links:
        detail = ', '.join('{0} {1}'.format(
            name, sum(s['links'].get(name, 0) for _, s in file_stats))
            for name in LINK_RULES
            if any(s['links'].get(name) for _, s in file_stats))
        lines.append('修改文件: {0} | 链接替换: {1} 处 ({2}) | 404 回退: {3} 处'
                     .format(len(changed), total_links, detail, total_reverted))
    elif total_reverted:
        lines.append('修改文件: 0 | 404 回退: {0} 处'.format(total_reverted))
    if total_kept:
        lines.append('未替换保持原样: {0} 处 (见"未替换链接"明细)'.format(total_kept))

    if warnings:
        lines.append('')
        lines.append('---- 告警 ----')
        for warning in warnings:
            lines.append('[WARN] ' + warning)

    return '\n'.join(lines)


def main():
    """入口: 解析参数与目标 -> 探测锚定与分支校验 -> 构建链接替换规则 -> 逐文件替换
    -> 修改后链接在线校验与 404 回退 -> 输出修改清单并按需落盘。
    """
    parser = argparse.ArgumentParser(
        description='文档参考链接版本号更新: 按当前分支映射更新 gitcode/hiascend 链接中的版本号, '
                    '直接修改并输出修改清单')
    parser.add_argument('-d', '--dir', metavar='DIR', default=None,
                        help='目标目录或单个 .md 文件 (默认: <仓库根>/docs/zh)')
    parser.add_argument('-b', '--branch', metavar='BRANCH', default=None,
                        help='目标版本分支 (默认: 当前 git 分支)')
    parser.add_argument('--output', metavar='FILE', default=None,
                        help='修改清单写入指定文件 (默认: 有净命中时写入 <仓库根>/'
                             'reports/docs-branch-update/update_links-<时间戳>.md, 不覆盖历史)')
    args = parser.parse_args()

    repo_root = run_git(['git', 'rev-parse', '--show-toplevel'])
    # 修改清单报告路径: 显式 --output 优先, 缺省为当前仓库固定目录下的时间戳新文件
    default_report = default_report_path(repo_root, 'update_links')
    report_path = args.output or default_report

    target = args.dir
    if not target:
        if repo_root:
            target = os.path.join(repo_root, 'docs', 'zh')
        else:
            target = os.path.join('docs', 'zh')
    if not os.path.exists(target):
        sys.stderr.write('[ERROR] 目标不存在: {0}\n'.format(target))
        sys.exit(1)
    # 中间位为 0 的 beta 分支的探测锚定: 目标所在 git 仓 (非目标仓目录运行时,
    # ls-remote 须探测目标仓库的远端而非当前目录仓库的远端)
    set_probe_repo(target)

    branch = detect_branch(args.branch)
    if not branch:
        sys.stderr.write('[ERROR] 无法自动获取当前分支, 请通过 -b 指定版本分支\n')
        sys.exit(1)
    if branch in ('master', 'main', 'HEAD'):
        sys.stderr.write("[ERROR] 当前分支为 '{0}', 链接版本更新无意义, "
                         '请切换到版本分支或通过 -b 指定\n'.format(branch))
        sys.exit(1)

    link_rules, ascend_branch = build_link_rules(branch)
    files = collect_md_files(target)
    # 报告不参与处理, 避免上一轮报告被当作目标文档再次修改
    files = exclude_report_paths(files, report_path, default_report)
    warnings = []
    file_stats = []
    modified_paths = []

    for path in files:
        new_data, changed, stats = process_file(path, branch, link_rules,
                                                ascend_branch, warnings)
        file_stats.append((display_relpath(path), stats))
        if changed:
            modified_paths.append(path)
            with open(path, 'wb') as handle:
                handle.write(new_data)

    # 修改完成后, 对本次修改产生的所有唯一链接做在线有效性校验;
    # 校验 404 的链接逐处回退为原链接 (不保留无效修改)
    checked_urls = set()
    for _, stats in file_stats:
        checked_urls.update(stats['checked_urls'])
    check_lines = []
    if checked_urls:
        print('[INFO] 正在校验 {0} 个修改后链接的有效性...'.format(len(checked_urls)),
              file=sys.stderr)
        results = check_all_links(checked_urls)
        blocked_404 = set(url for url, (status, _) in results.items()
                          if status == '404')
        if blocked_404:
            stats_by_path = dict(zip(files, (stats for _, stats in file_stats)))
            for path in modified_paths:
                data, changed = revert_404_links(path, link_rules, blocked_404,
                                                 stats_by_path[path])
                if changed:
                    with open(path, 'wb') as handle:
                        handle.write(data)
        check_lines = render_link_check(results)

    manifest = render_manifest(target, branch, ascend_branch, file_stats, warnings)
    manifest += '\n'.join(check_lines)
    print(manifest)

    # 报告落盘: 显式 --output 始终写指定文件; 缺省路径仅在本次存在净命中 (替换存活的
    # 链接) 时生成时间戳新文件, 零命中的幂等重跑不生成报告 (清单仍完整打印控制台)
    if args.output or any(stats['links'] for _, stats in file_stats):
        write_report(report_path, manifest, '# 链接版本更新修改清单')
    else:
        print('[INFO] 本次运行零命中 (幂等), 不生成报告文件')

    return 0


if __name__ == '__main__':
    sys.exit(main())
