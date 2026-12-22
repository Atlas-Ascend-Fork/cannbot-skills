#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
docs-common-review / docs-api-review PR 检视模式共用辅助脚本（自包含，不依赖其他组件）

子命令：
  filter   解析 unified diff（git diff -U0 输出）的变更行区间，把质检结果过滤为仅
           PR 引入的问题（存量问题剔除），并渲染行内评论清单。--result 兼容两种
           输入：aggregate.js 聚合报告（{"issues": [...]}）与裸 issue 数组
           （如 docs-api-review 的 api-markdown-check-result.json）
  submit   把渲染好的评论提交到 GitCode PR。安全流程：提交前与 PR 已有评论去重
           （拉取失败即中止，不假定没有重复）→ head SHA 核对 → 首条 smoke test →
           GET 回读验证行号 → 错位 DELETE 撤回并中止批量 → 逐条发送前刷新判重 →
           行内评论 POST 400 先回查（服务端可能已创建，命中直接采用）→ 确认未创建
           重试一次 → 仍未创建才降级普通评论（正文首行补文件行号）→ 发布记录防重发

Token 获取优先级（对齐 pypto-doc-reviewer 约定）：
  1. --config <json 文件>，格式 {"token": "<令牌>", "baseUrl": "https://api.gitcode.com/api/v5"}
     （baseUrl 可省略，缺省即官方公网地址）；默认路径
     ~/.config/opencode/skills/docs-common-review/config/gitcode-config.json
  2. 环境变量 GITCODE_TOKEN
  Token 全程不回显、不打印、不写入任何产物。

用法：
  python3 pr_review_filter.py filter --diff=<diff文件> --result=<聚合报告.json> \
      --output=<过滤结果.json> [--comments=<评论清单.json>] [--context=3]
  python3 pr_review_filter.py submit --comments=<评论清单.json> --repo=<owner/repo> \
      --pr=<编号> [--expect-sha=<检视head_sha>] [--proximity=5] [--record=<发布记录.json>] \
      [--config=<token配置.json>] [--base-url=<API根地址>]

退出码：0 成功；1 用法错误；2 环境缺失（token / 输入文件 / 去重前置失败 / head SHA 不一致）；
        3 smoke test 错位中止；4 存在提交失败；5 提交过程中版本变化或无法核对，停止剩余提交
单测：python3 -m unittest scripts.test_pr_review_filter（本 skill 根目录内执行）
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
DEFAULT_CONFIG = os.path.join(
    os.path.expanduser("~"),
    ".config/opencode/skills/docs-common-review/config/gitcode-config.json",
)
DEFAULT_BASE_URL = "https://api.gitcode.com/api/v5"
# aggregate.js 聚合规范化后 rule_group 恒为该值；邻近判重的规则标识不采纳它，避免泛化误配
GENERIC_RULE_GROUP = "通用规则"
# 索引文件同步检查：问题锚定在索引文件（应补/应删条目处，通常不在变更 hunk 内），
# 判定依据是 diff 中新增/删除的产品文档文件——跨文件锚定场景不按行号距离剔除
SYNC_RULE_NAME = "索引文件同步检查"
SYNC_REF_PATH_RE = re.compile(r"[\w\-./\\]+\.md")


def unquote_path(s):
    """还原 git 对含特殊字符路径的 C 风格引号转义（+++ b/"docs/\\346\\226\\207.md"）。

    git 按字节转义 UTF-8 多字节字符（如 新 → \\346\\226\\260），须做字节级解码。
    """
    if not (len(s) >= 2 and s.startswith('"') and s.endswith('"')):
        return s
    body = s[1:-1]
    out = bytearray()
    i = 0
    simple = {"n": 10, "t": 9, "r": 13, '"': 34, "\\": 92}
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567":
                start, end = i + 1, i + 4
                out.append(int(body[start:end], 8) & 0xFF)
                i += 4
                continue
            out.append(simple.get(nxt, ord(nxt) & 0xFF))
            i += 2
            continue
        out.append(ord(c) & 0xFF)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1")


def parse_diff(diff_path):
    """解析 unified diff，返回 {head侧文件路径: [[起始行, 结束行], ...]}。

    纯删除 hunk（+侧 count=0）记为 [start, start-1]：context 匹配时仍覆盖插入点邻域，
    严格匹配（context=0）时天然不命中（head 侧无变更行）。
    """
    ranges = {}
    current = None
    with open(diff_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("diff --git "):
                current = None
            elif line.startswith("+++ "):
                rest = line[4:].strip()
                if rest.startswith("b/"):
                    rest = rest[2:]
                if rest == "/dev/null":
                    current = None
                else:
                    current = unquote_path(rest)
                    ranges.setdefault(current, [])
            elif line.startswith("@@") and current is not None:
                m = HUNK_RE.match(line)
                if m:
                    start = int(m.group(1))
                    count = int(m.group(2)) if m.group(2) is not None else 1
                    ranges[current].append([start, start + count - 1])
    return ranges


def parse_diff_statuses(diff_path):
    """解析 diff 中各文件的增删状态，返回 {仓库相对路径: 'added'|'deleted'}（仅收录这两种）。

    新增文件以 `new file mode` + `+++ b/<path>` 识别；删除文件以 `deleted file mode`
    + `--- a/<path>` 识别（删除文件的 +++ 侧为 /dev/null）。
    """
    statuses = {}
    current = None
    status = None
    with open(diff_path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("diff --git "):
                if current and status in ("added", "deleted"):
                    statuses[current] = status
                current, status = None, None
            elif line.startswith("new file mode"):
                status = "added"
            elif line.startswith("deleted file mode"):
                status = "deleted"
            elif line.startswith("--- "):
                rest = line[4:].strip()
                if rest.startswith("a/"):
                    rest = rest[2:]
                if rest != "/dev/null":
                    current = unquote_path(rest)
            elif line.startswith("+++ "):
                rest = line[4:].strip()
                if rest.startswith("b/"):
                    rest = rest[2:]
                if rest != "/dev/null":
                    current = unquote_path(rest)
    if current and status in ("added", "deleted"):
        statuses[current] = status
    return statuses


def norm_path(p):
    p = str(p).replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def first_head_line(hunk_ranges):
    """取首个 head 侧非空区间（s>=1 且 s<=e）的起始行，作为合成锚定行。

    纯删除区间（[s, s-1]，head 侧无该行）与空列表均返回 None——锚定到此类
    行号会被服务端拒绝（position=0/非 diff 行），且 `_plain_body` 会因 0 为假
    丢失行号（PR #2238 评审意见：锚定行须校验 head 侧存在该变更行）。
    """
    for s, e in hunk_ranges or []:
        if s >= 1 and s <= e:
            return s
    return None


def file_matches(issue_file, diff_path):
    """问题文件名与 diff 内仓库相对路径做后缀匹配。"""
    f = norm_path(issue_file)
    d = norm_path(diff_path)
    return f == d or f.endswith("/" + d)


def parse_int(v):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def in_ranges(line, ranges, context):
    return any(s - context <= line <= e + context for s, e in ranges)


def in_strict(line, ranges):
    return any(s <= line <= e for s, e in ranges)


def issue_path(issue):
    """问题文件的匹配键：优先 location 的路径部分（聚合层保证 绝对路径[:行号]，而
    file_name 可能是裸文件名无法做路径匹配），退化用 file_name。
    """
    loc = str(issue.get("location") or "").strip()
    if loc:
        head, sep, tail = loc.rpartition(":")
        if sep and parse_int(tail) is not None:
            loc = head
        if loc and not loc.isdigit():
            return loc
    return str(issue.get("file_name") or "")


def issue_kept(issue, ranges, context):
    """单条问题的红线判定：返回 (kept, matched_path)。"""
    matched = next((p for p in ranges if file_matches(issue_path(issue), p)), None)
    if matched is None:
        return False, None
    line = parse_int(issue.get("line_number"))
    if line is None:
        return True, matched
    return in_ranges(line, ranges[matched], context), matched


def sync_ref_in_diff(issue, statuses):
    """索引文件同步检查的跨文件锚定识别：description/snippet 中引用的文件路径
    出现在 diff 的新增或删除文件里时返回 (路径, 'added'|'deleted')（问题由 PR 引入）；
    否则返回 (None, None)。
    """
    text = one_line(str(issue.get("description") or "")) + " " + one_line(
        str(issue.get("snippet") or "")
    )
    for tok in SYNC_REF_PATH_RE.findall(text):
        tok = norm_path(tok)
        for p, st in statuses.items():
            if tok == p or tok.endswith("/" + p) or p.endswith("/" + tok):
                return p, st
    return None, None


def one_line(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def render_body(issue, diff_path, line, inline):
    """评论正文：首行 [级别] [问题大类] [规则项名称] [规则名称]，
    四个中括号分别取问题契约的 rule_level / rule_group / rule_item / rule_name
    （问题大类或规则名称为空时省略对应中括号）；正文仅 问题/建议 两段。
    行内评论锚定在对应行上，正文不重复文件与行号；降级普通评论（无锚定）时
    首行保留 文件(:行号)，位置信息自含。
    """
    level = one_line(issue.get("rule_level")) or "提示"
    item = one_line(issue.get("rule_item")) or "检查项"
    group = one_line(issue.get("rule_group"))
    rule = one_line(issue.get("rule_name"))
    desc = one_line(issue.get("description"))
    sug = one_line(issue.get("suggestion"))
    head = f"[{level}]"
    if group:
        head += f" [{group}]"
    head += f" [{item}]"
    if rule:
        head += f" [{rule}]"
    if not inline:
        loc = f"{diff_path}:{line}" if line else diff_path
        head = f"{head} {loc}"
    return f"{head}\n\n**问题**：{desc}\n\n**建议**：{sug}"


def dedup_issues(issues):
    """11 字段全等的问题视为重复（原子 skill 可能对同一行重复上报），保留首条。
    返回 (kept, dedup_removed)。
    """
    seen, kept, dup = set(), [], 0
    for issue in issues:
        key = tuple(sorted((k, str(v)) for k, v in issue.items()))
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        kept.append(issue)
    return kept, dup


def dedup_comments(comments):
    """正文 + 文件 + 行号 全等的评论视为重复，保留首条。"""
    seen, kept = set(), []
    for c in comments:
        key = (c.get("file"), c.get("line"), str(c.get("body")))
        if key in seen:
            continue
        seen.add(key)
        kept.append(c)
    return kept


def cmd_filter(args):
    try:
        ranges = parse_diff(args.diff)
        statuses = parse_diff_statuses(args.diff)
    except OSError as e:
        print(f"读取 diff 失败: {e}", file=sys.stderr)
        sys.exit(2)
    try:
        with open(args.result, encoding="utf-8") as fh:
            result = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"读取质检报告失败: {e}", file=sys.stderr)
        sys.exit(2)
    # 兼容两种结果形态：aggregate.js 聚合报告（{"issues": [...]}）与裸 issue 数组
    all_issues = result if isinstance(result, list) else (result.get("issues") or [])
    issues, dedup_removed = dedup_issues(all_issues)
    kept, dropped, comments = [], 0, []
    cross_file = 0
    report_only = 0
    for issue in issues:
        ok, matched = issue_kept(issue, ranges, args.context)
        anchor_line = None
        anchor_side = None
        if not ok and str(issue.get("rule_name") or "") == SYNC_RULE_NAME:
            # 跨文件锚定保留：问题由 diff 中新增/删除的文件引入
            ref, ref_status = sync_ref_in_diff(issue, statuses)
            if ref is not None:
                cross_file += 1
                ok = True
                if ref_status == "added" and ref in ranges:
                    # 行级评论（RIGHT）：锚定新增文件首个 head 侧非空变更行（修复
                    # 位置与锚定位置不同，正文首行保留问题的索引锚定位置以自明）；
                    # 新增文件理论上全部 hunk 非空，此处统一走有效性校验防纯删除
                    # 区间/空列表等边界（PR #2238 评审意见）
                    anchor = first_head_line(ranges.get(ref))
                    if anchor is not None:
                        matched = ref
                        anchor_line = anchor
                        anchor_side = "RIGHT"
                elif ref_status == "deleted":
                    # 行级评论（LEFT）：锚定删除文件自身的旧侧行（head 侧已无此文件，
                    # 平台支持 side=LEFT + old_line），正文首行保留索引锚定位置以自明
                    matched = ref
                    anchor_line = 1
                    anchor_side = "LEFT"
                else:
                    matched = next(
                        (p for p in ranges if file_matches(issue_path(issue), p)), None
                    )
        if not ok:
            dropped += 1
            continue
        line = parse_int(issue.get("line_number"))
        kept.append(issue)
        # 评论清单仅含行级评论（可见、可解决、计入合入门禁）；
        # 无法行级锚定的保留问题仅入报告，不提交评论
        if anchor_line is not None:
            issue_loc_path = next(
                (p for p in ranges if file_matches(issue_path(issue), p)), None
            ) or norm_path(issue_path(issue))
            comments.append(
                {
                    "file": matched,
                    "line": anchor_line,
                    "side": anchor_side,
                    "inline": True,
                    "body": render_body(issue, issue_loc_path, line, False),
                    "rule_item": str(issue.get("rule_item") or ""),
                    "rule_name": str(issue.get("rule_name") or ""),
                }
            )
        elif matched is not None and line is not None and in_strict(line, ranges[matched]):
            comments.append(
                {
                    "file": matched,
                    "line": line,
                    "inline": True,
                    "body": render_body(issue, matched, line, True),
                    "rule_item": str(issue.get("rule_item") or ""),
                    "rule_name": str(issue.get("rule_name") or ""),
                }
            )
        elif matched is not None and line is None:
            # 文件级问题（无行号）：锚定该文件首个 head 侧非空变更行，正文首行
            # 保留 文件（位置自含）；首个 hunk 为纯删除时取下一非空区间，
            # 全部区间无效则 report_only（不产出非法行号评论）
            anchor = first_head_line(ranges[matched])
            if anchor is None:
                report_only += 1
            else:
                comments.append(
                    {
                        "file": matched,
                        "line": anchor,
                        "inline": True,
                        "body": render_body(issue, matched, None, False),
                        "rule_item": str(issue.get("rule_item") or ""),
                        "rule_name": str(issue.get("rule_name") or ""),
                    }
                )
        else:
            # 无法行级锚定（±3 保留但 hunk 外的邻近行、引用删除文件等）：
            # 仅入报告，不进评论提交清单
            report_only += 1
    comments = dedup_comments(comments)
    out = {
        "issues": kept,
        "stats": {
            "total": len(all_issues),
            "kept": len(kept),
            "dedup_removed": dedup_removed,
            "dropped_existing": dropped,
            "cross_file_kept": cross_file,
            "report_only": report_only,
            "files_in_diff": len(ranges),
        },
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    if args.comments:
        with open(args.comments, "w", encoding="utf-8") as fh:
            json.dump(comments, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    print(
        f"kept={len(kept)} dropped_existing={dropped} cross_file_kept={cross_file} "
        f"report_only={report_only} total={len(issues)} files_in_diff={len(ranges)}"
    )


def resolve_token(args):
    """Token 获取优先级：--config / 默认配置文件 → 环境变量；返回 (token, base_url)。"""
    config_path = args.config or DEFAULT_CONFIG
    if os.path.isfile(config_path):
        try:
            with open(config_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"读取 token 配置失败: {config_path}: {e}", file=sys.stderr)
            sys.exit(2)
        token = str(cfg.get("token") or "").strip()
        base_url = str(cfg.get("baseUrl") or "").strip()
        if token:
            return token, (base_url or DEFAULT_BASE_URL)
        print(f"token 配置存在但缺少 token 字段: {config_path}", file=sys.stderr)
        sys.exit(2)
    env_token = os.environ.get("GITCODE_TOKEN", "").strip()
    if env_token:
        return env_token, (args.base_url or DEFAULT_BASE_URL)
    print(
        "提交评论需要 GitCode 私人令牌，二选一配置后重试：\n"
        "  1. 创建配置文件 " + config_path + '，内容 {"token": "<令牌>"}\n'
        "     （令牌在 GitCode「设置 → 私人令牌」生成，需具备 PR 评论写权限）\n"
        "  2. 自行执行 export GITCODE_TOKEN=<令牌>（令牌不得出现在对话上下文中）",
        file=sys.stderr,
    )
    sys.exit(2)


def api_request(method, url, token, payload=None, timeout=30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("PRIVATE-TOKEN", token)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body) if body else {}


def _find_created_comment(base, repo, pr, token, entry):
    """行内 POST 返回 400 后回查：GitCode 存在"假报错"——服务端实际已创建评论但响应报错。
    返回 (confirmed, note_id)：confirmed=True 表示回查成功（note_id 为命中的已创建评论，
    或 None 表示确认未创建）；confirmed=False 表示回查失败、无法确认。
    """
    existing = get_existing_comments(base, repo, pr, token)
    if existing is None:
        return False, None
    target = one_line(entry.get("body"))
    for c in existing:
        if c.get("id") is None:
            continue
        if one_line(c.get("body")) == target:
            return True, c.get("id")
    return True, None


def _plain_body(entry):
    """降级普通评论：首行补 文件(:行号) 使位置自含（幂等，已含则不重复追加）。"""
    body = str(entry.get("body") or "")
    file = str(entry.get("file") or "").strip()
    if not file:
        return body
    line = entry.get("line")
    loc = f"{file}:{line}" if line else file
    first, sep, rest = body.partition("\n")
    if loc in first:
        return body
    return f"{first} {loc}\n{rest}" if sep else f"{first} {loc}"


def submit_one(base, repo, pr, token, entry):
    """提交单条评论。返回 (status, note_id, detail)；status ∈ ok/fallback/failed/mismatch。

    行级评论两种锚定形态：
    - RIGHT（默认）：{"path", "position"(head侧行号), "side":"RIGHT"}，回读校验
      position.new_line；
    - LEFT（删除文件）：{"path", "old_line"(旧侧行号), "side":"LEFT"}，回读校验
      position.old_line（平台已验证支持；`position` 参数在删除文件上无效返回 400）。
    平台对部分评论形态返回的 id 是不可回读的十六进制串——此时按正文指纹回查已有
    评论取数字 note_id，回查确认未命中则报 failed 人工核查，不盲发重试。
    行内 POST 返回 400 时的处理：①回查已有评论（假报错可能已创建，命中直接采用）；
    ②确认未创建重试一次；③仍失败降级普通评论（正文首行补 文件(:行号)）；
    ④回查失败不降级不重发。
    """
    url = f"{base}/repos/{repo}/pulls/{pr}/comments"
    if entry.get("inline"):
        side = entry.get("side") or "RIGHT"
        if side == "LEFT":
            payload = {
                "body": entry["body"],
                "path": entry["file"],
                "old_line": entry["line"],
                "side": "LEFT",
            }
            anchor_field = "old_line"
        else:
            payload = {
                "body": entry["body"],
                "path": entry["file"],
                "position": entry["line"],
                "side": "RIGHT",
            }
            anchor_field = "new_line"
        for attempt in (1, 2):
            try:
                resp = api_request("POST", url, token, payload)
                note_id = resp.get("id")
                if not note_id:
                    return "failed", None, "响应缺少 note_id"
                # 回读校验：数字 id 直接按 id 回读；非数字 id（平台部分形态返回
                # 十六进制/字符串串）同样尝试回读——平台拒绝（400）时按正文指纹
                # 回查确认，仍无法定位则按 2xx 响应视为提交成功（不重发，防双发）
                try:
                    check = api_request(
                        "GET", f"{base}/repos/{repo}/pulls/comments/{note_id}", token
                    )
                except urllib.error.HTTPError:
                    check = None
                pos = (check or {}).get("position") or {}
                got = pos.get(anchor_field) or pos.get("new_line") or pos.get(
                    "old_line"
                )
                if got is not None and got != entry["line"]:
                    if isinstance(note_id, int):
                        api_request(
                            "DELETE",
                            f"{base}/repos/{repo}/pulls/comments/{note_id}",
                            token,
                        )
                    return (
                        "mismatch",
                        note_id,
                        f"期望行 {entry['line']}，落点 {got}，已撤回",
                    )
                if got is not None:
                    return "ok", note_id, ""
                confirmed, created_id = _find_created_comment(
                    base, repo, pr, token, entry
                )
                if created_id is not None:
                    return (
                        "ok",
                        created_id,
                        "响应 id 不可按 id 回读，按正文回查采用数字 note_id",
                    )
                extra = "列表回查失败" if not confirmed else "列表回查未命中"
                return (
                    "ok",
                    note_id,
                    f"响应 id 不可按 id 回读（{extra}），按 2xx 响应视为提交成功",
                )
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    return "failed", None, f"{e.code} {e.reason}"
                confirmed, created_id = _find_created_comment(
                    base, repo, pr, token, entry
                )
                if not confirmed:
                    return (
                        "failed",
                        None,
                        "行内 POST 400 且已有评论回查失败，无法确认服务端是否已创建，"
                        "该条未提交也未降级（不盲发降级避免重复），请人工核查",
                    )
                if created_id is not None:
                    return (
                        "ok",
                        created_id,
                        "POST 返回 400，但回查发现服务端已创建该评论，直接采用",
                    )
                if attempt == 1:
                    time.sleep(0.5)
                    continue
                try:
                    resp = api_request("POST", url, token, {"body": _plain_body(entry)})
                    return (
                        "fallback",
                        resp.get("id"),
                        "行内锚定重试仍失败，已降级普通评论（正文首行含文件行号）",
                    )
                except urllib.error.HTTPError as e2:
                    return "failed", None, f"{e2.code} {e2.reason}"
    try:
        resp = api_request("POST", url, token, {"body": entry["body"]})
        return "ok", resp.get("id"), "plain"
    except urllib.error.HTTPError as e:
        return "failed", None, f"{e.code} {e.reason}"


def get_existing_comments(base, repo, pr, token):
    """拉取 PR 全部已有评论（分页）。失败时返回 None——调用方必须中止提交，
    不假定没有重复（去重是硬门禁，不做尽力而为降级）。
    """
    out, page = [], 1
    while True:
        url = f"{base}/repos/{repo}/pulls/{pr}/comments?per_page=100&page={page}"
        try:
            batch = api_request("GET", url, token)
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            print(f"已有评论拉取失败: {e}", file=sys.stderr)
            return None
        if not batch:
            break
        out.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return out


def get_pull(base, repo, pr, token):
    """GET PR 元数据；失败抛异常，由调用方决定中止。"""
    return api_request("GET", f"{base}/repos/{repo}/pulls/{pr}", token)


def entry_rule_tags(entry):
    """条目的规则标识（rule_name / rule_item 优先），清单旧条目缺失时从正文首行
    `[级别] [问题大类] [规则项名称] [规则名称]` 解析（问题大类不参与标识，
    避免邻近判重被泛化值误配）。供邻近判重做同风险近似比对。
    """
    tags = []
    for key in ("rule_name", "rule_item"):
        val = str(entry.get(key) or "").strip()
        if val:
            tags.append(val)
    if tags:
        return tags
    body = str(entry.get("body") or "")
    head = body.splitlines()[0] if body else ""
    segs = re.findall(r"\[([^\[\]]+)\]", head)
    if len(segs) >= 4:
        raw = (segs[2], segs[3])
    elif len(segs) == 3:
        raw = (segs[1], segs[2])
    elif len(segs) == 2:
        raw = tuple(segs[1].split("|"))
    else:
        raw = ()
    tags = [t.strip() for t in raw if t.strip() and t.strip() != GENERIC_RULE_GROUP]
    return tags


def dedup_entry(entry, existing, proximity=5):
    """单条候选与已有评论判重，返回跳过原因；不重复返回 None。判重规则：
    1. file+line 命中已有行内评论；
    2. 正文指纹（去空白）相同；
    3. 同文件、落点距离 ≤proximity 行且已有评论正文含本条规则标识
       （同一风险的确定性近似；proximity=0 关闭）。
    """

    def body_key(b):
        return re.sub(r"\s+", "", str(b or ""))

    ekey = body_key(entry.get("body"))
    tags = entry_rule_tags(entry)
    file, line = entry.get("file"), entry.get("line")
    for c in existing or []:
        pos = c.get("position") or {}
        cf = c.get("path") or pos.get("new_path") or pos.get("path") or ""
        cl = pos.get("new_line")
        if cl is None:
            cl = pos.get("old_line")  # LEFT 侧（删除文件）评论以旧侧行号判重
        cbody = body_key(c.get("body"))
        cid = c.get("id") or "?"
        if file and cf == file and line is not None and cl == line:
            # 同锚定行的 file+line 判重须正文指纹相同或规则标识命中——合成锚定行
            # （新增文件首行/文件级首个变更行）可承载多条不同意见，仅按位置判重
            # 会误杀（PR #2238 评审意见）
            if ekey and ekey == cbody:
                return f"file+line 已有评论（comment {cid}）"
            if any(t and t in cbody for t in tags):
                return (
                    f"file+line 同锚定行且规则标识相同（comment {cid}），疑似同一问题"
                )
            # 正文与规则标识均不同：同位置的不同意见，放行
        if ekey and ekey == cbody:
            return f"正文指纹与已有评论相同（comment {cid}）"
        if (
            proximity > 0
            and file
            and cf == file
            and isinstance(line, int)
            and isinstance(cl, int)
            and abs(cl - line) <= proximity
            and any(t and t in cbody for t in tags)
        ):
            return (
                f"落点距离 {abs(cl - line)} 行且规则标识相同"
                f"（comment {cid}），疑似同一问题"
            )
    return None


def dedup_against_existing(comments, existing, proximity=5):
    """与 PR 已有评论去重：file+line 命中、正文指纹相同、或同文件邻近且同规则
    → 跳过（语义与 ascendc-code-review 对齐，确定性近似）。返回 (kept, skipped)。
    """
    kept, skipped = [], []
    for e in comments:
        reason = dedup_entry(e, existing, proximity)
        if reason:
            e = dict(e)
            e["skip_reason"] = reason
            skipped.append(e)
        else:
            kept.append(e)
    return kept, skipped


def load_record(path):
    """读取发布记录（防重发）。缺失或损坏按无记录处理，不阻塞提交。"""
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                return data
        except (OSError, ValueError) as e:
            print(f"发布记录读取失败（按无记录处理）: {e}", file=sys.stderr)
    return []


def dump_record(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def cmd_submit(args):
    token, base_url = resolve_token(args)
    base = base_url.rstrip("/")

    def label_of(entry):
        return (
            f"{entry.get('file')}:{entry.get('line')}"
            if entry.get("line")
            else str(entry.get("file"))
        )

    try:
        with open(args.comments, encoding="utf-8") as fh:
            comments = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"读取评论清单失败: {e}", file=sys.stderr)
        sys.exit(2)

    # 发布记录（防重发）：默认与评论清单同目录 <pr>_inline_comment_results.json
    record_path = args.record or os.path.join(
        os.path.dirname(os.path.abspath(args.comments)),
        f"{args.pr}_inline_comment_results.json",
    )
    records = load_record(record_path)

    def body_key(b):
        return re.sub(r"\s+", "", str(b or ""))

    done_keys = {
        (r.get("file"), r.get("line"), body_key(r.get("body")))
        for r in records
        if r.get("status") in ("ok", "fallback")
    }
    pending, skipped = [], 0
    for entry in comments:
        key = (entry.get("file"), entry.get("line"), body_key(entry.get("body")))
        if key in done_keys:
            skipped += 1
            print(f"SKIP {label_of(entry)} 发布记录中已提交过（防重发）")
        else:
            pending.append(entry)

    # head SHA 基准：--expect-sha 优先（阶段 1 记录值），否则取当前值；
    # 提交过程中每条发送前复核，版本漂移立即停止
    try:
        pull = get_pull(base, args.repo, args.pr, token)
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        print(f"PR 信息获取失败，无法核对 head SHA，中止提交: {e}", file=sys.stderr)
        sys.exit(2)
    expect_sha = args.expect_sha or (pull.get("head") or {}).get("sha")
    if not expect_sha:
        print("无法获取 PR head SHA，中止提交（不沿用旧行号）", file=sys.stderr)
        sys.exit(2)
    current_sha = (pull.get("head") or {}).get("sha")
    if args.expect_sha and current_sha != args.expect_sha:
        print(
            f"PR head SHA 已变化（检视 {args.expect_sha}，当前 {current_sha}），中止提交",
            file=sys.stderr,
        )
        sys.exit(2)

    # 提交前去重（硬门禁）：拉取失败即中止，不假定没有重复
    existing = get_existing_comments(base, args.repo, args.pr, token)
    if existing is None:
        print(
            "已有评论拉取失败，中止提交（不假定没有重复，避免重复评论）",
            file=sys.stderr,
        )
        sys.exit(2)
    pending, dup_skipped = dedup_against_existing(pending, existing, args.proximity)
    for e in dup_skipped:
        print(f"SKIP {label_of(e)} {e.get('skip_reason')}")
    skipped += len(dup_skipped)
    if not pending:
        print(
            f"submitted ok=0 fallback=0 failed=0 dup_skipped={skipped}"
            "（全部与已有评论/发布记录重复，未提交新评论）"
        )
        return

    ok = fallback = failed = refreshed_skip = 0
    for idx, entry in enumerate(pending):
        label = label_of(entry)
        # 每条发送前：核对 head SHA 并刷新已有评论重新判重（严格模式）
        try:
            head_now = (
                get_pull(base, args.repo, args.pr, token).get("head") or {}
            ).get("sha")
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            print(f"FAIL {label} head SHA 核对失败，停止剩余提交: {e}", file=sys.stderr)
            sys.exit(5)
        if head_now != expect_sha:
            print(
                f"PR head SHA 已变化（基准 {expect_sha}，当前 {head_now}），停止剩余提交",
                file=sys.stderr,
            )
            sys.exit(5)
        fresh = get_existing_comments(base, args.repo, args.pr, token)
        if fresh is None:
            print(
                f"FAIL {label} 已有评论刷新失败，中止提交（不假定没有重复）",
                file=sys.stderr,
            )
            sys.exit(2)
        reason = dedup_entry(entry, fresh, args.proximity)
        if reason:
            refreshed_skip += 1
            skipped += 1
            print(f"SKIP {label} {reason}")
            continue
        try:
            status, note_id, detail = submit_one(base, args.repo, args.pr, token, entry)
        except urllib.error.URLError as e:
            status, note_id, detail = "failed", None, str(e)
        if status == "mismatch" and idx == 0:
            print(
                f"SMOKE-MISMATCH {label} {detail}；已中止批量提交，请修正行号后重试",
                file=sys.stderr,
            )
            sys.exit(3)
        if status in ("ok", "fallback"):
            records.append(
                {
                    "repo": args.repo,
                    "pr": args.pr,
                    "head_sha": expect_sha,
                    "file": entry.get("file"),
                    "line": entry.get("line"),
                    "body": entry.get("body"),
                    "status": status,
                    "note_id": note_id,
                    "detail": detail,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            dump_record(record_path, records)
        if status == "ok":
            ok += 1
            print(
                f"OK {label} note_id={note_id}{' plain' if not entry.get('inline') else ''}"
            )
        elif status == "fallback":
            fallback += 1
            print(f"FALLBACK {label} note_id={note_id} {detail}")
        elif status == "mismatch":
            failed += 1
            print(f"DROP {label} {detail}")
        else:
            failed += 1
            print(f"FAIL {label} {detail}")
        time.sleep(0.2)
    print(
        f"submitted ok={ok} fallback={fallback} failed={failed} dup_skipped={skipped}"
        f"（其中逐条复查阶段跳过 {refreshed_skip} 条）"
    )
    if failed:
        sys.exit(4)


def build_parser():
    parser = argparse.ArgumentParser(
        description="docs-common-review PR 检视模式辅助脚本"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_filter = sub.add_parser(
        "filter", help="解析 diff 变更行并过滤聚合结果，渲染行内评论"
    )
    p_filter.add_argument(
        "--diff", required=True, help="unified diff 文件（git diff -U0 输出）"
    )
    p_filter.add_argument(
        "--result",
        required=True,
        help='质检报告 JSON（{"issues": [...]} 聚合报告或裸 issue 数组）',
    )
    p_filter.add_argument("--output", required=True, help="过滤后问题清单输出路径")
    p_filter.add_argument("--comments", help="行内评论清单输出路径（可选）")
    p_filter.add_argument(
        "--context", type=int, default=3, help="变更行上下文扩展行数（默认 3）"
    )
    p_filter.set_defaults(func=cmd_filter)

    p_submit = sub.add_parser(
        "submit", help="提交评论到 GitCode PR（需 token 配置，见模块说明）"
    )
    p_submit.add_argument(
        "--comments", required=True, help="filter 生成的评论清单 JSON"
    )
    p_submit.add_argument("--repo", required=True, help="仓库（owner/repo）")
    p_submit.add_argument("--pr", required=True, type=int, help="PR 编号")
    p_submit.add_argument(
        "--config",
        help="token 配置 JSON 路径（缺省用 ~/.config/opencode/skills/"
        "docs-common-review/config/gitcode-config.json）",
    )
    p_submit.add_argument(
        "--base-url",
        help="GitCode API 根地址（默认官方公网地址，config 内 baseUrl 优先）",
    )
    p_submit.add_argument(
        "--expect-sha",
        help="检视时的 PR head SHA（提供则先核对，不一致中止；提交过程中逐条复核）",
    )
    p_submit.add_argument(
        "--proximity",
        type=int,
        default=5,
        help="邻近判重窗口：同文件落点距离 ≤N 行且规则标识出现在已有评论正文视为重复"
        "（默认 5，0 关闭）",
    )
    p_submit.add_argument(
        "--record",
        help="发布记录 JSON 路径（默认与评论清单同目录 <pr>_inline_comment_results.json），"
        "成功项实时写入，重跑时防重发",
    )
    p_submit.set_defaults(func=cmd_submit)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
