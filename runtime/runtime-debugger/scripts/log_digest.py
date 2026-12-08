#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""错误日志摘要：从日志文件/目录中提炼错误相关行并去重聚合。

面向 CANN Runtime / TSCH 等场景：日志动辄几十 MB、满屏 INFO 噪声，
本脚本扫一遍提炼出错误相关行，按"剥离时间戳/pid/地址后归一化"聚合去重
（同一错误刷屏只保留首次 + ×N 次数），输出一份小摘要，供人或 AI 先看
摘要锁定关键错误、再按 文件:行号 回查原文。

零第三方依赖，纯标准库。

用法：
    python log_digest.py <日志文件或目录> [--out 摘要路径] \
        [--max-lines N] [--max-bytes N]

示例：
    python log_digest.py ./logs                       # 扫目录，摘要默认写到 ./logs/error_digest.txt
    python log_digest.py host.log --out digest.txt    # 扫单文件
"""

import argparse
import re
import sys
from pathlib import Path

DIGEST_NAME = "error_digest.txt"
DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 512 * 1024  # 512KB

# 候选文本日志扩展名；CANN 日志常无扩展名，故空串也纳入
_TEXT_EXTS = {".log", ".txt", ".out", ".err", ".trace", ""}

# 错误关键行（大小写不敏感）：日志级别标记、常见错误关键字、CANN 错误码、非零返回码
_ERROR_RE = re.compile(
    r"\[(ERROR|FATAL|CRITICAL|EVENT)\]"
    r"|\b(error|fatal|failed|failure|exception|abort(ed)?|assert|segfault|"
    r"core\s?dump(ed)?|panic|errno|traceback|stack\s?trace|timed?\s?out)\b"
    r"|\b[EW]{2}\d{4,}\b"  # CANN 错误码风格，如 EE1001 / EW2002
    r"|\bACL_ERROR[_A-Z0-9]*\b"  # ACL 错误枚举
    r"|\bret\s*[=:]\s*(0x[0-9a-fA-F]+|[1-9]\d*)\b",  # 非零返回码
    re.IGNORECASE,
)

# 明确低级别日志直接排除（即便含 "error" 字样，如 "no error"）
_INFO_RE = re.compile(r"\[(INFO|DEBUG|TRACE)\]", re.IGNORECASE)

# 归一化用于聚合重复错误：抹掉时间戳、pid/tid、十六进制地址、纯数字
_NORM_RES = (
    (re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?"), "<TS>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}(\.\d+)?"), "<TS>"),
    (re.compile(r"\b(pid|tid)[:=\s]*\d+", re.IGNORECASE), r"\1<N>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<ADDR>"),
    (re.compile(r"\b\d+\b"), "<N>"),
)


def _normalize(line: str) -> str:
    s = line
    for rx, repl in _NORM_RES:
        s = rx.sub(repl, s)
    return s.strip()


def _iter_text_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == DIGEST_NAME:
            continue
        if p.suffix.lower() in _TEXT_EXTS:
            yield p


def _rel(p: Path, base: Path) -> str:
    try:
        return str(p.relative_to(base)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def build_log_digest(
    log_path: Path,
    out_path: Path,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> int:
    """扫描日志，写出去重错误摘要。返回提炼到的去重错误条数（0 表示没有错误行）。"""
    base = log_path if log_path.is_dir() else log_path.parent
    seen: dict[str, int] = {}  # 归一化 key -> 出现次数
    entries: list[tuple[str, int, str, str]] = []  # (相对路径, 行号, 原始行, key)

    for f in _iter_text_files(log_path):
        try:
            rel = _rel(f, base)
            with f.open("r", encoding="utf-8", errors="replace") as fh:
                for lineno, raw in enumerate(fh, 1):
                    line = raw.rstrip("\n").rstrip("\r")
                    if not line or _INFO_RE.search(line):
                        continue
                    if not _ERROR_RE.search(line):
                        continue
                    key = _normalize(line)
                    if not key:
                        continue
                    if key in seen:
                        seen[key] += 1
                    elif len(entries) < max_lines:
                        seen[key] = 1
                        entries.append((rel, lineno, line.strip(), key))
        except OSError as e:
            print(f"[warn] 读取失败 {f}: {e}", file=sys.stderr)

    if not entries:
        return 0

    lines = [
        "# 错误日志摘要（自动提炼、去重聚合，仅供快速定位）",
        f"# 共提炼 {len(entries)} 条去重错误行（×N 表示该错误重复出现的次数）",
        "# 每条标注了原始 [文件:行号]，需要上下文时请回查对应原始日志文件",
        "",
    ]
    for rel, lineno, text, key in entries:
        count = seen.get(key, 1)
        suffix = f" (×{count})" if count > 1 else ""
        lines.append(f"[{rel}:{lineno}]{suffix}")
        lines.append(text)
        lines.append("")

    content = "\n".join(lines)
    if len(content.encode("utf-8")) > max_bytes:
        content = content.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
        content += "\n\n# …摘要已达大小上限被截断，更多错误请直接检索原始日志"

    out_path.write_text(content, encoding="utf-8")
    return len(entries)


def main() -> int:
    ap = argparse.ArgumentParser(description="提炼去重错误日志摘要（CANN 友好）")
    ap.add_argument("log_path", help="日志文件或目录")
    ap.add_argument("--out", help="摘要输出路径（默认：目录下 error_digest.txt）")
    ap.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = ap.parse_args()

    log_path = Path(args.log_path).resolve()
    if not log_path.exists():
        print(f"[error] 路径不存在：{log_path}", file=sys.stderr)
        return 1

    if args.out:
        out_path = Path(args.out).resolve()
    else:
        base = log_path if log_path.is_dir() else log_path.parent
        out_path = base / DIGEST_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = build_log_digest(log_path, out_path, args.max_lines, args.max_bytes)
    if n == 0:
        print("[done] 未匹配到任何错误行（可直接查看原始日志）")
    else:
        print(f"[done] 已提炼 {n} 条去重错误 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
