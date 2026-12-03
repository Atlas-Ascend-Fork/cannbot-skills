#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Parse Git's unified diff format for line-oriented review tools.

The parser deliberately keeps diff context and line numbers separate from the
source text.  Consumers can therefore ask a model to reason about a complete
hunk while restricting findings to lines introduced by the patch.
"""

from __future__ import annotations

__all__ = [
    "DiffDocument",
    "DiffFile",
    "DiffHunk",
    "DiffLine",
    "ReviewUnit",
    "added_review_units",
    "parse_unified_diff",
]

import re
from dataclasses import dataclass, field
from typing import Optional


_HUNK_RE = re.compile(
    r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@(?P<context>.*)$"
)
_QUOTED_PATH_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_PATCH_MAIL_RE = re.compile(r"^From [0-9a-f]+ Mon Sep 17 00:00:00 2001$")
_GIT_ESCAPE_RE = re.compile(rb"\\([0-7]{3}|.)")
_GIT_ESCAPES = {
    b"a": b"\a",
    b"b": b"\b",
    b"t": b"\t",
    b"n": b"\n",
    b"v": b"\v",
    b"f": b"\f",
    b"r": b"\r",
    b'"': b'"',
    b"\\": b"\\",
}


def _decode_path(token: str) -> str:
    """Decode a path token from a Git header without requiring a shell."""
    if not token.startswith('"'):
        return token
    if not _QUOTED_PATH_RE.fullmatch(token):
        raise ValueError("无法解析带引号的 diff 路径: %s" % token)

    def unescape(match: re.Match[bytes]) -> bytes:
        escape = match.group(1)
        if len(escape) == 3:
            return bytes((int(escape, 8),))
        return _GIT_ESCAPES[escape]

    try:
        return _GIT_ESCAPE_RE.sub(unescape, token[1:-1].encode("utf-8")).decode("utf-8")
    except (KeyError, ValueError) as exc:
        raise ValueError("无法解码 diff 路径: %s" % token) from exc


def _header_paths(header: str) -> tuple[str, str]:
    quoted_old = _QUOTED_PATH_RE.match(header)
    quoted_new = re.search(r" (" + _QUOTED_PATH_RE.pattern + r")$", header)
    if quoted_old:
        old = quoted_old[0]
        end = quoted_old.end()
        new_start = end + 1
        separator = header[end:new_start]
        new = header[new_start:]
    elif quoted_new:
        end = quoted_new.start()
        old, separator, new = header[:end], " ", quoted_new[1]
    else:
        # Git leaves spaces unquoted. With --no-prefix, unchanged paths are
        # identical on both sides of the separator.
        midpoint = len(header) // 2
        old = header[:midpoint]
        if header == f"{old} {old}":
            return old, old
        for match in re.finditer(r" (?=b/)", header):
            start, end = match.span()
            old, new = header[:start], header[end:]
            if _strip_prefix(old, "a/") == _strip_prefix(new, "b/"):
                return _decode_path(old), _decode_path(new)
        old, separator, new = header.partition(" b/")
        if separator:
            separator = " "
            new = "b/" + new
        else:
            old, separator, new = header.partition(" ")
    if not (old and separator == " " and new):
        raise ValueError("diff --git 头必须包含两个路径: %s" % header)
    return _decode_path(old), _decode_path(new)


def _file_header_path(line: str) -> str:
    """Read an old/new file header, ignoring optional timestamp metadata."""
    value = line[4:]
    if value.startswith('"'):
        match = _QUOTED_PATH_RE.match(value)
        if not match:
            raise ValueError("无法解析带引号的 diff 路径: %s" % value)
        return _decode_path(match[0])
    return value.split("\t", 1)[0]


def _strip_prefix(path: str, prefix: str) -> str:
    if path == "/dev/null":
        return path
    return path.removeprefix(prefix)


def _uses_git_prefixes(old: str, new: str) -> bool:
    return (old.startswith("a/") or old == "/dev/null") and (
        new.startswith("b/") or new == "/dev/null"
    )


@dataclass(frozen=True)
class DiffLine:
    kind: str
    old_line: Optional[int]
    new_line: Optional[int]
    text: str
    changed: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "changed", self.kind in {"add", "delete"})

    @property
    def reportable(self) -> bool:
        return self.kind == "add" and self.new_line is not None


@dataclass
class DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    context: str
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def added_lines(self) -> list[DiffLine]:
        return [line for line in self.lines if line.reportable]


@dataclass
class DiffFile:
    file: str
    status: str
    old_file: str
    new_file: str
    is_binary: bool = False
    hunks: list[DiffHunk] = field(default_factory=list)

    @property
    def added_lines(self) -> list[DiffLine]:
        return [line for hunk in self.hunks for line in hunk.added_lines]


@dataclass
class DiffDocument:
    files: list[DiffFile] = field(default_factory=list)


@dataclass
class ReviewUnit:
    """One changed file and all hunk context needed for model review."""

    file: str
    status: str
    old_file: str
    new_file: str
    lines: list[DiffLine]
    hunks: list[DiffHunk]
    is_binary: bool = False

    @property
    def added_lines(self) -> list[DiffLine]:
        return [line for line in self.lines if line.reportable]


def _parse_hunk_header(line: str) -> DiffHunk:
    match = _HUNK_RE.match(line)
    if not match:
        raise ValueError("无法解析 hunk 头: %s" % line.rstrip())
    hunk = DiffHunk(
        old_start=int(match.group("old")),
        old_count=int(match.group("old_count") or 1),
        new_start=int(match.group("new")),
        new_count=int(match.group("new_count") or 1),
        context=match.group("context").strip(),
    )
    if (hunk.old_start == 0 and hunk.old_count) or (
        hunk.new_start == 0 and hunk.new_count
    ):
        raise ValueError("非空 hunk 的起始行号必须大于 0: %s" % line)
    return hunk


def _validate_hunk(hunk: DiffHunk, source: str) -> None:
    old_seen = sum(line.kind != "add" for line in hunk.lines)
    new_seen = sum(line.kind != "delete" for line in hunk.lines)
    if old_seen != hunk.old_count or new_seen != hunk.new_count:
        raise ValueError(
            "hunk 行数与头部不一致 (%s: -%d,%d +%d,%d，实际 -%d +%d)"
            % (
                source,
                hunk.old_start,
                hunk.old_count,
                hunk.new_start,
                hunk.new_count,
                old_seen,
                new_seen,
            )
        )


def parse_unified_diff(text: str) -> DiffDocument:
    """Parse a complete unified diff and validate every hunk counter."""
    if not isinstance(text, str):
        raise TypeError("diff 内容必须是字符串")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    document = DiffDocument()
    current: Optional[DiffFile] = None
    hunk: Optional[DiffHunk] = None
    old_cursor = new_cursor = 0
    patch_crlf = False
    mail_preamble = False
    has_file_headers = False
    pending_old_path: Optional[str] = None
    git_prefixes: Optional[bool] = None

    def finish_hunk() -> None:
        nonlocal hunk
        if hunk is not None:
            _validate_hunk(hunk, current.file if current else "<unknown>")
            current.hunks.append(hunk)
            hunk = None

    def finish_file() -> None:
        nonlocal current
        finish_hunk()
        if pending_old_path is not None:
            raise ValueError("--- 文件头缺少 +++ 新文件路径")
        if current is not None:
            document.files.append(current)
            current = None

    for raw in lines:
        if current is None and raw.startswith(("diff --git ", "--- ")):
            patch_crlf = raw.endswith("\r")
        line = raw[:-1] if patch_crlf and raw.endswith("\r") else raw
        if hunk is not None and current is not None:
            if line.startswith("\\ "):
                continue
            old_seen = old_cursor - hunk.old_start
            new_seen = new_cursor - hunk.new_start
            if old_seen == hunk.old_count and new_seen == hunk.new_count:
                finish_hunk()
            else:
                # Git may suppress the space prefix on blank context lines.
                marker = line[:1] or " "
                if marker not in {"+", "-", " "}:
                    _validate_hunk(hunk, current.file)
                body = line[1:]
                if marker == "+":
                    hunk.lines.append(DiffLine("add", None, new_cursor, body))
                    new_cursor += 1
                elif marker == "-":
                    hunk.lines.append(DiffLine("delete", old_cursor, None, body))
                    old_cursor += 1
                else:
                    hunk.lines.append(DiffLine("context", old_cursor, new_cursor, body))
                    old_cursor += 1
                    new_cursor += 1
                if (
                    old_cursor - hunk.old_start > hunk.old_count
                    or new_cursor - hunk.new_start > hunk.new_count
                ):
                    _validate_hunk(hunk, current.file)
                continue
        if pending_old_path is not None and not line.startswith("+++ "):
            raise ValueError("--- 文件头缺少 +++ 新文件路径")
        if _PATCH_MAIL_RE.fullmatch(line.rstrip("\r")):
            finish_file()
            mail_preamble = True
            continue
        if line.startswith(("diff --cc ", "diff --combined ", "@@@")):
            raise ValueError("当前输入是 combined diff，请重新生成 unified diff")
        if line.startswith("diff --git "):
            finish_file()
            old_header, new_header = _header_paths(line.removeprefix("diff --git "))
            git_prefixes = _uses_git_prefixes(old_header, new_header)
            if git_prefixes:
                old_header = _strip_prefix(old_header, "a/")
                new_header = _strip_prefix(new_header, "b/")
            current = DiffFile(
                file=new_header,
                status="modified",
                old_file=old_header,
                new_file=new_header,
            )
            has_file_headers = False
            mail_preamble = False
            continue
        if mail_preamble:
            continue
        if line.startswith("--- "):
            if current is None or has_file_headers:
                finish_file()
                current = DiffFile("", "modified", "", "")
                git_prefixes = None
            pending_old_path = _file_header_path(line)
            has_file_headers = True
            continue
        if current is None:
            # Empty input and ancillary patch email headers are harmless. A
            # hunk without a file header is malformed and should be explicit.
            if line.startswith("@@"):
                raise ValueError("hunk 出现在 diff 文件头之前")
            continue
        if line == "GIT binary patch" or line.startswith("Binary files "):
            finish_hunk()
            current.is_binary = True
            continue
        if line.startswith("new file mode "):
            current.status = "added"
            current.old_file = "/dev/null"
            continue
        if line.startswith("deleted file mode "):
            current.status = "deleted"
            current.new_file = "/dev/null"
            continue
        if line.startswith("similarity index "):
            continue
        if line.startswith("rename from "):
            current.old_file = _decode_path(line.removeprefix("rename from "))
            current.status = "renamed"
            continue
        if line.startswith("rename to "):
            current.new_file = _decode_path(line.removeprefix("rename to "))
            current.file = current.new_file
            current.status = "renamed"
            continue
        if line.startswith("+++ "):
            old_path = pending_old_path
            pending_old_path = None
            new_path = _file_header_path(line)
            if not old_path or not new_path:
                raise ValueError("unified diff 文件头必须包含非空的 --- 和 +++ 路径")
            if current.status != "renamed":
                use_prefixes = (
                    git_prefixes
                    if git_prefixes is not None
                    else _uses_git_prefixes(old_path, new_path)
                )
                current.old_file = (
                    _strip_prefix(old_path, "a/") if use_prefixes else old_path
                )
                current.new_file = (
                    _strip_prefix(new_path, "b/") if use_prefixes else new_path
                )
            if old_path == "/dev/null":
                current.status = "added"
            if new_path == "/dev/null":
                current.status = "deleted"
                current.file = current.old_file
            else:
                current.file = current.new_file
            continue
        if line.startswith("@@"):
            if not current.file:
                raise ValueError("hunk 缺少新文件路径")
            hunk = _parse_hunk_header(line)
            old_cursor, new_cursor = hunk.old_start, hunk.new_start
            continue
        if line == "-- ":
            finish_file()
            continue
        if current.hunks and line[:1] in {" ", "+", "-"}:
            raise ValueError("hunk 行数与头部不一致 (%s: 含额外行)" % current.file)
    finish_file()
    if not document.files and text.strip():
        raise ValueError("输入未包含 unified diff 文件头")
    return document


def added_review_units(document: DiffDocument) -> list[ReviewUnit]:
    """Return changed files containing additions, preserving hunk context."""
    units = []
    for changed_file in document.files:
        if changed_file.is_binary or not changed_file.added_lines:
            continue
        lines = []
        for hunk in changed_file.hunks:
            lines.extend(hunk.lines)
        units.append(
            ReviewUnit(
                file=changed_file.file,
                status=changed_file.status,
                old_file=changed_file.old_file,
                new_file=changed_file.new_file,
                lines=lines,
                hunks=list(changed_file.hunks),
                is_binary=changed_file.is_binary,
            )
        )
    return units
