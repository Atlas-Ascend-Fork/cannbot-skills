# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Validate that the interface-stage artifact is complete enough to freeze."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

UNRESOLVED = re.compile(r"(?im)(?:^|\s)(?:TODO|TBD|待填写|待补充|待确认)(?=\s|$|[:：])")
REQUIRED_SECTIONS = ("接口签名", "支持范围", "边界行为", "主 case")


def _section(text: str, title: str) -> str | None:
    match = re.search(rf"(?ms)^##\s+{re.escape(title)}\s*$\n?(.*?)(?=^##\s+|\Z)", text)
    return match.group(1) if match else None


def workspace_limit(text: str) -> int | None:
    """Only an explicit user workspace limit is a contract; absence is unrestricted."""
    body = _section(text, "支持范围") or ""
    limits = set()
    for match in re.finditer(
        r"用户\s*workspace\s*上限\s*(?:为|[：:])?\s*([^\n；;。]+)", body, re.IGNORECASE
    ):
        value = match[1].strip()
        if value in {"无", "未设置", "未指定"}:
            continue
        size = re.fullmatch(r"(\d+)\s*(B|KiB|MiB|GiB|字节)", value, re.IGNORECASE)
        if not size:
            raise ValueError("在支持范围内用整数 B 记录已确认的用户 workspace 上限")
        limits.add(
            int(size[1])
            * {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "字节": 1}[
                size[2].lower()
            ]
        )
    if len(limits) > 1:
        raise ValueError("用户 workspace 上限存在冲突")
    return next(iter(limits), None)


def validate_interface(text: str) -> list[str]:
    errors: list[str] = []
    if not text.strip():
        errors.append("api.md must not be empty")
    if UNRESOLVED.search(text):
        errors.append("api.md contains an unresolved placeholder")
    for title in REQUIRED_SECTIONS:
        body = _section(text, title)
        if body is None:
            errors.append(f"api.md missing required section: {title}")
        elif not body.strip():
            errors.append(f"api.md section must not be empty: {title}")
    try:
        workspace_limit(text)
    except ValueError as exc:
        errors.append(str(exc))
    main_case = _section(text, "主 case")
    if main_case is not None and main_case.strip():
        if "来源" not in main_case:
            errors.append("api.md main case section must record its source")
        if not re.search(r"确认|用户", main_case):
            errors.append("api.md main case section must record the user confirmation")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, type=Path)
    args = parser.parse_args()

    if not args.api.is_file():
        print(f"FAIL\n- interface file not found: {args.api}")
        return 1

    try:
        text = args.api.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"FAIL\n- cannot read interface file: {exc}")
        return 1

    errors = validate_interface(text)
    if errors:
        print("FAIL")
        print("\n".join(f"- {error}" for error in errors))
        return 1

    print("PASS: interface artifact is complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
