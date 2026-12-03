# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Check the accepted template inventory and its language-neutral dispatch contract."""

import re
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "catlass-op-interface/scripts")
)
from workflow_io import filled, tables, visible


def validate_plan(text: str, template_ids: set[str], *, staged=False) -> list[str]:
    text = visible(text)
    errors, found = [], set()
    for headers, rows in tables(text):
        if "模板 ID" not in headers:
            continue
        for row in rows:
            if len(row) != len(headers):
                errors.append("template inventory has a malformed row")
                continue
            key = row[headers.index("模板 ID")]
            if key in found:
                errors.append("duplicate template ID in design entry")
            found.add(key)
            if not all(filled(cell) for cell in row):
                errors.append("template inventory contains unfinished fields")
            prefix = "" if staged else "design/"
            if not re.search(rf"\]\({prefix}{re.escape(key)}\.md\)", row[-1]):
                errors.append("template design link must match its ID")
    if found != template_ids or not found:
        errors.append("design inventory must match the proposed/effective template set")
    for label in (
        "模板划分依据",
        "Stage 与计算依赖",
        "任务划分",
        "数据与空间",
        "流水与同步",
        "完整覆盖依据",
        "唯一选择依据",
        "边界行为",
    ):
        if label not in text:
            errors.append(f"template plan missing: {label}")
    for label in ("选择规则", "完整覆盖依据", "唯一选择依据", "边界行为"):
        match = re.search(rf"{label}[：:]\s*(.+)", text)
        if not match or not filled(match[1]):
            errors.append(f"template plan needs concrete {label}")
    return errors
