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
"""Extract a specific section from a markdown file by section number.

Usage:
    python3 read_section.py <md_file> <section_id>

Examples:
    python3 read_section.py cast-api.md §1
    python3 read_section.py cast-api.md §4.2
    python3 read_section.py cast-api.md §5
"""

import sys
import re
from pathlib import Path


def parse_sections(lines: list[str]) -> list[dict]:
    """Parse markdown into sections based on ## and ### headers."""
    sections = []
    current = None

    for i, line in enumerate(lines):
        # Match both "## §N" and "### N.M" formats
        header_match = re.match(r"^(#{1,3})\s+(§?[\d.]+)", line)
        if header_match:
            if current:
                current["end"] = i
                sections.append(current)
            level = len(header_match.group(1))
            section_id = header_match.group(2)
            # Normalize: remove § if present for consistent matching
            if section_id.startswith("§"):
                section_id = section_id[1:]
            current = {
                "id": section_id,
                "level": level,
                "start": i,
                "end": None,
            }

    if current:
        current["end"] = len(lines)
        sections.append(current)

    return sections


def find_section(sections: list[dict], target: str) -> list[dict]:
    """Find target section and all its sub-sections."""
    matched = []
    capturing = False

    for sec in sections:
        if sec["id"] == target:
            capturing = True
            matched.append(sec)
        elif capturing:
            if sec["id"].startswith(target + "."):
                matched.append(sec)
            elif sec["level"] <= sections[0]["level"] if matched else False:
                break
            else:
                break

    return matched


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip())
        sys.exit(1)

    md_file = Path(sys.argv[1])
    target = sys.argv[2]

    # Normalize: remove § if present
    if target.startswith("§"):
        target = target[1:]

    if not md_file.exists():
        print(f"Error: file not found: {md_file}", file=sys.stderr)
        sys.exit(1)

    lines = md_file.read_text(encoding="utf-8").splitlines(keepends=True)
    sections = parse_sections(lines)

    if not sections:
        print(f"Error: no sections found in {md_file}", file=sys.stderr)
        sys.exit(1)

    matched = find_section(sections, target)

    if not matched:
        available = ["§" + s["id"] for s in sections]
        print(f"Error: section §{target} not found", file=sys.stderr)
        print(f"Available sections: {', '.join(available)}", file=sys.stderr)
        sys.exit(1)

    start = matched[0]["start"]
    end = matched[-1]["end"]
    content = "".join(lines[start:end]).rstrip()

    print(content)


if __name__ == "__main__":
    main()
