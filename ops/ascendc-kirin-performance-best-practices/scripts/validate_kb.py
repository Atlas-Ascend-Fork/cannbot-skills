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
"""Structural validator for ascendc-kirin-performance-best-practices."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

VALID_ARCH_DIRS = {"dav3003", "dav3113"}
VALID_VERIFY_LEVELS = {"skeleton", "sim_verified", "device_verified", "deprecated"}
VALID_CASE_VERIFY_LEVELS = {"sim_verified", "device_verified", "deprecated"}
ALLOWED_FRONTMATTER_KEYS = {
    "name",
    "description",
    "license",
    "allowed-tools",
    "metadata",
    "compatibility",
}
REQUIRED_TEMPLATES = {
    "bottleneck_guide_template.md",
    "technique_design_template.md",
    "case_record_template.md",
}
REQUIRED_COMMON = {
    "architecture-scope.md",
    "evidence-and-profiling.md",
}
REQUIRED_BOTTLENECKS = {
    "mte2",
    "mte3",
    "fixpipe",
    "vector",
    "cube",
    "scalar",
    "sync",
    "memory-capacity",
    "startup-and-balance",
}
ALLOWED_REF_DIRS = {"common", "bottlenecks", "cases"}
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
PRIVATE_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)"
)


def strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def extract_frontmatter(path: Path) -> str | None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        return None
    return parts[1]


def fm_value(fm: str, key: str) -> str | None:
    match = re.search(rf"^{re.escape(key)}:\s*([^\n#]+)", fm, flags=re.MULTILINE)
    if not match:
        return None
    return match.group(1).strip().strip("\"'")


def fm_list(fm: str, key: str) -> list[str] | None:
    match = re.search(rf"^{re.escape(key)}:\s*\[([^\]]*)\]", fm, flags=re.MULTILINE)
    if not match:
        return None
    inner = match.group(1).strip()
    if not inner:
        return []
    return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]


def extract_fm_block_value(fm: str, key: str) -> str | None:
    lines = fm.splitlines()
    for idx, line in enumerate(lines):
        m = re.match(rf"^{re.escape(key)}:\s*(.*)$", line)
        if not m:
            continue
        rest = m.group(1).strip()
        if rest in {">", ">-", "|", "|-"}:
            collected: list[str] = []
            for nxt in lines[idx + 1:]:
                if nxt and not nxt[0].isspace():
                    break
                collected.append(nxt.strip())
            return " ".join(s for s in collected if s)
        return rest.strip("\"'")
    return None


def check_frontmatter(skill_md: Path, expected_name: str, errors: list[str]) -> None:
    fm = extract_frontmatter(skill_md)
    if fm is None:
        errors.append("SKILL.md missing valid YAML frontmatter")
        return

    top_keys = set(re.findall(r"^([a-zA-Z0-9_-]+):", fm, flags=re.MULTILINE))
    unexpected = top_keys - ALLOWED_FRONTMATTER_KEYS
    if unexpected:
        errors.append(f"SKILL.md unexpected frontmatter keys: {sorted(unexpected)}")

    name = fm_value(fm, "name")
    if not name:
        errors.append("SKILL.md frontmatter missing 'name'")
    else:
        if name != expected_name:
            errors.append(
                f"SKILL.md name '{name}' != directory name '{expected_name}'"
            )
        if (
            not re.match(r"^[a-z0-9-]+$", name)
            or name.startswith("-")
            or name.endswith("-")
            or "--" in name
        ):
            errors.append(f"SKILL.md name '{name}' must be kebab-case")
        if len(name) > 64:
            errors.append(f"SKILL.md name exceeds 64 chars ({len(name)})")

    desc_body = extract_fm_block_value(fm, "description")
    if not desc_body:
        errors.append("SKILL.md frontmatter missing 'description'")
    else:
        if "<" in desc_body or ">" in desc_body:
            errors.append("SKILL.md description cannot contain angle brackets (< or >)")
        if len(desc_body) > 1024:
            errors.append(f"SKILL.md description exceeds 1024 chars ({len(desc_body)})")


def check_no_private_paths(root: Path, errors: list[str]) -> None:
    for md_file in sorted(root.rglob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        for match in PRIVATE_PATH_RE.finditer(content):
            rel = md_file.relative_to(root)
            errors.append(f"Private local path in {rel}: {match.group(0)!r}")
            break


def check_markdown_links(root: Path, errors: list[str]) -> None:
    for md_file in sorted(root.rglob("*.md")):
        if "templates" in md_file.parts:
            continue
        content = strip_code_blocks(md_file.read_text(encoding="utf-8"))
        for raw_target in MD_LINK_RE.findall(content):
            target = raw_target.strip()
            if (
                not target
                or target.startswith(("http://", "https://", "mailto:", "#"))
                or "..." in target
            ):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (md_file.parent / path_part).resolve()
            if not resolved.exists():
                rel = md_file.relative_to(root)
                errors.append(f"Broken link in {rel}: ({raw_target})")


def check_templates(root: Path, errors: list[str]) -> None:
    tpl_dir = root / "templates"
    if not tpl_dir.is_dir():
        errors.append("Missing templates/ directory")
        return
    for name in sorted(REQUIRED_TEMPLATES):
        if not (tpl_dir / name).is_file():
            errors.append(f"Missing required template: templates/{name}")


def check_technique_doc(
    tech_file: Path, expected_bn: str, root: Path, errors: list[str]
) -> None:
    rel = tech_file.relative_to(root)
    fm = extract_frontmatter(tech_file)
    if fm is None:
        errors.append(f"Technique missing YAML frontmatter: {rel}")
        return
    if fm_value(fm, "doc_type") != "technique_design":
        errors.append(f"Technique '{rel}' frontmatter doc_type must be 'technique_design'")
    bn = fm_value(fm, "bottleneck")
    if bn != expected_bn:
        errors.append(
            f"Technique '{rel}' bottleneck '{bn}' != directory '{expected_bn}'"
        )
    if not fm_value(fm, "technique"):
        errors.append(f"Technique '{rel}' frontmatter missing 'technique'")
    applicable = fm_list(fm, "applicable_archs")
    if not applicable:
        errors.append(f"Technique '{rel}' must specify non-empty applicable_archs")
    else:
        invalid_app = set(applicable) - VALID_ARCH_DIRS
        if invalid_app:
            errors.append(
                f"Technique '{rel}' invalid applicable_archs: {sorted(invalid_app)}"
            )
    verified = fm_list(fm, "verified_archs")
    if verified is None:
        errors.append(f"Technique '{rel}' missing verified_archs list")
    else:
        invalid_ver = set(verified) - VALID_ARCH_DIRS
        if invalid_ver:
            errors.append(
                f"Technique '{rel}' invalid verified_archs: {sorted(invalid_ver)}"
            )
        if applicable and not set(verified).issubset(set(applicable)):
            errors.append(
                f"Technique '{rel}' verified_archs {verified} must be subset of applicable_archs {applicable}"
            )
    verify_level = fm_value(fm, "verify_level")
    if verify_level not in VALID_VERIFY_LEVELS:
        errors.append(f"Technique '{rel}' invalid verify_level '{verify_level}'")
    elif verify_level in {"sim_verified", "device_verified"} and not verified:
        errors.append(
            f"Technique '{rel}' with verify_level '{verify_level}' must list non-empty verified_archs"
        )


def check_references(root: Path, errors: list[str]) -> tuple[list[str], list[str], list[str]]:
    ref_dir = root / "references"
    if not ref_dir.is_dir():
        errors.append("Missing references/ directory")
        return [], [], []

    for child in sorted(ref_dir.iterdir()):
        if child.is_dir() and child.name not in ALLOWED_REF_DIRS:
            errors.append(
                f"Unexpected top-level references/ directory '{child.name}' "
                f"(allowed: {sorted(ALLOWED_REF_DIRS)})"
            )

    common_dir = ref_dir / "common"
    for name in sorted(REQUIRED_COMMON):
        if not (common_dir / name).is_file():
            errors.append(f"Missing required common doc: references/common/{name}")

    bn_dir = ref_dir / "bottlenecks"
    bottlenecks: list[str] = []
    techniques: list[str] = []
    if not bn_dir.is_dir():
        errors.append("Missing references/bottlenecks/ directory")
    else:
        for child in sorted(bn_dir.iterdir()):
            if not child.is_dir():
                continue
            bottlenecks.append(child.name)
            if not (child / "guide.md").is_file():
                errors.append(
                    f"Bottleneck '{child.name}' missing references/bottlenecks/{child.name}/guide.md"
                )
            for sub in sorted(child.iterdir()):
                if not sub.is_dir():
                    continue
                if sub.name in {"code", "scripts"}:
                    continue
                if sub.name.startswith(("arch", "dav")) and sub.name not in VALID_ARCH_DIRS:
                    errors.append(
                        f"Invalid arch directory 'references/bottlenecks/{child.name}/{sub.name}' "
                        f"(allowed: {sorted(VALID_ARCH_DIRS)})"
                    )
            for tech_file in sorted(child.rglob("technique-*.md")):
                techniques.append(str(tech_file.relative_to(root)))
                check_technique_doc(tech_file, child.name, root, errors)
        missing_bn = sorted(REQUIRED_BOTTLENECKS - set(bottlenecks))
        for name in missing_bn:
            errors.append(f"Missing required bottleneck directory: references/bottlenecks/{name}")

    cases_dir = ref_dir / "cases"
    cases: list[str] = []
    if not cases_dir.is_dir():
        errors.append("Missing references/cases/ directory")
    else:
        readme = cases_dir / "README.md"
        readme_text = ""
        if not readme.is_file():
            errors.append("Missing references/cases/README.md")
        else:
            readme_text = readme.read_text(encoding="utf-8")
        valid_bn_set = set(bottlenecks)
        for case_file in sorted(cases_dir.glob("*.md")):
            if case_file.name == "README.md":
                continue
            cases.append(case_file.name)
            if readme_text and f"({case_file.name})" not in readme_text:
                errors.append(
                    f"Case '{case_file.name}' is not registered in references/cases/README.md"
                )
            fm = extract_frontmatter(case_file)
            if fm is None:
                errors.append(f"Case missing YAML frontmatter: references/cases/{case_file.name}")
                continue
            if fm_value(fm, "doc_type") != "case_record":
                errors.append(
                    f"Case '{case_file.name}' frontmatter doc_type must be 'case_record'"
                )
            case_id = fm_value(fm, "case_id")
            if case_id != case_file.stem:
                errors.append(
                    f"Case '{case_file.name}' frontmatter case_id '{case_id}' != filename stem '{case_file.stem}'"
                )
            arch = fm_value(fm, "npu_arch")
            if arch not in VALID_ARCH_DIRS:
                errors.append(
                    f"Case '{case_file.name}' invalid npu_arch '{arch}' "
                    f"(allowed: {sorted(VALID_ARCH_DIRS)})"
                )
            primary_bn = fm_value(fm, "primary_bottleneck")
            if primary_bn not in valid_bn_set:
                errors.append(
                    f"Case '{case_file.name}' invalid primary_bottleneck '{primary_bn}' "
                    f"(allowed: {sorted(valid_bn_set)})"
                )
            secondary_bns = fm_list(fm, "secondary_bottlenecks")
            if secondary_bns is not None:
                invalid_sec = set(secondary_bns) - valid_bn_set
                if invalid_sec:
                    errors.append(
                        f"Case '{case_file.name}' invalid secondary_bottlenecks {sorted(invalid_sec)} "
                        f"(allowed: {sorted(valid_bn_set)})"
                    )
            verify_level = fm_value(fm, "verify_level")
            if verify_level not in VALID_CASE_VERIFY_LEVELS:
                errors.append(
                    f"Case '{case_file.name}' invalid verify_level '{verify_level}' "
                    f"(allowed for cases: {sorted(VALID_CASE_VERIFY_LEVELS)})"
                )

    return bottlenecks, techniques, cases


def check_evals(root: Path, expected_name: str, errors: list[str]) -> int:
    eval_file = root / "evals" / "evals.json"
    if not eval_file.is_file():
        errors.append("Missing evals/evals.json")
        return 0
    try:
        data = json.loads(eval_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON in evals/evals.json: {exc}")
        return 0
    if data.get("skill_name") != expected_name:
        errors.append(
            f"evals.json skill_name '{data.get('skill_name')}' != '{expected_name}'"
        )
    evals = data.get("evals")
    if not isinstance(evals, list) or not evals:
        errors.append("evals.json must contain a non-empty 'evals' list")
        return 0
    for item in evals:
        if not isinstance(item, dict):
            errors.append("evals.json contains non-object entry")
            continue
        for req in ("id", "prompt", "expected_output", "expectations"):
            if req not in item:
                errors.append(f"evals.json entry {item.get('id')} missing '{req}'")
        if isinstance(item.get("expectations"), list) and not item["expectations"]:
            errors.append(f"evals.json entry {item.get('id')} has empty 'expectations'")
    return len(evals)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    expected_name = root.name
    errors: list[str] = []

    skill_md = root / "SKILL.md"
    if not skill_md.is_file():
        errors.append("Missing SKILL.md")
    else:
        check_frontmatter(skill_md, expected_name, errors)

    check_templates(root, errors)
    bottlenecks, techniques, cases = check_references(root, errors)
    check_markdown_links(root, errors)
    check_no_private_paths(root, errors)
    eval_count = check_evals(root, expected_name, errors)

    if errors:
        print(f"[FAIL] {len(errors)} issue(s) found in {expected_name}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"[OK] {expected_name} validated: "
        f"{len(bottlenecks)} bottlenecks ({', '.join(bottlenecks)}), "
        f"{len(techniques)} technique(s), {len(cases)} cases, "
        f"{len(REQUIRED_TEMPLATES)} templates, {eval_count} evals, all links intact."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
