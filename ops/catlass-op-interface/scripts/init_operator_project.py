# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Initialize routing and shared reference inputs without choosing a language."""

import argparse
import json
import re
import shutil
from pathlib import Path

from validate_workflow import (
    ALGORITHM_FAMILIES,
    TARGET_ARCHITECTURES,
    new_workflow,
    validate_workflow,
)
from workflow_io import SKILLS_ROOT, atomic_write, project_path, read_json


def initialize(
    root: Path, name: str, architecture: str, family: str = "general"
) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("operator name must be safe snake_case")
    state = new_workflow(architecture, family)
    errors = validate_workflow(state)
    if errors:
        raise ValueError("; ".join(errors))
    project = (root / "operators" / name).resolve()
    if not project.is_relative_to(root.resolve()):
        raise ValueError("operator project must stay in the selected work directory")
    marker = project / "docs/workflow.json"
    if marker.exists():
        state = read_json(marker)
        errors = validate_workflow(state)
        if errors:
            raise ValueError("; ".join(errors))
        if (
            state["target_architecture"] != architecture
            or state["algorithm_family"] != family
        ):
            raise ValueError(
                "existing architecture/family differs; preserve it and start a separate project"
            )
        if (project / "docs/.workflow-transaction.json").exists():
            raise ValueError("recover the interrupted transition before initialization")
    project.mkdir(parents=True, exist_ok=True)
    directories = ["docs", "reference", "test", "build", "scripts"]
    directories.extend(
        "docs/" + stage
        for stage in (
            "reference",
            "design",
            "implementation",
            "validation",
            "optimization",
        )
    )
    for directory in directories:
        project_path(project, directory).mkdir(exist_ok=True)
    for source, target in (
        (
            "catlass-op-reference/templates/definition.template.json",
            "reference/definition.template.json",
        ),
        (
            "catlass-op-reference/templates/precision-policy.json",
            "reference/precision-policy.json",
        ),
    ):
        destination = project_path(project, target)
        if not destination.exists():
            shutil.copyfile(SKILLS_ROOT / source, destination)
    # Marker is written last: a failed copy never creates a falsely initialized state.
    if not marker.exists():
        atomic_write(marker, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    return project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "--target-architecture", required=True, choices=tuple(TARGET_ARCHITECTURES)
    )
    parser.add_argument(
        "--algorithm-family", default="general", choices=ALGORITHM_FAMILIES
    )
    parser.add_argument("--work-dir", default=Path.cwd(), type=Path)
    args = parser.parse_args()
    try:
        initialize(
            args.work_dir, args.name, args.target_architecture, args.algorithm_family
        )
        print("PASS: project initialized; existing files preserved")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL\n- {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
