# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Locate the Fusion agent assets and main skill in an installation or source checkout."""

import os
from pathlib import Path

PLUGIN = "ops-fusion-design"


class InvalidPluginPath(FileNotFoundError):
    """An explicitly configured path is invalid."""


def _configured(name):
    value = os.environ.get(name)
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        raise InvalidPluginPath(f"{name} must be a non-empty absolute path: {value!r}")
    return path


def _resources():
    resources = _configured("GATE_LIB_DIR")
    if resources is not None and (
        resources.name != "resources" or not (resources / "gate_lib.py").is_file()
    ):
        raise InvalidPluginPath(f"Invalid GATE_LIB_DIR: {resources}")
    return resources


def _plugin_candidates():
    configured = _configured("FUSION_PLUGIN_ROOT")
    if configured is not None:
        yield configured
        return
    # Use the registered skill location before resolving symlinks.
    resources = _resources()
    locations = [Path(__file__).absolute().parents[2]]
    if resources is not None:
        locations.insert(0, resources.parent.parent)
    for skills in locations:
        if skills.name == "skills":
            yield skills.parent
            yield skills.parent.parent / ".cannbot/plugins" / PLUGIN
        elif skills.name == "ops":
            yield skills.parent / "plugins-official" / PLUGIN
            if (
                skills.parent.name == "cannbot-skills"
                and skills.parent.parent.name == "vendor"
            ):
                yield skills.parent.parent.parent / "plugins-official" / PLUGIN


def plugin_root():
    for path in _plugin_candidates():
        if (path / "agents/design-sync-planner/AGENT.md").is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Set FUSION_PLUGIN_ROOT to the Fusion directory containing agents/"
    )


def skill_root():
    resources = _resources()
    if resources is not None:
        return resources.resolve().parent
    if "FUSION_PLUGIN_ROOT" not in os.environ:
        sibling = Path(__file__).absolute().parents[2] / PLUGIN
        if (sibling / "resources/gate_lib.py").is_file():
            return sibling.resolve()
    path = plugin_root() / "skills" / PLUGIN
    if (path / "resources/gate_lib.py").is_file():
        return path.resolve()
    raise FileNotFoundError(
        "Set GATE_LIB_DIR to the main Fusion skill's resources directory"
    )
