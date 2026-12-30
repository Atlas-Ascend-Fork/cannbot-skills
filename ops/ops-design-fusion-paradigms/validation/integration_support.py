# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Only skip integration tests when their external Fusion dependency is absent."""

import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fusion_plugin import InvalidPluginPath, plugin_root, skill_root


def require_plugin():
    try:
        return plugin_root()
    except FileNotFoundError as exc:
        if "FUSION_PLUGIN_ROOT" in os.environ or isinstance(exc, InvalidPluginPath):
            raise
        raise unittest.SkipTest(
            "Fusion plugin not installed. Set FUSION_PLUGIN_ROOT."
        ) from exc


def require_skill():
    try:
        return skill_root()
    except FileNotFoundError:
        if "GATE_LIB_DIR" in os.environ:
            raise
        # Skip only if no plugin was found. Missing resources in an installed plugin are an error.
        require_plugin()
        raise
