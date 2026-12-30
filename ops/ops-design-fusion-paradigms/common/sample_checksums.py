# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Load the reviewed sample digests without deriving them from the files under test."""

import re
from pathlib import Path


def load_sample_checksums(checker):
    """Read the P0 or VF manifest relative to ir-stages, including VF's frozen P0 inputs."""
    stage = Path(checker).resolve().parents[1]
    manifest = stage.with_suffix(".sha256")
    checksums = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        path = stage.parent / name
        if (
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not re.fullmatch(r"ir_after_(?:p0|vf)/samples/\w+\.(?:py|json)", name)
            or path in checksums
        ):
            raise ValueError(f"Invalid or duplicate checksum at {manifest}:{number}")
        checksums[path] = digest
    return checksums
