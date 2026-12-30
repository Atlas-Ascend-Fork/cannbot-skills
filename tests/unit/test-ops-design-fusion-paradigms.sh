#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SKILL="$ROOT/ops/ops-design-fusion-paradigms"
export PYTHONDONTWRITEBYTECODE=1

python3 "$SKILL/common/gate_lib_selftest.py"
for stage in "$SKILL"/ir-stages/ir_after_*; do
    if [[ -d "$stage" ]] && compgen -G "$stage/test_*.py" >/dev/null; then
        python3 -m unittest discover -s "$stage" -v
    fi
done
python3 -m unittest discover -s "$SKILL/validation" -v
