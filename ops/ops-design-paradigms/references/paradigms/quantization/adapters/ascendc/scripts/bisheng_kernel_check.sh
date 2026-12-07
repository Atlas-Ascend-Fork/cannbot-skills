#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# bisheng semantic compile check for the example kernel (arch35 / dav-3510), enforcing KERNEL-12.
#
# 1. grep gate: no `__VEC_SCOPE__` may remain under op_kernel/ (KERNEL-12 detection rule).
# 2. compile a wrapper TU that includes fake_quant_with_min_max_args_regbase.h directly and
#    instantiates FakeQuantWithMinMaxArgsRegbase<0>, using the stock CANN headers only
#    (the real entry .cpp depends on ops-nn generated TPL/tiling headers).
#
# Usage: bash scripts/bisheng_kernel_check.sh [CANN_ROOT]    (default /usr/local/Ascend/cann-9.3.0)
# This is a compiler semantic check only; it does not replace building the binary or running UT/ST on device.

set -euo pipefail

CANN_ROOT="${1:-/usr/local/Ascend/cann-9.3.0}"
BISHENG="$CANN_ROOT/bin/bisheng"
PKG="$(cd "$(dirname "$0")/../example/fake_quant_with_min_max_args_package" && pwd)"
KERNEL_DIR="$PKG/op_kernel"

if [ ! -x "$BISHENG" ]; then
    echo "bisheng not found: $BISHENG (pass CANN_ROOT as \$1)" >&2
    exit 2
fi

# 1. KERNEL-12 grep gate
if grep -rn "__VEC_SCOPE__" "$KERNEL_DIR" --include=*.h --include=*.cpp; then
    echo "KERNEL-12 FAIL: __VEC_SCOPE__ found under $KERNEL_DIR" >&2
    exit 1
fi
echo "KERNEL-12 grep gate: OK (no __VEC_SCOPE__ under op_kernel/)"

# 2. wrapper TU
WORK="$(mktemp -d)"
WRAP="$WORK/fq_wrap.cpp"
OBJ="$WORK/fq_wrap.o"
# Cleanup removes only the two files created below and the then-empty directory.
# It never deletes recursively, so an unset or empty path cannot remove anything else.
cleanup() {
    local f
    for f in "$WRAP" "$OBJ"; do
        if [ -f "$f" ]; then
            rm -- "$f" || true
        fi
    done
    if [ -d "$WORK" ]; then
        rmdir -- "$WORK" || true
    fi
}
trap cleanup EXIT
cat > "$WRAP" <<'EOF'
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_with_min_max_args_tilingdata.h"
#include "fake_quant_with_min_max_args_regbase.h"

using namespace AscendC;
using namespace FakeQuantWithMinMaxArgs;

template <uint64_t schMode>
__global__ __aicore__ void fake_quant_with_min_max_args_wrap(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __gm__ FakeQuantWithMinMaxArgsTilingData* tilingGm = reinterpret_cast<__gm__ FakeQuantWithMinMaxArgsTilingData*>(tiling);
    FakeQuantWithMinMaxArgsTilingData tilingData;
    tilingData.totalLen = tilingGm->totalLen;
    tilingData.numCore = tilingGm->numCore;
    tilingData.blockFactor = tilingGm->blockFactor;
    tilingData.blockTailFactor = tilingGm->blockTailFactor;
    tilingData.baseLen = tilingGm->baseLen;
    tilingData.nudgedMin = tilingGm->nudgedMin;
    tilingData.nudgedMax = tilingGm->nudgedMax;
    tilingData.scale = tilingGm->scale;
    tilingData.scaleInv = tilingGm->scaleInv;
    tilingData.quantZero = tilingGm->quantZero;
    FakeQuantWithMinMaxArgsRegbase<schMode> op(&tilingData);
    op.Init(x, y);
    op.Process();
}
EOF

INC=()
for d in \
    "$CANN_ROOT/x86_64-linux/asc" \
    "$CANN_ROOT/x86_64-linux/asc/include" \
    "$CANN_ROOT/x86_64-linux/asc/include/interface" \
    "$CANN_ROOT/x86_64-linux/asc/include/basic_api" \
    "$CANN_ROOT/x86_64-linux/ascendc" \
    "$CANN_ROOT/x86_64-linux/ascendc/include" \
    "$CANN_ROOT/x86_64-linux/ascendc/include/highlevel_api" \
    "$CANN_ROOT/x86_64-linux/include" \
    "$CANN_ROOT/x86_64-linux/include/ascendc" \
    "$CANN_ROOT/x86_64-linux/asc/include/ascendc" \
    "$CANN_ROOT/x86_64-linux/asc/include/utils"; do
    [ -d "$d" ] && INC+=("-I" "$d")
done

"$BISHENG" -x asc --npu-arch=dav-3510 --cce-aicore-only "${INC[@]}" -I "$KERNEL_DIR/arch35" -O2 \
    -c "$WRAP" -o "$OBJ"
echo "bisheng dav-3510 semantic compile: OK"
