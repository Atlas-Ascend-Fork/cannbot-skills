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
# Offline mock-repo probe verifying incremental build cache pitfalls & build_target.sh / check_artifacts.py:
#   1) Additive copy_directory leaves deleted/renamed headers unless retry cleans staged op_kernel/.
#   2) Editing op_host/CMakeLists invalidates cached autogen/aic-<soc>-ops-info.json and binary/<soc>/gen.
#   3) Direct `build.sh --incremental` bypassing build_target.sh retry leaves stale staged kernel inputs,
#      which check_artifacts.py rejects with exit 2 and a remediation hint.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/../../scripts" && pwd)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/inc_cache_probe.XXXXXX")"
trap '[[ -d "$WORK" ]] && rm -r -- "$WORK"' EXIT

mkdir -p "$WORK/fake_cann/bin" "$WORK/repo/ops/demo_op/op_kernel/arch22" "$WORK/repo/ops/demo_op/op_host"
export ASCEND_HOME_PATH="$WORK/fake_cann"
export OP_NAME=demo_op
export SOC_BUILD=ascend910b
export CANN_VERSION=9.3.0
export BUILD_SECONDS=60

cd "$WORK/repo"
printf '# cmake v1\n' > ops/demo_op/CMakeLists.txt
printf '// def v1\n' > ops/demo_op/op_host/demo_op_def.cpp
printf '#include "arch22/helper_a.h"\n// kernel v1\n' > ops/demo_op/op_kernel/demo_op.cpp
printf '// helper_a v1\n' > ops/demo_op/op_kernel/arch22/helper_a.h

cat > build.sh <<'BSH'
#!/usr/bin/env bash
set -euo pipefail
if [[ " $* " == *" --help "* ]]; then
    echo "Usage: build.sh --pkg --ops=... --soc=... --incremental"
    exit 0
fi
INC=0
[[ " $* " == *" --incremental "* ]] && INC=1
if [[ $INC == 0 ]]; then for d in build build_out; do [[ -e "$d" ]] && rm -r -- "$d"; done; fi
mkdir -p build/autogen/inner build/impl/dynamic build/binary/ascend910b/src/demo_op \
         build/binary/ascend910b/gen build/binary/ascend910b/bin/demo_op build_out

if [[ ! -f build/autogen/aic-ascend910b-ops-info.json ]]; then
    sha256sum ops/demo_op/op_host/demo_op_def.cpp > build/autogen/aic-ascend910b-ops-info.json
    echo "autogen" > build/autogen/inner/stamp
    echo "gen" > build/binary/ascend910b/gen/DemoOp-demo_op-0.sh
fi
if [[ ! -f build/binary/ascend910b/src/demo_op/demo_op_ascend910b_src_copy.done ]]; then
    mkdir -p build/binary/ascend910b/src/demo_op/op_kernel
    cp -a ops/demo_op/op_kernel/. build/binary/ascend910b/src/demo_op/op_kernel/
    touch build/binary/ascend910b/src/demo_op/demo_op_ascend910b_src_copy.done
fi
if [[ ! -f build/binary/ascend910b/gen/demo_op_ascend910b_0.done ]]; then
    find build/binary/ascend910b/src/demo_op/op_kernel -type f | sort | xargs sha256sum \
        > build/binary/ascend910b/bin/demo_op/DemoOp_0.o
    touch build/binary/ascend910b/gen/demo_op_ascend910b_0.done
fi
printf '#!/usr/bin/env bash\n# %s\nexit 0\n' "$(date +%s%N)_$(sha256sum build/binary/ascend910b/bin/demo_op/DemoOp_0.o)" \
    > build_out/demo.run
chmod +x build_out/demo.run
BSH
chmod +x build.sh

echo "scenario,exit_code,result"

# 1. First build
bash "$SCRIPTS_DIR/build_target.sh" first >/dev/null 2>&1
echo "first_build,0,PASS"

# 2. Delete & rename kernel header + build_target.sh retry
rm ops/demo_op/op_kernel/arch22/helper_a.h
printf '// helper_b v2\n' > ops/demo_op/op_kernel/arch22/helper_b.h
printf '#include "arch22/helper_b.h"\n// kernel v2\n' > ops/demo_op/op_kernel/demo_op.cpp
bash "$SCRIPTS_DIR/build_target.sh" retry >/dev/null 2>&1
test ! -f build/binary/ascend910b/src/demo_op/op_kernel/arch22/helper_a.h
test -f build/binary/ascend910b/src/demo_op/op_kernel/arch22/helper_b.h
echo "retry_deleted_header,0,PASS_stale_header_removed"

# 3. Edit op_host def.cpp + build_target.sh retry
OLD_INFO="$(cat build/autogen/aic-ascend910b-ops-info.json)"
printf '// def v2\n' > ops/demo_op/op_host/demo_op_def.cpp
bash "$SCRIPTS_DIR/build_target.sh" retry >/dev/null 2>&1
NEW_INFO="$(cat build/autogen/aic-ascend910b-ops-info.json)"
[[ "$OLD_INFO" != "$NEW_INFO" ]]
echo "retry_op_host_change,0,PASS_autogen_regenerated"

# 4. Direct build.sh --incremental bypassing build_target.sh retry
printf '// helper_b v3\n' > ops/demo_op/op_kernel/arch22/helper_b.h
mkdir -p .migration-build/manual_bypass
python3 "$SCRIPTS_DIR/check_artifacts.py" start .migration-build/manual_bypass
bash build.sh --pkg --ops=demo_op --soc=ascend910b --incremental >/dev/null 2>&1
set +e
ERR="$(python3 "$SCRIPTS_DIR/check_artifacts.py" finish .migration-build/manual_bypass --package build_out/demo.run 2>&1)"
RC=$?
set -e
[[ $RC == 2 ]] && printf '%s\n' "$ERR" | grep -q "build_target.sh retry"
echo "direct_incremental_bypass,$RC,CAUGHT_stale_compiler_input"
