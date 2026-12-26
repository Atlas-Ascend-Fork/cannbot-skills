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
# Linux, build.sh --pkg, build_out/*.run. Run from the operator repository.
set -euo pipefail
fail() { printf 'BLOCKED: %s\n' "$*" >&2; exit 2; }

[[ $# == 1 && ($1 == first || $1 == retry) ]] || fail "usage: bash build_target.sh first|retry"
[[ -f build.sh ]] || fail "run from the operator repository root"
: "${ASCEND_HOME_PATH:?source the CANN environment first}" "${OP_NAME:?}" "${SOC_BUILD:?}" "${BUILD_SECONDS:?}"
[[ $SOC_BUILD == ascend910b || $SOC_BUILD == ascend910_93 ]] || fail "unexpected target"
[[ $OP_NAME =~ ^[[:alnum:]_]+(,[[:alnum:]_]+)*$ ]] || fail "expected comma-separated operator names"
IFS=, read -ra ops <<< "$OP_NAME"
[[ $BUILD_SECONDS =~ ^[1-9][0-9]*$ ]] || fail "BUILD_SECONDS must be a positive integer"
[[ ${JOBS:-1} =~ ^[1-9][0-9]*$ ]] || fail "invalid JOBS"

state=.migration-build
checker="$(dirname "$(realpath -e "$0")")/check_artifacts.py"
mkdir -p "$state"
{
flock -n 9 || fail "another build owns this workspace"
run=$(mktemp -d "$state/$1.XXXXXXXX")
printf 'evidence=%s\n' "$run"
date -u +%FT%TZ > "$run/start.utc"
trap 'date -u +%FT%TZ > "$run/end.utc"' EXIT
python3 "$checker" start "$run"
# Screen simple literal allocations before a long compilation. Keep the full review list.
scan="$(dirname "$checker")/local_capacity.py"
if [[ -f "$scan" ]]; then
    mapfile -t kernel_dirs < <(python3 -c 'import json,sys
from pathlib import Path
for d in json.load(open(sys.argv[1]))["roots"].values():
    p=Path(d)/"op_kernel"
    if p.is_dir(): print(p)' "$run/inputs.json")
    if ((${#kernel_dirs[@]})); then
        bounds=()
        if [[ -n ${MIGRATION_LOCAL_COUNTS:-} ]]; then bounds+=(--counts "$MIGRATION_LOCAL_COUNTS"); fi
        rc=0
        python3 "$scan" "${kernel_dirs[@]}" "${bounds[@]}" >"$run/local-capacity.jsonl" || rc=$?
        if ((rc != 0)); then
            grep -m 4 '"state": "overflow"' "$run/local-capacity.jsonl" >&2 || true
            [[ -z ${MIGRATION_LOCAL_COUNTS:-} && $rc == 1 ]] || fail "verify local write capacity"
            printf 'WARNING: possible oversized local write. Review %s/local-capacity.jsonl\n' "$run" >&2
        fi
        grep -m 3 '"state": "review"' "$run/local-capacity.jsonl" >&2 || true
    fi
fi
args=(--pkg "--ops=$OP_NAME" "--soc=$SOC_BUILD")
if [[ -n ${JOBS:-} ]]; then args+=("-j$JOBS"); fi
{
    pwd -P
    realpath -e "$ASCEND_HOME_PATH"
    printf '%s\n' "${OP_DIRS:-}" "${ASCEND_OPP_PATH:-}"
    printf '%s\n' "$SOC_BUILD" "$OP_NAME" "${CANN_VERSION:-}" "${CC:-}" "${CXX:-}"
    sha256sum build.sh
} > "$run/config"
if [[ $1 == retry ]]; then
    [[ -d build && ! -L build && $(realpath -e build) == "$(pwd -P)/build" ]] &&
        cmp -s "build/.migration-config" "$run/config" ||
        fail "missing cache or changed configuration"
    timeout -k 5s 30s bash build.sh --pkg --help > "$run/help.log" 2>&1 || fail "cannot verify build options"
    grep -Eq '(^|[[:space:]])--incremental([[:space:]]|$)' "$run/help.log" ||
        fail "no confirmed --incremental option; check repository instructions"
    args+=(--incremental)
elif [[ -e build ]]; then
    fail "existing build directory; use retry or a fresh workspace"
fi

# Only accept a package created or updated by this invocation.
shopt -s nullglob
declare -A before=()
stamp() { stat -c '%i %s %y %z' -- "$1"; }
for pkg in build_out/*.run; do before["$pkg"]=$(stamp "$pkg"); done
binary="build/binary/$SOC_BUILD"
kernel_manifest() {
    local op obj
    for op in "${ops[@]}"; do
        for obj in "$binary/bin/$op/"*.o; do
            [[ -f $obj && ! -L $obj && -s $obj ]] || fail "unexpected kernel object: $obj"
            sha256sum -- "$obj"
        done
    done
}
printf '%q ' bash build.sh "${args[@]}" > "$run/command"
printf '\n' >> "$run/command"
cat "$run/command"
# The generated compiler driver aborts on a leftover stop flag. Preserve
# diagnostics and never reuse a PID list that could target unrelated jobs.
safe_rm_under_build() {
    local target="$1" real_t real_b repo_build
    [[ -e $target || -L $target ]] || return 0
    [[ ! -L build ]] || fail "unsafe build symlink"
    [[ ! -L $target ]] || fail "unsafe symlink under build: $target"
    repo_build="$(pwd -P)/build"
    real_b=$(realpath -e build)
    [[ $real_b == "$repo_build" ]] || fail "build resolves outside repository"
    real_t=$(realpath -e "$target")
    [[ $real_t == "$real_b"/* ]] || fail "refusing to remove path outside build/: $target"
    rm -r -- "$target"
}

host_or_stage_stale() {
    python3 - "$run/inputs.json" "build/.migration-last.json" "build/.migration-inputs.json" "$binary" "${ops[@]}" <<'PYCHECK'
import json, sys
from pathlib import Path
cur = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
last_path = Path(sys.argv[2])
inputs_path = Path(sys.argv[3])
binary = Path(sys.argv[4])
ops = sys.argv[5:]
prior_path = last_path if last_path.is_file() else inputs_path
if not prior_path.is_file():
    print("STALE")
    sys.exit(0)
prev = json.loads(prior_path.read_text(encoding="utf-8"))
for op in ops:
    if not (binary / "src" / op / "op_kernel").is_dir():
        print("STALE")
        sys.exit(0)
    for suffix in ("/op_host", "/CMakeLists.txt"):
        key = f"{op}{suffix}"
        if cur["source"].get(key) != prev["source"].get(key):
            print("STALE")
            sys.exit(0)
print("FRESH")
PYCHECK
}

archive_compiler_state() (
    local gen="$binary/gen" pid file op marker stale_state
    stale_state=$(host_or_stage_stale) || fail "failed to inspect build cache state"
    [[ $stale_state == STALE || $stale_state == FRESH ]] || fail "unexpected cache state: $stale_state"

    backup_done_markers() {
        for op in "${ops[@]}"; do
            marker="$binary/src/$op/${op}_${SOC_BUILD}_src_copy.done"
            if [[ -e $marker || -L $marker ]]; then
                [[ -f $marker && $(realpath -e "$marker") == "$(pwd -P)/$marker" ]] || fail "unsafe source marker: $marker"
                cp -- "$marker" "$run/"
                rm -- "$marker"
            fi
            if [[ -d $gen ]]; then
                for marker in "$gen/${op}_${SOC_BUILD}_"*.done; do
                    [[ $marker =~ /"${op}_${SOC_BUILD}_"[0-9]+\.done$ ]] || continue
                    [[ -f $marker && ! -L $marker ]] || fail "unsafe compiler marker: $marker"
                    cp -- "$marker" "$run/"
                    rm -- "$marker"
                done
            fi
        done
    }

    invalidate_cache() {
        if [[ $stale_state == STALE ]]; then
            printf 'NOTE: op_host/CMakeLists changed or staged kernel missing; clearing stale autogen and gen cache for %s\n' "$SOC_BUILD" >&2
            backup_done_markers
            safe_rm_under_build "build/autogen/aic-${SOC_BUILD}-ops-info.json"
            safe_rm_under_build "build/autogen/inner"
            safe_rm_under_build "build/impl/dynamic"
            safe_rm_under_build "$gen"
            for op in "${ops[@]}"; do
                safe_rm_under_build "$binary/src/$op/op_kernel"
                safe_rm_under_build "$binary/src/$op/${op}_${SOC_BUILD}_src_copy.done"
                safe_rm_under_build "$binary/bin/$op"
            done
            return 0
        fi
        [[ -d $gen ]] || return 0
        # Some generated Make rules have no prerequisites on kernel headers, and
        # cmake copy_directory is additive (leaving deleted/renamed headers behind).
        # Invalidate staged op_kernel, the source copy stamp, and compilation stamps.
        backup_done_markers
        for op in "${ops[@]}"; do
            safe_rm_under_build "$binary/src/$op/op_kernel"
        done
    }

    if [[ -d $gen ]]; then
        [[ ! -L build && $(realpath -e build) == "$(pwd -P)/build" ]] || fail "unsafe build symlink"
        [[ $(realpath -e "$gen") == "$(pwd -P)/$gen" ]] || fail "unexpected compiler state path"
        for file in compile_pids.txt.lock compile_pids.txt compile_stop.flag; do
            [[ ! -L $gen/$file && ( ! -e $gen/$file || -f $gen/$file ) ]] || fail "unsafe compiler state: $file"
        done
        {
            flock -n 8 || fail "compiler state is in use"
            if [[ -f $gen/compile_pids.txt ]]; then
                while IFS= read -r pid || [[ -n $pid ]]; do
                    [[ $pid =~ ^[1-9][0-9]*$ ]] || fail "invalid compiler PID"
                    [[ ! -d /proc/$pid ]] || fail "compiler PID $pid still exists; verify before retry"
                done < "$gen/compile_pids.txt"
            fi
            for file in compile_pids.txt compile_stop.flag; do
                if [[ -f $gen/$file ]]; then
                    cp -- "$gen/$file" "$run/$file"
                    rm -- "$gen/$file"
                fi
            done
            invalidate_cache
        } 8>>"$gen/compile_pids.txt.lock"
    else
        invalidate_cache
    fi
)
# Leave time for the timeout grace period, verification and reporting.
if [[ -n ${MIGRATION_DEADLINE_EPOCH:-} ]]; then
    [[ $MIGRATION_DEADLINE_EPOCH =~ ^[1-9][0-9]*$ &&
        ${VERIFY_RESERVE_SECONDS:-} =~ ^[1-9][0-9]*$ &&
        ${BUILD_ESTIMATE_SECONDS:-} =~ ^[1-9][0-9]*$ ]] || fail "invalid deadline, estimate or reserve"
    available=$((MIGRATION_DEADLINE_EPOCH - $(date +%s) - VERIFY_RESERVE_SECONDS - 10))
    if ((available < BUILD_SECONDS)); then BUILD_SECONDS=$available; fi
    printf 'available=%s estimate=%s reserve=%s\n' "$BUILD_SECONDS" "$BUILD_ESTIMATE_SECONDS" \
        "$VERIFY_RESERVE_SECONDS" > "$run/budget"
    ((BUILD_SECONDS >= BUILD_ESTIMATE_SECONDS)) || fail "insufficient time for rebuild and verification"
fi
# A timeout or an interrupted retry must not leave a reusable cache marker.
if [[ $1 == retry ]]; then
    kernel_manifest > "$run/previous-kernels.sha256"
    archive_compiler_state
    cp -- build/.migration-config "$run/previous-config"
    rm -- build/.migration-config
fi
start=$SECONDS
rc=0
MIGRATION_INNER_BUILD=1 timeout -k 10s "$BUILD_SECONDS" bash build.sh "${args[@]}" > "$run/build.log" 2>&1 || rc=$?
printf 'build_exit=%s elapsed_seconds=%s\n' "$rc" "$((SECONDS-start))" | tee "$run/status"
if [[ -d build && $rc -lt 124 ]]; then
    cp "$run/config" build/.migration-config
    cp "$run/inputs.json" build/.migration-inputs.json
fi
if ((rc != 0)); then
    tail -n 15 "$run/build.log" >&2
    exit "$rc"
fi
for marker in "$run/"*.done; do
    file=${marker##*/}
    dir="$binary/gen"
    if [[ $file == *_src_copy.done ]]; then dir="$binary/src/${file%_${SOC_BUILD}_src_copy.done}"; fi
    [[ -f "$dir/$file" ]] || fail "completion marker not regenerated: $file"
done
kernel_manifest > "$run/kernels.sha256"
if [[ -s $run/previous-kernels.sha256 && ! -s $run/kernels.sha256 ]]; then
    fail "missing target kernel objects after retry"
fi
if [[ -s $run/previous-kernels.sha256 ]] && cmp -s "$run/previous-kernels.sha256" "$run/kernels.sha256"; then
    printf 'WARNING: identical kernel objects; check expected changes before installation\n' >&2
fi
fresh=()
for pkg in build_out/*.run; do
    if [[ -f $pkg && -s $pkg && ! -L $pkg && $(stamp "$pkg") != "${before[$pkg]:-}" ]]; then
        fresh+=("$pkg")
    fi
done
((${#fresh[@]} == 1)) || fail "expected one updated package, found ${#fresh[@]}"
python3 "$checker" finish "$run" --package "${fresh[0]}"
sha256sum -- "${fresh[0]}" | tee "$run/package.sha256"
printf 'Next: verify package and installed files, then run python3 %q test %q adapter.py before performance.\n' \
    "$(dirname "$checker")/cycle.py" "$run"
} 9>"$state/lock"
