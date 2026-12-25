#!/bin/bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# op_perf_diff.sh - 算子改动前后性能回归对比（复用 cannbot ops-profiling）
#
# 本脚本不自带采集实现：所有测量都调用 cannbot 自带的 ops-profiling。
#   standard: collect_perf_application.py -> performance.csv（10 组 warmup→target 中位数，推荐）
#   quick   : msprof_profile_run.sh --quick -> performance.json
#
# 流程：
#   git worktree 检出基线 -> 构建/安装 -> 每轮交替采集 baseline/current -> 对比出报告
#
# 示例：
#   bash op_perf_diff.sh --op-dir csrc/ops/gelu/test --baseline-ref HEAD \
#       --output ./perf_diff_out/gelu --device 0 \
#       --build-cmd 'bash build.sh --pkg --soc=$SOC --ops=gelu -j16' \
#       --install-cmd './build_out/cann-ops-nn-*linux*.run --quiet' \
#       --collect-cmd 'python3 $OPS_PROFILING_DIR/scripts/collect_perf_application.py ... --out-dir {out}'
# ----------------------------------------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OP_DIR=""
BASELINE_REF="HEAD"
REPO=""
MODE="auto"
COLLECT_CMD=""
CASES_CSV=""
BUILD_CMD=""
INSTALL_CMD=""
SKIP_BUILD=0
SOC=""
DEVICE=""
WARM_UP=3
ROUNDS=""
OUTPUT=""
THRESHOLD=5
KEEP_WORKTREE=0
WORKTREE_CREATED=0
WORKTREE=""
PERF_SKILL_DIR=""
FAIL_ON_REGRESSION=0

# aclnn fallback（源码工程无 model.py / *_perf_cases.jsonl 时）
ACLNN_CASES=""
ACLNN_BENCH_SRC=""
ACLNN_HEADER=""
ACLNN_FUNC=""
ACLNN_INCLUDE=""
ACLNN_LIB=""
ACLNN_LIBS=""
ACLNN_REPEATS=3
OP_TYPE=""
CANN_SET_ENV=""
VENDOR_ENV=""
BENCH_SRC=""
BENCH_BIN=""

usage() {
    cat <<'EOF'
Usage: bash op_perf_diff.sh --op-dir=<dir> --baseline-ref=<ref> [OPTIONS]

采集模式（复用 cannbot ops-profiling）:
  --mode=auto|standard|quick|aclnn   默认 auto：有 --collect-cmd 用 standard，否则 quick
  --collect-cmd=<cmd>          standard 模式命令模板（collect_perf_application.py），
                               在 $TREE 下执行，必须含 {out}，产物含 performance.csv
  --cases-csv=<path>           用例定义 CSV，用于给结果补 shape/dtype

aclnn fallback（源码工程 / 无 model.py 时，直接跑 aclnn 微基准 + msprof）:
  --aclnn-cases=<json>         cases.json（含 op.header/op.func/op_type 与 cases[]）
  --aclnn-bench=<cpp>          直接用已有基准源码（跳过生成）
  --aclnn-header=<h>           覆盖 cases.json 的 op.header（如 aclnnop/aclnn_sigmoid.h）
  --aclnn-func=<fn>            覆盖 cases.json 的 op.func（如 aclnnSigmoid）
  --aclnn-include=<dir>        aclnn 头文件目录（缺省按 vendor/CANN 自动探测）
  --aclnn-lib=<dir>            libcust_opapi/libopapi 所在目录（缺省自动探测）
  --aclnn-libs=<" -lxxx ...">  链接库覆盖（缺省 -lcust_opapi ... 或 -lopapi_nn ...）
  --aclnn-repeats=<n>          每个 case 的计时重复轮数，默认 3
  --op-type=<str>              op_summary 的 OP Type 过滤（如 Sigmoid；缺省取 cases.json）
  --cann-set-env=<path>        CANN set_env.sh（缺省用 preflight 自动探测）
  --vendor-env=<path>          安装后 vendor 的 set_env.bash（设置 ASCEND_CUSTOM_OPP_PATH/LD_LIBRARY_PATH）

算子与构建:
  --op-dir=<dir>       算子工程目录（相对仓库根或绝对路径）
  --baseline-ref=<ref> 基线版本，默认 HEAD
  --repo=<dir>         仓库根，默认 git rev-parse --show-toplevel
  --soc=<soc>          传给构建命令的 SOC
  --build-cmd=<cmd>    构建命令，在 $TREE 下执行
  --install-cmd=<cmd>  安装命令，在 $TREE 下执行；每轮采集前执行
  --skip-build         跳过构建（产物已就绪）

采集:
  --device=<n>         NPU 设备号
  --warm-up=<n>        预热次数（quick 模式），默认 3
  --rounds=<n>         交替轮数；standard 默认 1，quick 默认 3

结果:
  --output=<dir>       输出目录
  --threshold=<pct>    回归/提升阈值，默认 5
  --keep-worktree      保留基线工作树
  --worktree=<dir>     自定义基线工作树路径
  --perf-collect-dir=<dir>  显式指定 ops-profiling 目录
  --fail-on-regression 检测到回归时退出码 2

  -h, --help           Show this help.
EOF
}

log()  { printf '[INFO] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }
die()  { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    if [[ "$1" == --*=* ]]; then
        set -- "${1%%=*}" "${1#*=}" "${@:2}"
    fi
    case "$1" in
        --op-dir)            OP_DIR="$2"; shift 2 ;;
        --baseline-ref)      BASELINE_REF="$2"; shift 2 ;;
        --repo)              REPO="$2"; shift 2 ;;
        --mode)              MODE="$2"; shift 2 ;;
        --collect-cmd)       COLLECT_CMD="$2"; shift 2 ;;
        --cases-csv)         CASES_CSV="$2"; shift 2 ;;
        --build-cmd)         BUILD_CMD="$2"; shift 2 ;;
        --install-cmd)       INSTALL_CMD="$2"; shift 2 ;;
        --skip-build)        SKIP_BUILD=1; shift ;;
        --soc)               SOC="$2"; shift 2 ;;
        --device)            DEVICE="$2"; shift 2 ;;
        --warm-up)           WARM_UP="$2"; shift 2 ;;
        --rounds)            ROUNDS="$2"; shift 2 ;;
        --output)            OUTPUT="$2"; shift 2 ;;
        --threshold)         THRESHOLD="$2"; shift 2 ;;
        --keep-worktree)     KEEP_WORKTREE=1; shift ;;
        --worktree)          WORKTREE="$2"; shift 2 ;;
        --perf-collect-dir)  PERF_SKILL_DIR="$2"; shift 2 ;;
        --fail-on-regression) FAIL_ON_REGRESSION=1; shift ;;
        --aclnn-cases)       ACLNN_CASES="$2"; shift 2 ;;
        --aclnn-bench)       ACLNN_BENCH_SRC="$2"; shift 2 ;;
        --aclnn-header)      ACLNN_HEADER="$2"; shift 2 ;;
        --aclnn-func)        ACLNN_FUNC="$2"; shift 2 ;;
        --aclnn-include)     ACLNN_INCLUDE="$2"; shift 2 ;;
        --aclnn-lib)         ACLNN_LIB="$2"; shift 2 ;;
        --aclnn-libs)        ACLNN_LIBS="$2"; shift 2 ;;
        --aclnn-repeats)     ACLNN_REPEATS="$2"; shift 2 ;;
        --op-type)           OP_TYPE="$2"; shift 2 ;;
        --cann-set-env)      CANN_SET_ENV="$2"; shift 2 ;;
        --vendor-env)        VENDOR_ENV="$2"; shift 2 ;;
        -h|--help)           usage; exit 0 ;;
        *) die "未知参数: $1（--help 查看用法）" ;;
    esac
done

command -v python3 >/dev/null || die "缺少 python3"
[[ -n "$OP_DIR" ]] || die "必须指定 --op-dir"

# ---------- 定位 ops-profiling（cannbot 自带，不重复实现采集） ----------
detect_ops_profiling() {
    local c
    for c in "$PERF_SKILL_DIR" \
             "${OPS_PROFILING_DIR:-}" \
             "${TOOL_PERF_COLLECT_DIR:-}" \
             "${CANNBOT_REPO_PATH:-}/ops/ops-profiling" \
             "$HOME/.cannbot/repo/ops/ops-profiling" \
             "$PWD/.opencode/skills/ops-profiling" \
             "$PWD/.agents/skills/ops-profiling" \
             "$PWD/.claude/skills/ops-profiling" \
             "$HOME/.config/opencode/skills/ops-profiling" \
             "$HOME/.config/opencode/skills/tool-perf-collect" \
             "$HOME/.opencode/skills/tool-perf-collect"; do
        [[ -n "$c" ]] || continue
        if [[ -f "$c/scripts/msprof_profile_run.sh" ]]; then
            printf '%s' "$c"
            return 0
        fi
    done
    return 1
}

PERF_SKILL_DIR="$(detect_ops_profiling)" || die \
    "未找到 ops-profiling。请安装 cannbot 性能 bundle（install-helper install ops-perf-optimize-skills），
或设置 OPS_PROFILING_DIR / CANNBOT_REPO_PATH。"
PERF_RUNNER="$PERF_SKILL_DIR/scripts/msprof_profile_run.sh"
log "ops-profiling: $PERF_SKILL_DIR"

if [[ "$MODE" == "auto" ]]; then
    if [[ -n "$COLLECT_CMD" ]]; then MODE="standard"
    elif [[ -n "$ACLNN_CASES" || -n "$ACLNN_BENCH_SRC" ]]; then MODE="aclnn"
    else MODE="quick"; fi
fi
case "$MODE" in
    standard)
        [[ -f "$PERF_SKILL_DIR/scripts/collect_perf_application.py" ]] || \
            die "ops-profiling 缺少 collect_perf_application.py，无法使用 standard 模式"
        [[ -n "$COLLECT_CMD" ]] || die "standard 模式需要 --collect-cmd"
        [[ -n "$ROUNDS" ]] || ROUNDS=1
        ;;
    quick)
        [[ -n "$ROUNDS" ]] || ROUNDS=3
        ;;
    aclnn)
        [[ -n "$ACLNN_CASES" || -n "$ACLNN_BENCH_SRC" ]] || \
            die "aclnn 模式需要 --aclnn-cases=<json> 或 --aclnn-bench=<cpp>"
        [[ -n "$ROUNDS" ]] || ROUNDS=3
        ;;
    *)
        die "未知 --mode: $MODE（auto|standard|quick|aclnn）"
        ;;
esac

TS="$(date +%Y%m%d_%H%M%S)"
OP_NAME="$(basename "${OP_DIR%/}")"
[[ -n "$OUTPUT" ]] || OUTPUT="$PWD/perf_diff_out/${OP_NAME}_${TS}"
mkdir -p "$OUTPUT/rounds"
OUTPUT="$(cd "$OUTPUT" && pwd)"
ROUNDS_DIR="$OUTPUT/rounds"

if [[ -z "$REPO" ]]; then
    REPO="$(git rev-parse --show-toplevel 2>/dev/null)" || die "当前目录不是 git 仓库，请用 --repo 指定"
fi
REPO="$(cd "$REPO" && pwd)"
[[ "$OP_DIR" != /* ]] && OP_DIR="$REPO/$OP_DIR"
OP_DIR="$(cd "$OP_DIR" && pwd)" || die "算子目录不存在: $OP_DIR"
OP_REL="$(realpath --relative-to="$REPO" "$OP_DIR")"
[[ "$OP_REL" != ../* ]] || die "算子目录不在仓库内: $OP_DIR"

if [[ -z "$WORKTREE" ]]; then
    WORKTREE="/tmp/op_perf_diff_${OP_NAME}_$$"
fi

log "模式: $MODE"
log "仓库: $REPO"
log "算子目录: $OP_REL"
log "基线版本: $BASELINE_REF"
log "输出目录: $OUTPUT"
log "轮数: $ROUNDS  阈值: ±${THRESHOLD}%  设备: ${DEVICE:-auto}"

cleanup() {
    if [[ $WORKTREE_CREATED -eq 1 && -d "$WORKTREE" ]]; then
        if [[ $KEEP_WORKTREE -eq 1 ]]; then
            log "保留基线工作树: $WORKTREE"
        else
            log "清理基线工作树: $WORKTREE"
            if ! git -C "$REPO" worktree remove --force "$WORKTREE" 2>/dev/null; then
                warn "无法移除基线工作树，请手工清理: $WORKTREE"
            fi
            git -C "$REPO" worktree prune 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT

# ---------- 基线工作树 ----------
[[ -e "$WORKTREE" ]] && die "工作树路径已存在: $WORKTREE（换 --worktree 或先删除）"
log "创建工作树 $WORKTREE @ $BASELINE_REF"
git -C "$REPO" worktree add --detach "$WORKTREE" "$BASELINE_REF" >/dev/null
WORKTREE_CREATED=1
[[ -d "$WORKTREE/$OP_REL" ]] || die "基线版本中不存在算子目录 $OP_REL（新增算子？请换 --baseline-ref）"

# ---------- 构建 ----------
run_hook() {
    local tree="$1" cmd="$2" name="$3"
    [[ -n "$cmd" ]] || return 0
    log "执行${name}（$tree）"
    (
        cd "$tree"
        TREE="$tree" REPO="$REPO" OP_DIR="$OP_DIR" \
        OP_DIR_IN_TREE="$tree/$OP_REL" SOC="$SOC" \
        bash -c "$cmd"
    )
}

if [[ $SKIP_BUILD -eq 1 ]]; then
    warn "已跳过构建，请确认基线与当前产物均已就绪"
else
    [[ -n "$BUILD_CMD" ]] || die "未提供 --build-cmd；如无需构建请显式加 --skip-build"
    run_hook "$WORKTREE" "$BUILD_CMD" "基线构建"
    run_hook "$REPO" "$BUILD_CMD" "当前构建"
fi
[[ -z "$INSTALL_CMD" ]] && warn "未提供 --install-cmd，默认采集时已安装的是待测版本"

# ---------- aclnn fallback（无 model.py / *_perf_cases.jsonl 时） ----------
resolve_path() {  # 相对路径依次尝试 PWD / REPO
    local p="$1"
    [[ -z "$p" ]] && { printf ''; return; }
    if [[ "$p" != /* ]]; then
        if [[ -f "$PWD/$p" ]]; then p="$PWD/$p"
        elif [[ -f "$REPO/$p" ]]; then p="$REPO/$p"; fi
    fi
    printf '%s' "$p"
}

detect_cann_setenv() {
    [[ -n "$CANN_SET_ENV" ]] && return 0
    local json p
    json="$(bash "$SCRIPT_DIR/preflight.sh" --json 2>/dev/null || true)"
    p="$(printf '%s' "$json" | python3 -c 'import sys,json
try:
    d=json.load(sys.stdin); print(d.get("cann",{}).get("set_env","") or "")
except Exception:
    pass' 2>/dev/null || true)"
    CANN_SET_ENV="$p"
}

load_aclnn_env() {
    if [[ -n "$CANN_SET_ENV" && -f "$CANN_SET_ENV" ]]; then
        source "$CANN_SET_ENV" >/dev/null 2>&1 || true
    fi
    if [[ -n "$VENDOR_ENV" && -f "$VENDOR_ENV" ]]; then
        source "$VENDOR_ENV" >/dev/null 2>&1 || true
    fi
}

prepare_aclnn_bench() {
    local bench_dir="$OUTPUT/bench"
    mkdir -p "$bench_dir"
    ACLNN_CASES="$(resolve_path "$ACLNN_CASES")"
    if [[ -z "$OP_TYPE" && -n "$ACLNN_CASES" ]]; then
        OP_TYPE="$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1])).get("op",{}).get("op_type",""))
except Exception:
    pass' "$ACLNN_CASES" 2>/dev/null || true)"
    fi

    if [[ -n "$ACLNN_BENCH_SRC" ]]; then
        ACLNN_BENCH_SRC="$(resolve_path "$ACLNN_BENCH_SRC")"
        [[ -f "$ACLNN_BENCH_SRC" ]] || die "aclnn 基准源不存在: $ACLNN_BENCH_SRC"
        BENCH_SRC="$ACLNN_BENCH_SRC"
    else
        [[ -n "$ACLNN_CASES" && -f "$ACLNN_CASES" ]] || die "aclnn cases 不存在: ${ACLNN_CASES:-<empty>}"
        BENCH_SRC="$bench_dir/aclnn_bench.cpp"
        log "生成 aclnn 基准: $BENCH_SRC"
        python3 "$SCRIPT_DIR/gen_aclnn_bench.py" \
            --cases-json "$ACLNN_CASES" --output "$BENCH_SRC" \
            ${ACLNN_HEADER:+--header "$ACLNN_HEADER"} \
            ${ACLNN_FUNC:+--func "$ACLNN_FUNC"} || die "生成 aclnn 基准失败"
    fi
    BENCH_BIN="$bench_dir/aclnn_bench"

    log "编译 aclnn 基准（设备 ${DEVICE:-0}）"
    (
        set +e +u
        load_aclnn_env
        H="${ASCEND_HOME_PATH:-}"
        [[ -n "$H" ]] || { echo "[ERROR] ASCEND_HOME_PATH 为空；请 --cann-set-env 或先 source CANN set_env.sh" >&2; exit 1; }
        inc="$ACLNN_INCLUDE"; lib="$ACLNN_LIB"; libs="$ACLNN_LIBS"
        vend="${ASCEND_CUSTOM_OPP_PATH:-}"; vend="${vend%%:*}"
        if [[ -n "$vend" && -f "$vend/op_api/lib/libcust_opapi.so" ]]; then
            inc="${inc:-$vend/op_api/include}"
            lib="${lib:-$vend/op_api/lib}"
            libs="${libs:--lcust_opapi -lopapi_math -lascendcl -lnnopbase}"
        else
            inc="${inc:-$H/include/aclnnop}"
            lib="${lib:-$H/lib64}"
            libs="${libs:--lopapi_nn -lopapi_math -lascendcl -lnnopbase}"
        fi
        g++ -O2 -std=c++17 "$BENCH_SRC" \
            -I"$inc" -I"$H/include" -I"$H/include/aclnnop" \
            -L"$lib" -L"$H/lib64" $libs \
            -Wl,-rpath,"$lib:$H/lib64" -o "$BENCH_BIN"
    ) || die "aclnn 基准编译失败"
    log "aclnn 基准就绪: $BENCH_BIN"
}

collect_aclnn() {
    local tree="$1" label="$2" round="$3"
    local out="$OUTPUT/collect/${label}_r${round}"
    if [[ -e "$out" ]]; then
        die "采集目录已存在: $out（请使用新的 --output）"
    fi
    mkdir -p "$out"
    log "采集 $label（第 $round 轮，aclnn+msprof）"
    (
        set +e +u
        load_aclnn_env
        H="${ASCEND_HOME_PATH:-}"
        [[ -n "$H" ]] || { echo "[ERROR] ASCEND_HOME_PATH 为空" >&2; exit 1; }
        msp="$H/bin/msprof"; [[ -x "$msp" ]] || msp="$(command -v msprof)"
        if ! "$msp" --output="$out" --ai-core=on --task-time=on --aic-mode=task-based \
                "$BENCH_BIN" "${DEVICE:-0}" "$ACLNN_REPEATS" > "$out/bench_stdout.log" 2>&1; then
            echo "[ERROR] msprof 执行失败，日志:" >&2
            tail -n 20 "$out/bench_stdout.log" >&2 || true
            exit 1
        fi
    ) || die "$label aclnn 采集失败（第 $round 轮）"
    python3 "$SCRIPT_DIR/op_summary_to_unified.py" --input "$out" \
        --output "$ROUNDS_DIR/${label}_r${round}.json" --label "$label" \
        ${OP_TYPE:+--op-type "$OP_TYPE"} || die "$label 结果转换失败"
}

if [[ "$MODE" == "aclnn" ]]; then
    # vendor-env 可能尚未生成（首次安装前），只做相对路径补全，不要求已存在
    if [[ -n "$VENDOR_ENV" && "$VENDOR_ENV" != /* ]]; then VENDOR_ENV="$PWD/$VENDOR_ENV"; fi
    detect_cann_setenv
    [[ -n "$CANN_SET_ENV" ]] && log "CANN set_env: $CANN_SET_ENV"
    [[ -n "$VENDOR_ENV" ]] && log "vendor set_env: $VENDOR_ENV"
    # 先安装一次当前版本，供基准编译链接 libcust_opapi
    [[ -n "$INSTALL_CMD" ]] && run_hook "$REPO" "$INSTALL_CMD" "当前安装（供基准编译）"
    prepare_aclnn_bench
fi

# ---------- 采集（全部交给 ops-profiling） ----------
collect_standard() {
    local tree="$1" label="$2" round="$3"
    local out="$OUTPUT/collect/${label}_r${round}"
    local cases="$CASES_CSV"
    [[ -n "$cases" && "$cases" != /* ]] && cases="$tree/$cases"
    mkdir -p "$out"
    log "采集 $label（第 $round 轮，ops-profiling standard）"
    (
        cd "$tree"
        TREE="$tree" REPO="$REPO" OP_DIR="$OP_DIR" \
        OP_DIR_IN_TREE="$tree/$OP_REL" SOC="$SOC" OUT="$out" \
        bash -c "${COLLECT_CMD//\{out\}/$out}"
    ) || die "$label standard 采集失败（第 $round 轮）"

    local csv
    csv="$(find "$out" -type f -name performance.csv | sort | head -1)"
    [[ -n "$csv" ]] || die "$label 未产出 performance.csv: $out"
    python3 "$SCRIPT_DIR/extract_ops_profiling.py" \
        --input "$csv" \
        --output "$ROUNDS_DIR/${label}_r${round}.json" \
        --label "$label" \
        ${cases:+--cases-csv "$cases"} || die "$label 结果转换失败"
}

collect_quick() {
    local tree="$1" label="$2" round="$3"
    local op_in_tree="$tree/$OP_REL"
    local perf_json="$op_in_tree/performance.json"
    local backup=""
    if [[ -f "$perf_json" ]]; then
        backup="$OUTPUT/preexisting_${label}_r${round}.json"
        cp "$perf_json" "$backup"
    fi
    log "采集 $label（第 $round 轮，ops-profiling quick）"
    local cmd=(bash "$PERF_RUNNER" --quick --output-dir="$op_in_tree" --warm-up="$WARM_UP")
    [[ -n "$DEVICE" ]] && cmd+=(--device="$DEVICE")
    "${cmd[@]}" || die "$label quick 采集失败（第 $round 轮）"
    [[ -f "$perf_json" ]] || die "$label 采集后未生成 performance.json: $perf_json"
    cp "$perf_json" "$ROUNDS_DIR/${label}_r${round}.json"
    if [[ -n "$backup" ]]; then
        cp "$backup" "$perf_json"
    else
        rm -f "$perf_json" "$op_in_tree/performance.log" "$op_in_tree/perf_report.md"
    fi
}

for ((r = 1; r <= ROUNDS; r++)); do
    log "===== 第 $r/$ROUNDS 轮 ====="
    run_hook "$WORKTREE" "$INSTALL_CMD" "基线安装"
    case "$MODE" in
        standard) collect_standard "$WORKTREE" baseline "$r" ;;
        quick)    collect_quick "$WORKTREE" baseline "$r" ;;
        aclnn)    collect_aclnn "$WORKTREE" baseline "$r" ;;
    esac

    run_hook "$REPO" "$INSTALL_CMD" "当前安装"
    case "$MODE" in
        standard) collect_standard "$REPO" current "$r" ;;
        quick)    collect_quick "$REPO" current "$r" ;;
        aclnn)    collect_aclnn "$REPO" current "$r" ;;
    esac
done

# ---------- 对比 ----------
BASE_FILES=("$ROUNDS_DIR"/baseline_r*.json)
CUR_FILES=("$ROUNDS_DIR"/current_r*.json)
[[ -f "${BASE_FILES[0]}" ]] || die "没有任何基线结果"
[[ -f "${CUR_FILES[0]}" ]] || die "没有任何当前结果"

compare_args=()
for f in "${BASE_FILES[@]}"; do compare_args+=(--baseline "$f"); done
for f in "${CUR_FILES[@]}"; do compare_args+=(--current "$f"); done

log "生成对比报告"
python3 "$SCRIPT_DIR/perf_diff_compare.py" \
    "${compare_args[@]}" \
    --threshold "$THRESHOLD" \
    --output-dir "$OUTPUT" \
    --baseline-label "$BASELINE_REF" \
    --current-label "working-tree" || die "对比失败"

if [[ $FAIL_ON_REGRESSION -eq 1 ]] && grep -q '"n_regressions": [1-9]' "$OUTPUT/perf_diff.json"; then
    warn "检测到性能回归，退出码 2"
    exit 2
fi

log "完成，报告: $OUTPUT/perf_diff_report.md"
