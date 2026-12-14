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
# 定位 atc 可执行文件并自检环境（版本 + opp/built-in 三子目录完整性）
# 用法：bash find_atc.sh [-v]
#   -v  额外打印 atc --help 头部与 opp/built-in 顶层内容
# 退出码：0=atc 与 opp 完整就绪  1=atc 不可用或 opp 缺失关键子目录  2=参数错误

set -euo pipefail

VERBOSE=false
while [ $# -gt 0 ]; do
    case "$1" in
        -v|--verbose) VERBOSE=true ;;
        -h|--help)
            echo "用法: bash find_atc.sh [-v]"
            exit 0
            ;;
        *)
            echo "✗ 未知参数: $1（仅支持 -v）" >&2
            exit 2
            ;;
    esac
    shift
done

print_ok()   { echo "✓ $*"; }
print_warn() { echo "⚠ $*"; }
print_err()  { echo "✗ $*" >&2; }

# 校验确为 CANN 的 atc 且能在当前环境启动
validate_atc() {
    local atc="$1" out
    [ -n "$atc" ] && [ -x "$atc" ] || return 1
    out=$("$atc" --help 2>&1 || true)
    printf '%s\n' "$out" | grep -q "soc_version"
}

# 从 atc 真实路径推导 CANN 根目录（兼容 <root>/<arch>-linux/bin/atc 与 <root>/bin/atc）
resolve_cann_home() {
    local atc="$1" real bin_dir parent grand
    real="$(readlink -f "$atc" 2>/dev/null || printf '%s' "$atc")"
    bin_dir="$(dirname "$real")"
    parent="$(dirname "$bin_dir")"
    if [ -d "$parent/opp" ] || [ -f "$parent/compiler/version.info" ]; then
        printf '%s' "$parent"
        return
    fi
    grand="$(dirname "$parent")"
    if [ -d "$grand/opp" ] || [ -f "$grand/compiler/version.info" ]; then
        printf '%s' "$grand"
        return
    fi
    printf '%s' "$parent"
}

# 1. 候选顺序：PATH 优先，其次环境变量与常见安装目录
ATC_BIN=""
CANN_HOME=""

if command -v atc >/dev/null 2>&1; then
    PATH_ATC="$(command -v atc)"
    if validate_atc "$PATH_ATC"; then
        ATC_BIN="$PATH_ATC"
        CANN_HOME="$(resolve_cann_home "$PATH_ATC")"
        if [ ! -f "$CANN_HOME/compiler/version.info" ] && [ ! -d "$CANN_HOME/opp" ]; then
            for var in ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME; do
                val="${!var:-}"
                if [ -n "$val" ] && { [ -f "$val/compiler/version.info" ] || [ -d "$val/opp" ]; }; then
                    print_warn "无法从 PATH atc 推导 CANN 根目录，改用 $var=$val"
                    CANN_HOME="$val"
                    break
                fi
            done
        fi
        print_ok "atc: $ATC_BIN"
        for var in ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME; do
            val="${!var:-}"
            [ -n "$val" ] || continue
            val_real="$(readlink -f "$val" 2>/dev/null || printf '%s' "$val")"
            home_real="$(readlink -f "$CANN_HOME" 2>/dev/null || printf '%s' "$CANN_HOME")"
            if [ "$val_real" != "$home_real" ]; then
                print_warn "$var=$val 与 PATH 中 atc 所在目录 $CANN_HOME 不一致；后续检查以 PATH 的 atc 为准"
            fi
        done
    else
        print_err "PATH 中的 atc（$PATH_ATC）无法正常运行或不是 CANN ATC，请检查 PATH 或先 source <CANN安装根>/set_env.sh"
        exit 1
    fi
else
    for c in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" \
             "$HOME/Ascend/ascend-toolkit/latest" \
             "/usr/local/Ascend/ascend-toolkit/latest" \
             "$HOME/Ascend/cann" "/usr/local/Ascend/cann"; do
        [ -n "$c" ] || continue
        for cand in "$c/bin/atc" "$c/$(uname -m)-linux/bin/atc"; do
            if [ -x "$cand" ]; then
                if validate_atc "$cand"; then
                    ATC_BIN="$cand"
                    CANN_HOME="$c"
                    print_ok "atc: $ATC_BIN"
                    break 2
                else
                    print_warn "候选 atc 无法运行：$cand（可能未 source set_env.sh）"
                fi
            fi
        done
    done
    if [ -z "$ATC_BIN" ]; then
        print_err "未找到可用的 atc，请先执行: source <CANN安装根>/set_env.sh（勿手动 export 单个变量替代）"
        exit 1
    fi
fi

# 2. CANN 版本
VINFO=""
for cand in "$CANN_HOME/compiler/version.info" "$CANN_HOME/$(uname -m)-linux/compiler/version.info"; do
    if [ -f "$cand" ]; then
        VINFO="$cand"
        break
    fi
done
if [ -n "$VINFO" ]; then
    ver=$(grep -m1 '^Version=' "$VINFO" | cut -d'=' -f2 || true)
    print_ok "CANN 版本: ${ver:-未知}"
else
    print_warn "未找到 compiler/version.info（版本未知）"
fi

# 3. OPP 完整性检查（与 E20002 判据一致：op_graph/op_proto、op_impl、framework 三子目录）
# 候选顺序与前面「以当前命中的 atc 为准」保持一致：先同源 $CANN_HOME，再校验 ASCEND_OPP_PATH
OPP_DIR=""
for cand in "$CANN_HOME/opp" "$CANN_HOME/$(uname -m)-linux/opp"; do
    if [ -n "$cand" ] && [ -d "$cand" ]; then
        OPP_DIR="$cand"
        break
    fi
done

HOME_REAL="$(readlink -f "$CANN_HOME" 2>/dev/null || printf '%s' "$CANN_HOME")"
ENV_OPP_REAL=""
if [ -n "${ASCEND_OPP_PATH:-}" ]; then
    ENV_OPP_REAL="$(readlink -f "$ASCEND_OPP_PATH" 2>/dev/null || printf '%s' "$ASCEND_OPP_PATH")"
fi

if [ -n "$OPP_DIR" ]; then
    if [ -n "${ASCEND_OPP_PATH:-}" ]; then
        OPP_REAL="$(readlink -f "$OPP_DIR" 2>/dev/null || printf '%s' "$OPP_DIR")"
        if [ "$ENV_OPP_REAL" != "$OPP_REAL" ]; then
            print_warn "ASCEND_OPP_PATH=$ASCEND_OPP_PATH 与 atc 同源 OPP（$OPP_DIR）不一致；后续检查以 atc 同源 OPP 为准，建议重新 source $CANN_HOME/set_env.sh"
        fi
    fi
elif [ -n "${ASCEND_OPP_PATH:-}" ] && [ -d "$ASCEND_OPP_PATH" ]; then
    case "$ENV_OPP_REAL" in
        "${HOME_REAL%/}"/*)
            OPP_DIR="$ASCEND_OPP_PATH"
            ;;
        *)
            print_err "atc 所在 $CANN_HOME 未找到同源 opp，但 ASCEND_OPP_PATH=$ASCEND_OPP_PATH 指向另一套安装目录（混合环境）；请执行 source $CANN_HOME/set_env.sh"
            exit 1
            ;;
    esac
fi

if [ -z "$OPP_DIR" ]; then
    print_err "未找到 opp 目录（atc FE 初始化将报 E20002），请确认 OPP 组件安装完整并已 source set_env.sh"
    exit 1
fi

OPP_BASE="$OPP_DIR"
[ -d "$OPP_DIR/built-in" ] && OPP_BASE="$OPP_DIR/built-in"

MISSING=""
if ! { [ -d "$OPP_BASE/op_graph" ] || [ -d "$OPP_BASE/op_proto" ] \
    || [ -d "$OPP_DIR/op_graph" ] || [ -d "$OPP_DIR/op_proto" ]; }; then
    MISSING="$MISSING op_graph/op_proto"
fi
for d in op_impl framework; do
    if ! { [ -d "$OPP_BASE/$d" ] || [ -d "$OPP_DIR/$d" ]; }; then
        MISSING="$MISSING $d"
    fi
done

if [ -n "$MISSING" ]; then
    print_err "OPP 不完整（$OPP_BASE 缺失:$MISSING）→ atc FE 初始化将报 E20002"
    exit 1
fi

print_ok "OPP 完整: $OPP_BASE（op_graph/op_proto、op_impl、framework 齐备）"
if [ "$VERBOSE" = true ]; then
    echo "--- $OPP_BASE 顶层 ---"
    ls "$OPP_BASE" 2>/dev/null || true
    echo "--- atc --help（头部） ---"
    "$ATC_BIN" --help 2>&1 | head -8 || true
fi
exit 0
