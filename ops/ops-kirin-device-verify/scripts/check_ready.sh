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
# Kirin 端侧设备验证就绪检查（步骤 0）
# 宿主机/CANN 双能力检查委托 ascendc-kirin-env-check；通用 hdc 命令与排障委托 tool-hdc。
# 用法:
#   bash check_ready.sh                # vendor 装入 + 本机 hdc 在线设备 + HAP 就绪
#   bash check_ready.sh --skip-device  # 仅 Stage A（跳过设备侧 hdc 在线校验）
#   bash check_ready.sh --hap <hap文件>
# 退出码: 0=READY（无 FAIL）  1=NOT READY（存在 FAIL）  2=参数错误

set -euo pipefail

PASS=0; FAIL=0; WARN=0
ok()   { echo "[PASS] $1"; PASS=$((PASS + 1)); }
bad()  { echo "[FAIL] $1"; FAIL=$((FAIL + 1)); }
warn() { echo "[WARN] $1"; WARN=$((WARN + 1)); }

HAP_FILE=""
SKIP_DEVICE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-device) SKIP_DEVICE=1 ;;
        --help)
            echo "用法: bash check_ready.sh [--skip-device] [--hap <hap文件>]"
            exit 0
            ;;
        -h|--hap)
            if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
                echo "[ERROR] $1 需跟文件路径" >&2
                exit 2
            fi
            HAP_FILE="$2"
            shift
            ;;
        -h=*|--hap=*)
            HAP_FILE="${1#*=}"
            ;;
        -*)
            echo "[ERROR] 未知参数: $1" >&2
            exit 2
            ;;
        *)
            HAP_FILE="$1"
            ;;
    esac
    shift
done

echo "=== 设备验证就绪检查 ==="
echo "（host/CANN 环境见 ascendc-kirin-env-check；通用 hdc 命令见 tool-hdc）"

# 1. 自定义 vendor 已激活（需先 source set_env.sh 与 vendor 的 bin/set_env.bash）
CUSTOM_OPP="${ASCEND_CUSTOM_OPP_PATH:-}"
if [ -n "${CUSTOM_OPP}" ]; then
    valid_vendors=""
    valid_count=0
    missing_entries=""
    IFS=':' read -r -a _opp_entries <<< "${CUSTOM_OPP}"
    for entry in "${_opp_entries[@]+"${_opp_entries[@]}"}"; do
        [ -n "${entry}" ] || continue
        if [ ! -d "${entry}" ]; then
            missing_entries="${missing_entries}${entry} "
        elif [ -d "${entry}/op_impl" ] || [ -d "${entry}/op_graph" ] || [ -d "${entry}/op_proto" ]; then
            valid_vendors="${valid_vendors}${entry} "
            valid_count=$((valid_count + 1))
        fi
    done
    if [ "${valid_count}" -gt 1 ]; then
        ok "已激活自定义 vendor（共 ${valid_count} 个，按冒号顺序靠前优先，防旧路径残留串包）: ${valid_vendors}"
    elif [ "${valid_count}" -eq 1 ]; then
        ok "已激活自定义 vendor: ${valid_vendors}（改码后须清理旧目录并全量重编重装）"
    else
        warn "ASCEND_CUSTOM_OPP_PATH 中未发现有效 vendor 目录（缺少 op_impl/op_graph/op_proto）；请按步骤 2 隔离安装并加载 bin/set_env.bash"
    fi
    if [ -n "${missing_entries}" ]; then
        warn "ASCEND_CUSTOM_OPP_PATH 包含不存在的目录: ${missing_entries}"
    fi
else
    warn "ASCEND_CUSTOM_OPP_PATH 未设置；请按步骤 2 隔离安装 vendor 包并加载 bin/set_env.bash"
fi

# 2. 本机 hdc 工具与在线设备自含校验（未传 --skip-device 时缺失/异常/无设备一律 FAIL）
if [ "${SKIP_DEVICE}" -eq 1 ]; then
    echo "=== 已跳过 hdc 连接检查（--skip-device，仅就绪 Stage A） ==="
else
    HDC_BIN=""
    PATH_HDC="$(command -v hdc 2>/dev/null || true)"
    HDC_FROM_ENV=""
    if [ -n "${HDC_PATH:-}" ]; then
        if [ -f "$HDC_PATH" ] && [ -x "$HDC_PATH" ]; then
            HDC_FROM_ENV="$HDC_PATH"
        elif [ -d "$HDC_PATH" ]; then
            HDC_FROM_ENV="${HDC_PATH%/}/hdc"
        fi
    fi
    for cand in \
        "$PATH_HDC" \
        "$HDC_FROM_ENV" \
        "$HOME/DevEco-Studio/sdk/default/openharmony/toolchains/hdc" \
        "/opt/command-line-tools/sdk/default/openharmony/toolchains/hdc" \
        "/usr/local/bin/hdc"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            HDC_BIN="$cand"
            break
        fi
    done

    if [ -z "$HDC_BIN" ]; then
        bad "未找到 hdc 可执行文件（Stage B 需设备链路，请按 tool-hdc 配置 hdc；仅执行 Stage A 请加 --skip-device）"
    else
        if ! raw_targets=$("$HDC_BIN" list targets 2>&1); then
            bad "hdc 服务异常（可执行 hdc kill -r，排查见 tool-hdc）：${raw_targets}"
        else
            targets=$(printf '%s\n' "$raw_targets" | tr -d '\r' | grep -vE '^[[:space:]]*$|\[Empty\]|^\[|^total' || true)
            if [ -z "$targets" ]; then
                bad "hdc 可用但未发现已连接设备（hdc list targets 为空；排查见 tool-hdc；仅执行 Stage A 请加 --skip-device）"
            else
                ok "hdc 在线设备: $(printf '%s' "$targets" | tr '\n' ' ')"
            fi
        fi
    fi
fi

# 3. HAP 文件
if [ -n "${HAP_FILE}" ] && [ -f "${HAP_FILE}" ]; then
    ok "HAP 文件: ${HAP_FILE}"
elif [ -n "${HAP_FILE}" ]; then
    bad "HAP 文件不存在: ${HAP_FILE}（获取方式见 references/hap-protocol.md）"
else
    warn "未传入 HAP 文件路径（步骤 5 前需准备）"
fi

echo "=== 汇总: PASS=${PASS} WARN=${WARN} FAIL=${FAIL} ==="
if [ "${FAIL}" -ne 0 ]; then
    echo "NOT READY (${FAIL} failure(s), ${WARN} warning(s))"
    exit 1
fi
if [ "${WARN}" -ne 0 ]; then
    echo "READY (${WARN} warning(s): 请按提示补齐对应项)"
else
    echo "READY"
fi
exit 0
