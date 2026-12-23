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
# 定位 hdc 可执行文件并自检版本与设备连接
# 用法：
#   bash find_hdc.sh              # 定位 hdc + 版本 + 检查在线设备（无设备/服务异常退出 1）
#   bash find_hdc.sh -v           # 额外执行 hdc list targets -v 查看设备详情
#   bash find_hdc.sh --tool-only  # 仅检查 hdc 工具是否可用，不检查在线设备
# 退出码：0=就绪  1=hdc 缺失/服务异常/无在线设备  2=参数错误

set -euo pipefail

VERBOSE=false
TOOL_ONLY=false
while [ $# -gt 0 ]; do
    case "$1" in
        -v|--verbose) VERBOSE=true ;;
        --tool-only)  TOOL_ONLY=true ;;
        -h|--help)
            echo "用法: bash find_hdc.sh [-v] [--tool-only]"
            exit 0
            ;;
        *)
            echo "✗ 未知参数: $1（支持 -v, --tool-only）" >&2
            exit 2
            ;;
    esac
    shift
done

print_ok()   { echo "✓ $*"; }
print_warn() { echo "⚠ $*"; }
print_err()  { echo "✗ $*" >&2; }

# 1. 候选路径：PATH 优先，其次 HDC_PATH（兼容目录或可执行文件全路径），再查常见 SDK toolchains 路径
PATH_HDC="$(command -v hdc 2>/dev/null || true)"
HDC_FROM_ENV=""
if [ -n "${HDC_PATH:-}" ]; then
    if [ -f "$HDC_PATH" ] && [ -x "$HDC_PATH" ]; then
        HDC_FROM_ENV="$HDC_PATH"
    elif [ -d "$HDC_PATH" ]; then
        HDC_FROM_ENV="${HDC_PATH%/}/hdc"
    fi
fi
CANDIDATES=(
    "$PATH_HDC"
    "$HDC_FROM_ENV"
    "$HOME/DevEco-Studio/sdk/default/openharmony/toolchains/hdc"
    "/opt/command-line-tools/sdk/default/openharmony/toolchains/hdc"
    "/usr/local/bin/hdc"
)

HDC=""
for c in "${CANDIDATES[@]}"; do
    if [ -n "$c" ] && [ -x "$c" ]; then
        HDC="$c"
        break
    fi
done

if [ -z "$HDC" ]; then
    print_err "未找到 hdc 可执行文件"
    echo "  获取方式（二选一，见官方文档）："
    echo "    1. DevEco Studio 内嵌 SDK：{DevEco Studio}/sdk/default/openharmony/toolchains/"
    echo "    2. Command Line Tools：{CLT}/sdk/default/openharmony/toolchains/"
    echo "  独立运行需 hdc + libusb_shared 同目录，并将该目录加入 PATH"
    exit 1
fi
print_ok "hdc: $HDC"

# 2. 版本检查
ver=$("$HDC" version 2>/dev/null | head -1 || true)
if [ -n "$ver" ]; then
    print_ok "版本: $ver"
else
    print_warn "无法获取版本（检查依赖 libusb_shared）"
fi

if [ "$TOOL_ONLY" = true ]; then
    exit 0
fi

# 3. 服务与在线设备检查（严格退出码）
if ! raw_targets=$("$HDC" list targets 2>&1); then
    print_err "hdc 服务异常，可尝试: hdc kill -r"
    [ -n "$raw_targets" ] && echo "  回显: $raw_targets" >&2
    exit 1
fi

targets=$(printf '%s\n' "$raw_targets" | tr -d '\r' | grep -vE '^[[:space:]]*$|\[Empty\]|^\[|^total' || true)
if [ -z "$targets" ]; then
    print_err "服务正常，但未发现已连接设备（排查：USB 调试开关 / 数据线 / 授权弹窗 / hdc list targets -v）"
    exit 1
fi

print_ok "已连接设备:"
while IFS= read -r line; do
    [ -n "$line" ] && echo "    $line"
done <<< "$targets"

if [ "$VERBOSE" = true ]; then
    echo "--- hdc list targets -v ---"
    "$HDC" list targets -v 2>/dev/null || true
fi
exit 0
