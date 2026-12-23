#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# AICPU 算子执行日志规范化搜索脚本
# 用法: ./grep_err.sh <日志目录>
# 组件标识: [AICPU]=算子内核(根因), [CCECPU]=调度框架, [RUNTIME]=Runtime层
LOG_DIR=${1:-"."}

if [ ! -d "$LOG_DIR" ]; then
    echo "Error: 日志目录不存在: $LOG_DIR"
    exit 1
fi

echo "=== AICPU OPS 算子日志搜索 ==="
echo "日志目录: $LOG_DIR"
echo ""

echo "=== 1. [AICPU] 算子内部日志 (根因所在, debug/device-*/) ==="
found_debug_dev=false
for devdir in "${LOG_DIR}/debug/device-"*; do
    if [ -d "$devdir" ] 2>/dev/null; then
        found_debug_dev=true
        echo "--- $devdir ---"
        grep -rn "\[AICPU\]" "$devdir/" --include="*.log" 2>/dev/null | head -30
    fi
done
if [ "$found_debug_dev" = false ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/debug/device-*" >&2
fi

echo ""
echo "=== 2. [CCECPU] 调度框架执行错误 (debug/device-*/) ==="
for devdir in "${LOG_DIR}/debug/device-"*; do
    if [ -d "$devdir" ] 2>/dev/null; then
        grep -rn "\[CCECPU\]" "$devdir/" --include="*.log" 2>/dev/null | grep -i "failed\|error\|RunCpuKernel\|op_executor\|event_process\|event_manager" | head -20
    fi
done

echo ""
echo "=== 3. [RUNTIME] Host侧Runtime错误上报 (debug/plog/) ==="
if [ ! -d "${LOG_DIR}/debug/plog" ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/debug/plog" >&2
fi
grep -rn "\[RUNTIME\]" "${LOG_DIR}/debug/plog/" --include="*.log" 2>/dev/null | grep -i "AI CPU kernel\|kernel execute failed\|kernelName\|E39999\|E30008" | head -20

echo ""
echo "=== 4. E39999/E30008 错误码全局搜索 ==="
grep -rn "E39999\|E30008" "${LOG_DIR}/" --include="*.log" 2>/dev/null | head -20

echo ""
echo "=== 5. 算子SO加载信息 (run/device-*/) ==="
found_run_dev=false
for devdir in "${LOG_DIR}/run/device-"*; do
    if [ -d "$devdir" ] 2>/dev/null; then
        found_run_dev=true
        grep -rn "\[CCECPU\]" "$devdir/" --include="*.log" 2>/dev/null | grep -i "SO\|RunCpuKernel.*from so\|cust.*engine\|custom" | head -10
    fi
done
if [ "$found_run_dev" = false ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/run/device-*" >&2
fi

echo ""
echo "=== 6. [GE] 算子相关GE错误 (debug/plog/) ==="
grep -rn "\[GE\]" "${LOG_DIR}/debug/plog/" --include="*.log" 2>/dev/null | grep -i "aicpu\|AI CPU\|Run graph failed\|CropAndResize\|op_name" | head -20

echo ""
echo "=== 搜索完成 ==="
