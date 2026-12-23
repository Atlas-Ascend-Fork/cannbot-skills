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
# CPU 调度框架日志规范化搜索脚本
# 用法: ./grep_err.sh <日志目录>
# 组件标识: [TDT]=Host+Device TSD模块, [CCECPU]=CPU调度框架, [TSCH]=硬件任务调度器(仅辅助)
LOG_DIR=${1:-"."}

if [ ! -d "$LOG_DIR" ]; then
    echo "Error: 日志目录不存在: $LOG_DIR"
    exit 1
fi

echo "=== CPU Schedule 日志搜索 ==="
echo "日志目录: $LOG_DIR"
echo ""

echo "=== 1. [TDT] Host+Device TSD模块日志 (run/plog/) ==="
if [ ! -d "${LOG_DIR}/run/plog" ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/run/plog" >&2
fi
echo "--- E3xxxx 调度错误码 ---"
grep -rn "E3[0-9]\{4\}\|EM9[0-9]\{3\}" "${LOG_DIR}/run/plog/" --include="*.log" 2>/dev/null | grep "\[TDT\]" | head -30
echo ""
echo "--- 包加载/验签错误 ---"
grep -rn "\[TDT\]" "${LOG_DIR}/run/plog/" --include="*.log" 2>/dev/null | grep -i "verify\|Package\|cms\|certType\|verifyFlag\|LoadPackage\|TsdOpen" | head -20
echo ""
echo "--- TSD通信错误 ---"
grep -rn "\[TDT\]" "${LOG_DIR}/run/plog/" --include="*.log" 2>/dev/null | grep -i "error\|failed\|timeout" | head -20

echo ""
echo "=== 2. [CCECPU] Device侧CPU调度框架日志 (device-*/) ==="
found_devdir=false
for devdir in "${LOG_DIR}/run/device-"* "${LOG_DIR}/debug/device-"*; do
    if [ -d "$devdir" ] 2>/dev/null; then
        found_devdir=true
        echo "--- $devdir ---"
        grep -rn "\[CCECPU\]" "$devdir/" --include="*.log" 2>/dev/null | grep -i "error\|failed\|timeout\|aicpusd_\|RunCpuKernel\|op_executor\|event_process" | head -20
    fi
done
if [ "$found_devdir" = false ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/run/device-* 和 ${LOG_DIR}/debug/device-*" >&2
fi

echo ""
echo "=== 3. [TSCH] 硬件任务调度器（仅辅助参考）==="
found_tslog=false
for tslog in "${LOG_DIR}/"*/hisst_logs/device-*/log/ts.log "${LOG_DIR}/"*/device-*/log/ts.log; do
    if [ -f "$tslog" ] 2>/dev/null; then
        found_tslog=true
        echo "--- $tslog ---"
        grep -rn "\[TSCH\]" "$tslog" 2>/dev/null | head -10
    fi
done
if [ "$found_tslog" = false ]; then
    echo "[WARN] 未找到TS日志文件: ${LOG_DIR}/*/hisst_logs/device-*/log/ts.log 或 ${LOG_DIR}/*/device-*/log/ts.log" >&2
fi

echo ""
echo "=== 4. [RUNTIME] Runtime层错误上报 (debug/plog/) ==="
if [ ! -d "${LOG_DIR}/debug/plog" ]; then
    echo "[WARN] 目录不存在: ${LOG_DIR}/debug/plog" >&2
fi
grep -rn "\[RUNTIME\]" "${LOG_DIR}/debug/plog/" --include="*.log" 2>/dev/null | grep -i "AI CPU\|aicpu\|TsdOpen\|executor\|0x7020009\|507033" | head -20

echo ""
echo "=== 5. E3xxxx/EM9xxx 错误码全局搜索 ==="
grep -rn "E3[0-9]\{4\}\|EM9[0-9]\{3\}" "${LOG_DIR}/" --include="*.log" 2>/dev/null | head -30

echo ""
echo "=== 搜索完成 ==="
