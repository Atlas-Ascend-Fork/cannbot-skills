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
# 从 GE 日志中按阶段提取符号化失败证据，并汇总候选根因节点。
# 用法: collect_symbolic_evidence.sh <日志文件或目录> [...]
# 支持 .log/.txt/.gz（gz 用 zgrep）。
set -u

if [[ $# -lt 1 ]]; then
  echo "用法: $0 <日志文件或目录> [...]" >&2
  exit 2
fi

files=()
for arg in "$@"; do
  if [[ -d "$arg" ]]; then
    while IFS= read -r f; do files+=("$f"); done \
      < <(find "$arg" -type f \( -name '*.log' -o -name '*.txt' -o -name '*.gz' \) 2>/dev/null)
  elif [[ -f "$arg" ]]; then
    files+=("$arg")
  else
    echo "[WARN] 跳过不存在的路径: $arg" >&2
  fi
done

if [[ ${#files[@]} -eq 0 ]]; then
  echo "未找到可分析的日志文件" >&2
  exit 1
fi

scan() {
  local pattern="$1"
  local f
  for f in "${files[@]}"; do
    if [[ "$f" == *.gz ]]; then
      zgrep -HnE -- "$pattern" "$f" 2>/dev/null
    else
      grep -HnE -- "$pattern" "$f" 2>/dev/null
    fi
  done
}

section() {
  local title="$1"; shift
  local pattern="$1"
  echo
  echo "===== ${title} ====="
  local out
  out="$(scan "$pattern")"
  if [[ -z "$out" ]]; then
    echo "(未命中)"
  else
    printf '%s\n' "$out"
  fi
}

echo "分析文件数: ${#files[@]}"

section "A 流程准入" \
  'slice schedule is not enabled|does not support slice schedule|SliceSchedule is enable|Start symbolize graph'

section "B 输入符号化 失败/降级" \
  'is not symbolizable|origin/storage shape are different|data node number .*not equal|input origin dim value .*negative|does not support symbolize, output is aipp|shape dim num between Data node|Symbolize value unsupported|tensor data is invalid|does not support data type|exceeds value symbolize limit|exceeds shape elem num'

section "C 符号 Shape 推导 失败/降级" \
  'Subgraph is not supported Currently|symbolic infer shape unsupported|Symbolic infershape callback .*is not implemented|Symbol infer unsupported|unsupported assert failed|InferSymbolShapeFunc.*failed|Check support infer symbol shape failed|Symbol_DimNum_Check|Custom infer symbol failed|InferOneNode unsupported'

section "D 符号值计算 失败/降级" \
  'Cannot find op type .*to do host symbolic compute|Symbol compute unsupported|InferSymbolCompute.*failed|Ops host symbolic kernel .*already exist'

section "E Guard 生成/运行期" \
  'Failed to compile guard_check.so|Failed to get environment variable ASCEND_OPP_PATH|GuardMiss reason|Guard self-check failed before loading model|LoadGuardCheckFunc.*failed'

section "F JIT 未推导节点分类" \
  'pulled into current EP, reason:|may be the breakpoint|value dependency unsuppliable|no callback registered|no lowering registered'

section "G 关键上下文（成功符号化/算子快照）" \
  'Start symbolize graph|symbolize root graph|symbolize input\[|Symbolize value success|Before_Infer_Symbol|After_Infer_Symbol|After_Compute_Symbol|After_Infer_Symbol_Static|After_Custom_Infer_Symbol'

section "H 断符号与能力缺失" \
  'is not implemented|Cannot find op type|no callback registered|no lowering registered|not symbolizable|rank mismatch'

echo
echo "===== 候选根因节点 ====="
nodes="$(
  {
    scan 'node [^][ ,]+\[[^]]+\]' | sed -E 's/.*[^a-zA-Z_]node ([^][ ,]+)\[([^]]+)\].*/\1(\2)/'
    scan 'op [^][ ,]+\[[^]]+\]'   | sed -E 's/.*[^a-zA-Z_]op ([^][ ,]+)\[([^]]+)\].*/\1(\2)/'
    scan 'op_desc\[[^]]+\]'       | sed -E 's/.*op_desc\[([^]]+)\].*/\1/'
    scan '\[[^]]+\]\[[^]]+\] pulled into current EP' | sed -E 's/.*\[([^]]+)\]\[([^]]+)\] pulled into current EP.*/\1(\2)/'
    scan 'Node\[[^]]+\]'          | sed -E 's/.*Node\[([^]]+)\].*/\1/'
    scan 'data node [^ ,]+'       | sed -E 's/.*data node ([^ ,]+).*/\1/'
  } | sort -u
)"
if [[ -z "$nodes" ]]; then
  echo "(未提取到节点，检查日志级别或关键字)"
else
  printf '%s\n' "$nodes"
fi

echo
echo "提示:"
echo "  1. 先判断 A 是否命中；流程被跳过时不要分析具体算子。"
echo "  2. B/C/D 的 UNSUPPORTED 是正常降级，只有硬报错/崩溃/结果错误才是失败。"
echo "  3. 需要节点前后符号快照时，将日志级别调到 debug 后重采。"
echo "  4. dump 解析: python3 parse_symbolic_dump.py ge_proto_*.txt"
