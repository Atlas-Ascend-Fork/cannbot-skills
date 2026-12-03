#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# triton-simulator-optimizer 多 kernel 并行采集编排：并发运行多个 collect.sh 实例（各 kernel 的
# msprof 采集进程相互独立、产物目录隔离），结束后输出汇总表。
#
# 两种内核清单来源:
#   1) --selection sim_selection.json  从选择记录读取（推荐）: 每 kernel 按 active_driver
#      自动选 real/shrunk 驱动，每次按当前 selection 原子刷新 meta；untriggered kernel 跳过并标注
#   2) --kernels k1,k2 --case-template 'sim_case_shrunk__{kernel}.py'  手工指定
#
# 用法（roundsN 内缺省推导 roundN）:
#   collect_all.sh --selection sim_selection.json [--only k1,k2] [--jobs 4] [--workdir <roundsN>]
#   collect_all.sh --kernels k1,k2 --case-template 'sim_case__{kernel}.py' [--jobs 4]
#
# 并发度建议: 每个 msprof op simulator 实例约占 24 个仿真 worker 线程 + 数 GB 内存
# （驱动脚本会构建全部 case 的输入张量），--jobs 建议 ≤ nproc/24 且 ≤ 可用内存/单实例峰值。
# ----------------------------------------------------------------------------------------------------------

set -u

if [ -t 1 ]; then
  GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; DIM='\033[2m'; BOLD='\033[1m'; NC='\033[0m'
else
  GREEN=''; YELLOW=''; RED=''; CYAN=''; DIM=''; BOLD=''; NC=''
fi
ok()   { echo -e "  ${DIM}${GREEN}✓${NC}${DIM} $*${NC}"; }
warn() { echo -e "  ${YELLOW}⚠${NC}${DIM} $*${NC}"; }
err()  { echo -e "  ${RED}✗${NC}${DIM} $*${NC}"; }
info() { echo -e "  ${DIM}${CYAN}→${NC}${DIM} $*${NC}"; }

usage() {
  cat << 'EOF'
triton-simulator-optimizer 多 kernel 并行采集编排

Usage:
  collect_all.sh --selection <sim_selection.json> [--only k1,k2] [options]
  collect_all.sh --kernels <k1,k2> --case-template <'...{kernel}.py'> [options]

Options:
  --selection <path>     选择记录（推荐来源）：按 active_driver 自动选 real/shrunk 驱动，
                         meta 缺失或旧值均按当前 selection 刷新；untriggered 跳过并标注
  --only <k1,k2>         只采指定 kernel（配合 --selection）
  --kernels <k1,k2>      手工指定 kernel 清单（需同时给 --case-template）
  --case-template <tpl>  驱动脚本路径模板，{kernel} 占位，如 'sim_case_shrunk__{kernel}.py'
  --tag <tag>            采集标记（roundsN 缺省自动推导 roundN 且禁止错配；
                         其他目录缺省沿用 legacy sim 并打印警告）
  --timeout <sec>        传给 collect.sh 的部分采集窗口（默认 180；0 = 策略 C 全量采集）
  --jobs <N>             并发度（默认 4；每实例约 24 仿真线程 + 数 GB 内存，建议 ≤ nproc/24）
  --workdir <dir>        采集工作目录（默认当前目录）
  --meta-dir <dir>       meta JSON 所在目录（默认 --workdir；--kernels 模式下缺失则不带 --meta）
  --soc <SOC_VERSION>    仿真芯片（默认取环境变量 SOC_VERSION）
  --skip-env             跳过环境设置（透传 collect.sh）
  -h | --help            显示本帮助

产物布局（在 --workdir 下，每 kernel 与单 kernel 采集完全一致）:
  <tag>__<kernel>/  采集产物（OPPROF_* 等）
  log/              归档目录（固化）：<tag>__<kernel>.log 采集日志、collect__<kernel>.out
                    编排输出、.rc__<kernel> 单 kernel 退出码
结束输出汇总表；全部采集成功 exit 0，任一失败 exit 1。
EOF
}

SELECTION=""
ONLY=""
KERNELS=""
CASE_TEMPLATE=""
TAG=""
TIMEOUT="180"
JOBS="4"
WORKDIR="$PWD"
META_DIR=""
ARG_SOC=""
SKIP_ENV=0

while [ $# -gt 0 ]; do
  case "$1" in
    --selection)     SELECTION="$2"; shift 2 ;;
    --only)          ONLY="$2"; shift 2 ;;
    --kernels)       KERNELS="$2"; shift 2 ;;
    --case-template) CASE_TEMPLATE="$2"; shift 2 ;;
    --tag)           TAG="$2"; shift 2 ;;
    --timeout)       TIMEOUT="$2"; shift 2 ;;
    --jobs)          JOBS="$2"; shift 2 ;;
    --workdir)       WORKDIR="$2"; shift 2 ;;
    --meta-dir)      META_DIR="$2"; shift 2 ;;
    --soc)           ARG_SOC="$2"; shift 2 ;;
    --skip-env)      SKIP_ENV=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "Error: 未知参数 '$1'（--help 查看用法）"; exit 1 ;;
  esac
done

[ -n "$SELECTION" -o -n "$KERNELS" ] || { err "缺少 --selection 或 --kernels"; usage; exit 1; }
[ -n "$SELECTION" ] && [ -n "$KERNELS" ] && { err "--selection 与 --kernels 互斥"; exit 1; }
[ -n "$KERNELS" ] && [ -z "$CASE_TEMPLATE" ] && { err "--kernels 模式需 --case-template"; exit 1; }
case "$JOBS" in ''|*[!0-9]*) err "--jobs 须为正整数"; exit 1 ;; esac
[ "$JOBS" -ge 1 ] || { err "--jobs 须为正整数"; exit 1; }
mkdir -p "$WORKDIR"
WORKDIR="$(cd "$WORKDIR" && pwd)"
ROUND_DIR="$(basename "$WORKDIR")"
if [[ "$ROUND_DIR" =~ ^rounds([1-9][0-9]*)$ ]]; then
  EXPECTED_TAG="round${BASH_REMATCH[1]}"
  if [ -n "$TAG" ] && [ "$TAG" != "$EXPECTED_TAG" ]; then
    err "轮目录 $ROUND_DIR 与 tag $TAG 不一致，应为 $EXPECTED_TAG"; exit 1
  fi
  TAG="$EXPECTED_TAG"
elif [ -z "$TAG" ]; then
  TAG="sim"
  warn "非 roundsN 目录未显式传 --tag，沿用 legacy tag=sim"
fi
mkdir -p "$WORKDIR/log"   # 固化格式：日志/编排留档/rc 归档于 log/ 子目录
META_DIR="${META_DIR:-$WORKDIR}"
if [[ "$META_DIR" != /* ]]; then
  META_DIR="$(cd "$META_DIR" && pwd)" || { err "meta 目录不存在: $META_DIR"; exit 1; }
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- 内核清单与驱动解析 ---
PLAN_FILE="$WORKDIR/.collect_plan.$$"
if [ -n "$SELECTION" ]; then
  [ -f "$SELECTION" ] || { err "选择记录不存在: $SELECTION"; exit 1; }
  SELECTION="$SELECTION" ONLY="$ONLY" WORKDIR="$WORKDIR" META_DIR="$META_DIR" \
  python3 - "$PLAN_FILE" <<'PYEOF'
import json, os, sys
sel = json.load(open(os.environ["SELECTION"], encoding="utf-8"))["kernels"]
only = [k.strip() for k in os.environ["ONLY"].split(",") if k.strip()] if os.environ["ONLY"] else None
workdir, meta_dir = os.environ["WORKDIR"], os.environ["META_DIR"]
lines = []
skipped = []
for k, rec in sel.items():
    if only and k not in only:
        continue
    if rec.get("status") != "ready":
        skipped.append((k, rec.get("status")))
        continue
    driver_name = rec.get("driver_shrunk") if rec.get("active_driver") == "shrunk" else rec.get("driver")
    if not driver_name:
        skipped.append((k, "no driver"))
        continue
    driver = os.path.join(workdir, driver_name)
    if not os.path.exists(driver):
        skipped.append((k, f"driver missing: {driver_name}"))
        continue
    s = rec.get("shrunk") or {}
    active_driver = rec.get("active_driver")
    if active_driver == "shrunk" and s.get("verified") is not True:
        skipped.append((k, "shrunk driver without verified=true"))
        continue
    meta = {
        "kernel": k,
        "case_idx": s.get("case_idx", rec["source"]["case_idx"]),
        "source_case_idx": rec["source"]["case_idx"],
        "source_workload": rec["source"]["workload"],
        "dispatch_path": rec["dispatch_path"],
        "sim_mode": active_driver,
        "shrunk_verified": s.get("verified"),
        "shrunk_workload": s.get("workload"),
        "shrunk_spec": s.get("spec"),
        "shrunk_spec_hash": s.get("spec_hash"),
        "strategy": rec.get("strategy"),
    }
    meta_path = os.path.join(meta_dir, f"meta__{k}.json")
    # 每次按当前 selection 原子刷新：A→B、case 或 spec 变化后禁止复用旧 meta。
    temporary = f"{meta_path}.tmp.{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(temporary, meta_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    lines.append(f"{k}\t{driver}\t{meta_path}")
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + ("\n" if lines else ""))
for k, why in skipped:
    print(f"SKIP {k}: {why}", file=sys.stderr)
PYEOF
  [ $? -eq 0 ] || { err "解析选择记录失败"; rm -f "$PLAN_FILE"; exit 1; }
else
  : > "$PLAN_FILE"
  echo "$KERNELS" | tr ',' '\n' | while read -r k; do
    [ -n "$k" ] || continue
    driver="${CASE_TEMPLATE/\{kernel\}/$k}"
    case "$driver" in /*) ;; *) driver="$WORKDIR/$driver" ;; esac
    meta_path="$META_DIR/meta__${k}.json"
    [ -f "$meta_path" ] || meta_path=""
    printf '%s\t%s\t%s\n' "$k" "$driver" "$meta_path" >> "$PLAN_FILE"
  done
fi

TOTAL=$(grep -c . "$PLAN_FILE" || true)
[ "$TOTAL" -gt 0 ] || { err "无可采集 kernel（全部跳过）"; rm -f "$PLAN_FILE"; exit 1; }

# 清理旧采集前校验路径分量：kernel/tag 均不可携带目录分隔符或父目录语义。
case "$TAG" in
  ''|.|..|*[!A-Za-z0-9_.-]*) err "非法采集 tag: $TAG"; rm -f "$PLAN_FILE"; exit 1 ;;
esac
while IFS=$'\t' read -r k _driver _meta; do
  [ -n "$k" ] || continue
  case "$k" in
    ''|.|..|*[!A-Za-z0-9_.-]*) err "非法 kernel 名称: $k"; rm -f "$PLAN_FILE"; exit 1 ;;
  esac
done < "$PLAN_FILE"

info "并行采集: $TOTAL 个 kernel，jobs=$JOBS，tag=$TAG，timeout=$TIMEOUT"
echo ""

# --- 并发执行（collect.sh 各实例产物目录天然隔离）---
declare -A RC_OF
clean_one() {
  local k="$1"
  python3 - "$WORKDIR" "$TAG" "$k" <<'PY'
import os
import shutil
import sys

base, tag, kernel = sys.argv[1:]
base = os.path.realpath(base)
target = os.path.abspath(os.path.join(base, f"{tag}__{kernel}"))
if os.path.dirname(target) != base:
    raise SystemExit(f"拒绝清理越界采集目录: {target}")
if os.path.lexists(target):
    if os.path.islink(target) or not os.path.isdir(target):
        raise SystemExit(f"拒绝清理非普通采集目录: {target}")
    shutil.rmtree(target)
log = os.path.join(base, "log", f"{tag}__{kernel}.log")
if os.path.lexists(log):
    if os.path.isdir(log) and not os.path.islink(log):
        raise SystemExit(f"采集日志路径应为文件或软链: {log}")
    os.unlink(log)
PY
}
run_one() {
  local k="$1" driver="$2" meta="$3"
  local args=(--case "$driver" --kernel "$k" --tag "$TAG" --timeout "$TIMEOUT")
  [ -n "$meta" ] && args+=(--meta "$meta")
  [ "$SKIP_ENV" -eq 1 ] && args+=(--skip-env)
  [ -n "$ARG_SOC" ] && args+=(--soc "$ARG_SOC")
  (
    cd "$WORKDIR" || exit 1
    bash "$SCRIPT_DIR/collect.sh" "${args[@]}"
  ) > "$WORKDIR/log/collect__${k}.out" 2>&1
  echo "$?" > "$WORKDIR/log/.rc__${k}"
}
# 全部旧产物清理成功后再启动任何后台任务，避免中途失败留下未纳管子进程。
while IFS=$'\t' read -r k _driver _meta; do
  [ -n "$k" ] || continue
  clean_one "$k" || { err "清理旧采集失败: $k"; rm -f "$PLAN_FILE"; exit 1; }
done < "$PLAN_FILE"
pids=()
while IFS=$'\t' read -r k driver meta; do
  [ -n "$k" ] || continue
  run_one "$k" "$driver" "$meta" &
  pids+=("$!")
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
    wait -n || true
  done
  info "已提交 $k（运行中: $(jobs -rp | wc -l)）"
done < "$PLAN_FILE"
wait

# --- 汇总 ---
echo ""
echo -e "${BOLD}===== 并行采集汇总（tag=$TAG）=====${BOLD}"
FAIL=0
while IFS=$'\t' read -r k driver meta; do
  [ -n "$k" ] || continue
  rc=$(cat "$WORKDIR/log/.rc__${k}" 2>/dev/null || echo 127)
  csv=$(find "$WORKDIR/${TAG}__${k}" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)  # 兼容 parse 晚到产物的时间戳命名
  if [ "$rc" -eq 0 ] && [ -n "$csv" ]; then
    ok "$k  ✓ 采集成功"
  else
    err "$k  ✗ exit=$rc CSV=$([ -n "$csv" ] && echo yes || echo no)（日志: log/collect__${k}.out）"
    FAIL=$((FAIL + 1))
  fi
  RC_OF[$k]="$rc"
done < "$PLAN_FILE"
rm -f "$PLAN_FILE"
echo ""
if [ "$FAIL" -eq 0 ]; then
  ok "全部 $TOTAL 个 kernel 采集成功 → 运行 build_sim_index.py 组装 sim_index.json"
  exit 0
else
  err "$FAIL/$TOTAL 个 kernel 采集失败，排查 collect__<kernel>.out 后可单独重采（collect.sh --kernel <k>）"
  exit 1
fi
