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
# triton-simulator-optimizer 一键采集驱动：对单个 @triton.jit kernel 执行 msprof op simulator 采集。
#
# 策略 A 窗口采集（默认）: 真实 case 原样仿真，--timeout 为部分采集窗口——
#   窗口到点对 app 进程发 SIGINT 强杀、保存已仿真部分并继续 parse，数分钟内拿到指令级数据。
#   判读两态（写 capture_status.json）:
#     complete  产物完整 + 执行完整：Cube/Vector 两侧各自 instr/code CSV 非空 + trace.json + visualize_data.bin，
#               且日志含独立 DONE 行、未发生未完成的窗口截断
#     fail      产物缺失、缺少 DONE 或窗口截断 → 转策略 B 收缩复验后重采
#               （失败与部分产物均不交付，避免截断偏置占比流入诊断）
# 策略 C 全量采集（A/B 均失败后兜底）: --timeout 0 表示不设部分采集窗口——不发窗口 SIGINT、
#   等待 kernel 自然仿真完成拿完整无偏数据；设 20 分钟使用时限（到点 SIGINT 保存偏置部分 +
#   120s save/parse 余量 + SIGKILL 硬兜底，watchdog 独立文件留痕）——放宽自原"不设上限"，
#   超限产物按 fail 判读降级，不流入诊断。
#
# 本脚本只采集，不解析、不诊断（解析/诊断见 triton-simulator-optimizer）。
#
# 主机自适应（单脚本覆盖 910B 常规环境与 950PR/x86_64 新环境，运行时自动探测）:
#   A1. simulator lib 路径自适应: 依次探测
#       $CANN_HOME/{aarch64-linux,x86_64-linux}/simulator/<SOC>/lib，
#       均缺失时回落 x86_64-linux/simulator/dav_3510/lib（Ascend950PR 系列, <SOC> 为其符号链接）。
#   A2. msprof 调用形式自适应: 新版 msprof 已废弃 --application="python <script>" 拼接形式
#       （整串被当作路径 → not exist/not executable，且该形式下 --kernel-name 过滤失效）。
#       驱动脚本带 shebang → chmod +x 后直启（可执行文件形式，实测过滤正常）；无 shebang →
#       回落拼接形式（旧版 msprof 兼容）。
#   A3. 窗口/硬上限信号: 策略 A 到点只向 app 发 SIGINT，让 msprof 存活完成 save/parse；
#       app 尚未出现时无法满足保存语义，直接清理 msprof/进程组。策略 C 超上限先 SIGINT app，
#       grace 后 SIGKILL app、msprof PID 和进程组；DONE 证明执行完成，hard_cap 不可豁免。
#   A4. watchdog 触发标记写独立文件 <LOG>.watchdog（msprof 以非 append 的 > 持有 $LOG，
#       追加行会被其后续输出同偏移覆盖）。
#   A5. 采集启动前把 OUT 内历史 OPPROF_* 归档到 log/stale__*（重采防护，防判读归属污染）。
#   A6. parse 子进程树精确等待（上限 120s）: 以 setsid 独立会话启动 msprof,其 parse 子进程
#       树与主进程同组(PGID=MSPROF_PID)——主进程退出后 parse 子进程仍异步写 CSV/trace,
#       固定时长轮询存在误判竞态;改为 pgrep -g 跟踪进程组退出(子进程退出即写盘终结),
#       结果记入日志与 capture_status.json 的 parse_wait 字段(tree_exited/timeout_120s)。
#
# 用法:
#   collect.sh --case <prof_case.py> --kernel <name> [--out <dir>] [options]
# 示例:
#   collect.sh --case sim_case__k.py --kernel k_kernel                  # 策略 A 真实 case 部分采集
#   collect.sh --case sim_case_shrunk__k.py --kernel k_kernel           # 缩小副本驱动（策略 B 产物）
#   cd <workdir>/simulator/rounds2 && collect.sh --case prof_small.py --kernel xfa_attn_stats_kernel
#   # roundsN 轮次约定: cwd=roundsN 内运行，输入/产物/日志均自包含于本轮目录
#   cd <workdir>/simulator/roundsN && collect.sh --case sim_case_shrunk__k.py \
#       --kernel k_kernel --tag roundN --soc Ascend950PR_9599 --meta meta__k.json
# ----------------------------------------------------------------------------------------------------------

set -u

# --- Color & output helpers ---
if [ -t 1 ]; then
  GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; DIM='\033[2m'; NC='\033[0m'
else
  GREEN=''; YELLOW=''; RED=''; CYAN=''; DIM=''; NC=''
fi
ok()   { echo -e "  ${DIM}${GREEN}✓${NC}${DIM} $*${NC}"; }
warn() { echo -e "  ${YELLOW}⚠${NC}${DIM} $*${NC}"; }
err()  { echo -e "  ${RED}✗${NC}${DIM} $*${NC}"; }
info() { echo -e "  ${DIM}${CYAN}→${NC}${DIM} $*${NC}"; }

usage() {
  cat << 'EOF'
triton-simulator-optimizer 一键采集驱动（单 kernel，策略 A 窗口采集，仅采集不解析；主机自适应）

Usage: collect.sh --case <prof_case.py> --kernel <name> [--out <dir>] [options]

Required:
  --case <path>         用例驱动脚本（典型 case / 缩小副本，单次 forward、结尾 print("DONE")）
  --kernel <name>       目标 @triton.jit kernel 源码函数名（--kernel-name 子串匹配）

Options:
  --out <dir>           msprof --output 目录（默认 <TAG>__<kernel_name>，相对当前目录）
  --tag <tag>           目录/日志前缀标记（roundsN 缺省自动推导 roundN 且禁止错配；
                        其他目录缺省沿用 legacy sim 并打印警告）
  --log <path>          采集日志路径（默认 log/<out>.log，归档于 log/ 子目录）
  --soc <SOC_VERSION>   仿真芯片规范名，如 Ascend910B1 / Ascend950DT_9582
                      （须与 CANN platform_config/<SOC>.ini 同名；默认取环境变量，
                        小写别名会自动按 platform_config 规范化并告警）
  --timeout <sec>       部分采集窗口（默认 180，到点对 app 发 SIGINT 强杀保存已仿真部分；
                        不用 msprof 内置 --timeout，实测其不按设定秒数生效）；
                        0 = 策略 C 全量采集：不发窗口 SIGINT，等 kernel 自然跑完，
                        20 分钟使用时限（到点 SIGINT 偏置保存 + 120s 余量 + SIGKILL）
  --launch-count <n>    采集实例数（默认 1）
  --meta <json>         关联元数据 JSON（典型 case/workload/dispatch_path 等，
                        由本轮 select_sim_case.py 的选择记录生成，禁止跨轮复用）；
                        采集结束（无论成功/失败）后原样拷贝为 <out>/collection_meta.json 供 build_sim_index 关联
  --skip-env            跳过环境设置（已手动 source set_env.sh + LD_LIBRARY_PATH 时）
  -h | --help           显示本帮助

产物布局（roundsN 轮次约定: cwd=<workdir>/simulator/roundsN，一切自包含于本轮目录）:
  <cwd>/<TAG>__<kernel_name>/           msprof 产出（OPPROF_* 目录，含逐核两张 CSV）
  <cwd>/log/<TAG>__<kernel_name>.log    采集日志（含逐核 duration 表）
  <cwd>/log/<TAG>__<kernel_name>.log.watchdog  watchdog 触发标记（独立文件防覆盖）
  <cwd>/<TAG>__<kernel_name>/collection_meta.json  关联元数据（--meta 时）
  <cwd>/<TAG>__<kernel_name>/capture_status.json   采集判读（verdict=complete/fail）

成功判据:
  complete  产物完整 + 执行完整: Cube/Vector 两侧各自 *_instr_exe.csv 与 *_code_exe.csv 非空 + trace.json
            + visualize_data.bin，且日志含独立 DONE 行、未发生未完成的窗口截断
  fail      产物缺失、缺少 DONE 或窗口截断 → 转策略 B 收缩复验后重采；
            成功与失败均写 capture_status.json，失败及部分产物不交付
EOF
}

CASE=""
KERNEL=""
OUT=""
TAG=""
LOG=""
ARG_SOC=""
TIMEOUT="180"
LAUNCH_COUNT="1"
META=""
SKIP_ENV=0

while [ $# -gt 0 ]; do
  case "$1" in
    --case)         CASE="$2"; shift 2 ;;
    --kernel)       KERNEL="$2"; shift 2 ;;
    --out)          OUT="$2"; shift 2 ;;
    --tag)          TAG="$2"; shift 2 ;;
    --log)          LOG="$2"; shift 2 ;;
    --soc)          ARG_SOC="$2"; shift 2 ;;
    --timeout)      TIMEOUT="$2"; shift 2 ;;
    --launch-count) LAUNCH_COUNT="$2"; shift 2 ;;
    --meta)         META="$2"; shift 2 ;;
    --skip-env)     SKIP_ENV=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "Error: 未知参数 '$1'（--help 查看用法）"; exit 1 ;;
  esac
done

# --- 1. 参数校验 ---
[ -n "$CASE" ]   || { err "缺少 --case"; usage; exit 1; }
[ -n "$KERNEL" ] || { err "缺少 --kernel"; usage; exit 1; }
[ -f "$CASE" ]   || { err "用例脚本不存在: $CASE"; exit 1; }
case "$TIMEOUT" in ''|*[!0-9]*) err "--timeout 须为非负整数"; exit 1 ;; esac

ROUND_DIR="$(basename "$PWD")"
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

[ -n "$OUT" ] || OUT="${TAG}__${KERNEL}"
# 固化格式：采集日志归档到 log/ 子目录（log/<TAG>__<kernel>.log）
[ -n "$LOG" ] || LOG="log/${OUT}.log"

# --- 2. 环境校验与设置（A1: simulator lib 路径自适应） ---
# --soc 优先于环境变量，且在 --skip-env 下同样生效（否则会静默用错芯片）
SOC_VERSION="${ARG_SOC:-${SOC_VERSION:-}}"
# 根目录与版本指纹都调用共享实现；显式无效路径不得回落到另一安装。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v python3 >/dev/null 2>&1 || { err "python3 不在 PATH，无法确认 CANN 环境"; exit 1; }
CANN_HOME="$(python3 "$SCRIPT_DIR/cann_env.py" --resolve-home)"
if [ "$SKIP_ENV" -eq 0 ]; then
  info "环境设置..."
  if [ -z "$SOC_VERSION" ]; then
    # 自动探测（驱动权威值，免硬编码）
    _D=$(command -v python3 >/dev/null && python3 -c "import torch, torch_npu; print(torch_npu.npu.get_device_name(0))" 2>/dev/null || true)
    SOC_VERSION="${_D:-}"
  fi
  [ -n "$SOC_VERSION" ] || { err "无法确定 SOC_VERSION（--soc / 环境变量 / 自动探测均失败）"; exit 1; }
  [ -n "$CANN_HOME" ] || { err "未找到 CANN 安装（ASCEND_HOME_PATH 或 /usr/local/Ascend/cann-*）"; exit 1; }
  ok "CANN_HOME=$CANN_HOME"
  # shellcheck disable=SC1091
  source "$CANN_HOME/set_env.sh"
  SIM_LIB=""
  for _arch in aarch64-linux x86_64-linux; do
    _d="$CANN_HOME/$_arch/simulator/${SOC_VERSION}/lib"
    [ -d "$_d" ] && { SIM_LIB="$_d"; break; }
  done
  if [ -z "$SIM_LIB" ]; then
    # Ascend950PR 系列: 各 <SOC> 为指向 dav_3510 的符号链接，个别 SOC 名可能缺链接，直接回落
    for _arch in x86_64-linux aarch64-linux; do
      _d="$CANN_HOME/$_arch/simulator/dav_3510/lib"
      [ -d "$_d" ] && { SIM_LIB="$_d"; break; }
    done
  fi
  if [ -n "$SIM_LIB" ]; then
    export LD_LIBRARY_PATH="$SIM_LIB:${LD_LIBRARY_PATH:-}"
    ok "simulator lib: $SIM_LIB"
  else
    warn "未定位到 simulator lib（已探测 <CANN>/{aarch64,x86_64}-linux/simulator/<SOC>/lib 与 dav_3510）"
    warn "若采集报 'Failed to load simulator so'，请手动 export LD_LIBRARY_PATH 后加 --skip-env 重试"
  fi
  export TRITON_DEBUG=1 TRITON_ALWAYS_COMPILE=1 TRITON_DISABLE_LINE_INFO=0
  command -v msprof >/dev/null 2>&1 || { err "msprof 不在 PATH（source set_env.sh 后仍未见）"; exit 1; }
  ok "msprof=$(command -v msprof)  SOC_VERSION=$SOC_VERSION"
else
  info "跳过环境设置（--skip-env）"
  [ -n "${SOC_VERSION:-}" ] || { err "--skip-env 时须通过 --soc 或环境变量提供 SOC_VERSION"; exit 1; }
  ok "SOC_VERSION=$SOC_VERSION"
fi

# 在启动采集前固定所用安装的指纹，避免采集后按别名或另一安装重新猜测。
CANN_VERSION="$(python3 "$SCRIPT_DIR/cann_env.py" --home "$CANN_HOME")"
if [ "$CANN_VERSION" = "unknown" ] || [ -z "$CANN_VERSION" ]; then
  CANN_VERSION="unknown"
  warn "CANN 安装元数据缺失或不可读，跨轮数据不可比"
fi

# --- 2b. simulator 目标名规范化 ---
# msprof 的 --soc-version 按 platform_config/<SOC>.ini 精确匹配（大小写敏感）。
# 环境变量里常是小写别名（ascend950dt_9582），直接传给 msprof 会报
# "--soc-version is invalid" 且零产物；规范名 Ascend950DT_9582 是可接受的。
# 因此这里只做“大小写规范化”，不改变芯片身份、不降级仿真目标。
HARDWARE_SOC="$SOC_VERSION"
SIM_SOC="$HARDWARE_SOC"
if [ -n "$CANN_HOME" ] && [ -d "$CANN_HOME" ]; then
  for _dir in "$CANN_HOME"/*/data/platform_config "$CANN_HOME"/data/platform_config; do
    [ -d "$_dir" ] || continue
    _hit=$(
      cd "$_dir" 2>/dev/null || exit 0
      for _f in *.ini; do
        [ -e "$_f" ] || continue
        _name=${_f%.ini}
        if [ "$(printf '%s' "$_name" | tr '[:upper:]' '[:lower:]')" = \
             "$(printf '%s' "$SOC_VERSION" | tr '[:upper:]' '[:lower:]')" ]; then
          printf '%s' "$_name"
          break
        fi
      done
    )
    if [ -n "$_hit" ]; then
      SIM_SOC="$_hit"
      break
    fi
  done
fi
if [ "$SIM_SOC" != "$SOC_VERSION" ]; then
  warn "SOC_VERSION=$SOC_VERSION 非规范大小写，改用 platform_config 规范名 $SIM_SOC"
  SOC_VERSION="$SIM_SOC"
fi
# 规范名与别名都不在 platform_config 时，才回落到库目录探测（仅提示，不改身份）
if [ "$SIM_SOC" = "$HARDWARE_SOC" ] && [ -n "$CANN_HOME" ] && [ -d "$CANN_HOME" ]; then
  _found=0
  for _arch in aarch64-linux arm64-linux x86_64-linux; do
    [ -d "$CANN_HOME/$_arch/simulator/$SOC_VERSION" ] && { _found=1; break; }
  done
  if [ "$_found" -eq 0 ]; then
    warn "platform_config 与 simulator 目录均未见 $SOC_VERSION，若 msprof 报 invalid 请显式传 --soc <规范名>"
  fi
fi

# --- 3. 采集（策略 A：部分采集窗口） ---
mkdir -p "$OUT"
chmod 750 "$OUT" 2>/dev/null || true
# A5: 重采防护——把 OUT 内历史 OPPROF_* 归档移出 find 作用域，防旧产物污染本次判读归属
if ls "$OUT"/OPPROF_* >/dev/null 2>&1; then
  STALE_DIR="log/stale__$(basename "$OUT")__$(date '+%H%M%S')"
  mkdir -p "$STALE_DIR"
  mv "$OUT"/OPPROF_* "$STALE_DIR"/ 2>/dev/null && warn "已归档历史产物 → $STALE_DIR"
fi
mkdir -p "$(dirname "$LOG")"
rm -f "$LOG.watchdog"
if [ "$TIMEOUT" = "0" ]; then
  info "采集 kernel: $KERNEL（策略 C 全量采集, 无 timeout 窗口, launch-count=$LAUNCH_COUNT）"
else
  info "采集 kernel: $KERNEL（策略 A 窗口采集, timeout=${TIMEOUT}s, launch-count=$LAUNCH_COUNT）"
fi
info "日志: $LOG"
echo ""

# A2: msprof 调用形式自适应——驱动带 shebang 则 chmod +x 直启（可执行文件形式，
# 新版 msprof 下 --kernel-name 过滤仅此形式有效）; 无 shebang 回落拼接形式（旧版兼容）。
DIRECT_EXEC=0
if head -1 "$CASE" 2>/dev/null | grep -q '^#!'; then
  chmod +x "$CASE"
  DIRECT_EXEC=1
  ok "驱动 shebang 直启（--application=<可执行脚本>）"
else
  warn "驱动无 shebang，回落拼接形式 --application=\"python <script>\"（新版 msprof 下 --kernel-name 过滤可能失效）"
fi

# 窗口到点对 app 进程发 SIGINT 强杀、保存已仿真部分并继续 parse
# （机制: KillBinaryProcess() → "existing data has been saved for subsequent analysis"，
#   本质 = 模拟终端 CTRL-C）。
# ⚠️ 触发用外部 SIGINT 而非 msprof 内置 --timeout——实测内置 timeout 不按设定秒数生效。
# A3: SIGINT 双通道——直发 msprof PID（直启形式下 msprof cmdline 不含 "python <script>"
#     子串，pkill 模式不会命中它）+ pkill app 兜底（模式限定 "python.*<驱动脚本名>"：
#     只命中 python app 与 msprof 包装进程；不能用裸脚本名——本脚本自身 cmdline 含
#     --case <同名>，会误杀自己）。
# A6: setsid 独立会话启动——msprof 及其 parse 子进程树同属一个进程组(PGID=MSPROF_PID),
#     主进程退出后仍可 pgrep -g 跟踪/等待 parse 子进程树退出（见判读前 A6 等待段）。
SETSID_BIN="$(command -v setsid 2>/dev/null || true)"
SESSION_MODE=0
if [ -n "$SETSID_BIN" ] && [ "$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')" != "$$" ]; then
  SESSION_MODE=1
elif [ -n "$SETSID_BIN" ]; then
  warn "本 shell 已是进程组组长,setsid 将 fork 导致会话跟踪失效,回落 90s 产物轮询"
fi

# A2: 直启形式传可执行脚本路径；无 shebang 时回落 "python3 <script>" 拼接形式
if [ "$DIRECT_EXEC" = 1 ]; then
  APP_ARG="$CASE"
else
  APP_ARG="python3 $CASE"
fi

if [ "$SESSION_MODE" = 1 ]; then
  setsid msprof op simulator \
    --application="$APP_ARG" \
    --output="$OUT" \
    --kernel-name="$KERNEL" \
    --launch-count="$LAUNCH_COUNT" \
    --soc-version="$SOC_VERSION" > "$LOG" 2>&1 &
else
  msprof op simulator \
    --application="$APP_ARG" \
    --output="$OUT" \
    --kernel-name="$KERNEL" \
    --launch-count="$LAUNCH_COUNT" \
    --soc-version="$SOC_VERSION" > "$LOG" 2>&1 &
fi
MSPROF_PID=$!
HARD_CAP_HIT=false

process_alive() {
  kill -0 "$1" 2>/dev/null || return 1
  _state=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')
  [[ "$_state" != Z* ]]
}

bounded_wait() {
  _pid="$1"; _limit="$2"; _deadline=$((SECONDS + _limit))
  while process_alive "$_pid" && [ "$SECONDS" -lt "$_deadline" ]; do sleep 1; done
  if process_alive "$_pid"; then
    warn "进程 $_pid 在 SIGKILL 后 ${_limit}s 仍未退出，放弃 wait 以防编排永久阻塞"
    return 1
  fi
  wait "$_pid" 2>/dev/null || true
  return 0
}

if [ "$TIMEOUT" = "0" ]; then
  # 策略 C：整体 cap、app 保存余量、msprof/进程组硬杀是三个独立阶段。
  C_CAP="${STRATEGY_C_CAP_SEC:-1200}"
  C_GRACE="${STRATEGY_C_GRACE_SEC:-120}"
  C_START=$SECONDS
  while process_alive "$MSPROF_PID" && [ $((SECONDS - C_START)) -lt "$C_CAP" ]; do sleep 1; done
  if process_alive "$MSPROF_PID"; then
    HARD_CAP_HIT=true
    APP_PIDS=$(pgrep -f "^python3? .*${CASE}" 2>/dev/null)
    echo "[strategy-c] cap=${C_CAP}s reached, SIGINT to app pid(s): $(echo $APP_PIDS)" >> "$LOG.watchdog"
    [ -n "$APP_PIDS" ] && kill -INT $APP_PIDS 2>/dev/null
    _DL=$((SECONDS + C_GRACE))
    while process_alive "$MSPROF_PID" && [ "$SECONDS" -lt "$_DL" ]; do sleep 1; done
    if process_alive "$MSPROF_PID"; then
      APP_PIDS=$(pgrep -f "^python3? .*${CASE}" 2>/dev/null)
      echo "[strategy-c] grace=${C_GRACE}s expired, SIGKILL app/msprof/process-group: $(echo $APP_PIDS) $MSPROF_PID" >> "$LOG.watchdog"
      [ -n "$APP_PIDS" ] && kill -9 $APP_PIDS 2>/dev/null
      kill -9 "$MSPROF_PID" 2>/dev/null
      [ "$SESSION_MODE" = 1 ] && kill -9 -"$MSPROF_PID" 2>/dev/null
    fi
  fi
  bounded_wait "$MSPROF_PID" "${COLLECT_KILL_WAIT_SEC:-30}" || true
else
(
  # TIMEOUT 是从 msprof 启动起算的应用墙钟窗口；marker 仅用于观测。
  _START=$SECONDS
  MARKER_SEEN=false
  MARKER_WAIT=0
  while process_alive "$MSPROF_PID" && [ $((SECONDS - _START)) -lt "$TIMEOUT" ]; do
    if [ "$MARKER_SEEN" = false ] && grep -q "Start profiling on kernel: .*${KERNEL}" "$LOG" 2>/dev/null; then
      MARKER_SEEN=true
      MARKER_WAIT=$((SECONDS - _START))
    fi
    sleep 1
  done
  WINDOW_ELAPSED=$((SECONDS - _START))
  WINDOW_TRIGGER="natural_exit"
  if process_alive "$MSPROF_PID"; then
    WINDOW_TRIGGER="timeout"
    APP_PIDS=$(pgrep -f "^python3? .*${CASE}" 2>/dev/null)
    if [ -n "$APP_PIDS" ]; then
      for p in $APP_PIDS; do kill -INT "$p" 2>/dev/null; done
      echo "[partial] SIGINT sent to app pid(s): $(echo $APP_PIDS) (timeout=${TIMEOUT}s elapsed=${WINDOW_ELAPSED}s)" >> "$LOG.watchdog"
    elif grep -qE 'Start parse dump file|Profiling results saved|Op profiling finish' "$LOG" 2>/dev/null; then
      # app 已退出、msprof 进入 parse 阶段：此时硬杀会丢掉落盘产物，改为等待其自然结束
      WINDOW_TRIGGER="timeout_app_exited"
      echo "[partial] timeout=${TIMEOUT}s reached, app already exited and parse started; wait msprof=$MSPROF_PID" >> "$LOG.watchdog"
    else
      WINDOW_TRIGGER="timeout_no_app"
      # 确无 app 进程也未见 parse 证据（app 尚未启动）才硬杀，满足应用墙钟窗口。
      kill -9 "$MSPROF_PID" 2>/dev/null
      [ "$SESSION_MODE" = 1 ] && kill -9 -"$MSPROF_PID" 2>/dev/null
      echo "[partial] timeout=${TIMEOUT}s reached before app spawn; SIGKILL msprof=$MSPROF_PID" >> "$LOG.watchdog"
    fi
  else
    echo "[partial] app/msprof 自然结束，无需 SIGINT" >> "$LOG.watchdog"
  fi
  echo "STATE marker_seen=${MARKER_SEEN} marker_wait_seconds=${MARKER_WAIT} window_elapsed_seconds=${WINDOW_ELAPSED} window_trigger=${WINDOW_TRIGGER}" >> "$LOG.watchdog"
) &
WATCHDOG=$!
HARD_BOUND=$((TIMEOUT * 2 + 360))
ELAPSED=0
while process_alive "$MSPROF_PID" && [ "$ELAPSED" -lt "$HARD_BOUND" ]; do
  sleep 1; ELAPSED=$((ELAPSED + 1))
done
if process_alive "$MSPROF_PID"; then
  HARD_CAP_HIT=true
  warn "超过整体硬兜底 ${HARD_BOUND}s，kill -9 清理 msprof/进程组"
  APP_PIDS=$(pgrep -f "^python3? .*${CASE}" 2>/dev/null)
  [ -n "$APP_PIDS" ] && kill -9 $APP_PIDS 2>/dev/null
  kill -9 "$MSPROF_PID" 2>/dev/null
  [ "$SESSION_MODE" = 1 ] && kill -9 -"$MSPROF_PID" 2>/dev/null
fi
wait "$WATCHDOG" 2>/dev/null || true
bounded_wait "$MSPROF_PID" "${COLLECT_KILL_WAIT_SEC:-30}" || true
fi

# A6.1(2026-10-22 修订): parse 等待上限改为可调——env PARSE_WAIT_SEC 覆盖, 默认 120s。
#   实测大 trace 的 parse 可能 >120s(晚落盘的 CSV 还带时间戳后缀), 固定 120s 会把
#   "仍在写盘"误判为产物缺失(建议大 case 用 PARSE_WAIT_SEC=300)。
#   另: 晚到产物文件名带时间戳(*_instr_exe_<ts>.csv), 产物判读需兼容两种命名。
PARSE_WAIT_SEC_LIMIT="${PARSE_WAIT_SEC:-120}"
PARSE_WAIT="unsupported"
PARSE_WAIT_SEC=0
if [ "$SESSION_MODE" = 1 ]; then
  PW_START=$SECONDS
  PW_DEADLINE=$((PW_START + PARSE_WAIT_SEC_LIMIT))
  while :; do
    _left=$(pgrep -g "$MSPROF_PID" 2>/dev/null | wc -l)
    if [ "$_left" -eq 0 ]; then
      PARSE_WAIT="tree_exited"; break
    fi
    if [ "$SECONDS" -ge "$PW_DEADLINE" ]; then
      PARSE_WAIT="timeout_${PARSE_WAIT_SEC_LIMIT}s"
      warn "parse 子进程树 120s 未退出(剩余 $_left 个进程),按当前落盘状态判读"
      break
    fi
    sleep 3
  done
  PARSE_WAIT_SEC=$((SECONDS - PW_START))
  info "parse 子进程树等待: $PARSE_WAIT（${PARSE_WAIT_SEC}s）"
else
  warn "setsid 不可用,无法跟踪 parse 子进程树,回落 90s 产物轮询"
fi
echo ""
if [ "$TIMEOUT" = "0" ]; then
  if [ "$HARD_CAP_HIT" = true ]; then
    info "全量采集达到硬上限并强制终止，parse 子进程树: $PARSE_WAIT"
  else
    info "全量采集自然结束（无窗口），parse 子进程树: $PARSE_WAIT"
  fi
else
  info "部分采集窗口结束（${TIMEOUT}s），parse 子进程树: $PARSE_WAIT"
fi

# --- 4. 判读两态: complete（产物完整 + 执行完整）/ fail（转策略 B） ---
# 四类产物: *_instr_exe.csv 非空 + *_code_exe.csv 非空 + trace.json + visualize_data.bin
INSTR_CSV=$(find "$OUT" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
CODE_CSV=$(find "$OUT" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)
VIS=$(find "$OUT" -name "visualize_data.bin" -size +0c 2>/dev/null | head -1)
TRACE=$(find "$OUT" -name "trace.json" -size +0c 2>/dev/null | head -1)
CUBE_INSTR=$(find "$OUT" -path "*.cubecore*" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
CUBE_CODE=$(find "$OUT" -path "*.cubecore*" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)
VECTOR_INSTR=$(find "$OUT" -path "*.veccore*" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
VECTOR_CODE=$(find "$OUT" -path "*.veccore*" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)

if [ -z "$INSTR_CSV" ] || [ -z "$CODE_CSV" ] || [ -z "$VIS" ] || [ -z "$TRACE" ] || \
   [ -z "$CUBE_INSTR" ] || [ -z "$CUBE_CODE" ] || [ -z "$VECTOR_INSTR" ] || [ -z "$VECTOR_CODE" ]; then
  # A6: 会话模式下进程组已退出=写盘终结,缺产物即真缺失(不轮询);否则回落 90s 轮询兜底
  if [ "$SESSION_MODE" = 1 ] && [ "$PARSE_WAIT" = "tree_exited" ]; then
    : # no-op: 精确等待已覆盖,直接判读
  else
  # 轮询最多 90s，等后台 parse 落盘(90s 依据: msprof 主进程退出后其 parse 子进程仍异步写 CSV——round5 attn 实测 60s 窗口后落盘导致误判 fail;超过 90s 仍需人工核验)（trace/visualize 最后写盘），避免竞态误判
  for _ in $(seq 1 30); do
    INSTR_CSV=$(find "$OUT" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
    CODE_CSV=$(find "$OUT" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)
    VIS=$(find "$OUT" -name "visualize_data.bin" -size +0c 2>/dev/null | head -1)
    TRACE=$(find "$OUT" -name "trace.json" -size +0c 2>/dev/null | head -1)
    CUBE_INSTR=$(find "$OUT" -path "*.cubecore*" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
    CUBE_CODE=$(find "$OUT" -path "*.cubecore*" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)
    VECTOR_INSTR=$(find "$OUT" -path "*.veccore*" -name "*_instr_exe*.csv" -size +0c 2>/dev/null | head -1)
    VECTOR_CODE=$(find "$OUT" -path "*.veccore*" -name "*_code_exe*.csv" -size +0c 2>/dev/null | head -1)
    [ -n "$INSTR_CSV" ] && [ -n "$CODE_CSV" ] && [ -n "$VIS" ] && [ -n "$TRACE" ] && \
      [ -n "$CUBE_INSTR" ] && [ -n "$CUBE_CODE" ] && [ -n "$VECTOR_INSTR" ] && [ -n "$VECTOR_CODE" ] && break
    sleep 3
  done
  fi
fi

echo ""
# 按“实际存在的核目录”判定需要哪些侧：纯 Vector / 纯 Cube 算子只产一侧，
# 缺的另一侧是 absent（正常），不能当不完整；存在的侧则两张 CSV 必须齐。
CUBE_PRESENT=false
VECTOR_PRESENT=false
[ -n "$(find "$OUT" -path "*.cubecore*" -type f 2>/dev/null | head -1)" ] && CUBE_PRESENT=true
[ -n "$(find "$OUT" -path "*.veccore*" -type f 2>/dev/null | head -1)" ] && VECTOR_PRESENT=true

# complete 同时要求产物齐全与执行未截断。四类文件齐全只证明 artifacts_complete，
# 不能证明窗口 SIGINT 前的部分仿真可以交付；驱动契约中的独立 DONE 行是执行完成证据。
ARTIFACTS_COMPLETE=false
INSTR_OK=false
CODE_OK=false
VIS_OK=false
TRACE_OK=false
CUBE_CSV_OK=false
VECTOR_CSV_OK=false
CUBE_INSTR_OK=false
CUBE_CODE_OK=false
VECTOR_INSTR_OK=false
VECTOR_CODE_OK=false
[ -n "$INSTR_CSV" ] && INSTR_OK=true
[ -n "$CODE_CSV" ] && CODE_OK=true
[ -n "$VIS" ] && VIS_OK=true
[ -n "$TRACE" ] && TRACE_OK=true
[ -n "$CUBE_INSTR" ] && CUBE_INSTR_OK=true
[ -n "$CUBE_CODE" ] && CUBE_CODE_OK=true
[ -n "$VECTOR_INSTR" ] && VECTOR_INSTR_OK=true
[ -n "$VECTOR_CODE" ] && VECTOR_CODE_OK=true
[ -n "$CUBE_INSTR" ] && [ -n "$CUBE_CODE" ] && CUBE_CSV_OK=true
[ -n "$VECTOR_INSTR" ] && [ -n "$VECTOR_CODE" ] && VECTOR_CSV_OK=true
# 存在侧必须完整；两侧都不存在则说明产物异常
SIDE_CSV_OK=true
[ "$CUBE_PRESENT" = true ] && [ "$CUBE_CSV_OK" != true ] && SIDE_CSV_OK=false
[ "$VECTOR_PRESENT" = true ] && [ "$VECTOR_CSV_OK" != true ] && SIDE_CSV_OK=false
[ "$CUBE_PRESENT" != true ] && [ "$VECTOR_PRESENT" != true ] && SIDE_CSV_OK=false
[ "$INSTR_OK" = true ] && [ "$CODE_OK" = true ] && [ "$VIS_OK" = true ] && [ "$TRACE_OK" = true ] \
  && [ "$SIDE_CSV_OK" = true ] && ARTIFACTS_COMPLETE=true

MARKER_SEEN=false
MARKER_WAIT_SECONDS=0
WINDOW_ELAPSED_SECONDS=0
WINDOW_TRIGGER="no_window"
if [ -f "$LOG.watchdog" ]; then
  for _token in $(grep '^STATE ' "$LOG.watchdog" 2>/dev/null | tail -1); do
    case "$_token" in
      marker_seen=*) MARKER_SEEN="${_token#*=}" ;;
      marker_wait_seconds=*) MARKER_WAIT_SECONDS="${_token#*=}" ;;
      window_elapsed_seconds=*) WINDOW_ELAPSED_SECONDS="${_token#*=}" ;;
      window_trigger=*) WINDOW_TRIGGER="${_token#*=}" ;;
    esac
  done
fi

DONE_SEEN=false
grep -qE '^DONE[[:space:]]*$' "$LOG" 2>/dev/null && DONE_SEEN=true
RAW_WINDOW_SIGNAL=false
if [ -f "$LOG.watchdog" ] && grep -qE 'SIGINT sent to app|strategy-c.*cap.*reached' "$LOG.watchdog" 2>/dev/null; then
  RAW_WINDOW_SIGNAL=true
fi
# window_interrupted 只表示破坏执行完整性的中断；原始信号由 window_trigger/日志留痕。
WINDOW_INTERRUPTED=false
if [ "$RAW_WINDOW_SIGNAL" = true ] && [ "$DONE_SEEN" != true ]; then
  WINDOW_INTERRUPTED=true
fi
if [ "$HARD_CAP_HIT" = true ] && [ "$DONE_SEEN" != true ]; then
  WINDOW_INTERRUPTED=true
fi
EXECUTION_COMPLETE="$DONE_SEEN"
CAPTURE_PARTIAL="$WINDOW_INTERRUPTED"
[ "$HARD_CAP_HIT" = true ] && CAPTURE_PARTIAL=true

VERDICT="fail"
FAILURE_REASON=""
if [ "$HARD_CAP_HIT" = true ]; then
  FAILURE_REASON="hard_cap"
elif [ "$ARTIFACTS_COMPLETE" != true ]; then
  FAILURE_REASON="artifacts_incomplete"
elif [ "$WINDOW_INTERRUPTED" = true ] && [ "$DONE_SEEN" != true ]; then
  FAILURE_REASON="partial_capture"
elif [ "$DONE_SEEN" != true ]; then
  FAILURE_REASON="missing_done"
fi
if [ "$ARTIFACTS_COMPLETE" = true ] && [ "$EXECUTION_COMPLETE" = true ] && [ "$HARD_CAP_HIT" != true ]; then
  VERDICT="complete"
fi
CAPTURE_MODE="full"
[ "$CAPTURE_PARTIAL" = true ] && CAPTURE_MODE="partial"
CAPTURE_STRATEGY="windowed"
[ "$TIMEOUT" = "0" ] && CAPTURE_STRATEGY="no_window"
# CANN_VERSION 已在启动采集前由 cann_env.py 固定，三处入口使用同一元数据指纹。

MISSING=""
[ -z "$INSTR_CSV" ] && MISSING="${MISSING} instr_exe.csv"
[ -z "$CODE_CSV" ] && MISSING="${MISSING} code_exe.csv"
[ -z "$TRACE" ]    && MISSING="${MISSING} trace.json"
[ -z "$VIS" ]      && MISSING="${MISSING} visualize_data.bin"
[ "$CUBE_PRESENT" = true ] && [ "$CUBE_CSV_OK" != true ] && MISSING="${MISSING} cube_instr/code_csv"
[ "$VECTOR_PRESENT" = true ] && [ "$VECTOR_CSV_OK" != true ] && MISSING="${MISSING} vector_instr/code_csv"
[ "$CUBE_PRESENT" != true ] && [ "$VECTOR_PRESENT" != true ] && MISSING="${MISSING} 双侧产物均缺失"
if [ "$VERDICT" = "complete" ]; then
  ok "采集成功（verdict=complete，产物齐全且 DONE 已确认）"
  ok "instr_exe: $INSTR_CSV"
  ok "code_exe:  $CODE_CSV"
  ok "trace.json / visualize_data.bin: 已落盘"
else
  err "采集失败（verdict=fail，reason=$FAILURE_REASON，partial=$CAPTURE_PARTIAL）"
  [ -n "$MISSING" ] && err "缺失产物:${MISSING}"
  [ "$DONE_SEEN" != true ] && err "日志中未确认独立 DONE 行，不能证明执行未截断"
  err "排查: ① kernel 是否被 forward 触发（未触发标'未触发'） ② 窗口是否过小（调大 --timeout 重采）"
  err "     ③ 可转策略 B（select_sim_case.py --shrink-spec 收缩复验后重采）；日志尾部: $LOG"
fi

# 成功与失败都落 capture_status.json，给 sim_index 与 archive 提供可机读的失败证据。
cat > "$OUT/capture_status.json" <<EOF
{
  "mode": "${CAPTURE_MODE}",
  "strategy": "${CAPTURE_STRATEGY}",
  "partial": ${CAPTURE_PARTIAL},
  "window_interrupted": ${WINDOW_INTERRUPTED},
  "done_seen": ${DONE_SEEN},
  "artifacts_complete": ${ARTIFACTS_COMPLETE},
  "execution_complete": ${EXECUTION_COMPLETE},
  "timeout_sec": ${TIMEOUT},
  "marker_seen": ${MARKER_SEEN},
  "marker_wait_seconds": ${MARKER_WAIT_SECONDS},
  "window_elapsed_seconds": ${WINDOW_ELAPSED_SECONDS},
  "window_trigger": "${WINDOW_TRIGGER}",
  "hard_cap_hit": ${HARD_CAP_HIT},
  "verdict": "${VERDICT}",
  "failure_reason": "${FAILURE_REASON}",
  "cann_version": "${CANN_VERSION}",
  "soc_version": "${SOC_VERSION}",
  "parse_wait": "${PARSE_WAIT}",
  "parse_wait_seconds": ${PARSE_WAIT_SEC},
  "artifacts": {
    "instr_csv": ${INSTR_OK},
    "code_csv": ${CODE_OK},
    "visualize_data_bin": ${VIS_OK},
    "trace_json": ${TRACE_OK}
  },
  "per_side_csv": {
    "cube": {
      "present": ${CUBE_PRESENT},
      "instr_csv": ${CUBE_INSTR_OK},
      "code_csv": ${CUBE_CODE_OK},
      "complete": ${CUBE_CSV_OK},
      "instr_path": "${CUBE_INSTR}",
      "code_path": "${CUBE_CODE}"
    },
    "vector": {
      "present": ${VECTOR_PRESENT},
      "instr_csv": ${VECTOR_INSTR_OK},
      "code_csv": ${VECTOR_CODE_OK},
      "complete": ${VECTOR_CSV_OK},
      "instr_path": "${VECTOR_INSTR}",
      "code_path": "${VECTOR_CODE}"
    }
  },
  "artifact_paths": {
    "instr_exe": "${INSTR_CSV}",
    "code_exe": "${CODE_CSV}",
    "visualize_data": "${VIS}",
    "trace_json": "${TRACE}"
  }
}
EOF
if [ -s "$OUT/capture_status.json" ]; then
  ok "capture_status: $OUT/capture_status.json（verdict=$VERDICT）"
  [ "$VERDICT" = complete ] && RESULT=0 || RESULT=1
else
  err "capture_status.json 写入失败"
  RESULT=1
fi
if [ -n "$META" ]; then
  if [ -f "$META" ]; then
    cp "$META" "$OUT/collection_meta.json" \
      && ok "关联元数据: $OUT/collection_meta.json"
  else
    warn "--meta 文件不存在，跳过: $META"
  fi
fi

echo ""
[ "$RESULT" -eq 0 ] && ok "完成: $OUT（解析/诊断交回调用方）" || err "失败: $OUT"
exit "$RESULT"
