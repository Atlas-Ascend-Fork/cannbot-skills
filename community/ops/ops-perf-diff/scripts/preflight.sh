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
# preflight.sh - 检查 cannbot 自带 ops-profiling 与 CANN 环境是否可用
#
# 本 skill 不自带采集实现，采集全部复用 ops-profiling。
# 退出码：ops-profiling 可用为 0，不可用为 1。
#
# CANN 发现优先级（个人安装优先，系统安装兜底）：
#   1. 显式 $ASCEND_HOME_PATH / $ASCEND_CUSTOM_PATH
#   2. $HOME/Ascend/ascend-toolkit、$HOME/Ascend/cann、$HOME/Ascend/cann-*（版本从新到旧）
#   3. /usr/local/Ascend/ascend-toolkit、/usr/local/Ascend/cann、/usr/local/Ascend/cann-*
# 对每个候选 source 其 set_env.sh 解析真实 ASCEND_HOME_PATH，并用
#   lib64/libhccl.so、lib64/libopapi.so、bin/msprof
# 判定是否“完整安装”；优先选完整安装。npu-smi 视为可选（缺失不阻塞）。
#
# Usage:
#   bash preflight.sh            # 人类可读
#   bash preflight.sh --json     # 机器可读
# ----------------------------------------------------------------------------------------------------------

set -uo pipefail

JSON=0
[[ "${1:-}" == "--json" ]] && JSON=1

have() { command -v "$1" >/dev/null 2>&1; }

json_escape() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    printf '%s' "$s"
}

# ---- 基础工具 ----
GIT=$(have git && echo ok || echo missing)
PYTHON=$(have python3 && echo ok || echo missing)

# ---- CANN 候选 ----
declare -a CANDS=()
add_cand() { [[ -n "${1:-}" ]] && CANDS+=("$1"); }

# ---- CANN 候选：按“内容”识别 CANN 根，不依赖目录名 ----
declare -a CANDS=()
add_cand() { [[ -n "${1:-}" ]] && CANDS+=("$1"); }

# 目录 d 本身是否是 CANN 根：能定位 set_env.sh，且有 CANN 标志（不限目录名）
add_if_cann() {
    local d="$1"
    [[ -n "$d" && -d "$d" ]] || return 0
    local s=""
    for x in "$d/set_env.sh" "$d/ascend-toolkit/set_env.sh" "$d/latest/set_env.sh"; do
        [[ -f "$x" ]] && { s="$x"; break; }
    done
    [[ -n "$s" ]] || return 0
    if [[ -d "$d/compiler" || -d "$d/opp" || -f "$d/lib64/libascendcl.so" \
          || -d "$d/runtime" || -d "$d/$(uname -m)-linux" || -x "$d/bin/msprof" ]]; then
        add_cand "$d"
    fi
}

# 扫描一个 base 目录：常见布局 + 有限深度内容搜索（用户目录命名任意也能发现）
scan_base() {
    local base="$1"
    [[ -d "$base" ]] || return 0
    add_if_cann "$base"
    add_if_cann "$base/ascend-toolkit"
    add_if_cann "$base/Ascend"
    add_if_cann "$base/Ascend/ascend-toolkit"
    add_if_cann "$base/cann"
    local p
    while IFS= read -r p; do add_if_cann "$p"; done < <(
        ls -d "$base"/cann* "$base"/ascend* "$base"/Ascend/cann* \
              "$base"/*/ascend-toolkit "$base"/*/cann* "$base"/*/ascend* 2>/dev/null | sort -Vr)
    while IFS= read -r s; do add_if_cann "$(dirname "$s")"; done < <(
        timeout 5 find "$base" -maxdepth 3 -name set_env.sh -type f 2>/dev/null | sort -Vr)
}

# 1) 显式环境（任意安装路径优先；含官方常用变量）
add_cand "${ASCEND_HOME_PATH:-}"
add_cand "${ASCEND_TOOLKIT_HOME:-}"
add_cand "${ASCEND_CUSTOM_PATH:-}"
if [[ -n "${ASCEND_OPP_PATH:-}" ]]; then
    _opp="${ASCEND_OPP_PATH%/}"
    [[ "$(basename "$_opp")" == "opp" ]] && add_cand "$(dirname "$_opp")"
fi
# 2) 从 PATH 上的 CANN 工具反推安装根（覆盖任意目录名）
for _t in msprof atc ccec ascendcc; do
    _tp="$(command -v "$_t" 2>/dev/null)" || continue
    _d="$(dirname "$_tp")"
    add_if_cann "$_d"
    _d="$(dirname "$_d")"; add_if_cann "$_d"
    _d="$(dirname "$_d")"; add_if_cann "$_d"
done
# 3) “我自己的” home（按身份优先级）：当前用户 -> sudo 用户 -> 仓库/PWD 属主 -> PWD 所属用户
user_home() {
    local u="$1" h
    h="$(getent passwd "$u" 2>/dev/null | cut -d: -f6)"
    if [[ -n "$h" ]]; then printf '%s' "$h"; else printf '/home/%s' "$u"; fi
}
declare -a PERS_HOMES=()
add_home() {
    local h="${1:-}"
    [[ -n "$h" && -d "$h" ]] || return 0
    local r; r="$(readlink -f "$h" 2>/dev/null || echo "$h")"
    local e
    for e in "${PERS_HOMES[@]}"; do [[ "$e" == "$r" ]] && return 0; done
    PERS_HOMES+=("$r")
}
add_home "$HOME"
[[ -n "${SUDO_USER:-}" ]] && add_home "$(user_home "$SUDO_USER")"
REPO_ROOT="$(git -C "$PWD" rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -n "$REPO_ROOT" ]]; then
    _u="$(stat -c '%U' "$REPO_ROOT" 2>/dev/null || true)"
    [[ -n "$_u" && "$_u" != "root" ]] && add_home "$(user_home "$_u")"
fi
_u="$(stat -c '%U' "$PWD" 2>/dev/null || true)"
[[ -n "$_u" && "$_u" != "root" ]] && add_home "$(user_home "$_u")"
WS_USER=""
case "$PWD" in /home/*) _p="${PWD#/home/}"; WS_USER="${_p%%/*}" ;; esac
[[ -n "$WS_USER" ]] && add_home "$(user_home "$WS_USER")"
for _h in "${PERS_HOMES[@]}"; do scan_base "$_h"; done

# 4) 常见系统/工具根（仍按内容识别；不跨用户乱扫）
for _b in /usr/local/Ascend /usr/local /opt /data; do scan_base "$_b"; done

# 解析候选目录对应的 set_env.sh
setenv_of() {
    local c="$1"
    for s in "$c/set_env.sh" "$c/ascend-toolkit/set_env.sh" "$c/latest/set_env.sh"; do
        [[ -f "$s" ]] && { printf '%s' "$s"; return 0; }
    done
    return 1
}

# 在子 shell 中 source set_env 得到真实 home，避免污染当前 shell
resolve_home() {
    local setenv="$1"
    bash -c 'source "$1" >/dev/null 2>&1; printf "%s" "${ASCEND_HOME_PATH:-}"' _ "$setenv" 2>/dev/null
}

# 输出缺失的关键文件（逗号分隔），空表示完整
missing_of() {
    local home="$1"
    local -a miss=()
    [[ -e "$home/lib64/libhccl.so"  ]] || miss+=("libhccl.so")
    [[ -e "$home/lib64/libopapi.so" ]] || miss+=("libopapi.so")
    [[ -x "$home/bin/msprof"        ]] || miss+=("bin/msprof")
    local IFS=,
    printf '%s' "${miss[*]}"
}

CANN_HOME=""
CANN_SETENV=""
CANN_COMPLETE="false"
CANN_MISSING=""
CANN_FALLBACK_MISSING=""
declare -A SEEN=()

for c in "${CANDS[@]}"; do
    [[ -n "$c" && -d "$c" ]] || continue
    setenv="$(setenv_of "$c" 2>/dev/null || true)"
    if [[ -n "$setenv" ]]; then
        home=$(resolve_home "$setenv")
        [[ -n "$home" ]] || home="$c"
    else
        home="$c"
    fi
    # 去重（按真实安装目录）
    real=$(readlink -f "$home" 2>/dev/null || echo "$home")
    [[ -n "${SEEN[$real]:-}" ]] && continue
    SEEN[$real]=1

    miss=$(missing_of "$home")
    if [[ -z "$miss" ]]; then
        CANN_HOME="$home"; CANN_SETENV="$setenv"; CANN_COMPLETE="true"; CANN_MISSING=""
        break
    else
        # 记录第一个“存在但不完整”的候选，作为兜底
        if [[ -z "$CANN_FALLBACK_MISSING" ]]; then
            CANN_HOME="$home"; CANN_SETENV="$setenv"; CANN_COMPLETE="false"; CANN_FALLBACK_MISSING="$miss"
        fi
    fi
done

if [[ "$CANN_COMPLETE" != "true" ]]; then
    CANN_MISSING="$CANN_FALLBACK_MISSING"
fi

# ---- msprof（优先所选 CANN，其次 PATH）----
MSPROF="missing"; MSPROF_PATH=""
if [[ -n "$CANN_HOME" && -x "$CANN_HOME/bin/msprof" ]]; then
    MSPROF="ok"; MSPROF_PATH="$CANN_HOME/bin/msprof"
elif have msprof; then
    MSPROF="ok"; MSPROF_PATH="$(command -v msprof)"
fi
NPU_SMI=$(have npu-smi && echo ok || echo "optional-missing")

# ---- 设备与 soc（best-effort）----
declare -a DEVICES=()
while IFS= read -r d; do DEVICES+=("$d"); done < <(compgen -G '/dev/davinci[0-9]*' | sort -V)
DEVICE_PRESENT=$([[ ${#DEVICES[@]} -gt 0 ]] && echo true || echo false)

SOC=""
DEVPATH=/usr/local/Ascend/driver/device
if [[ -d "$DEVPATH" ]]; then
    img=$(ls "$DEVPATH"/ascend_*_device_config.bin 2>/dev/null | head -1)
    if [[ -n "$img" ]]; then
        base=$(basename "$img")
        tok=${base#ascend_}; tok=${tok%%_*}
        case "$tok" in
            910) if [[ "$base" == *910_93* ]]; then SOC="ascend910_93"; else SOC="ascend910b"; fi ;;
            310) SOC="ascend310p" ;;
            *)   SOC="ascend${tok}" ;;
        esac
    fi
fi

# ---- ops-profiling 定位 ----
PERF_SKILL="missing"
PERF_SKILL_DIR=""
PERF_RUNNER=""
for candidate in \
    "${OPS_PROFILING_DIR:-}" \
    "${TOOL_PERF_COLLECT_DIR:-}" \
    "${CANNBOT_REPO_PATH:-}/ops/ops-profiling" \
    "$HOME/.cannbot/repo/ops/ops-profiling" \
    "$PWD/.opencode/skills/ops-profiling" \
    "$PWD/.agents/skills/ops-profiling" \
    "$PWD/.claude/skills/ops-profiling" \
    "$HOME/.config/opencode/skills/ops-profiling" \
    "$HOME/.config/opencode/skills/tool-perf-collect" \
    "$HOME/.opencode/skills/tool-perf-collect"
do
    [[ -n "$candidate" ]] || continue
    if [[ -f "$candidate/scripts/msprof_profile_run.sh" ]]; then
        PERF_SKILL_DIR="$candidate"
        PERF_RUNNER="$candidate/scripts/msprof_profile_run.sh"
        PERF_SKILL="$(basename "$candidate")"
        break
    fi
done

STANDARD_SUPPORT="missing"
if [[ -n "$PERF_SKILL_DIR" && -f "$PERF_SKILL_DIR/scripts/collect_perf_application.py" ]]; then
    STANDARD_SUPPORT="ok"
fi

# ops-profiling 可用性与采集工具是否就绪分开表达
OK=1
[[ "$PYTHON" == "ok" && "$GIT" == "ok" && "$PERF_SKILL" != "missing" ]] && OK=0
CANN_OK=$([[ "$CANN_COMPLETE" == "true" && "$MSPROF" == "ok" ]] && echo true || echo false)

# 逗号/数组序列化为 JSON 片段
json_str_array() {
    local first=1
    printf '['
    for v in "$@"; do
        [[ -z "$v" ]] && continue
        [[ $first -eq 1 ]] || printf ', '
        first=0
        printf '"%s"' "$(json_escape "$v")"
    done
    printf ']'
}

if [[ $JSON -eq 1 ]]; then
    printf '{\n'
    printf '  "schema_version": 1,\n'
    printf '  "ok": %s,\n' "$([[ $OK -eq 0 ]] && echo true || echo false)"
    printf '  "cann_ok": %s,\n' "$CANN_OK"
    printf '  "tools": {\n'
    printf '    "git": "%s",\n' "$GIT"
    printf '    "python3": "%s",\n' "$PYTHON"
    printf '    "msprof": "%s",\n' "$MSPROF"
    printf '    "msprof_path": "%s",\n' "$(json_escape "$MSPROF_PATH")"
    printf '    "npu_smi": "%s"\n' "$NPU_SMI"
    printf '  },\n'
    printf '  "cann": {\n'
    printf '    "ascend_home_path": "%s",\n' "$(json_escape "$CANN_HOME")"
    printf '    "set_env": "%s",\n' "$(json_escape "$CANN_SETENV")"
    printf '    "complete": %s,\n' "$CANN_COMPLETE"
    printf '    "missing": "%s",\n' "$(json_escape "$CANN_MISSING")"
    printf '    "soc": "%s",\n' "$(json_escape "$SOC")"
    printf '    "device_present": %s,\n' "$DEVICE_PRESENT"
    printf '    "devices": %s\n' "$(json_str_array "${DEVICES[@]}")"
    printf '  },\n'
    printf '  "perf_skill": "%s",\n' "$(json_escape "$PERF_SKILL")"
    printf '  "perf_skill_dir": "%s",\n' "$(json_escape "$PERF_SKILL_DIR")"
    printf '  "perf_skill_runner": "%s",\n' "$(json_escape "$PERF_RUNNER")"
    printf '  "standard_timing_support": "%s"\n' "$STANDARD_SUPPORT"
    printf '}\n'
    exit $OK
fi

printf '%-26s %s\n' "git"                     "$GIT"
printf '%-26s %s\n' "python3"                 "$PYTHON"
printf '%-26s %s\n' "msprof"                  "$MSPROF${MSPROF_PATH:+ ($MSPROF_PATH)}"
printf '%-26s %s\n' "npu-smi"                 "$NPU_SMI"
printf '%-26s %s\n' "CANN home"               "${CANN_HOME:-<none>}"
printf '%-26s %s\n' "CANN set_env"            "${CANN_SETENV:-<none>}"
printf '%-26s %s\n' "CANN complete"           "$CANN_COMPLETE${CANN_MISSING:+ (missing: $CANN_MISSING)}"
printf '%-26s %s\n' "soc"                     "${SOC:-<unknown>}"
printf '%-26s %s\n' "device present"          "$DEVICE_PRESENT${DEVICES[*]:+ (${DEVICES[*]})}"
printf '%-26s %s\n' "ops-profiling"           "$PERF_SKILL"
printf '%-26s %s\n' "ops-profiling dir"       "$PERF_SKILL_DIR"
printf '%-26s %s\n' "standard timing support" "$STANDARD_SUPPORT"

if [[ "$CANN_COMPLETE" != "true" ]]; then
    echo "" >&2
    if [[ -z "$CANN_HOME" ]]; then
        echo "[WARN] 未发现任何 CANN 安装。" >&2
    else
        echo "[WARN] 选中的 CANN 不完整：$CANN_HOME（缺: $CANN_MISSING）。" >&2
        echo "       请优先使用个人安装（如 \$HOME/Ascend/cann-*），或 source 完整安装的 set_env.sh。" >&2
    fi
fi

if [[ -n "$CANN_SETENV" ]]; then
    echo ""
    echo "[INFO] 后续构建/采集请先执行:  source \"$CANN_SETENV\""
fi

if [[ $OK -ne 0 ]]; then
    echo "" >&2
    echo "[ERROR] 未找到 ops-profiling。本 skill 依赖 cannbot 自带的 ops-profiling，请确认：" >&2
    echo "  - 已安装 cannbot（默认仓库路径 ~/.cannbot/repo）" >&2
    echo "  - 安装性能 bundle: install-helper install ops-perf-optimize-skills" >&2
    echo "  - 或设置 OPS_PROFILING_DIR / CANNBOT_REPO_PATH" >&2
else
    echo ""
    echo "[OK] 采集后端: $PERF_SKILL ($PERF_SKILL_DIR)"
fi
exit $OK
