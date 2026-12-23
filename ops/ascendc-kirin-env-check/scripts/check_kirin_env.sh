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
# Kirin（鸿蒙端侧）平台开发环境只读检查脚本
# 用途：检查宿主机开发前提 / 当前 CANN 包（基础就绪 + atc→omc 与 camodel sim 双能力）/ hdc 设备连接与芯片型号
# 用法：
#   bash check_kirin_env.sh                # 全量检查（含设备段）
#   bash check_kirin_env.sh --skip-device  # 仅宿主机与 CANN 检查
# 退出码：0=主链路就绪（允许提醒项）  1=存在必需项缺失  2=参数错误

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; BLUE='\033[0;34m'; NC='\033[0m'
WARNINGS=0
FAILURES=0
SKIP_DEVICE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --skip-device) SKIP_DEVICE=1 ;;
        -h|--help)
            echo "用法: bash check_kirin_env.sh [--skip-device]"
            exit 0
            ;;
        *)
            echo "✗ 未知参数: $1（仅支持 --skip-device）" >&2
            exit 2
            ;;
    esac
    shift
done

echo "Kirin 平台开发环境检查"
echo "=================================="

version_ge() {
    local -a curr_arr req_arr
    IFS='.' read -r -a curr_arr <<< "$1"
    IFS='.' read -r -a req_arr <<< "$2"
    local i curr req
    for ((i=0; i<${#req_arr[@]}; i++)); do
        curr=${curr_arr[i]:-0}
        req=${req_arr[i]}
        if (( 10#$curr > 10#$req )); then
            return 0
        elif (( 10#$curr < 10#$req )); then
            return 1
        fi
    done
    return 0
}

check_version() {
    local name="$1"; shift
    local req="${!#}"
    local cmd=("${@:1:$#-1}")
    local raw ver
    raw=$("${cmd[@]}" 2>&1 | head -1 || true)
    ver=$(printf '%s\n' "$raw" | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1 || true)
    if [ -z "$ver" ]; then
        echo -e "${RED}✗ $name 未安装${NC}"
        echo -e "  补齐：见 references/kirin-env-guide.md（宿主机前提条件）"
        FAILURES=$((FAILURES + 1))
        return 0
    fi
    if version_ge "$ver" "$req"; then
        echo -e "${GREEN}✓ $name = $ver（要求 >= $req）${NC}"
    else
        echo -e "${RED}✗ $name = $ver，低于要求 $req${NC}"
        echo -e "  补齐：见 references/kirin-env-guide.md（宿主机前提条件）"
        FAILURES=$((FAILURES + 1))
    fi
}

# ---------------------------------------------------------------
# 段 1：开发环境检查（官方前提条件）
# ---------------------------------------------------------------
echo ""
echo -e "${YELLOW}[1/3] 开发环境检查（宿主机前提条件）${NC}"

check_version "python3" python3 --version 3.7.0
check_version "gcc" gcc --version 7.3.0
check_version "cmake" cmake --version 3.16.0

if command -v pigz >/dev/null 2>&1; then
    check_version "pigz（可选，加速打包）" pigz --version 2.4
else
    echo -e "${YELLOW}⚠ pigz 未安装（可选，仅影响打包速度）${NC}"
fi

for tool in dos2unix gawk; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo -e "${GREEN}✓ $tool 可用${NC}"
    else
        echo -e "${RED}✗ $tool 未安装（官方前提条件项）${NC}"
        echo -e "  补齐：见 references/kirin-env-guide.md（宿主机前提条件）"
        FAILURES=$((FAILURES + 1))
    fi
done

GLIBC_VER=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
if [ -n "$GLIBC_VER" ] && version_ge "$GLIBC_VER" 2.34; then
    echo -e "${GREEN}✓ glibc = $GLIBC_VER（要求 >= 2.34）${NC}"
else
    echo -e "${RED}✗ glibc = ${GLIBC_VER:-未知}，低于 2.34（官方前提条件）${NC}"
    FAILURES=$((FAILURES + 1))
fi

echo "--- Python 包（数据生成/模型构造/精度比对）---"
for pkg in numpy onnx; do
    if python3 -c "import $pkg" >/dev/null 2>&1; then
        echo -e "${GREEN}✓ python 包 $pkg 可导入${NC}"
    else
        echo -e "${YELLOW}⚠ python 包 $pkg 不可导入（用例数据生成/ONNX 构造/精度比对需要）${NC}"
        echo -e "  补齐：pip3 install $pkg"
        WARNINGS=$((WARNINGS + 1))
    fi
done

# ---------------------------------------------------------------
# 段 2：当前 CANN 包环境就绪与双能力检查（atc→omc / camodel sim）
# ---------------------------------------------------------------
echo ""
echo -e "${YELLOW}[2/3] CANN 环境与双能力检查（atc→omc / camodel sim）${NC}"

normalize_cann_root() {
    local p="$1" base parent
    while [ "${p%/}" != "$p" ] && [ "$p" != "/" ]; do
        p="${p%/}"
    done
    [ -n "$p" ] || { printf '%s' "$1"; return; }
    base="$(basename "$p")"
    case "$base" in
        x86_64-linux|aarch64-linux|"$(uname -m)-linux")
            parent="$(dirname "$p")"
            if [ -d "$parent/opp" ] || [ -d "$parent/compiler" ] || [ -d "$parent/ccec_compiler" ] \
                || [ -f "$parent/set_env.sh" ] || [ -f "$parent/ascend_toolkit_install.info" ] \
                || [ -f "$parent/ascend_all_cann_install.info" ]; then
                printf '%s' "$parent"
                return
            fi
            ;;
    esac
    printf '%s' "$p"
}

pick_arch_dir() {
    local root="$1" d
    for d in "$root/$(uname -m)-linux" "$root/x86_64-linux" "$root/aarch64-linux"; do
        if [ -d "$d" ]; then
            printf '%s' "$d"
            return
        fi
    done
    printf '%s' "$root"
}

ATC_OK=0
SIM_OK=0
RAW_CANN_ROOT="${ASCEND_HOME_PATH:-}"
while [ "${RAW_CANN_ROOT%/}" != "$RAW_CANN_ROOT" ] && [ "$RAW_CANN_ROOT" != "/" ]; do
    RAW_CANN_ROOT="${RAW_CANN_ROOT%/}"
done
CANN_ROOT="$RAW_CANN_ROOT"

if [ -z "$CANN_ROOT" ] || [ ! -d "$CANN_ROOT" ]; then
    echo -e "${RED}✗ ASCEND_HOME_PATH 未设置或目录不存在（未 source set_env.sh）${NC}"
    FOUND_ENVS=$(find /usr/local/Ascend "$HOME/Ascend" -maxdepth 3 -name set_env.sh 2>/dev/null | head -5 || true)
    if [ -n "$FOUND_ENVS" ]; then
        echo "  检测到候选 set_env.sh，请先 source 后重跑本脚本："
        while IFS= read -r env_line; do
            [ -n "$env_line" ] && echo "    source $env_line"
        done <<< "$FOUND_ENVS"
    else
        echo "  补齐：安装含完整 opp 与目标平台 simulator 的 CANN 包并 source <安装目录>/set_env.sh（见 references/kirin-env-guide.md）"
    fi
    FAILURES=$((FAILURES + 1))
else
    CANN_ROOT=$(normalize_cann_root "$RAW_CANN_ROOT")
    if [ "$CANN_ROOT" != "$RAW_CANN_ROOT" ]; then
        echo -e "${BLUE}ℹ 检测到 ASCEND_HOME_PATH 指向架构子目录，已归一化至包根: $CANN_ROOT${NC}"
        ARCH_DIR="$RAW_CANN_ROOT"
    else
        ARCH_DIR=$(pick_arch_dir "$CANN_ROOT")
    fi

    MISS=""
    INFO=$(find "$CANN_ROOT" -maxdepth 2 \( -name "ascend_toolkit_install.info" -o -name "ascend_all_cann_install.info" \) 2>/dev/null | head -1 || true)
    [ -n "$INFO" ] || MISS="$MISS 安装信息文件(*install.info)"
    { [ -d "$ARCH_DIR/bin" ] || [ -d "$CANN_ROOT/bin" ]; } || MISS="$MISS bin/"
    { [ -d "$ARCH_DIR/lib64" ] || [ -d "$CANN_ROOT/lib64" ]; } || MISS="$MISS lib64/"
    { [ -d "$CANN_ROOT/ccec_compiler" ] || [ -d "$ARCH_DIR/ccec_compiler" ]; } || MISS="$MISS ccec_compiler/"
    if [ -z "$MISS" ]; then
        BASE_DETAIL="${GREEN}✓（安装信息文件 + bin/lib64/ccec_compiler 齐备）${NC}"
    else
        BASE_DETAIL="${RED}✗（缺:$MISS）→ 组件定位/编译入口将失败${NC}"
        FAILURES=$((FAILURES + 1))
    fi

    # 能力项 1：atc→omc 转换
    ATC_BIN=""
    for c in "$ARCH_DIR/bin/atc" "$CANN_ROOT/bin/atc"; do
        if [ -x "$c" ]; then
            ATC_BIN="$c"
            break
        fi
    done
    OPP_DIR="$ARCH_DIR/opp"
    [ -d "$OPP_DIR" ] || OPP_DIR="$CANN_ROOT/opp"
    OPP_BASE="$OPP_DIR"
    [ -d "$OPP_DIR/built-in" ] && OPP_BASE="$OPP_DIR/built-in"

    ATC_SRC_WARN=""
    PATH_ATC=$(command -v atc 2>/dev/null || true)
    if [ -n "$PATH_ATC" ] && [ -n "$ATC_BIN" ]; then
        PATH_ATC_REAL="$(readlink -f "$PATH_ATC" 2>/dev/null || printf '%s' "$PATH_ATC")"
        ATC_BIN_REAL="$(readlink -f "$ATC_BIN" 2>/dev/null || printf '%s' "$ATC_BIN")"
        if [ "$PATH_ATC_REAL" != "$ATC_BIN_REAL" ]; then
            ATC_SRC_WARN="PATH 中 atc（$PATH_ATC）与当前 CANN 包（$ATC_BIN）不同源，atc 可能报 E20002，请重新 source $CANN_ROOT/set_env.sh"
            WARNINGS=$((WARNINGS + 1))
        fi
    fi

    OPP_SRC_WARN=""
    if [ -n "${ASCEND_OPP_PATH:-}" ]; then
        ENV_OPP_REAL="$(readlink -f "$ASCEND_OPP_PATH" 2>/dev/null || printf '%s' "$ASCEND_OPP_PATH")"
        OPP_DIR_REAL="$(readlink -f "$OPP_DIR" 2>/dev/null || printf '%s' "$OPP_DIR")"
        if [ "$ENV_OPP_REAL" != "$OPP_DIR_REAL" ]; then
            OPP_SRC_WARN="ASCEND_OPP_PATH=$ASCEND_OPP_PATH 与当前 CANN 包同源 opp（$OPP_DIR）不一致，atc 可能报 E20002，请重新 source $CANN_ROOT/set_env.sh"
            WARNINGS=$((WARNINGS + 1))
        fi
    fi

    MISSING_OPP=""
    if ! { [ -d "$OPP_BASE/op_graph" ] || [ -d "$OPP_BASE/op_proto" ] \
        || [ -d "$OPP_DIR/op_graph" ] || [ -d "$OPP_DIR/op_proto" ]; }; then
        MISSING_OPP="$MISSING_OPP op_graph/op_proto"
    fi
    for d in op_impl framework; do
        if ! { [ -d "$OPP_BASE/$d" ] || [ -d "$OPP_DIR/$d" ]; }; then
            MISSING_OPP="$MISSING_OPP $d"
        fi
    done

    if [ -n "$ATC_BIN" ] && [ -z "$MISSING_OPP" ]; then
        ATC_OK=1
        ATC_DETAIL="${GREEN}atc ✓（$ATC_BIN）| opp 完整（$OPP_BASE 下 op_graph/op_proto、op_impl、framework 齐备）${NC}"
    elif [ -n "$ATC_BIN" ] && [ -n "$MISSING_OPP" ]; then
        ATC_DETAIL="${RED}atc 可执行但 opp 不完整（$OPP_BASE 缺:$MISSING_OPP）→ atc 转 omc 将报 E20002（FE 初始化失败）${NC}"
    else
        ATC_DETAIL="${RED}atc 不可用（未找到可执行 bin/atc）${NC}"
    fi

    # 能力项 2：camodel sim 直调
    SIM_LIBS=0
    SIM_SHELL=0
    SIM_NAMES=""
    for platdir in "$ARCH_DIR"/simulator/*/; do
        [ -d "$platdir" ] || continue
        SIMLIB="${platdir%/}/lib"
        [ -f "$SIMLIB/libruntime_camodel.so" ] || continue
        SIM_LIBS=$((SIM_LIBS + 1))
        SIM_NAMES="$SIM_NAMES $(basename "${platdir%/}")"
        [ -f "$SIMLIB/libascendcl.so" ] && SIM_SHELL=$((SIM_SHELL + 1))
    done

    if [ "$SIM_LIBS" -gt 0 ] && [ "$SIM_SHELL" -ge "$SIM_LIBS" ]; then
        SIM_OK=1
        SIM_DETAIL="${GREEN}camodel sim ✓（$SIM_LIBS 个 simulator:${SIM_NAMES}，含 camodel 版 libascendcl.so 壳）${NC}"
    elif [ "$SIM_LIBS" -gt 0 ]; then
        SIM_DETAIL="${RED}simulator 存在但缺 camodel 版 libascendcl.so 壳（$SIM_SHELL/$SIM_LIBS）→ 直调将报 aclInit 500000${NC}"
    else
        SIM_DETAIL="${YELLOW}无 Kirin simulator 目录${NC}"
    fi

    echo "CANN 包: $CANN_ROOT"
    echo -e "  [基础就绪]     $BASE_DETAIL"
    echo -e "  [atc→omc]      $ATC_DETAIL"
    [ -n "$ATC_SRC_WARN" ] && echo -e "  ${YELLOW}⚠ $ATC_SRC_WARN${NC}"
    [ -n "$OPP_SRC_WARN" ] && echo -e "  ${YELLOW}⚠ $OPP_SRC_WARN${NC}"
    echo -e "  [camodel sim]  $SIM_DETAIL"

    if [ "$ATC_OK" -eq 0 ]; then
        echo "  缺什么：完整 opp（op_graph/op_proto、op_impl、framework）或 atc → 不可用功能：atc 转 omc → 补齐：安装完整 CANN 包（见 references/kirin-env-guide.md）"
        FAILURES=$((FAILURES + 1))
    fi
    if [ "$SIM_OK" -eq 0 ]; then
        echo "  缺什么：含 camodel libascendcl.so 壳的 simulator → 不可用功能：camodel sim 直调（ST/UT 仿真）→ 补齐：更换含目标平台 simulator 的 CANN 包"
        WARNINGS=$((WARNINGS + 1))
    fi

    echo "--- GLIBCXX 运行时 ---"
    GXX_BIN=$(command -v g++ 2>/dev/null || true)
    if [ -n "$GXX_BIN" ] && [ -x "$GXX_BIN" ]; then
        LIBSTDCPP=$("$GXX_BIN" -print-file-name=libstdc++.so.6 2>/dev/null || true)
        SYS_GLIBCXX=$(strings "$LIBSTDCPP" 2>/dev/null </dev/null | grep -oE 'GLIBCXX_3\.4\.[0-9]+' | sort -uV | tail -1 || true)
        if [ -n "$SYS_GLIBCXX" ]; then
            REQ_GLIBCXX=""
            if command -v readelf >/dev/null 2>&1; then
                for lib in "$ARCH_DIR"/simulator/*/lib/libruntime_camodel.so; do
                    [ -f "$lib" ] || continue
                    v=$(readelf -V "$lib" 2>/dev/null | grep -oE 'GLIBCXX_3\.4\.[0-9]+' | sort -uV | tail -1 || true)
                    if [ -n "$v" ]; then
                        REQ_GLIBCXX=$(printf '%s\n%s\n' "$REQ_GLIBCXX" "$v" | grep -v '^$' | sort -uV | tail -1 || true)
                    fi
                done
            fi
            if [ -n "$REQ_GLIBCXX" ] && version_ge "${SYS_GLIBCXX#GLIBCXX_}" "${REQ_GLIBCXX#GLIBCXX_}"; then
                echo -e "${GREEN}✓ 系统 libstdc++ ${SYS_GLIBCXX} >= simulator 所需 ${REQ_GLIBCXX}${NC}"
            elif [ -n "$REQ_GLIBCXX" ]; then
                echo -e "${YELLOW}⚠ 系统 libstdc++ ${SYS_GLIBCXX} < simulator 所需 ${REQ_GLIBCXX}：camodel 直调需 LD_PRELOAD 满足该符号的 libstdc++（见 references/kirin-env-guide.md）${NC}"
                WARNINGS=$((WARNINGS + 1))
            else
                echo -e "${GREEN}✓ 系统 libstdc++ 最高 ${SYS_GLIBCXX}（未从 simulator 库解析到更高需求）${NC}"
            fi
        else
            echo -e "${YELLOW}⚠ 无法探测系统 libstdc++；camodel 直调若报 GLIBCXX not found，用 LD_PRELOAD 提供所需符号${NC}"
            WARNINGS=$((WARNINGS + 1))
        fi
    else
        echo -e "${YELLOW}⚠ 未找到 g++，跳过 GLIBCXX 自动探测${NC}"
        WARNINGS=$((WARNINGS + 1))
    fi
fi

# ---------------------------------------------------------------
# 段 3：设备检查（委托 tool-hdc；--skip-device 可跳过）
# ---------------------------------------------------------------
echo ""
echo -e "${YELLOW}[3/3] 设备检查（hdc）${NC}"
if [ "$SKIP_DEVICE" -eq 1 ]; then
    echo "（--skip-device，跳过）"
else
    HDC_BIN=$(command -v hdc 2>/dev/null || true)
    if [ -z "$HDC_BIN" ]; then
        echo -e "${YELLOW}⚠ 未在 PATH 找到 hdc，设备检查项标记为待确认（定位与自检见 tool-hdc skill）${NC}"
        WARNINGS=$((WARNINGS + 1))
    else
        TARGETS=$("$HDC_BIN" list targets 2>/dev/null | tr -d '\r' | grep -vE '^[[:space:]]*$|\[Empty\]|^\[|^total' || true)
        if [ -z "$TARGETS" ]; then
            echo -e "${YELLOW}⚠ hdc 可用但无设备在线（hdc list targets 为空）——请检查设备连接与授权（详见 tool-hdc skill）${NC}"
            WARNINGS=$((WARNINGS + 1))
        else
            DEV_COUNT=$(printf '%s\n' "$TARGETS" | wc -l | tr -d ' ')
            echo -e "${GREEN}✓ 设备在线（共 ${DEV_COUNT} 台）: $(printf '%s' "$TARGETS" | tr '\n' ' ')${NC}"
            if [ "$DEV_COUNT" -gt 1 ]; then
                echo -e "${YELLOW}⚠ 检测到多台设备在线，请通过 hdc -t <connect-key> shell \"hidumper -c base\" 显式指定目标设备查询芯片型号${NC}"
                WARNINGS=$((WARNINGS + 1))
            else
                SN="$TARGETS"
                HID=$("$HDC_BIN" -t "$SN" shell "hidumper -c base" 2>/dev/null | tr -d '\r' || true)
                CHIP=$(printf '%s\n' "$HID" | grep -oE 'ohos\.boot\.(hardware|chiptype)=[A-Za-z0-9_-]+' | head -1 | cut -d'=' -f2 || true)
                PNAME=$(printf '%s\n' "$HID" | grep -m1 "MarketName" | awk -F': ' '{print $2}' || true)
                PMODEL=$(printf '%s\n' "$HID" | grep -m1 "ProductModel" | awk -F': ' '{print $2}' || true)
                [ -n "$PNAME" ] || PNAME=$("$HDC_BIN" -t "$SN" shell param get const.product.name 2>/dev/null | tr -d '\r\n' || true)
                [ -n "$PMODEL" ] || PMODEL=$("$HDC_BIN" -t "$SN" shell param get const.product.model 2>/dev/null | tr -d '\r\n' || true)
                echo "  设备型号: ${PNAME:-未知} / ${PMODEL:-未知}（SN=$SN）"
                if [ -n "$CHIP" ]; then
                    echo -e "  ${GREEN}✓ 芯片型号（hidumper -c base）: ${CHIP}${NC}"
                else
                    echo -e "  ${BLUE}芯片型号：未从 hidumper 自动提取到 ohos.boot.hardware/chiptype，请人工核对或由用户指定${NC}"
                fi
            fi
        fi
    fi
fi

# ---------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------
echo ""
echo "=================================="
echo "检查结果"
echo "  双能力状态: atc→omc=$([ "$ATC_OK" -eq 1 ] && echo ✓ || echo ✗) | camodel sim=$([ "$SIM_OK" -eq 1 ] && echo ✓ || echo ✗)"
echo "  失败 $FAILURES 项 / 提醒 $WARNINGS 项"
if [ "$FAILURES" -gt 0 ]; then
    echo -e "${RED}✗ 存在缺失项，按上述「缺什么→不可用功能→补齐方式」处理${NC}"
    exit 1
elif [ "$WARNINGS" -gt 0 ]; then
    echo -e "${YELLOW}⚠ 主链路可用，存在提醒项${NC}"
else
    echo -e "${GREEN}✓ Kirin 开发环境检查通过${NC}"
fi
exit 0
