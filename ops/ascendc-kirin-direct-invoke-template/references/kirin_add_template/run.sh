#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
export PRINT_TIK_MEM_ACCESS=FALSE

CURRENT_DIR=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
); cd $CURRENT_DIR

declare -A VersionMap
#kirin
VersionMap["KirinX90"]="KirinX90"
VersionMap["Kirin9030"]="Kirin9030"
#迁移算子修改点：FILE_NAME控制编译获得的二进制名
FILE_NAME="add"

RUN_MODE=""
SOC_VERSION=""
ASCEND_INSTALL_PATH=""

while [ $# -gt 0 ]; do
    case "$1" in
    -r | --run-mode)
        if [ $# -lt 2 ]; then
            echo "[ERROR] Missing value for option: $1"
            exit 1
        fi
        RUN_MODE="$2"
        shift 2
        ;;
    --run-mode=*)
        RUN_MODE="${1#*=}"
        shift
        ;;
    -v | --soc-version)
        if [ $# -lt 2 ]; then
            echo "[ERROR] Missing value for option: $1"
            exit 1
        fi
        SOC_VERSION="$2"
        shift 2
        ;;
    --soc-version=*)
        SOC_VERSION="${1#*=}"
        shift
        ;;
    -i | --install-path)
        if [ $# -lt 2 ]; then
            echo "[ERROR] Missing value for option: $1"
            exit 1
        fi
        ASCEND_INSTALL_PATH="$2"
        shift 2
        ;;
    --install-path=*)
        ASCEND_INSTALL_PATH="${1#*=}"
        shift
        ;;
    --)
        shift
        break
        ;;
    *)
        echo "[ERROR] Unexpected option: $1"
        break
        ;;
    esac
done

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_TOOLKIT_HOME" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_TOOLKIT_HOME
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi


if [[ " ${!VersionMap[*]} " != *" $SOC_VERSION "* ]]; then
    echo "ERROR: SOC_VERSION should be in [${!VersionMap[*]}]"
    exit -1
fi
_SOC_VERSION=${VersionMap[$SOC_VERSION]}

if [[ "$_SOC_VERSION" == Kirin* ]]; then
    CORE_TYPE="AiCore"
fi

RUN_MODE_LIST="cpu sim npu"
if [[ " $RUN_MODE_LIST " != *" $RUN_MODE "* ]]; then
    echo "ERROR: RUN_MODE error, This sample only support specify cpu, sim or npu!"
    exit -1
fi

#cpu暂不支持
if [ "${RUN_MODE}" = "cpu" ] && [[ "$_SOC_VERSION" == Kirin* ]]; then
    echo "Kirin Soc Currently not support cpu!"
    exit -1
fi


# in case of running op in simulator, use stub so instead
if [ "${RUN_MODE}" = "sim" ]; then
    export LD_LIBRARY_PATH=$_ASCEND_INSTALL_PATH/x86_64-linux/simulator/${_SOC_VERSION}/lib:$LD_LIBRARY_PATH
    CAMODEL_LOG_PATH_DEFAULT=0
    if [ -z "${CAMODEL_LOG_PATH:-}" ]; then
        export CAMODEL_LOG_PATH=./sim_log
        CAMODEL_LOG_PATH_DEFAULT=1
    fi
    # 仅在脚本使用默认 ./sim_log 时自动清理；外部传入的 CAMODEL_LOG_PATH 由调用方管理，避免误删共享目录
    if [ "${CAMODEL_LOG_PATH_DEFAULT}" = "1" ] && [ -d "${CAMODEL_LOG_PATH}" ]; then
        find "${CAMODEL_LOG_PATH}" -mindepth 1 -delete
    fi
    mkdir -p "${CAMODEL_LOG_PATH}"
fi

set -e
for path in build *_cpu *_sim *_npu cceprint npuchk *.vcd; do
    if [ -e "${path}" ] || [ -L "${path}" ]; then
        find "${path}" -delete
    fi
done

if [ -d build ]; then
    find build -mindepth 1 -delete
fi
mkdir -p build
cmake -B build \
    -Dsmoke_testcase=${FILE_NAME} \
    -DASCEND_PRODUCT_TYPE=${_SOC_VERSION} \
    -DASCEND_CORE_TYPE=${CORE_TYPE} \
    -DASCEND_RUN_MODE=${RUN_MODE} \
    -DASCEND_INSTALL_PATH=${_ASCEND_INSTALL_PATH}
cmake --build build --target ${FILE_NAME}_${RUN_MODE}
if [ $? -ne 0 ]; then
    echo "ERROR: compile op on failed!"
    exit -1
fi
echo "INFO: compile op on ${RUN_MODE} succeed!"

mkdir -p input output
find input output -maxdepth 1 -type f -name '*.bin' -delete
python3 scripts/gen_data.py

if [[ "$_SOC_VERSION" == Kirin* ]]; then
#kirin dependent libascendcl already in simulator/${_SOC_VERSION}/lib
     ./${FILE_NAME}_${RUN_MODE}
else
#ascend dependent libascendcl in public dir,placeholder
    (export LD_LIBRARY_PATH=${_ASCEND_INSTALL_PATH}/x86_64-linux/lib64:$LD_LIBRARY_PATH && ./${FILE_NAME}_${RUN_MODE})
fi

if [ $? -ne 0 ]; then
    echo "ERROR: execute op on ${RUN_MODE} failed!"
    exit -1
fi
echo "INFO: execute op on ${RUN_MODE} succeed!"
python3 scripts/verify_result.py output/output_z.bin output/golden.bin


#如果要保留仿真性能结果文件夹，请注释删除下面这行；
for path in *log *.vcd; do
    if [ -e "${path}" ] || [ -L "${path}" ]; then
        find "${path}" -delete
    fi
done
