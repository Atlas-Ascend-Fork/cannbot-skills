<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 AscendC 示例

本目录仅包含 **opdef / tiling / kernel 实现源码**，用于对照架构与 API 组织方式；不含构建脚本、测试、过程产物或运行期调试资产。

## 包含内容

| 目录/文件 | 职责 |
|---|---|
| `op_host/custom_rfft1d_def.cpp` | OpDef 注册：输入 `x`、输出 `y`、属性 `n/norm`、ascend950 配置 |
| `op_host/custom_rfft1d_infershape.cpp` | InferShape/InferDataType：R2C 输出实虚交错 shape |
| `op_host/arch35/custom_rfft1d_tiling.cpp` / `.h` | Host Tiling：平台信息、校验、路径选择、workspace/TilingData |
| `op_host/arch35/dft_gen_tiling.h` | DftGen 的尺寸与参数计算 |
| `op_host/arch35/rfft_plan_gen_tiling.h` | CT/Bluestein 因子分解、plan 布局与派生字段 |
| `op_kernel/custom_rfft1d_arch35.cpp` | Kernel 入口、模板分发、plan 发布、REGIST 顺序 |
| `op_kernel/arch35/kernel_rfft_fast_dft.h` | FastDFT kernel 与 `PrepareTiling` 系列 |
| `op_kernel/arch35/custom_rfft1d_tiling_data.h` | TilingData 结构（116B 静态断言） |
| `op_kernel/arch35/custom_rfft1d_tiling_key.h` | `ASCENDC_TPL_*` path 声明与实例选择 |
| `op_kernel/arch35/dft_gen/` | 设备侧 DFT 矩阵生成 |
| `op_kernel/arch35/rfft_plan_gen/` | 设备侧 CT/Bluestein plan 生成 |
| `op_kernel/arch35/kernel_rfft_cooley_tukey.h` | 三级混合基数 CT kernel |
| `op_kernel/arch35/kernel_rfft_bluestein.h` | chirp-z Bluestein kernel |
| `op_kernel/arch35/custom_rfft1d_complex_simt.h` | 复数乘/解交织/拆分的 SIMT VF |

## 不包含

- `op/build/` 构建产物、CMake/打包脚本、`build.sh`；
- `tests/`、示例程序等过程产物；
- 设计文档、运行期状态、外部 plan 缓存等非源码资产。

## 使用边界

> 本示例以 Ascend 950 的 MIX_AIC_1_2（1:2）为具体目标，仅覆盖 R2C、`n <= 262144`；Bluestein M 选择允许第一级 radix 扩展至 `96/128`（对应 `M <= 524288`），用于对照 opdef/tiling/kernel 组织与 API 用法，不代表通用配比。生成新设计/代码时，Cube:Vector 配比从目标平台信息获取并固化；核数、UB/L0/L1 容量与系统 workspace 必须在代码运行期从平台接口获取，不能把示例常量当作通用值。

1. 示例用于核对 opdef/tiling/kernel 组织、API 用法与模板参数，不代表可直接复制或泛化。
2. 具体阈值、tile 参数、线程数与 workspace 尺寸必须按当前算子规格和目标设备重新核定。
3. 示例中的路径选择（FastDFT/CT/Bluestein）与 TilingKey 组织是设计参考；若目标接口不同，应先调整 opdef/infer shape 与路径判据。
4. 若要从本镜像独立编译，需要补齐 CANN 头文件路径与构建配置；本镜像不提供独立构建承诺。
