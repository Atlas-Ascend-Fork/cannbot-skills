<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 能力契约

> 本文件定义通用层引用的语言/硬件能力谓词。具体真值由命中语言适配层的 `capability-mapping.md` 提供；通用层不得直接写死硬件常数或 API 名。

## 1 谓词定义

| 谓词 | 含义 | 使用示例 |
|---|---|---|
| `COMPLEX_LAYOUT` | 复数的物理布局（实虚交错 / 实虚分平面），影响 Copy/打包与 plan 系数排布 | R2C 输出采用实虚交错；C2C/Bluestein 中间量可按分平面组织 |
| `TRIG_GEN` | 三角/复数系数生成能力（生成精度、可生成长度） | DFT 矩阵与 twiddle 在内部 workspace 生成 |
| `NORM_FOLD` | 归一化是否可折叠进系数矩阵或反向 pack | FastDFT 把 norm 折叠进 DFT 矩阵；Bluestein 的反向 pack 带 `1/M` 缩放 |
| `CUBE_MATMUL` | 矩阵乘单元能力及可用布局 | FastDFT 的 DFT 矩阵乘；CT 各级小矩阵乘 |
| `MATMUL_TILE` | 单次 Matmul 的 M/N/K tile 与 depth 取值上限 | 各路径按目标设备与 shape 标定 tile 参数 |
| `SIMT_VF` | SIMT 线程并行能力与片上临时区访问 | CT/Bluestein 的复数乘、解交织、拆分 |
| `THREAD_MAX` | 单次 SIMT 执行的线程上限 | 复数乘线程数按目标平台核定 |
| `CORE_NUM` | 可用逻辑任务组数（混合执行为 AIC 组数，纯 Vector 为 Vector 核数；运行时从平台/设备信息获取，不写死） | batch 分核、每核任务量 |
| `CUBE_VECTOR_RATIO` | Cube:Vector 核配比（生成设计/代码时从目标平台信息获取并固化，如 1:1 或 1:2；不得假设固定 1:2） | 执行模型与核映射 |
| `UB_BUDGET` | 扣除运行上下文预留后的片上临时区可用字节数（代码运行期从平台接口查询，不写死） | Kernel 临时区预算与 Host 校验同源 |
| `L0AB_BUDGET` | 矩阵乘片上缓冲 ping-pong 容量约束（容量代码运行期从平台查询） | CT/Bluestein 的 tile K/M 推导 |
| `L1_BUDGET` | 矩阵乘片上缓存容量约束（A/B 装载，容量代码运行期从平台查询） | FastDFT 的 K 维分块 |
| `GM_WORKSPACE` | GM workspace 可用性与按 shape 精确计算能力；系统段容量代码运行期从平台查询 | plan 与 compute workspace 分离 |
| `SYNC_ALL` | 全核发布/屏障能力（plan 生成后） | 所有 worker 生成 plan 后向计算单元发布 |
| `CROSS_CORE_SYNC` | 跨核标志/等待能力（含同类核全核同步与 AIC↔AIV 同步模式；具体模式与参与集由适配层定义） | Bluestein 的 ctBeta 发布、AIC/AIV 阶段交接 |
| `MTE_COPY` | GM↔片上搬运能力（对齐/非对齐尾块） | 中间结果、twiddle 搬入搬出 |
| `NONALIGNED_COPY` | 非对齐搬运能力（pad/stride） | 奇数长度、非对齐尾巴 |
| `DEINTERLEAVE` | 实虚解交织/交织能力 | 实虚交换/拆分、Bluestein 布局转换 |
| `WINDOW_FRAME` | 滑动分帧与窗函数（含居中补零）能力 | STFT 组合方案的分帧/窗提取 |
| `PLAN_GEN` | 设备侧生成 DFT/twiddle/chirp 系数包能力 | 内部 plan 生成路径 |
| `DOUBLE_BUFFER` | GM workspace ping-pong 或片上双缓冲能力 | Stockham 阶段间交替；运行上下文预留 |

## 2 谓词之间的依赖

1. FastDFT 依赖 `CUBE_MATMUL`、`MATMUL_TILE`、`NORM_FOLD`、`PLAN_GEN`、`MTE_COPY`、`GM_WORKSPACE`。
2. Cooley-Tukey 依赖 `PLAN_GEN`、`CUBE_MATMUL`、`SIMT_VF`、`MTE_COPY`、`DEINTERLEAVE`、`UB_BUDGET`、`GM_WORKSPACE`；`L0AB_BUDGET` 影响 tile 推导。
3. Bluestein 在 Cooley-Tukey 依赖基础上增加 `TRIG_GEN`、`CROSS_CORE_SYNC`、`SYNC_ALL`，并依赖更长的 GM workspace。
4. STFT 组合形态依赖 `WINDOW_FRAME`、`CUBE_MATMUL`/`MTE_COPY`、`UB_BUDGET` 与跨引擎同步；小 nfft 可复用 FastDFT，大 nfft 可复用 1D FFT 模板。
5. 多核切分与执行模型依赖 `CORE_NUM`、`CUBE_VECTOR_RATIO`；`CUBE_VECTOR_RATIO` 在生成设计/代码时从平台信息获取并固化，`CORE_NUM` 与容量类谓词在代码运行期从平台信息查询，不写死具体数值。
6. 全部路径依赖 `COMPLEX_LAYOUT` 与目标接口约定的输出布局；若语言侧只有实虚分平面能力，则需在 kernel 内做一次布局转换。

## 3 使用规则

- 通用层公式中凡出现“对齐、容量、线程数、同步”等量，必须以谓词名引用，不写具体数值。
- 适配层 `capability-mapping.md` 逐项给出真值（可用 API 实体或平台常量）；无法给出真值的项标 **待验证**，并在产出中写明验证义务。
- 新增通用算法引用新能力时，先在本文件补谓词，再补各语言适配层真值，避免双源漂移。
