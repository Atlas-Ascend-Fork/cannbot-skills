<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 AscendC 能力映射

> 对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 的能力谓词给出 Ascend 950（arch35）及之后设备的真值与 API 实体。真值来自目标平台 API 文档与示例实现核对；未确认的项标注 **待验证**，不得当作已验证事实。

## 1 谓词真值表

| 谓词 | AscendC arch35 真值 | 依据 |
|---|---|---|
| `COMPLEX_LAYOUT` | ✔ 实虚交错与实虚分平面均可；R2C 逻辑输出 `⌊n/2⌋+1` 个复数，实虚交错存储可为 `[..., bins, 2]` 或展平 `2*bins`，中间 CT 结果可拆 real/imag 平面 | 示例实现 `kernel_rfft_fast_dft.h`、`kernel_rfft_cooley_tukey.h` 的输出/中间布局 |
| `TRIG_GEN` | ✔ 设备侧 `SinCos` 生成 DFT/twiddle/chirp 系数；FP32 计算，近似零值按接口约定置零 | 示例 plan 生成组件（`dft_gen`、`rfft_plan_gen`） |
| `NORM_FOLD` | ✔ norm=1/2/3 可折叠进首级正向 DFT 或系数矩阵；反向 pack 带 `1/M` 缩放 | 示例 plan 生成契约 |
| `CUBE_MATMUL` | ✔ 矩阵乘可用，支持 ND 布局；FastDFT 单 Matmul，CT 三级多 Matmul；批量模式按目标接口选择 | 示例 tiling/kernel 设计 |
| `MATMUL_TILE` | ✔ Matmul tile 参数（M/N/K 与 depth）按路径、shape 与目标设备标定 | 示例 tiling 设计；具体值需按目标设备核定 |
| `SIMT_VF` | ✔ SIMT 向量函数可用，线程数可配置；示例取值不作为平台上限 | 示例 `custom_rfft1d_complex_simt.h` |
| `THREAD_MAX` | ✔ 文档静态上限：SIMT Thread Block 最大 2048 线程；`__launch_bounds__(N)` 的 `N ∈ [1,2048]`，未配置默认 1024；`blockDim.x*y*z <= 2048`。运行时 Host 可用 `aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_MAX_THREADS_PER_BLOCK, &value)` 查询；`Simt::GetThreadNum()` 只返回当前配置的 `blockDim`，不是上限。混合 VF 由 `__launch_bounds__` + `asc_vf_call(dim3)` 配置，实际上限按目标编译环境核对 | `SIMT_programming_intro/programming_model.md`、`extended_syntax/kernel_function_config.md`、`cooperative_groups.h`（max_thread_block_size=2048）；`acl_rt.h` 的 `ACL_DEV_ATTR_MAX_THREADS_PER_BLOCK`（`aclrtGetDeviceInfo` 须在 `aclrtSetDevice` 后调用） |
| `CORE_NUM` | ✔ 代码运行期查询：Host 用 `PlatformAscendC::GetCoreNumAic()`/`GetCoreNumAiv()` 或 `aclrtGetDeviceInfo(..., ACL_DEV_ATTR_CUBE_CORE_NUM/VECTOR_CORE_NUM, ...)` 获取；分离模式下 `GetCoreNum()` 返回 Vector Core 数，不能直接当作混合逻辑 block 数；混合 `numBlocks` 为逻辑组数（AIC 组数），可用 `CalcTschNumBlocks` 辅助；不写死 | `PlatformAscendC`/`acl_rt.h` 文档；设计以运行时值参与分核 |
| `CUBE_VECTOR_RATIO` | ✔ 生成设计/代码时的平台事实：从目标平台信息获取实际 AIC:AIV 配比并固化（1:1 或 1:2），不得假设通用 1:2；示例可明确以 950 1:2 为目标。Kernel 侧可用 `GetTaskRatio()` 与 `GetBlockNum()` 得到实际 AIC/AIV 数量；Host 可由 `GetCoreNumAic()/GetCoreNumAiv()` 核对 | `GetTaskRatio.md`、`GetBlockNum.md`、`PlatformAscendC`；设计记录平台来源与目标版本 |
| `UB_BUDGET` | ✔ 代码运行期查询：Host 通过 `PlatformAscendC::GetCoreMemSize(CoreMemType::UB, size)` 获取平台 UB，若需预留则使用 `ReserveLocalMemory` 后再查询可用量；Kernel 可用 `GetRuntimeUBSize()` 核对运行时可用 UB（混合 SIMT 与非混合场景返回值不同，以目标运行时查询为准）；Host 与 Kernel 使用同一口径，不手工写死预留数值 | `PlatformAscendC`/`GetRuntimeUBSize.md`/`ReserveLocalMemory.md` 与 host/kernel 预算口径 |
| `L0AB_BUDGET` | ✔ 代码运行期查询 L0A/L0B/L0C 容量/接口约束（`PlatformAscendC::GetCoreMemSize(CoreMemType::L0_A/L0_B/L0_C, size)`）；tile K/M 按查询容量推导，不写死 | `PlatformAscendC` 与 Matmul 约束 |
| `L1_BUDGET` | ✔ 代码运行期查询 L1 容量（`PlatformAscendC::GetCoreMemSize(CoreMemType::L1, size)`）；FastDFT 的 K 维分块与 Matmul 装载按查询值推导，不写死 | `PlatformAscendC` 与 Matmul 约束 |
| `GM_WORKSPACE` | ✔ user workspace 起始为 plan，后续为 compute workspace；按路径与 shape 精确计算；系统段由 `GetLibApiWorkSpaceSize()` 运行期查询 | 示例 `custom_rfft1d_arch35.cpp`、host tiling 与平台接口 |
| `SYNC_ALL` | ✔ plan 生成后支持全核发布/屏障，未参与生成的 worker 也到达；`SyncAll<false>()` 占用 3510 模式0 flagId 11 及模式4 flagId 12/13/28/29，注意与其他同步/Matmul flag 的隔离 | 示例 kernel 入口与同步文档 |
| `CROSS_CORE_SYNC` | ✔ 支持跨核标志/等待发布 `ctBeta`：`CrossCoreSetFlag<0>` 分别同步全部 AIC / 全部 AIV，`mode=2/4` 表达 AIC↔AIV；3510 上 Matmul 占用模式4 flagId `[0,N+17]`，需避免冲突；具体参与集与模式按目标编译环境核定 | 示例 kernel 入口与同步文档；标志模式待目标验证 |
| `MTE_COPY` | ✔ GM↔UB 搬运使用 MTE；twiddle/中间结果按需搬入搬出 | 示例 CT/Bluestein 阶段 |
| `NONALIGNED_COPY` | ✔ 支持非对齐与尾部搬运（pad/stride）；API 实体见示例实现 | 示例 950 设计 |
| `DEINTERLEAVE` | ✔ 支持实虚解交织/交织（含符号处理）；API 实体见示例实现 | 示例 CT/Bluestein |
| `WINDOW_FRAME` | ✔ AIV 分帧/窗提取与居中补零（STFT 组合方案）；窗/plan 可在 AIV 侧预乘或与系数合并 | 本适配层设计；按目标接口核定 |
| `PLAN_GEN` | ✔ 设备侧可生成 DFT/twiddle/chirp；入口负责 worker 映射与发布同步 | 示例 plan 生成组件 |
| `DOUBLE_BUFFER` | ✔ GM workspace ping-pong + 片上临时区复用；运行上下文预留需从运行期预算扣除 | 示例 CT/Bluestein 数据流 |

## 2 设计取值与待验证项

| 项 | 设计取值 | 状态 |
|---|---|---|
| FastDFT 上限 | `n ≤ 4096` 且不在小长度 CT 白名单 | 设计取值，需按目标设备标定 |
| CT 候选因子 | 基础设计为 `[2,64]` 内、最多三级，`a*b*c==n`；Bluestein M 搜索在示例中允许第一级 radix 扩展至 `96/128`，用于覆盖 `M ≤ 524288` | 设计取值，需结合 tile 效率标定；扩展域需在适配层/示例声明并验证 |
| Bluestein M | `2n-1 ≤ M ≤ 2·next_pow2(n)`，优先可分解 M；示例支持域 `n ≤ 262144`、`M ≤ 524288` | 设计取值，需按 shape 标定 |
| FP16/BF16、双精度 | 未覆盖 | 待验证：需独立精度与容量路径 |
| 2D（arch35） | 未覆盖 | 待验证：需独立模板 |
| 外部 plan 缓存 | 未覆盖 | 待验证：需 host 设计与跨调用契约 |
| Matmul 混合形态同步 | 按路径选择可用同步形态（事件/标志或平台等价原语） | 待验证：跨 pipe 形态需按目标编译环境确认 |

## 3 消费规则

1. 通用层公式引用的谓词全部以本表真值为准；`待验证` 项不得写成已验证事实。
2. 设计文档必须逐项标注依赖的谓词；引用待验证项时同时给出验证义务（目标设备、shape、接口）。
3. 本适配层仅支持 Ascend 950（arch35）及之后设备；更早设备不支持，不提供适配结论。
4. 示例仅用于核对 API 组织方式，具体阈值与 tile 参数按当前算子规格重新核定。
5. `CORE_NUM`、UB/L0/L1 容量与系统 workspace 在代码运行期从平台接口查询；`CUBE_VECTOR_RATIO` 在生成设计/代码时从目标平台信息获取并固化；均不得写死通用值。
