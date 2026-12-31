<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 AscendC 设计约束

## 1 输入与输出

**输入**：算子公式、公开接口、shape/类型范围、目标平台事实、当前设计问题。
**输出**：路径判定（FastDFT / Cooley-Tukey / Bluestein）、模板参数、TilingKey/TilingData、UB/workspace/同步约束、验证要点。文档文件名与章节由调用方指定。

## 2 领域约束

- 公开输入 `x` 为 ND 连续 Tensor，末轴等于 `n`，`n ≥ 1`；输出按接口约定为实虚交错或分平面。
- STFT 组合形态的输入为 `[L]` 或 `[B,L]`，属性含 `nfft/hop/win_length/normalized/onesided/return_complex`；输出按 `onesided`/`return_complex` 组织，帧数 `T=(L-nfft)//hop+1`。
- 首批 dtype `DT_FLOAT`；dtype 由编译期注入，不进入 TilingKey（除非目标接口另有约定）。
- `norm ∈ {1,2,3}`，方向 forward/inverse；R2C 恒为正向。
- 平台范围：仅支持 Ascend 950（arch35）及之后设备；更早设备不支持。
- 执行模型：Cube Matmul + Vector/SIMT 混合（Cube:Vector 配比在生成设计/代码时从目标平台信息获取并固化，1:1 或 1:2，不得假设固定 1:2）；核数、UB/L0/L1 容量、系统 Matmul workspace 在代码运行期从平台接口查询，不写死；线程上限按静态文档上限与目标环境核定。
- plan 获取方式需在设计文档中声明：外部 plan 输入、Host 预计算上传或设备侧内部生成；不同方式影响接口、缓存与 workspace。

## 3 一致性检查

1. **TilingKey ↔ Kernel 实例**：路径模板（FastDFT / CT / Bluestein，可扩展 STFT）使用编译期模板参数/声明表达，编译期分发；每个 Key 值都有对应实例与条件。
2. **TilingData ↔ Host/Kernel**：每个字段的 Host 来源、单位、Kernel 消费点一致；静态断言结构体大小。
3. **路径选择 ↔ 规格**：FastDFT/CT/Bluestein（以及 STFT 组合形态）的判定覆盖所有支持的 shape、norm、方向；边界组合（n=1、非对齐、质数、大 batch、STFT 帧/窗边界）都有落点。
4. **切分 ↔ 资源**：batch 区间连续、完整、不重叠；每核基数/尾数与 Kernel 区间推导一致。
5. **UB ↔ workspace**：`UB_BUDGET` 与 Host 动态 UB 配置/TilingData 同源；plan 对齐、compute workspace 偏移与设计公式一致。
6. **同步 ↔ 数据流**：plan 发布、阶段间依赖、Cube↔Vector 形态可追溯；未证实形态标待验证。
7. **精度 ↔ golden**：独立 oracle、容差、norm/方向/布局覆盖；算法端口只作调试辅助。
8. **API 验证状态**：矩阵乘/SIMT/搬运/同步 API 以目标版本接口为准；未知项输出为待验证，不写成事实。
9. **平台事实**：`CUBE_VECTOR_RATIO` 在生成设计/代码时从目标平台信息获取并固化；`CORE_NUM`、UB/L0/L1 容量与系统 workspace 在代码运行期查询；核映射按实际 1:1 或 1:2 配比推导。

## 4 设计约束

- 切分顺序：先按 UB 预算规划临时区，再按 batch 分核，最后按路径微调 Matmul tile。
- 多核切分只在 UB 外轴（batch 展平轴）上进行，stage 在核内串行。
- 结构性路径用编译期模板参数表达，禁止运行期路径数值分支。
- `CUBE_VECTOR_RATIO` 在生成设计/代码时从目标平台信息获取并固化；`CORE_NUM`、UB/L0/L1 容量、系统 workspace 在代码运行期从平台接口获取；均禁止写死通用值。
- 按路径选择可用同步形态；同步与资源布局必须在设计与实现中保持同一口径。
