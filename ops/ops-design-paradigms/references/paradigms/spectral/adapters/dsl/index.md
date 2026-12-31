<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层（adapters/dsl/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。

## 1 定位

本目录承载 Spectral 范式中**强耦合 DSL** 的知识：DSL 实体映射、能力谓词真值、算法路径到入口/Host/Kernel 的组织方式与实现约束。**适用平台：Ascend 950（arch35）及之后设备；更早设备不支持。** 开发语言为 `dsl` 时，与通用知识层组合消费：

```text
通用算法/模型（generic/）× DSL 实现细节（本目录）→ CANNBotDSL 设计与代码产出
```

Spectral 的核心是频域变换及其资源编排：FastDFT 的矩阵乘/直接 DFT、Cooley-Tukey 的分解与阶段流转、Bluestein 的 chirp-z 组合，以及 STFT 等扩展形态。它们在 DSL 侧统一落到三层职责、静态 Buffer/workspace 规划、SIMT/Cube 能力选择与同步模型。

本适配层不携带 example 目录；设计以通用层方法、[capability-mapping.md](capability-mapping.md) 的能力真值和 [implementation-guide.md](implementation-guide.md) 的落地约束为准。

## 2 能力映射

本语言对通用层能力谓词的真值与 DSL 实体见 [capability-mapping.md](capability-mapping.md)。通用层算法中引用的谓词（复数布局、三角/系数生成、矩阵乘与 tile、SIMT、片上预算、workspace、同步、搬运、解交织、分帧/窗、plan 生成等）一律以该文件填值为准。标注**待确认**的窄项不得当作已验证真值，须在产出中声明假设与验证义务。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 方案设计 | [../../generic/index.md](../../generic/index.md)（通用层算法）→ [capability-mapping.md](capability-mapping.md)（谓词真值） | 变换模型 / 形状与切分 / 资源与同步等语言中立算法，叠加 DSL 能力真值与落地差异 |
| DSL 代码组织与实现 | [implementation-guide.md](implementation-guide.md) | 算法路径到入口/Host/Kernel 三层的映射、元数据与编译实例、Buffer/workspace、各路径落地、同步、精度、陷阱与自检 |
| 能力真值与待确认项 | [capability-mapping.md](capability-mapping.md) | 全部谓词的 DSL 真值、通用术语→DSL 实体对照、待确认项的收敛规则 |
| 扩展新变换形态 | [implementation-guide.md](implementation-guide.md)（“扩展方式”） | 复用路径分派、编译实例、Buffer/同步/验证模型接入新变体 |

## 4 补充输入

设计需要公开 DSL API 资料、目标设备能力和已有实现参考时，由调用方提供相应资料。只依据实际提供的证据选择 API、资源和同步写法；缺少证据时列出待确认事实，不把未提供的能力写成确定结论。

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载其他语言的适配层，不参考其他语言的 API 或代码模板。
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
3. 能力谓词以 [capability-mapping.md](capability-mapping.md) 的真值为准；**待确认**窄项支撑的设计结论必须在产出中声明假设并给出验证义务，禁止写成已验证事实。
4. **设计文档生成**：使用 `references/paradigms/general-methodology-dsl.md` 通用方法与通用层知识，并按 [capability-mapping.md](capability-mapping.md) 与 [implementation-guide.md](implementation-guide.md) 补充 DSL 设计约束。
