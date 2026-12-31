<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层（adapters/dsl/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。

## 1 定位

本目录承载 Padding 范式中**强耦合 DSL** 的知识：DSL 实体映射、能力谓词真值、代码组织与实现约束。开发语言为 `dsl` 时，与通用知识层组合消费：

```text
通用算法/模型（generic/）× DSL 实现细节（本目录）→ CANNBotDSL 设计与代码产出
```

Padding 的核心是「输出驱动 + 逐维源索引映射 + 按模板搬运/写回」：DSL 落地为 **SIMT VF（`cb.vf(mode="simt")`）** 输出驱动逐元素直拷，与 **SIMD VF（`cb.vf(mode="simd")`）** 分 tile 批量搬运（`mem_copy` + Buffer + 掩码/补齐）两形态，二者可同一 `@kernel` 内混用（SIMD 搬运 + SIMT 逐元素计算串接，数据经 UB Buffer 交接，对照 DSL 混合编程原生形态）。落地见 [capability-mapping.md](capability-mapping.md) 与 [implementation-guide.md](implementation-guide.md)。

> **大 shape 性能边界**：DSL 的 SIMD VF 走通用 `mem_copy`/向量掩码，单 tile 粒度与流水深度弱于 Ascend C regbase 专用指令（DataCopyPad/Reg mask），超大 shape 或小尾维 gather 场景吞吐可能低于同构 Ascend C 实现；选型时以实测为准，边界与缓解手段（增大 tile、减少 VF 切换、提升核率）见 [../../generic/optimization.md](../../generic/optimization.md) §10、§7 与 [implementation-guide.md](implementation-guide.md) §5。

## 2 能力映射

本语言对通用层能力谓词的真值与 DSL 实体见 [capability-mapping.md](capability-mapping.md)。通用层算法中引用的谓词（快除、GM 直拷、线程模型、向量化宽度等）一律以该文件填值为准；标注**待验证**的谓词不得当作已验证真值使用，须在产出中显式声明假设。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 方案设计 | [../../generic/index.md](../../generic/index.md)（通用层算法）→ [capability-mapping.md](capability-mapping.md)（谓词真值） | padding 模型 / 源索引映射 / 模板分派 / 线程切分等语言中立算法，叠加 DSL 能力真值与落地差异 |
| DSL 代码组织与实现 | [implementation-guide.md](implementation-guide.md) | SIMT VF 与 SIMD VF 两形态数据流骨架到 DSL 入口/Host/Kernel 三层的映射、分 tile 搬运、逐维解码与 mode 映射 |

## 4 补充输入

设计需要公开 DSL API 资料、目标设备能力和已有实现参考时，由调用方提供相应资料。只依据实际提供的证据选择 API、资源和同步写法；缺少证据时列出待确认事实。DSL 无 asc_vf_call/TilingKey/OpDef 概念，通用层中与这些强耦合的描述按 [capability-mapping.md](capability-mapping.md) §2 的实体对照转译；DataCopyPad/Reg mask/硬事件/快除等 Ascend C 概念按下表映射为 DSL 实体（`mem_copy`/`rg` 掩码/`cb.vf` 边界同步/构图期预计算），不得照搬 ascendc 适配层的 API。

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载 ascendc 适配层、不参考其 API 与代码模板。
2. 能力谓词以 [capability-mapping.md](capability-mapping.md) 为准；**待验证**谓词支撑的设计结论必须在产出中声明假设并给出验证义务，禁止写成已验证事实。
3. **设计文档生成**：使用 `references/paradigms/general-methodology-dsl.md` 通用方法与通用层知识，并按 [capability-mapping.md](capability-mapping.md) §4 和 [implementation-guide.md](implementation-guide.md) 补充 DSL 实现约束。

全局消费规则（按需加载、叶子文档限额、能力真值）见 [../../patterns.md](../../patterns.md) §消费规则。
