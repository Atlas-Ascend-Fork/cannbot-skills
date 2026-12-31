<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式入口（混合 SIMT VF + SIMD regbase）

> 本文件是 Padding 范式的**统一入口**：场景判定 + 语言路由 + 通用层索引 + 消费规则。
>
> 知识分两层：
>
> - **通用知识层** `generic/` — 语言无关的 padding 规格模型与 tiling 推导、逐维源索引映射、模板分派、线程/分 tile 组织、同步模型
> - **语言适配层** `adapters/<lang>/` — 强耦合具体开发语言的 API 真值与落地实现（提供 `ascendc` 适配层，覆盖混合 SIMT VF + SIMD regbase 两形态；`dsl` 适配层，覆盖 CANNBotDSL 混合 SIMD VF + SIMT VF）
>
> 范式路由（`routes.yaml` → 本文件）与语言路由（本文件 → 适配层）分离：范式路由由 `op.paradigms` 决定，语言路由由开发语言决定。

---

## 场景判定

满足以下条件的算子属于 Padding 范式：

> **前置约束（芯片范围）**：本范式支持 **Ascend 950 及以上** 芯片（arch35，`__NPU_ARCH__ == 3510`）；**Ascend 950 以下不进入本范式**。SIMT 逐元素形态（`__simt_vf__` + `asc_vf_call`）依赖芯片 SIMT 编程能力。

1. **边界扩充语义**——输出 `y` 的 shape 是输入 `x` 逐维加上 `paddings[d] = [padFront_d, padBack_d]`（可为 0 或负数裁剪），`outShape[d] = inShape[d] + padFront_d + padBack_d`。每个输出元素 `y[outIdx]` 由**输出坐标位置**映射回源元素 `x[inIdx]` 或填充常量，映射**只依赖坐标、不依赖元素值**。
2. **逐维源索引映射是位置的**——映射由输出坐标经 mode 公式决定（constant 越界填常量、edge 钳制、reflect/symmetric 镜像、circular 取模），而非元素值。Padding 输出逐元素、无冲突、纯 gather 语义（无原子、无归并）。
3. **mode 与 paddings 决定行为**——五种填充模式（constant/edge/reflect/symmetric/circular）对应五种源索引公式；`paddings` 为 `[rank, 2]`（行主序）或 `[2, rank]`（列主序，`paddings_contiguous=false`），每行 `[padFront, padBack]` 表示该维首/尾填充数；reflect 约束 `pad ≤ inShape-1`、symmetric/circular 约束 `pad ≤ inShape`、edge 要求 `inShape==0` 时 `pad==0`。

典型场景：`tf.pad`（constant/reflect/symmetric）、`torch.nn.functional.pad`（constant/reflect/replicate/circular）、`torch.nn.ReplicationPad1d/2d/3d`（edge）、`torch.nn.ReflectionPad1d/2d/3d`（reflect）、`torch.nn.CircularPad2d/3d`（circular）。

---

## 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + Ascend C 适配层（混合 SIMT VF + SIMD regbase） | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl`（CANNBotDSL） | 通用知识层 + Padding DSL 适配层（混合 SIMD VF + SIMT VF） | [adapters/dsl/index.md](adapters/dsl/index.md) |
| 其他语言 | 通用知识层；适配层待确认 | 报告当前没有对应的语言适配层，不读取其他语言的 API 或模板 |

**互斥规则**：一次任务只加载命中语言的适配层，其他语言的适配层不加载、不参考其 API 与代码模板。

> 说明：本范式的 `ascendc` 适配层覆盖 **Ascend C 混合编程**两形态——SIMT VF（`__simt_vf__` + `asc_vf_call`）与 SIMD regbase（`__aicore__` + `TBuf/TQue` + `DataCopyPad`/`Reg`）；`dsl` 适配层覆盖 **CANNBotDSL 混合编程**两形态——SIMT VF（`cb.vf(mode="simt")`）与 SIMD VF（`cb.vf(mode="simd")`）。两语言的两形态均按 [generic/template-selection.md](generic/template-selection.md) 的边界条件分派，属同一范式覆盖。

---

## 通用知识层索引

语言无关的算法与模型，按需展开。完整检索表（purpose / read_when / keywords）见 [generic/index.md](generic/index.md)。

---

## 消费规则

1. **按需加载**：Ascend C 先读适配层 index；DSL 先读 [adapters/dsl/index.md](adapters/dsl/index.md)，再按需展开。仅展开当前问题需要的叶子文档。
2. **叶子文档限额**：单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。
3. **能力真值**：Ascend C 读取 [capability-mapping.md](adapters/ascendc/capability-mapping.md)；DSL 读取 [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md)，其「待验证」谓词须从调用方提供的 DSL API 与设备证据确认，未知项保留待验证。
4. **编码前检视范式骨架**：Ascend C 以本范式 [adapters/ascendc/kernel-skeleton.md](adapters/ascendc/kernel-skeleton.md) 的两形态骨架（SIMT 逐元素 / SIMD 分 tile）为落地参考，API 真值按 [adapters/ascendc/capability-mapping.md](adapters/ascendc/capability-mapping.md) 核实；不提供当前算子的算法或资源默认值（由用户规格决定）。
5. **设计依据**：根据规格读取通用算法与对应语言约束，给出分支、数据结构、资源预算、同步和验证结论；输出格式由调用方指定。
6. **范式优先级**：本范式的专用知识优先于 agent 通用知识；同一设计点结论冲突时，以本范式指向的必读文件为准。
