<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 优化与性能

> 语言中立。汇总 Padding 范式的优化手法、选型准则与性能边界，按收益排序。分派阈值/容量/带宽等真值见对应适配层 `capability-mapping.md`；性能验收目标以各算子 Validation.md「性能目标」为准。

## 1 界内 tile 快速路径（首要优化）

SIMD 分 tile 模板**不必对每个 tile 都付出边界补齐成本**。按 tile 输出区间分类：

| tile 类别 | 处理 | 成本 |
|-----------|------|------|
| **interior tile**（整 tile 落在输入界内、尾维/行宽按 `` `ALIGN_GRANULARITY` `` 对齐） | 纯 `` `DATA_COPY_PAD` `` 直拷，**跳过** `` `DUPLICATE_FILL` `` 与 `` `REG_MASK_PAD` ``/向量阶段（搬入→搬出旁路） | 仅搬运 |
| **边界 tile**（含首/尾 pad 列、跨 pad 点） | `` `DUPLICATE_FILL` `` 填常量 + `` `DATA_COPY_PAD` `` 搬入界内 + `` `REG_MASK_PAD` `` 补齐边界列 | 搬运 + 向量补齐 |
| **全填充 tile**（见 §2） | 仅 `` `DUPLICATE_FILL` `` 常量 + 写回 | 仅填充 |

- **判定**：tile 输出区间完全落在 `[padFront, padFront+inShape)` 内、且尾维/行宽对齐 → interior；否则边界。
- **收益**：多数中间 tile 退化为纯搬运（访存 bound），避免把向量补齐指令施加到全部 tile。范式正文的「每 tile 先填常量再补齐」应理解为「**仅边界 tile** 需要」。
- **落地注意**：interior tile 直接 `MTE2→MTE3`（搬入→搬出）旁路，无需向量引擎介入；仅边界 tile 触发 `MTE2→V→MTE3` 三阶段。

## 2 全填充 tile 短路

某 tile 完全落在 pad 区（某高维坐标越界 / 整行填充）→ 直接 `` `DUPLICATE_FILL` `` 常量 + 写回，**免输入搬运（无 MTE2）、免 gather/scatter**。

## 3 零 pad / 全界内直拷短路（host 层）

- 整算子无有效 pad（全零 pad，或负 pad 裁剪后等价恒等）→ host 直接 ViewCopy / Contiguous 直拷，**跳过 tiling + kernel**，最省。
- 负 pad 裁剪委托 slice 算子（复用其 move-align / nddma 搬运优化，见 [template-selection.md](template-selection.md) §4）。

## 4 dtype improve（SIMT 带宽）

SIMT 尾维无 pad 且字节宽整除 8/4/2 → 窄 dtype 重解释为宽 dtype（int8→int64 等）提升单线程带宽（见 [pad-model.md](pad-model.md) §4）。

## 5 gather/scatter 索引 tensor 复用

- 小尾维 gather/scatter 的 index tensor **一次预生成、跨 tile / 跨 buffer 复用**；逐 VL 窗口仅叠加行偏移，不重复生成。
- 索引位宽约束：tile 元素数 ≤ 索引 dtype 可寻址范围（`uint16` → 65536）；int8 类 TILE_BYTES ≤ 64KB（见 [pad-model.md](pad-model.md) §5.1）。

## 6 双缓冲三级流水重叠

SIMD 分 tile 用 `` `DOUBLE_BUFFER` ``（depth 2）重叠「搬运 / 向量补齐 / 写回」；dirty 标记避免纯填充 tile 在复用前重复填常量；首尾特判做预热/收尾（见 [sync-model.md](sync-model.md) §2）。

## 7 用核率调优

用核率 < 80% 时跨维搜索切分轴/因子提升用核数，详见 [template-selection.md](template-selection.md) §3 的「用核率调优」条。

## 8 Loop 模式多轴搬运

多行/多轴 `` `DATA_COPY_PAD` `` 用 Loop 模式硬件循环替代软件 for 循环，降低搬运指令数（`` `LOOP_MODE` ``，Ascend 950 专项）。

## 9 分派阈值与容量调优

`` `SIMT_BRANCH_SIZE` ``（默认 4096 元素）、`` `MIN_PER_UB_SIZE` ``（默认 4KB）、SIMD per-mode bufferSize 分块系数（见 [pad-model.md](pad-model.md) §5.1）、每 block 线程数 `` `SIMT_THREAD_COUNT` `` 等均为初始经验值，**须按目标芯片/dtype/shape 分布实测标定**（见 [template-selection.md](template-selection.md) §2）。

## 10 DSL 大 shape 性能边界

DSL 大 shape 走 SIMD VF 分 tile（`mem_copy` + Buffer + 掩码），单 tile 粒度与流水深度弱于 Ascend C regbase 专用指令（DataCopyPad/Reg mask），吞吐可能低于同构 Ascend C 实现，选型时以实测为准（见 [../adapters/dsl/index.md](../adapters/dsl/index.md) 大 shape 性能边界与 [../adapters/dsl/implementation-guide.md](../adapters/dsl/implementation-guide.md) §4/§5）。**选型建议**：分派阈值以下用 DSL（开发效率高、小 shape 足够）；大 shape 用 AscendC SIMD 分 tile（搬运/流水性能显著更优），DSL 大 shape 可选但需实测权衡吞吐。

## 11 性能验收与基线

- 性能目标以各算子 Validation.md「性能目标」为准；本范式不预设绝对数值。

- 本范式生成算子的绝对性能与生成耗时已上板实测（Ascend950，CANN 9.3.0）：PadV3 平均 1.0 倍库上已有算子、最差 0.8 倍，生成时长约 2 天（不含性能优化阶段），见 [../readme.md](../readme.md)「典型生成耗时与性能」。
