<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 能力谓词契约

> 本文件定义通用层算法引用的**能力谓词**（语言/硬件能力参数）。通用层只引用谓词名，不写具体真值；
> 真值一律由命中语言适配层的 `capability-mapping.md` 填值（AscendC 见 [../adapters/ascendc/capability-mapping.md](../adapters/ascendc/capability-mapping.md)）。
> 编写新语言适配层时，必须为本表每个谓词给出该语言的真值；无法确定者标「待验证」并承担验证义务。

## 谓词语义

| 谓词 | 语义 | 引用位置 |
|------|------|----------|
| `SIMT_THREAD_COUNT` | SIMT VF 每 block（核）的线程数（编译期常量，决定每 block 并行度） | work-mapping |
| `GRID_DIM` | grid 维度（= 参与算子的 core 数，运行时） | work-mapping |
| `GRID_STRIDE_LOOP` | SIMT 输出驱动 grid-stride 遍历：输出元素按「block×线程数+线程号」起始、以「grid×线程数」跨步，每个输出元素恰被一个线程处理 | work-mapping、kernel-skeleton |
| `UINT_DIV_FAST` | 固定除数除法/取余的 magic/shift 快除能力（乘加移位替代运行期除法），用于 flat index → 多维坐标解码 | index-mapping、work-mapping |
| `MODE_INDEX_MAP` | 逐维源索引映射（constant/edge/reflect/symmetric/circular 五种公式，纯标量整数/取整运算） | index-mapping |
| `GM_DIRECT_COPY` | SIMT 逐元素全局内存直读/直写能力（输出写需保证跨核缓存一致性） | work-mapping、kernel-skeleton |
| `VECTOR_LOAD_WIDTH` | 向量化宽度（向量寄存器字节宽，单次读多元素时的访存宽度） | work-mapping、kernel-skeleton |
| `UB_CAPACITY` | 片上 UB 可用预算（扣除 DCache/SIMT 上下文预留），约束 SIMD 分 tile 的单 tile 容量与 bufferSize | pad-model、template-selection |
| `ALIGN_GRANULARITY` | 片上数据搬运/存储的对齐粒度（单位：字节）；SIMD tile 行宽对齐、边界列补齐按该粒度 | pad-model、kernel-skeleton |
| `DATA_COPY_PAD` | GM↔UB 批量搬运能力（支持左右填充，可选多轴硬件循环），SIMD 分 tile 的搬入/写回 | kernel-skeleton |
| `DUPLICATE_FILL` | 片上批量填充常量值能力（SIMD 模板先填 constant 再覆盖界内输入） | kernel-skeleton |
| `REG_MASK_PAD` | 向量掩码补齐能力（尾维非对齐的首/尾 pad 列按掩码填常量） | kernel-skeleton |
| `REG_GATHER` | 按预生成 index tensor 从片上收集元素的能力（小尾维模板） | kernel-skeleton |
| `REG_SCATTER` | 按预生成 index tensor 把元素展开写到片上的能力（小尾维 + 大扩展比模板） | kernel-skeleton |
| `HARD_EVENT_SYNC` | 硬件事件同步能力（SIMD 双缓冲「搬运/向量/写回」流水间可见性） | sync-model |
| `DOUBLE_BUFFER` | 片上双缓冲能力（重叠搬运 / 向量计算 / 写回，减少串行等待） | sync-model、kernel-skeleton |
| `LOOP_MODE` | 批量搬运的多轴硬件循环能力（SIMD 分 tile 多轴搬运用） | kernel-skeleton |
| `DTYPE_IMPROVE` | SIMT 尾维无 pad 时把窄 dtype 重解释为宽 dtype 提升带宽 | pad-model |
| `FP4_PACK` | fp4 packed 视图归一能力（`DT_INT8` 重解释 + 尾轴 //2；全模式 host tiling 均适用；尾轴/pad 偶数约束） | pad-model |

## 使用约束

1. 通用层算法文本中的能力依赖一律以 `code` 形式引用本表谓词名（如 ``需 `UINT_DIV_FAST` ``），不内联语言 API。
2. 真值只出现在 `capability-mapping.md`，不在通用层重复。
3. 谓词真值随语言/平台变化；同一范式不同语言适配层可给出不同真值，但语义必须一致。
   实现时**只取命中语言适配层的真值，禁止跨层取值**——例：`` `SIMT_THREAD_COUNT` `` 在 Ascend C 侧为 2048（默认，按性能测试结果调整）、DSL 侧为 256（默认，按性能测试结果调整），不得把 DSL 的 256 写进 Ascend C 代码。
4. 命中语言没有定义某谓词（能力缺失）时，该能力不可用于设计，需回退替代方案或在设计中标注能力缺口。
