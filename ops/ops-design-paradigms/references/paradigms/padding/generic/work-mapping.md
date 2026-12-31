<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 工作映射与分 tile 组织

> 语言中立。定义 SIMT 输出驱动 grid-stride 与 SIMD 分 tile 两种组织。真值（`` `SIMT_THREAD_COUNT` ``、`` `GRID_DIM` ``、`` `UINT_DIV_FAST` ``、`` `UB_CAPACITY` ``）见对应适配层 capability-mapping。

## 1 SIMT 逐元素模板：输出驱动 grid-stride

SIMT 内核由 host 侧启动，block 数（grid）= 参与算子的 core 数 `` `GRID_DIM` ``，每 block 线程数为编译期常量 `` `SIMT_THREAD_COUNT` ``：

```text
block    // block 号 = 物理 core 号 ∈ [0, GRID_DIM)
thread   // block 内线程号 ∈ [0, SIMT_THREAD_COUNT)
outputSize = ∏ outShape[d]

for (idx = blockIdx.x * blockDim.x + threadIdx.x; idx < outputSize; idx += blockDim.x * gridDim.x) {
    // 1) 输出 flat index → 多维输出坐标（快除解码）
    // 2) 逐维 ModeIndex 映射源坐标
    // 3) GM 直拷：界内拷输入，constant 越界填常量
}
```

- **输出驱动**：以输出元素为遍历主体（gather），每个输出元素恰被一个线程处理一次，无写冲突、无原子。
- **坐标解码**（`` `UINT_DIV_FAST` ``）：flat index → `(o_0, …, o_{D-1})` 用 magic/shift 快除逐维解码（见 [../common/uintdiv-rules.md](../../common/uintdiv-rules.md)）。
- **每维特化**：按 `dimNum` 分派到各维独立特化（寄存器布局与除重数不同）。
- **早退**：`outputSize == 0`（空 tensor）直接 return。

## 2 SIMD 分 tile 模板：输出沿切分轴分 tile

SIMD 模板把输出按切分轴 `ubAxis` 切成每 tile `ubFactor` 元素的连续块，每核顺序处理若干 tile：

```text
blockIdx        // 核号
startIdx = blockIdx × ubPerCount
endIdx   = min(startIdx + ubPerCount, ubTotalCount)
for (idx = startIdx; idx < endIdx; idx++) {
    // 1) tile flat index → 多维输出坐标（除重同 SIMT，切分轴用 ubFactor 取模）
    // 2) 判该 tile 是否全填充 / 跨 pad 点，算 inCopyLen[ubAxis]
    // 3) CopyIn(DATA_COPY_PAD) → Pad(REG_MASK_PAD) → CopyOut(DATA_COPY_PAD)
}
```

- **切分轴解码**：`outIndex[ubAxis] = (idx % ceil(outShape[ubAxis]/ubFactor)) × ubFactor`，其上各维 `curIdx / factor` 递推（与 SIMT 快除同构，但以 `ubFactor` 为切分轴步长）。
- **`inCopyLen[ubAxis]`**：该 tile 需从输入拷贝的切分轴元素数，按 tile 输出区间与 `[padFront, padFront+inShape)` 的关系三分类（全在左 pad / 跨右 pad 点 / 全在右 pad），见 [kernel-skeleton.md](../adapters/ascendc/kernel-skeleton.md)。
- **全填充 tile 短路**：某高维坐标越界时 `inCopyLen=0`，只 `` `DUPLICATE_FILL` `` 填常量写回。
- **尾块**：末核 `endIdx = ubTotalCount`、末 tile `ubTailFactor = outShape[ubAxis] % ubFactor`（0 时取 `ubFactor`）。

## 3 并行度与配置选择

| 量 | 语义 | 说明 |
|----|------|------|
| `` `SIMT_THREAD_COUNT` `` | 每 block 线程数 | 编译期常量；受每线程寄存器预算约束 |
| `` `GRID_DIM` `` | grid 维度（= core 数） | 运行时决定 |
| `` `VECTOR_LOAD_WIDTH` `` | 向量寄存器字节宽 | SIMD tile 行宽对齐与 VL 切分基准 |
| `ubAxis` / `ubFactor` | SIMD 切分轴 / 切分因子 | host tiling 按 `` `UB_CAPACITY` `` 求，见 [pad-model.md](pad-model.md) §5 |

**调优点**：SIMT 的 `` `GRID_DIM` `` 越大每核负载越低但调度开销增大；SIMD 的 `ubFactor`/`ubAxis` 决定 tile 数与用核率（见 [template-selection.md](template-selection.md) §3 用核率调优）。SIMT 尾维无 pad 时用 `` `DTYPE_IMPROVE` `` 提升单线程带宽。

## 4 负 padding（裁剪）的线程组织

负 padding（全负 pad）统一走 slice 合成路径（见 [template-selection.md](template-selection.md) §4）；其中 circular 子键（`10400`）的 SIMT 采用「行 × 列块」2D 任务切分：总任务 = 输出行数 × 每行列块数，每线程 grid-stride 过采样（每线程任务数默认 4）保证负载均衡，逐行按 H/D 维绕回偏移 + W 维三区交集拷贝（见 [kernel-skeleton.md](../adapters/ascendc/kernel-skeleton.md) §circular）。
