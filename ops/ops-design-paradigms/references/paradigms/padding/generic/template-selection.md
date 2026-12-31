<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 模板分派

> 语言中立。定义 host tiling 侧的两形态分派（SIMT vs SIMD regbase）与 SIMD 四种子模板选择，及 tilingKey 编码关系。
> 真值（`` `UB_CAPACITY` ``、`` `ALIGN_GRANULARITY` ``、`` `VECTOR_LOAD_WIDTH` ``）见对应适配层 capability-mapping。

## 1 分派总览

host tiling 按 `outShapeSize`（元素数）、`dimNum`、尾维宽度依次决策，产出 tilingKey 供 kernel 分支：

```text
① SIMT 触发（小 shape / 高维 / 负 padding / 混合符号，仅 Ascend 950 及以上）→ SIMT 模板（元素数超 INT32_MAX → BIG_SIZE 64 位）
② 尾维对齐宽 > bufferSize → 切尾轴（huge-width）
③ 单轴 & 尾维>VL/2，或倒数第二维只能切 1 → 切尾轴（huge-width）
④ 尾维 > VL/2 → big-last-dim（normal-width）
⑤ 否则 → small-last-dim（gather，扩展比大时 scatter）
```

## 2 SIMT vs SIMD regbase 边界条件

> **SIMT/SIMD 分派阈值 `` `SIMT_BRANCH_SIZE` ``**：默认 **4096 元素**（对应源码常量 `SIMT_BRANCH_SIZE = 4*1024`，按 `outShapeSize` 元素数比较，非固定字节阈值）。
> `outShapeSize ≤ SIMT_BRANCH_SIZE` 判为「小 shape」走 SIMT 逐元素模板，否则走 SIMD 分 tile 模板。
> **此阈值需实际测试优化**：最优分界点随芯片 / dtype / shape 分布变化，默认值仅为初始经验值，须按性能测试结果调整。

| 模式 | SIMT 触发条件 |
|------|--------------------------------------|
| constant | `outShapeSize ≤ SIMT_BRANCH_SIZE` 或 **混合符号（pad 有正有负）** |
| edge | `outShapeSize ≤ SIMT_BRANCH_SIZE` 或 `dimNum > 4` 或（`dimNum == 4 && padFront[0] != 0`）或 **混合符号（pad 有正有负）** |
| reflect / symmetric | `outShapeSize ≤ SIMT_BRANCH_SIZE` 或 `dimNum > 5` 或 **混合符号（pad 有正有负）** |
| circular | `outShapeSize ≤ SIMT_BRANCH_SIZE` 或 `dimNum > 5` 或 **混合符号（pad 有正有负）** |

- **符号路由（与 pad-model.md §2 对齐）**：全正 pad（所有 pad ≥ 0）→ SIMD 分支族（§3 四子模板）；全负 pad（所有 pad < 0）→ slice 合成路径（§4 `10000` 系列）；**混合符号（有正有负）→ SIMT 分支**。SIMD 四子模板的边界列口径（`inCopyLen[ubAxis]` 三分类、`REG_MASK_PAD` 边界列）按全正 pad 推导，混合符号下区间起止与 tile 切分口径不再成立，禁止进入 SIMD 子模板。

- **BIG_SIZE**：`inShapeSize > INT32_MAX || outShapeSize > INT32_MAX` 时 SIMT 模板切 BIG_SIZE 分支（64 位索引）。
- **负 padding（裁剪）**：全负 pad 统一走 slice 算子合成路径（§4 的 `10000` 系列），不进 SIMD 四子模板分派；其中 circular 子键（`10400`）采用「有效尺寸 + 偏移」取模裁剪语义（见 [index-mapping.md](index-mapping.md) §5）。

## 3 SIMD 四子模板（未触发 SIMT，仅全正 pad）

> **适用前提**：paddings 全正（所有 pad ≥ 0）。混合符号 pad 已在 §2 路由至 SIMT 分支，不进入本节四子模板。

记 `lastShapeSizeAlign = align(outShape[D-1] × dtypeBytes, vectorSize)`、`bufferSize` 由片上 `` `UB_CAPACITY` `` 分块推导：

| 子模板 | 分派条件 | 切分轴 | 边界列处理 |
|--------|---------|--------|-----------|
| **huge-width（切尾轴）** | `lastShapeSizeAlign > bufferSize`，或单轴&尾维>VL/2，或倒数第二维只能切 1 | 尾维 `ubAxis = D-1`，每 tile `ubFactor` 元素 | 单行，`` `REG_MASK_PAD` `` 双边补齐 |
| **normal-width（big-last-dim）** | 尾维 > VL/2 且不切尾轴 | 尾维之上的轴 | 多行，`` `REG_MASK_PAD` `` 右边界/双边补齐 |
| **gather（small-last-dim）** | 尾维 ≤ VL/2，扩展比小 | 尾维之上的轴 | `` `REG_GATHER` `` 按 index tensor 收集 |
| **scatter（small-last-dim）** | 尾维 ≤ VL/2，扩展比大（`inShape × 2 < outShape`） | 尾维之上的轴 | `` `REG_SCATTER` `` 按 index tensor 展开 |

- **gather vs scatter**（constant 模式专用判定）：`dimNum-1-vlAxis==1 && inShape[D-1]×2 < outShape[D-1]` 或含倒数第二维的扩展 `inShape×2 < outShape` 时用 scatter（输出比输入大得多、展开更省），否则 gather。
- **爆 UB 兜底**：big-last-dim / gather 切分后 `(outTileSize + additionTileSize) × 2 > ubSize` 时回退切尾轴。
- **用核率调优**：切分轴/因子使 tile 数偏离核数时（用核率 < 80%），跨维搜索切分轴/因子提升用核数，约束「每核数据量不增 + 用核数提升 + 切片 ≥ `` `MIN_PER_UB_SIZE` ``（最小每核切片字节数，默认 4KB = 4096 字节，需实际测试优化）」。

## 4 tilingKey 编码

tilingKey 为**三段式编码**（host/kernel 两侧对齐，须同步核对）：

```text
tilingKey = 模式基号 + 家族数字 + (dimNum − ubAxis) × 10
```

- **模式基号**：SIMT constant `20000`、reflect `21000`、symmetric `22000`、edge `23000`、circular `24000`（BIG_SIZE 为 `+1` → `20001/21001/…`）；SIMD constant `30000`、reflect `31000`、symmetric `32000`、edge `33000`、circular `34000`。
- **家族数字（子模板）**：`0`=cut-last-dim、`1`=big-last-dim、`2`=small-last-dim-gather、`3`=small-last-dim-scatter。
- **gather/scatter 索引位宽约束（家族 2/3 专用）**：gather/scatter 轨 tile 元素数 ≤ 索引 dtype 可寻址范围（`uint16` → 65536）；int8 raw 类 TILE_BYTES ≤ 64KB（uint16 索引封顶，防确定性静默错误）；UB 公式推导见 [pad-model.md](pad-model.md) §5。
- **维度偏移**：`(dimNum − ubAxis) × 10`，取值 `10/20/30/40`。
- **编码示例**：`30021 = 30000 + 1 + 20`（constant big-last-dim dim2）、`34022 = 34000 + 2 + 20`（circular gather dim2）、`30010 = 30000 + 0 + 10`（constant cut-last-dim）。
- 负 padding 裁剪走 slice 算子合成的 `10000` 系列 key（子键 `10100..10400`）。其中 `10103`（NDDMA LastDim）**可达**——切分轴为尾维（`ubIndex == dimNum−1`，如 1D 负 pad）时路由至 10103。
- **57 值全集**：SIMT 每模式 2（normal + BIG_SIZE）= 10；SIMD constant 10（cut×1 + big×3 + gather×3 + scatter×3）、reflect/symmetric/edge/circular 各 7（cut×1 + big×3 + gather×3，scatter 仅 constant）= 38；slice 子键 9（`10100..10400`）。共 **57** 个合法 tilingKey；**`ASCENDC_TPL` DECL 值域须程序化核对 57/57，遗漏值 = bug**。

kernel 入口按 tilingKey 逐分支分派到对应模板，与 host tiling 保持一致；修改任一侧必须同步核对。
