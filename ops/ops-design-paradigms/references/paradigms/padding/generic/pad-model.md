<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 规格与 tiling 推导

> 语言中立。定义 paddings 布局与语义、shape/stride 推导、维度坍缩、空 tensor、dtype improve 与分 tile 切分轴推导。

## 1 paddings 语义与布局

`paddings` 为 `[rank, 2]` 或 `[2, rank]`（`paddings_contiguous=false` 列主序）张量：

| 布局 | 形状 | `paddings[d]` 读法 |
|------|------|-------------------|
| 行主序（`paddings_contiguous=true`） | `[rank, 2]` | `[padFront[d], padBack[d]]` = `paddings[d][0] / [1]` |
| 列主序（`paddings_contiguous=false`） | `[2, rank]` | `padFront[d] = paddings[0][d]`、`padBack[d] = paddings[1][d]` |

`padFront[d]`/`padBack[d]` 为该维首（低下标）/尾（高下标）端填充数，可为 0；circular 模式允许负值（裁剪）。各模式 pad 约束（[index-mapping.md](index-mapping.md) §5）由 host tiling 校验。

**paddings 值依赖（必须声明）**：paddings 是值依赖张量——infershape/tiling 需解引用其 `GetData<T>()` 读取实际 pad 值（输出 shape 由值推导）。按 [value-depend-process.md](../../common/value-depend-process.md) 在 `op_def`（`ValueDepend`）、`IMPL_OP_INFERSHAPE`（`InputsDataDependency`）、`IMPL_OP_OPTILING`（`TilingInputsDataDependency`）三处同时声明；infershape 读取前须做 host 可读性防御（`paddingsIsHostReadable` 类判定，不可读时走设备侧安全路径），**禁止在 infershape 直接解引用设备值**。

## 2 shape 与 stride 推导

行主序下逐维反向（从最末维 `D-1` 到 0）计算：

```text
outShape[d] = inShape[d] + padFront[d] + padBack[d]
inStride[d] = ∏_{k=d+1}^{D-1} inShape[k]      // 行主序连续
outStride[d] = ∏_{k=d+1}^{D-1} outShape[k]
inShapeSize  = ∏ inShape[d]， outShapeSize = ∏ outShape[d]
```

- **通用规则**：任何一维 `outShape[d] < 0`（即 `inShape[d] + padFront[d] + padBack[d] < 0`）→ host 报错（负 padding 裁剪过度）；`outShape[d] == 0` → empty tensor，允许（走空 tensor 坍缩，见 §3）。
- **circular 专项**：裁剪后有效尺寸必须 `> 0`（`inShape[d] + padFront[d] + padBack[d] > 0`）；crop-to-zero（`== 0`）→ host 报错（与 [scene.md](scene.md) §2、[index-mapping.md](index-mapping.md) §6 一致）。
- **fp8/fp4 packed dtype 负 pad 禁令**：fp8/fp4 packed dtype 的 paddings 数组不得含负数（负裁剪不支持）；host tiling 各模式路径（统一公共入口或 DoTilingModeEdge/Mirror/Circular/Constant 等）都必须调用该校验，**不得仅 constant 入口**；错误码 `161002`（attribute_value_out_of_range）。
- **符号路由分类（host tiling 分派前提）**：按 paddings 符号分类路由——**全正**（所有 pad ≥ 0）→ SIMD 分支族（CUT/BIG/GATHER/SCATTER，见 [template-selection.md](template-selection.md)）；**全负**（所有 pad < 0）→ slice 算子合成路径（`10000` 系列 key）；**混合符号**（有正有负）→ SIMT 分支。旗标计算（`isPadAllPositive_`/`isPadAllNegative_`）须互斥赋值且与路由一致。
- 元素数 `outShapeSize`/`inShapeSize` 超过 `` `INT32_MAX` `` 时 SIMT 模板切 BIG_SIZE 分支（64 位索引），见 [template-selection.md](template-selection.md)。

### 2.1 负 padding formula 构造（spec/reference 实现）

spec 的 `formula` 或 `reference_oracle` 实现负 padding（裁剪）时，**禁止直接调用 `np.pad`/`F.pad`**（负宽 `ValueError`）。须采用"先裁剪后填充"两步模式：

```python
# 逐维：先按负 pad 裁剪切片，再对非负 pad 填充
for d in range(rank):
    lo = max(0, -padFront[d])   # 裁剪起点
    hi = inShape[d] - max(0, -padBack[d])  # 裁剪终点
    sl = [slice(None)] * rank
    sl[d] = slice(lo, hi)
    x = x[tuple(sl)]  # 切片裁剪第 d 维
    pw_front = max(0, padFront[d])
    pw_back  = max(0, padBack[d])
    x = np.pad(x, [(0, 0)] * d + [(pw_front, pw_back)] + [(0, 0)] * (rank - d - 1), mode=...)  # 仅非负 pad
```

- **裁剪区间**：`[max(-front, 0), in + min(back, 0)]`，切片后再 `np.pad`（宽度 `pw*(pw>0)` 钳到非负）
- **rank 0–8**：用 `np.s_` 切片条目 + `IfExp` 守卫表达，避免 `np.pad` 负宽
- 该模式适用于 spec `formula`、`reference_oracle` 及独立 Golden 实现

## 3 维度坍缩与空 tensor

host 侧在计算 tiling 前对 shape 做规整，减少无效维度：

1. **单位维坍缩**：`inShape[d]==1 && outShape[d]==1` 的维直接丢弃（`dimNum--`）。
2. **零 pad 连续维合并**：`padFront[d]==0 && padBack[d]==0` 的连续维合并成一根轴（`inShape`/`outShape` 相乘、`padFront/back` 按 stride 折叠）。
3. **空 tensor 坍缩**：`outShapeSize==0` 时坍缩为 `dimNum=1, inShape[0]=0`，kernel 按 `ubTotalCount==0` 早退。

坍缩保证 `dimNum ≤ 8`（最大维度数，默认 8），SIMT 逐维特化与 SIMD 切分轴数组按 8 维静态展开。

## 4 dtype improve（SIMT 带宽提升）

SIMT 模板在尾维无 pad 时把窄 dtype 重解释为宽 dtype（`` `DTYPE_IMPROVE` ``），提升单线程访存带宽：

```text
lastAxisBytes = inShape[D-1] * dtypeBytes
if (padFront[D-1]==0 && padBack[D-1]==0)：
    dtypeSize<8 && lastAxisBytes%8==0 → improve=8（int64）
    else dtypeSize<4 && lastAxisBytes%4==0 → improve=4（int32）
    else dtypeSize<2 && lastAxisBytes%2==0 → improve=2（int16）
```

- 提升后 `inShape/outShape/leftPad/rightPad[D-1]` 与所有 `inStride/outStride` 除以 `ratio = improve/dtypeBytes`；「提升后字节宽 / 原始字节宽」记入 tiling 供 kernel 反解常量字节。
- **fp8/fp4 packed 不做 improve**（packed 语义不适用位宽重解释）；fp4 常量需低位复制（`constValue = (low4<<4)|low4`）。
- **fp4 packed 视图归一（须全模式）**：fp4 packed dtype 在 host tiling **各模式路径**（DoTilingMode* + SIMT 分派）均须做 packed 视图归一（`` `FP4_PACK` ``：`DT_INT8` 重解释 + 尾轴 //2 + 尾轴/pad 偶数约束）；**仅 constant 路径归一 = 缺陷**——非 constant 路径逻辑视图原样下发 → kernel 按逻辑视图索引 packed 字节流 → 确定性错误 + OOB 写。**fp4 末维奇数为契约外**：尾轴奇数 → host 报错（错误码 `161002`，attribute_value_out_of_range），不做取偶归一。

## 5 分 tile 切分轴与因子推导（SIMD 模板）

SIMD 分 tile 模板把输出沿**切分轴 `ubAxis`** 切成每 tile `ubFactor` 个元素的连续块，`ubAxis` 及以上维整段装入 UB：

```text
// 从最末维往前累乘，找到首个使「尾维对齐宽 × 高维尺寸」超过 bufferSize 的轴
dimSizeInUb = dtypeBytes
for i = D-1 .. 0：
    dimSizeInUb *= (i==D-1 && isBigLastDim) ? align(outShape[i], blockSize) : outShape[i]
    if dimSizeInUb >= bufferSize： ubAxis = i; break
```

- **`ubFactor`**：`ubAxis` 维每 tile 元素数，由 `bufferSize / (dimSizeInUb / outShape[ubAxis])` 推出并 clamp 到 `[1, inShape[ubAxis]]`。
- **`outTileSize`**：单 tile 输出字节（32B 对齐）；**`additionTileSize`**：边界列补齐/左 pad 列辅助空间（按模板不同取 `vectorSize` 或尾维对齐宽）。
- **`ubTotalCount` / `ubPerCount`**：总 tile 数 / 每核 tile 数，由 `ceil(outShape[ubAxis]/ubFactor) × ∏_{i<ubAxis} outShape[i]` 分核得到。
- 切分轴超 4 维（`dimNum - ubAxis > 4`）时 clamp 到末 4 维内，超出部分整段装入。

### 5.1 per-mode bufferSize 与切分口径（host tiling）

各模式 SIMD 缓冲大小与切分轴口径：

| 模式 | bufferSize 公式 | additionTileSize | 切分轴口径 |
|------|----------------|-----------------|-----------|
| constant / edge | `Align(ubSize/2 − VL, VL)`（Clamp 64KB；constant 1 字节 dtype 65536 封顶；edge 无 Clamp、不支持 B4 packed） | 切尾轴/big-last-dim：`VL` / 尾维对齐宽；gather/scatter：`outTileSize + VL` | 输出侧（`DoFindSplitAxis`） |
| reflect / symmetric（mirror） | 切尾轴系 `Align(ubSize/6 − VL, VL)`；big/gather 系 `Align((ubSize − 2VL − 4×blockSize)/6 − VL, VL)` | `2×VL` | 输入侧（`DoFindSplitAxisByInput`） |
| circular | `(ubSize − 2VL)/2/VL×VL`（min 64KB/max VL）；小尾轴系 `(ubSize − 2VL − 4×blockSize)/4 − VL` | `VL` | 输入侧（`DoFindSplitAxisByInput`） |

- **gather/scatter 索引位宽约束**：gather/scatter 轨 tile 元素数 ≤ 索引 dtype 可寻址范围（`uint16` → 65536）；int8 类 TILE_BYTES ≤ 64KB（uint16 索引封顶）。
- **slice 合成路径 UB 预算（双缓冲 cacheLineSize 双扣）**：slice 合成路径（`10000` 系列，gather 子键含 `idxInitBuf` 索引张量）的 UB 预算须满足 `2×(ubSizeInput + ubSizeOutput) + idxInitBuf(512B) ≤ ubSize`——`halfUbSize` 扣减须**双扣 `cacheLineSize`**（双缓冲下每 set 加回 1 份、共 2 set）；仅扣 1 份 → 合计越界。

## 6 tiling 字段契约

host tiling 产出的 tiling 结构（kernel 侧解析）至少含：

| 字段 | 语义 |
|------|------|
| `dimNum` | 坍缩后维度数（≤ 8） |
| `ubAxis` / `ubFactor` | SIMD 切分轴 / 切分因子 |
| `improveDtypeSize` / `originDtypeSize` | dtype improve 提升后/前字节宽（SIMT 常量反解用） |
| `ubPerCount` / `ubTotalCount` | 每核 tile 数 / 总 tile 数 |
| `outTileSize` / `additionTileSize` | 单 tile 输出字节 / 辅助空间字节 |
| `inShape[] / outShape[]` | 输入 / 输出各维尺寸 |
| `inStride[] / outStride[]` | 输入 / 输出各维 stride |
| `leftPad[]` | 各维首端填充数（右端由 `outShape - inShape - leftPad` 反推，或单独 `rightPad[]`） |
