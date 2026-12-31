<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 逐维源索引映射

> 语言中立。定义五种填充模式的「输出坐标 → 源坐标」映射公式、负 padding（裁剪）处理与边界特判。
> 所有公式都是**纯标量整数/取整运算**（`` `MODE_INDEX_MAP` ``），不涉及原子/向量/搬运原语。

## 1 通用框架

输出元素 `y[outIdx]` 逐维解码为输出坐标 `(o_0, …, o_{D-1})`（`` `UINT_DIV_FAST` `` 快除，见 [work-mapping.md](work-mapping.md) §1），每维独立映射源坐标：

```text
t_d = o_d - padFront[d]                    // 输出坐标平移为「输入相对坐标」
i_d = ModeIndex_d(t_d, n_d)                // 按 mode 映射到 [0, n_d) 或越界
```

`t_d ∈ [0, n_d)` 时元素来自输入；否则按 mode 处理（constant 越界填常量、edge 钳制、reflect/symmetric 镜像、circular 取模）。

**p0/p1 读取规则与两族接口边界**：`padFront[d]`/`padBack[d]`（即 paddings 的 p0/p1 两列）按 [pad-model.md](pad-model.md) §1 布局读取——行主序 `[rank, 2]` 取 `paddings[d][0]/[1]`，列主序 `[2, rank]` 取 `paddings[0][d]/[1][d]`。两族接口边界：`[rank, 2]`（或 `[2, rank]`）为通用 pad 算子形态，`paddings_contiguous` 标志对 `[rank, 2]` **全 rank 无条件生效**（无 numel∈{4,6} 例外）；原生 1-D `[4]`/`[6]`（`[l,r,t,b]` / `[l,r,t,b,f,b]`）属循环填充族（host 展开前导维补 0、固定行主序、无该标志），为 aclnn 接口层适配，DSL 入口仅接受 `[rank, 2]`。判别依据：算子族（通用 pad 族 vs 循环填充族）与 paddings 张量形态（详见 [scene.md](scene.md) §2）。

## 2 constant（常量填充）

越界即填常量，不映射源：

```text
if 所有 d 满足 0 ≤ t_d < n_d： inIdx = Σ t_d × inStride[d]； y = x[inIdx]
else：                          y = constantValue（空 constant_values 时 = 0）
```

SIMT 实现为逐维判界 + 三元选择；SIMD 分 tile 实现为「先 `` `DUPLICATE_FILL` `` 填常量 → `` `DATA_COPY_PAD` `` 覆盖界内输入」（越界区域天然保留常量）。

## 3 edge（边缘钳制复制）

越界坐标钳制到边界：

```text
i_d = clamp(t_d, 0, n_d - 1) = min(max(t_d, 0), n_d - 1)
```

`inShape[d]==0` 且 `padFront[d]!=0 || padBack[d]!=0` 时 host 报错（无边缘可复制）。

## 4 reflect / symmetric（镜像）

镜像两种变体，差在「是否含边界」：

| 模式 | 边界 | 镜像周期 | pad 约束 |
|------|------|---------|---------|
| **reflect** | 不含边界 | `2(n_d - 1)` | `pad ≤ n_d - 1` |
| **symmetric** | 含边界 | `2n_d` | `pad ≤ n_d` |

**概念公式**（镜像反射，`reflect` 为不含边界周期 `P=2(n-1)`、`symmetric` 为含边界周期 `P=2n`）：

```text
reflect：   t' = ((t_d % P) + P) % P； i_d = t' < n_d ? t' : (2(n_d-1) - t')
symmetric： t' = ((t_d % P) + P) % P； i_d = t' < n_d ? t' : (2n_d - 1 - t')
```

**分支化 abs 公式**（无分支写法，语义等价）：

```text
reflect：   i_d = |t| - |t - (n-1)| - t + (n-1)
symmetric： i_d = (|2t+1| - |2(t-(n-1))-1|) / 2 - t + (n-1)
```

- 两公式只差在边界端点的归属（`reflect` 不含 `t=0`/`t=n-1` 的边界值，`symmetric` 含）；`t` 在 `[0, n)` 内两式结果一致。
- SIMD 分 tile 镜像模板不逐元素算镜像 index，而是「按段 `` `DATA_COPY_PAD` `` 正向/反向搬入 + 边界列补齐」，语义同 [kernel-skeleton.md](../adapters/ascendc/kernel-skeleton.md) §镜像。

## 5 circular（循环绕回）

周期性绕回，典型填充最后 2/3 维；范式支持任意维（最高 8 维，`dimNum > 5` 走 SIMT）：

```text
i_d = t_d mod n_d    // 负 t 需取正余数：if (t < 0) t += n_d；else if (t >= n_d) t -= n_d
```

- `pad ≤ n_d` 约束下绕回最多一圈，单次 `±n_d` 即回界内；`pad > n_d` 的多圈绕回需循环取模。
- **负 padding（裁剪）**：全负 pad 统一走 slice 合成路径（`10000` 系列）；circular 子键（`10400`）的裁剪语义为：用「有效尺寸 `eff_n = n_d + neg(padFront) + neg(padBack)` + 偏移 `cropBase`」表达源行起点，映射公式仍为取模，只是 `t_d` 与周期 `eff_n` 随裁剪量调整（见 [kernel-skeleton.md](../adapters/ascendc/kernel-skeleton.md) §circular）。

## 6 边界特判与约束汇总

| 模式 | 越界处理 | 端值归属 | pad 约束 |
|------|---------|---------|---------|
| constant | 填常量 | — | 无；fp8/fp4 packed 负 pad 禁令与尾维 pad 偶数约束见 [pad-model.md](pad-model.md) §2 |
| edge | 钳制 `[0, n-1]` | 两端都归边界 | `n==0 → pad==0` |
| reflect | 镜像 | 不含边界 | `pad ≤ n-1` |
| symmetric | 镜像 | 含边界 | `pad ≤ n` |
| circular | 取模绕回 | 周期首尾相接 | `pad ≤ n`（负裁剪后有效尺寸 > 0） |

- 逐维映射**独立**，各维 mode 一致（同一算子单一 mode，但每维 `n_d`/`pad_d` 不同）。
- SIMT 逐元素模板在 `` `GM_DIRECT_COPY` `` 前判界（constant/edge/reflect/circular 各自的分支），映射错误会静默读越界或填错值；UT 需覆盖 `t=0`、`t=n-1`、`t=n`、`t<0` 端值。
