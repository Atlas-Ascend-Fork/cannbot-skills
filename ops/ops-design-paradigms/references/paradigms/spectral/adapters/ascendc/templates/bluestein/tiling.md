<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Bluestein Tiling 设计

## 1 设计目标

- 对不可按候选因子分解的长度 `n`，用 chirp-z 把 DFT 化为长度 `M` 的卷积；
- 复用 Cooley-Tukey 的正向/反向 CT 作为内部变换；
- 追加 alpha、conjBeta、ctBeta 等系数与 real/imag 双平面工作区；
- 输出仍为 `⌊n/2⌋+1` 个复数（R2C），实虚交错截取前 `2*(⌊n/2⌋+1)` 个元素。

## 2 M 与因子设计

```text
M ∈ [2n-1, 2*next_pow2(n)]
优先选择可分解为候选因子的 M；找不到则回退到上界
factors = 对 M 的三级分解
```

- 第一级 radix 可按适配层支持域扩展（示例为 `96/128`，用于覆盖 `M ≤ 524288`）；扩展值需在适配层/示例中声明并纳入验证；
- `lengthPad = M`；M 同时影响 CT 因子、plan 布局、每核临时区与双平面容量；
- 若 M 无法分解，报告不支持或调整设计，不在 kernel 内静默截断；
- 输出长度与 M 无关，按原 `n` 计算 `outLength = n//2+1`。

## 3 分核与临时区

- 按 batch 分核；核内可逐 batch 循环，内部 CT 每次处理一个 batch 并复用每核临时区；
- 每核临时区至少覆盖 `2M + r*tailSize + 1`（float 元素，`r` 为最后有效 radix，按目标对齐粒度取整），总临时区按核数乘；
- Bluestein 额外需要 real/imag 双平面与 ctBeta 相关区；这些区与 CT 临时区分阶段复用或独立规划，不能重叠。

## 4 Workspace 设计

```text
plan 长度 = 2 * CT plan 长度 + 2n + 8M（追加 pack 与 chirp 系数）
planAlignedBytes = plan 字节按对齐粒度向上取整
每核 CT 临时区 = 对齐后的 2M + r*tailSize + 1
双平面/chirp 区 = 按核数与 M 计算的 real/imag/ctBeta 区域
workspace = planAlignedBytes + 每核临时区总量 + 双平面/chirp 区 + 平台系统段
```

所有中间计算用 64 位；按运行期核数计算，不写死核数；包装后的 β 序列区可与主计算区分阶段复用。

## 5 Matmul tile 设计

- 正/反向 CT 复用 Cooley-Tukey 的 tile 设计方法，但 M/K 维使用 `lengthPad` 与 Bluestein 专用因子；
- chirp/ctBeta/conjBeta 乘法由 Vector/SIMT 完成，不进入 Matmul tile；
- 第一级 K 维需包含 chirp 组织（如 `2a` 量级），按目标 Matmul 接口标定。

## 6 切分后处理

1. 写入 `lengthPad`、`factors`、`tailSize`、临时区长度/总量、双平面/chirp 偏移、plan 偏移、UB 预算与 norm 系数；
2. 每核按分核设计只处理本核 batch；非活跃核在 plan 发布阶段到达 barrier；
3. 输出截取前 `2*(⌊n/2⌋+1)` 个元素；
4. 反向 CT 的 `1/M` 缩放与 norm 补偿在系数/反向 pack 中处理，避免重复缩放。
