<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Bluestein DAG 与 Buffer 设计

## 1 数据流 DAG

```text
x → 乘 alpha/补零 → real/imag 双平面
  → 正向 CT → ctBeta 乘/拆平面 → 反向 CT → conjBeta 乘 → 截取输出
```

基础 plan 与 `ctBeta` 分两段生成/发布；`ctBeta` 生成复用一次内部正向 CT，其临时区与主计算区分阶段复用。

## 2 Buffer 设计

| Buffer | 位置 | 作用 | 容量设计 |
|---|---|---|---|
| CT plan + Bluestein 追加 pack | GM user workspace 起始 | DFT/twiddle、back pack、alpha、conjBeta、ctBeta | 按 M、n 与对齐计算 |
| 每核 CT 临时区 | GM compute workspace | CT 中间结果 | 覆盖 `2M + r*tailSize + 1`（float 元素，`r` 为最后有效 radix）并对齐，按核数乘 |
| real/imag 双平面 | GM compute workspace | chirp 输入、ctBeta 乘结果 | 按 M 与核数计算 |
| ctBeta 相关区 | GM/UB | 包装后的 β 序列频谱与发布 | 与主计算区分阶段复用 |
| 复数乘 UB | UB | alpha/ctBeta/conjBeta 乘法 | 在 UB 预算内按阶段复用 |
| 拆分/补零 UB | UB | 实虚拆分、尾部补零 | 按当前规模分配 |

## 3 划分原则

1. plan 与计算区分离；plan 起始并按对齐占位；追加 pack 顺序固定（back pack → alpha → conjBeta → ctBeta）。
2. 双平面工作区与 CT 临时区不重叠；包装后的 β 序列区可与主计算区分阶段复用，设计需给出容量比较。
3. 每核临时区按核号偏移；核数变化必须重算布局，不写死核数。
4. 双平面输入区与中间结果区的尾部/补零空间需预留，不越界写。
5. 输出只保留有效频率区间；截取长度与 `outLength` 一致。
