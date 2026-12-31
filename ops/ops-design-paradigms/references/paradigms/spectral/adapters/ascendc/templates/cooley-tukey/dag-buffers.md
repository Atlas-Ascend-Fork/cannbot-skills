<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Cooley-Tukey DAG 与 Buffer 设计

## 1 数据流 DAG

```text
x (GM) → 第一级 DFT (a) → 中间结果 (GM)
                              │
                    重排 + twiddle 复数乘 (UB/SIMT)
                              │
                    第二级 DFT (b) → 中间结果 (GM)
                              │
                    twiddle 复数乘 + 第三级 DFT (c) → 尾部/输出 (GM)
```

- 每级 Matmul 以 GM 为输入输出；中间结果在 GM 临时区 ping-pong；
- 复数乘/重排在 UB 完成，GM↔UB 由 MTE 搬运；
- 阶段间按数据依赖同步，不要求跨核数据交换（batch 区间独立）。

## 2 Buffer 设计

| Buffer | 位置 | 作用 | 容量设计 |
|---|---|---|---|
| plan | GM user workspace 起始 | 三级 DFT 实/虚矩阵与 twiddle | 按三级矩阵布局计算，对齐后占位 |
| 每核临时区 | GM compute workspace | 各级中间结果、实/虚平面、尾部 | 覆盖 `2*M + r*T + 1`（float 元素，`r` 为最后有效 radix）并对齐；按核数乘 |
| Matmul 输入/系数/输出 | GM | 各级 A/B/C | 按各级 M/N/K 与 tile 配置 |
| 复数乘 UB | UB | twiddle 实/虚、输入/输出 | 在 UB 预算内按阶段复用 |
| 重排 UB | UB | 跨步拷贝/解交织 | 按当前 radix/规模分配 |

## 3 划分原则

1. 每核临时区按核号偏移，batch 循环内复用，不乘 batch；
2. plan 与临时区分离；plan 偏移由 Host 计算并下发；
3. 第一级输出含实/虚与尾部补齐；后续级按实虚平面或交错布局处理，布局在阶段间保持一致；
4. 临时区长度必须覆盖最坏情况（M 为普通 n 或 Bluestein 的 lengthPad；末级有效 radix `r` 与 `tailSize` 相关）；
5. 每级 Matmul 的 tile 配置独立，但与因子/长度同源；
6. 大规模/特殊长度可拆分迭代与分块处理，buffer 语义与阶段依赖保持一致。
