<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# FastDFT DAG 与 Buffer 设计

## 1 数据流 DAG

```text
plan 准备/生成 → plan (GM)
                    │
X (GM) ─────────────┴→ Matmul → Y (GM)
```

- plan 阶段与计算阶段通过全核发布/同步交接；
- Matmul 直接读写 GM，不需要额外的 CopyIn/CopyOut 阶段；
- 尾部处理只影响 plan 或输出有效列，不改变 batch 区间划分。

## 2 Buffer 设计

| Buffer | 位置 | 作用 | 容量设计 |
|---|---|---|---|
| plan | GM user workspace 起始 | DFT 实/虚系数与 norm 折叠 | 由 DFT 矩阵布局与对齐计算 |
| X | GM 输入 | batch 行 × n | 输入 shape |
| W | GM plan 区 | n × modeLength（实/虚组织由布局决定） | plan 布局 |
| Y | GM 输出 | batch 行 × modeLength | 输出 shape |
| plan 生成临时区 | UB | DftGen 中间/对齐 | 在 UB 预算内按阶段复用 |
| 尾部辅助区 | UB | 补零/截取 | 按尾部大小分配 |

## 3 划分原则

1. plan 与计算区分离：plan 在 user workspace 起始，按对齐长度占位；后续区从对齐偏移开始。
2. plan 不占 UB；UB 只服务生成/尾部，避免挤占 Matmul 资源。
3. 每核只访问自己的 batch 区间；临时区在 batch 循环内复用。
4. 若 plan 来自外部输入，需在设计中明确输入布局、对齐与容量校验，且不与计算区重叠。
