<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# FastDFT Kernel 设计

## 1 数据流

```text
[plan 准备/生成] → plan (GM) → Cube Matmul: X(B×n) · W(n×modeLength) → Y(B×modeLength)
```

- `W` 含 DFT 实/虚系数与 norm 折叠系数；
- 执行模型为 Cube + Vector/SIMT 混合；Matmul 直接读写 GM；
- 输出为实虚交错（或接口约定的分平面布局）。

## 2 阶段设计

1. **plan 阶段**：若 plan 由设备生成，AIV 并行生成 DFT 系数并按对齐布局写入 plan 区；完成后全核发布。
2. **计算阶段**：按每核 batch 区间构造单 Matmul（M=本核行数，N=`modeLength`，K=`n`）；尾核以实际行数限制读写范围。
3. **尾部/输出**：非对齐尾部在 plan 生成阶段补齐；输出只写有效列，避免越界。

## 3 地址与尾核

- 每核输入起点 = batch 起点 × `n`；输出起点 = batch 起点 × `modeLength`；
- 尾核只处理实际行数；非活跃核不启动 Matmul；
- 所有偏移用 64 位，防大 batch/大 n 溢出。

## 4 同步

1. plan 生成完成 → 等待生成阶段全部完成 → 全核 barrier → 重置上下文；
2. Matmul 与尾部/输出之间按目标 Matmul 接口完成同步；
3. plan 由 Host/外部提供时，跳过生成阶段但仍需保证 plan 对消费核可见。

## 5 设计自检

- [ ] Matmul 的 M/N/K 与 Host 的 batch 分核、`modeLength`、`n` 一致；
- [ ] 尾核/非活跃核不越界、不重复写；
- [ ] plan 布局与生成/输入方案一致，norm 已正确折叠；
- [ ] 输出只覆盖有效区间；
- [ ] 同步顺序符合本路径的注册/初始化要求。
