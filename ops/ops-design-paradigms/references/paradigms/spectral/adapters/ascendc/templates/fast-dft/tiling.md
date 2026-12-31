<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# FastDFT Tiling 设计

## 1 设计目标

- 小 N 直接 DFT 矩阵乘：`Y = X · W`，`X` 为 batch 行 × `n`，`W` 为 `n × modeLength`，`Y` 为 batch 行 × `modeLength`；
- `modeLength = 2*(⌊n/2⌋+1)`（实虚交错输出，逻辑输出 `⌊n/2⌋+1` 个复数）；
- norm 折叠到 `W`，Kernel 不再单独缩放；
- 单 Matmul 完成主体，UB 只服务 plan 生成与尾部辅助。

## 2 UB 设计

- 可用预算 `UB_BUDGET` 在代码运行期从平台接口查询（平台 UB 容量扣除运行上下文预留），`ubLen = UB_BUDGET / sizeof(float)`；
- DftGen 临时区与尾部辅助区按对齐粒度分配，阶段内复用；
- plan 在 GM，不占 UB；Kernel 只消费 Host 下发的 UB 预算，不重新查询平台 UB；
- 若目标平台 DftGen 需要更多临时区，应在设计阶段重新计算 UB 预算并校验总量。

## 3 多核切分

按 batch 分核，两种可选设计：

- **均分式**：`q=ceil(B/C)`、`full=B/q`、`rem=B%q`；前 `full` 核各 `q`，下一核 `rem`，其余核不启动；尾核以真实行数限制读写；
- **基数+尾数式**：每核 `B/C`，前 `B%C` 核各 +1；按核号计算起点与数量。

无论哪种，要求区间连续、完整、不重叠；非活跃核在需要全核同步的阶段到达 barrier，计算阶段不启动。

## 4 Matmul tile 设计

| 维度 | 设计含义 |
|---|---|
| M | 每核 batch 行数（尾核取实际行数） |
| N | `modeLength = 2*(⌊n/2⌋+1)` |
| K | `n` |

baseM/baseN/baseK/depth 由目标设备的 L1/L0A/L0B 预算与 Matmul 接口标定；K 维大时按 L1 容量分块。tile 参数与 `modeLength`/`n` 必须与 Host 一致，不写死。

## 5 Workspace 设计

```text
plan 长度 = DFT 实/虚矩阵及对齐后的总大小
planAlignedBytes = plan 字节按目标对齐粒度向上取整
workspace = planAlignedBytes + 运行期查询的平台系统 Matmul workspace
```

FastDFT 无 CT 每核临时区；plan 位于 user workspace 起始。若采用外部 plan，则 plan 区可由输入替代，但接口/对齐/布局需在设计中写明。

## 6 切分后处理

1. 写入 plan 对齐长度、路径、batch 分核、输出长度、UB 预算与 norm 系数；
2. 尾核/非活跃核区间与读写上界明确；
3. 输出只覆盖 `modeLength` 列；非对齐尾部由 plan 生成或尾部处理补齐；
4. 若目标平台/接口只支持部分 N，Host 对超限输入返回明确错误。
