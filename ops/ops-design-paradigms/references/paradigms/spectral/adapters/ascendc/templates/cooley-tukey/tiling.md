<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Cooley-Tukey Tiling 设计

## 1 设计目标

- 将长度 `n` 分解为最多三级因子 `a*b*c`，用三级 Matmul 完成各级 DFT；
- 中间结果在 GM 临时区 ping-pong，复数乘/重排由 Vector/SIMT 完成；
- 支持 R2C/C2C（及复用的 Bluestein 内部 CT）；`lengthPad` 用于 Bluestein 内部长度。

## 2 因子设计

- 候选因子由目标设备与算法约束给出；分解结果满足 `a*b*c == n`，不足三级补 1；
- 因子选择需综合：各级 Matmul 规模与 tile 效率、重排跨步成本、plan 大小、中间 batch/尾部开销；
- 小长度白名单可按设计保留（如固定长度走 CT），其它小 N 默认 FastDFT。

## 3 尾部与临时区设计

```text
r = 最后一个 > 1 的因子；无有效末级时 r = 1
tailSize = 0,                                      r <= 1
tailSize = 2 * ((⌊n/2⌋ + 1) - ⌊r/2⌋ * (n/r)),     r > 1   # 整数除法
每核临时区 >= 2*n + r*tailSize + 1（按对齐取整）
总临时区 = 核数 * 每核临时区（batch 循环复用，不乘 batch）
```

- `tailSize` 表示末级输出与完整 radix 输出的差异，决定末级输出截取/尾部处理；若实现只支持偶数末级 radix，需在设计中明确限制，否则须验证奇数末级 radix；
- 首级输出行可能非对齐，需在重排路径中处理（逐行对齐/分块拷贝）；
- 临时区长度与 tile 推导共用同一组因子/长度参数。

## 4 Matmul tile 设计

| 级 | M 维 | N 维 | K 维 | 设计关注 |
|---|---|---|---|---|
| 第一级 | 每核 batch 行数或 `n/a` | `2a` | `a` | 首级矩阵规模与尾部补齐 |
| 第二级 | radix b 对应行数 | `2a`（或等价分组） | `b` | 重排/复数乘后的分组，按 L0A/L0B 预算定 tile |
| 第三级 | `c/2` 输出行 | `(n/c)*2` | `c` | 只写非负频率区域，避免覆盖完整 radix 输出 |

tile 参数（baseM/baseN/baseK/depth）按目标设备标定，不写死；多 batch 较大时可使用批量 Matmul 模式。

## 5 多核与 workspace

- 按 batch 分核：每核基数/尾数或均分式；输入偏移 = batch 起点 × `n`，输出偏移 = batch 起点 × `2*outLength`（R2C 逻辑 `outLength = ⌊n/2⌋+1`）；
- 每核临时区按核号偏移，batch 循环内复用；
- workspace 设计：

```text
workspace = planAlignedBytes + 核数 * 每核临时区 + 运行期查询的平台系统段
```

plan 含三级 DFT 实/虚矩阵与 twiddle，按三级偏移组织；plan 获取方式可为外部/Host/设备生成（见 transform-model §10）。

## 6 切分后处理

1. 写入因子、`lengthPad`、`tailSize`、临时区长度/总量、batch 分核、plan 偏移、UB 预算与 norm 系数；
2. 尾核只处理实际 batch 数；非活跃核不启动 Matmul；
3. 末级只输出 `2*outLength` 个有效元素；
4. 非对齐/奇数长度由因子分解或 Bluestein 兜底，不在 kernel 内静默截断。
