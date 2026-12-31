<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 形状预处理

## 1 batch 展平

输入 `x` 的末轴是信号轴，前面的维构成 batch：

```text
x.shape = [d0, d1, ..., d_{r-2}, n]
B = d0 * d1 * ... * d_{r-2}
```

Host 校验 `x` 非 scalar、末轴等于 `n`、`n ≥ 1`、`dtype` 符合目标支持域。2D 输入 `[N1,N2]` 的行 FFT 视 `N1` 为行数；列 FFT 前需转置语义。

## 2 输出 shape

| 族 | 输入逻辑末轴 | 输出逻辑末轴 | 物理存储说明 |
|---|---|---|---|
| C2C | `n` 个复数 | `n` 个复数 | 实虚交错时为 `2n` 个元素，或分平面存储 |
| R2C | `n` 个实数 | `⌊n/2⌋+1` 个复数 | 实虚交错可存为 `[..., bins, 2]` 或展平为 `2*bins` 个元素 |
| C2R | `⌊n/2⌋+1` 个复数 | `n` 个实数 | 实数连续存储 |
| 2D R2C | `[N1, N2]` 个实数 | `[N1, ⌊N2/2⌋+1]` 个复数 | 每行实虚交错或分平面 |

逻辑末轴描述复数/频点数量，物理存储描述实际元素排布；两者由接口契约明确区分，并在 TilingData 中表达布局。

## 3 因子分解与 Bluestein M 搜索

### 3.1 候选因子

```text
candidates = [2..64] 内的候选值（按目标设计与设备约束）
factors = []
temp = n
for f in reversed(candidates):
    while temp % f == 0 and len(factors) < 3:
        factors.append(f)
        temp //= f
if temp != 1:
    当前 3 级候选因子分解失败（进入 Bluestein，或按适配层声明的扩展域处理）
factors 补齐到 3 个（不足补 1）
```

要求：

- 最多三级；`a*b*c == n` 时可用 CT；
- 三级、每级因子位于 `[2,64]` 时，CT 支持域上界为 `64^3`；超过该上界需扩展级数/因子范围或在适配层声明为不支持；
- 优先选择逐级 base tile 效率高、重排跨步小、plan 小的组合；实现可扩展第一级 radix，但必须在适配层声明并重新标定支持域；
- 非 32B 对齐的首级输出行需要单独重排路径（逐行 pad 或分块拷贝）。

### 3.2 Bluestein M

```text
pow2 = 2 * next_pow2(n)          # 实际取 2 * 2^ceil(log2(n)) 对应的长度
M_min = 2*n - 1
M_max = pow2
M ∈ [M_min, M_max]，且 M 能分解为候选因子
```

若找不到可分解的 `M`，回退到 `M = pow2` 并用通用因子生成逻辑；若 `pow2` 在当前级数/因子支持域内仍不可分解，报告不支持，不静默截断。

## 4 对齐与 padding

| 对象 | 处理 |
|---|---|
| DFT 矩阵行/列 | 按目标 Matmul 布局的对齐粒度补齐；必要时额外保留完整对齐块 |
| 中间结果 | 尾部补齐到对齐粒度，避免非对齐读写 |
| 非对齐输入/输出 | 使用 `NONALIGNED_COPY`（pad/stride）处理尾块 |
| 奇数长度 | CT 因子分解或 Bluestein；不能假定 2 的幂 |

## 5 n 的边界

- `n = 1`：R2C 输出 1 个复数（实虚 `[x,0]`）；C2R 输入 1 个复数输出 1 个实数。
- `n` 非 2 的幂、含质因子、奇数：先尝试 CT，再尝试 Bluestein。
- `n` 超出 FastDFT 上限：走 CT 或 Bluestein。
- `n` 超出当前 plan/workspace 容量或候选因子/级数支持域：报告不支持或拆分策略，不在 kernel 内静默降级。
- `B = 0`（空 batch）：Host 拒绝或按目标接口定义返回空输出；Kernel 不启动计算。

## 6 预处理输出（设计分组）

预处理结果按职责分组传给后续 Tiling/Kernel 设计，具体字段名与布局由接口和实现确定：

| 分组 | 内容 | 用途 |
|---|---|---|
| 输入/路径 | `n`、方向、norm、路径选择 | 长度校验、路径判定、norm 系数 |
| 长度/因子 | Bluestein M（`lengthPad`）、三级因子、输出长度、尾部差异 | 各级 radix、输出布局、尾部截取 |
| batch 分核 | 每核基数/尾数或等价区间描述 | Kernel 分核与尾核处理 |
| plan 布局 | DFT/twiddle/chirp 各段尺寸与偏移 | 系数生成与访问 |
| workspace | plan 对齐长度、每核临时区、总量 | 资源分配与偏移 |
| UB 预算 | 平台 UB 减运行上下文预留 | Kernel 临时区上限 |
| norm 系数 | 缩放与补偿 | 系数生成/输出缩放 |

字段的 Host 来源、单位与 Kernel 消费点必须一一对应，并在语言适配层的概览中保持一致。
