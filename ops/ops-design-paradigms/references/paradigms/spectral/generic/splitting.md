<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 切分模型

## 1 多核切分

### 1.1 batch 分核

按 batch（末轴之前的展平样本数）分核，单核内串行处理自己的 batch 区间：

```text
C = CORE_NUM（逻辑任务组数；混合执行为 AIC 组数，纯 Vector 为 Vector 核数）
B = batches
if B == 0: 不启动计算或返回空输出
q = ceil(B / C)
full = B / q
rem = B % q
```

核内起点与数量：

```text
coreIdx < full:            start = coreIdx * q,          count = q
rem > 0 && coreIdx == full: start = full * q,            count = rem
其它:                      不启动 Matmul（dummy 注册或直接返回）
```

`B` 不被 `q` 整除时，尾核只处理 `rem` 个 batch，避免与满核重叠。

### 1.2 混合执行模型的核映射

当执行模型为 Cube + Vector 混合时，按生成设计/代码时从目标平台获取并固化的 `CUBE_VECTOR_RATIO`（1:1 或 1:2）确定核映射：

```text
按生成期固化的配比把逻辑 block/Cube 执行组映射到 Cube 与 Vector 核；
Cube 与 Vector 使用同一逻辑任务区间；
Vector 做打包/复数乘/重排，Cube 做各级 DFT 矩阵乘
```

映射规则由生成期平台事实与适配层确定，不写死 1:2 或固定除法因子。纯 SIMT 路径（部分 CT/Bluestein 子步骤）按核内线程跨步处理本核数据；线程数由 `THREAD_MAX` 与目标 shape 核定，不写死。

### 1.3 空任务

- `B = 0`：不 launch 计算，或由 Host 按接口契约返回空输出；
- `C` 大于实际 batch 数时，多余核不参与计算；仍需在需要全核同步的 plan 生成阶段到达 barrier；
- `CORE_NUM` 在代码运行期从平台信息获取；`CUBE_VECTOR_RATIO` 在生成设计/代码时从目标平台信息获取并固化；禁止写死。

## 2 UB 切分

Kernel 的片上临时区预算来源：

```text
UB_BUDGET = 运行时平台查询的 UB 容量 - runtimeContextReserve
ubLen = UB_BUDGET / sizeof(float)
```

运行上下文预留由语言适配层给出（例如 SIMT Data Cache）。临时区总占用不得超过 `UB_BUDGET`，并且与 Host 动态 UB 配置/TilingData 使用同一口径。

UB 内主要临时区：

- 复数乘的输入/输出临时区；
- twiddle 小矩阵/常量；
- 重排、解交织的中间临时区；
- 尾部补零/截取的辅助临时区。

CT/Bluestein 的临时区按目标对齐粒度分配，可采用单调增长（bump allocator）复用；释放仅回退游标，不释放真实内存。

## 3 GM workspace

### 3.1 规划

```text
userWorkspace = planAlignedBytes + computeWorkspaceBytes
plan 位于 userWorkspace 起始处
computeWorkspace 后移 planAlignedBytes
```

### 3.2 每核临时区

以 float 元素数为单位，设计下界为：

```text
r = factors 中最后一个 > 1 的因子；无有效末级时 r = 1
T = 0,                         r <= 1
T = 2 * ((⌊n/2⌋ + 1) - ⌊r/2⌋ * (n/r)),  r > 1   # 末级尾部差异；整数除法
M = isBluestein ? lengthPad : n
每核临时区 >= alignUp(2M + r*T + 1, 对齐粒度)   # 单位为 float 元素，对齐粒度需换算到元素
```

总临时区 = 核数 × 每核临时区；batch 循环内复用，不乘 batch。预留余量倍率与对齐粒度是目标设计参数，需按实现标定并在设计中记录。`T` 的推导需覆盖奇数末级 radix；若实现只支持偶数末级 radix，应在适配层明确限制。

### 3.3 plan 长度

```text
FastDFT:   plan = DFT 矩阵实/虚系数总量
普通 CT:   plan = 三级 DFT/twiddle pack 总量
Bluestein: plan = 2 * CT plan + 2n + 8M（追加 back pack 与 chirp 系数）
```

plan 字节按目标实现的对齐粒度向上取整；`planAlignedBytes` 写入 Host 下发参数。

### 3.4 总 workspace

```text
总 workspace = planAlignedBytes
             + 每核临时区总量
             + [Bluestein] 双平面/ctBeta 区
             + 平台系统 Matmul workspace
```

- 平台系统段从平台信息获取，不写死；
- Bluestein 双平面/ctBeta 区按 M 与核数计算，可与其他区按阶段复用；
- 所有中间计算使用 64 位，写入较小字段前检查范围。

## 4 Matmul tile 切分（设计）

各路径的 Matmul tile 由三个维度决定：M（每核 batch 行/输出行）、N（频点/radix 列）、K（输入/变换维）。具体 baseM/baseN/baseK/depth 是目标设备与 shape 的标定量，不在范式内写死。

| 路径 | M 维 | N 维 | K 维 | 设计要点 |
|---|---|---|---|---|
| FastDFT | 每核 batch 行数 | 实虚交错输出列 `2*(⌊n/2⌋+1)` | `n` | 单 Matmul；K 维大时按 L1/L0 预算分块 |
| CT 第一级 | 每核 batch 行数（或 `n/a`） | `2a` | `a` | 首级 radix 决定矩阵规模；尾部按 `tailSize` 处理 |
| CT 中间级 | radix b 的行数 | `2a`（或等价分组） | `b` | 重排/复数乘后的分组，按矩阵乘片上缓冲 ping-pong 标定 tile |
| CT 末级 | `c/2` 输出行 | `(n/c)*2` | `c` | 只写非负频率区域，避免覆盖完整 radix 输出 |
| Bluestein | 同 CT 结构 | 同 CT 结构 | 使用 `lengthPad` 与专用 radix | 正反向 CT 复用 CT tile 方法；chirp/ctBeta 乘法走 SIMT/UB |
| STFT（扩展） | 每核帧/行数 | `nfft//2+1`（onesided）或 `nfft` | `nfft` | 分帧由 AIV 完成；DFT 矩阵乘由 AIC 完成；窗/plan 乘在 AIV |

`tailSize`、每核临时区长度与 tile 推导必须共用同一组设计参数（因子、M、输出长度），Host 与 Kernel 不得各自推导不同口径。

## 5 切分后的处理（设计清单）

1. 片上存储预算：`UB_BUDGET`、`ubLen`、各临时区字节数（由适配层映射到具体片上存储）；
2. Workspace 规划：按路径与 shape 计算 plan 区、每核临时区、双平面/chirp 区；plan 与计算区分离；
3. 路径编码：TilingKey 表达结构性路径（FastDFT / CT / Bluestein / STFT 扩展），纯参数差异留在 TilingData；
4. Host 下发参数（TilingData）：字段按“输入/路径、因子与长度、batch 分核、plan/workspace 尺寸与偏移、UB 预算、norm 系数”分组，Host 来源与 Kernel 消费点一一对应；
5. 执行模型：按路径选择 Cube+Vector/SIMT 混合或纯 Vector/SIMT；
6. 尾核与空任务：明确区间、越界保护与不启动条件。

## 6 组合形态（STFT）切分要点

- 帧数 `T = (L - nfft) // hop + 1` 与 batch 维共同构成并行任务空间；帧/窗提取在 AIV 侧按帧分块，DFT 矩阵乘在 AIC 侧按 M（帧/行）分核。
- 窗函数长度不足 `nfft` 时先居中补零；窗/plan 可预乘后作为 DFT 系数或单独做一次向量乘。
- onesided 输出只保留 `nfft//2+1` 个频点；return_complex=false 时输出末维为实虚 2。
- 分帧工作区、窗/plan 工作区与 Matmul 临时区需分开规划，避免跨阶段覆盖。
- 可对常见属性组合（固定 nfft/hop/onesided/normalized 等）设置特化路径；特化路径仍需满足通用切分与输出契约，不改变语义。
