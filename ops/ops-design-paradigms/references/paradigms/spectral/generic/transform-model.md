<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 变换模型

## 1 DFT 定义与 norm

```text
Y[k] = s * Σ_{t=0}^{n-1} x[t] * exp(-j2πkt/n)
k = 0..n-1（C2C/C2R）或 k = 0..⌊n/2⌋（R2C）
```

| norm | PyTorch | 系数 `s` | 典型落地 |
|---|---|---|---|
| 1 | backward | 1 | 归一化省略 |
| 2 | forward | 1/n | 折叠进 DFT 矩阵或输出后乘 |
| 3 | ortho | 1/√n | 折叠进首级正向 DFT 或系数矩阵 |

反向变换：

```text
x[t] = (1/s) * Σ_{k} Y[k] * exp(+j2πkt/n)
```

## 2 共轭对称与 R2C/C2R

### R2C

实数输入的 DFT 满足共轭对称：

```text
Y[n-k] = conj(Y[k])
```

因此只需输出 `k=0..⌊n/2⌋`，共 `⌊n/2⌋+1` 个复数。

两条实现形态：

1. **直接矩阵乘**：`Y = X * W`，`X` 为 `B×n` 实数输入，`W` 为 `n×(⌊n/2⌋+1)` 复数系数（实部/虚部分开），norm 折叠进 `W`。
2. **实数打包**：偶数 `n` 时把实数输入打包成长度 `n/2` 的复数序列，做一次 C2C FFT，再乘 twiddle 后处理并截取半频谱；奇数 `n` 需要按接口约定单独处理打包/尾部。

### C2R

从半频谱恢复实数：

1. 构造 Hermitian 对称的完整频谱（镜像共轭）；
2. 做反向 C2C IFFT（含 norm 缩放）；
3. 取实部，输出 `n` 个实数。

也可复用“预处理 + 逆 FFT + 解包”的 real Stockham 变体，减少一次完整复数变换。

## 3 DFT 矩阵路径（FastDFT）

适用小 N。设计取值：`n ≤ 4096` 且不在小长度 CT 白名单内；上限需结合目标设备标定。

```text
Y = X * W
W_{k,t} = exp(-j2πkt/n)，必要时乘以 norm 系数
```

实现要点：

- 输入/系数/输出均为 ND 连续布局；
- 系数矩阵按实部、虚部拆列组织（或统一 ND 交错，由目标 Matmul 布局决定）；
- norm 折叠到 `W`，Kernel 不再单独做缩放；
- 为避免 `O(n²)`，大 N 不走本路径。

## 4 Cooley–Tukey 分解

### 4.1 因子分解

设 `n = a * b * c`（最多三级，`a,b,c` 在候选范围内）：

```text
第一级：按 a 分解
第二级：按 b 分解
第三级：按 c 分解
```

候选因子由目标设备与算法约束给出；基础设计取值使用 `[2,64]` 内的有序三因子，要求 `a*b*c == n`。因子选择需综合：

- 逐级 DFT 矩阵大小与 Matmul tile 效率；
- 每级重排的跨步拷贝成本；
- plan（DFT/twiddle）总大小；
- 中间 batch 与尾部补齐开销。

### 4.2 三级数据流（设计）

```text
第一级：xGm × dftReal(a) → matmulTmps[1]（含尾部补齐）
第二级：重排 + twiddle 复数乘 + dftMatmul(b)
第三级：twiddle 复数乘 + dftMatmul(c) + 尾部/共轭对称处理
```

中间结果保存在 GM 临时区，按 stage 交替读写；实部可直接写、虚部可按累加方式合并（是否支持原子累加由 Matmul 调用形态决定）。

### 4.3 Stockham 形态

与经典 Cooley-Tukey 的 in-place 位反转不同，Stockham 用两段 GM workspace ping-pong：

```text
CopyIn: x → workspace0
Stage_i: 读 workspace[i%2] → radix 蝶形 + twiddle → 写 workspace[1-i%2]
TransposeStage: 恢复自然序
CopyOut: workspace → y
```

要点：

- 不使用 bit-reversal；
- 每线程/每个输出位置独立，阶段间只依赖前一段 workspace；
- twiddle 矩阵放 GM，小矩阵可进 UB；
- 非对齐尾部用 `NONALIGNED_COPY` 或 pad；
- batch 分核，stage 内核内串行。

## 5 Bluestein（chirp-z）

对任意 `n`，用 chirp-z 把正向 DFT 化为卷积。取正向 DFT 的相位约定：

```text
α[t] = exp(-jπ t² / n)
β[m] = exp(+jπ m² / n)
Y[k] = α[k] * Σ_t x[t] α[t] β[k-t]
```

其中 `β` 需要按循环卷积长度 `M` 做负索引包装，`α[k] = conj(β[k])`。实现步骤：

```text
1. 输入 chirp 乘：x * α → real/imag 两平面，补零到 M
2. 正向 CT：对长度 M 做 FFT（复用 Cooley-Tukey）
3. 频域系数乘：乘 β 的频谱（ctBeta），并拆分平面
4. 反向 CT：对长度 M 做 IFFT（反向 pack 含 1/M）
5. 输出 chirp 乘：乘 conjBeta（即 α）
6. 截取前 2*(⌊n/2⌋+1) 个元素写 y
```

M 的选择区间：`2n-1 ≤ M ≤ 2·next_pow2(n)`；优先选可分解为小 radix 的 M。`M` 的 plan、workspace 和 tile 参数需单独计算，不能复用普通 CT 的临时区公式。

## 6 2D 行列分离

```text
行 FFT：batch 扩为 B*N1，每行长度 N2，复用 1D 模板
转置：(B,N1,N2) → (B,N2,N1)
列 FFT：每行长度 N1，复用 1D 模板
转回：(B,N2,N1) → (B,N1,N2)
```

固定尺寸 `{32,64,128}` 可走 DD 矩阵乘；一般尺寸走行列分离。转置成本需与计算成本共同评估。

## 7 算法路由（设计判定）

1. **小长度白名单 / FastDFT**：`n` 在 FastDFT 上限内且不命中小长度 CT 白名单 → FastDFT。
2. **Cooley-Tukey**：`n` 可分解为候选因子（且不在“仅 FastDFT”白名单外）→ 三级混合基数 CT。
3. **Bluestein**：`n` 不能按候选因子分解，或分解出的 M 不在可接受区间 → chirp-z。
4. **2D**：先判断是否固定尺寸 DD；否则行列分离。

> 阈值（4096、候选因子范围、M 搜索区间）是设计取值，应结合目标设备、shape 与 Matmul tile 效率标定；不在范式内写成平台默认事实。

## 8 plan 系数包

CT plan 布局：

```text
[dftReal | dftImag | twiddleReal | twiddleImag]
```

Bluestein 追加：

```text
[dftRealBack | dftImagBack | twiddleRealBack | twiddleImagBack | alpha | conjBetaReal | conjBetaImag | ctBetaReal | ctBetaImag]
```

- `twiddleRealBack` 可复用 `twiddleReal`；
- `alpha` 用于输入 chirp，`conjBeta` 用于最终输出，`ctBeta` 用于正反向变换之间的系数乘；
- norm 已折叠到首级正向 DFT；生成 `ctBeta` 时按 norm 补偿（具体系数由实现参数表达）；
- 反向 CT 预先带 `1/M` 缩放；
- 包装后的 `β` 序列的频谱由一次内部正向 CT 生成，不依赖外部 FFT。

## 9 STFT 组合方案（扩展）

STFT 可看作“滑动分帧 + 窗函数 + 帧内 DFT”，属于 Spectral 的组合形态。

### 9.1 数学定义

窗对齐（`winLength < nfft` 时居中补零）：

```text
left = floor((nfft - winLength) / 2)
window_pad[k] = window[k-left]  (left ≤ k < left + winLength)，其余为 0
```

帧变换：

```text
X[w,m] = Σ_{k=0}^{nfft-1} window_pad[k] * x[m*hop + k] * exp(-j2πwk/nfft)
normalized=true 时再乘 1/√nfft
```

### 9.2 形状与属性

| 项 | 规则 |
|---|---|
| 输入 | `[L]` 或 `[B,L]`；`nfft ≤ L`，`winLength ≤ nfft`，`hop > 0` |
| 帧数 | `T = (L - nfft) // hop + 1` |
| 频点数 | `onesided=true → nfft//2+1`；否则 `nfft` |
| 输出 | `[N,T]` / `[B,N,T]`；`return_complex=false` 时末维为实虚 2 |
| 归一化 | `normalized=true` 用 `1/√nfft`；否则不缩放 |

### 9.3 设计分解

1. **分帧/窗**：按帧提取窗口数据；窗长不足时居中补零。
2. **帧内 DFT**：小 `nfft` 可走 DFT 矩阵乘（矩阵乘单元，实/虚分量分开或用 4 个 Matmul 组合）；大 `nfft` 可复用 1D FFT 模板。
3. **输出**：按 onesided 截取半频谱；按 return_complex 组织实虚交错或分平面；normalized 缩放可折叠到窗/系数。
4. **并行**：帧维（T）与 batch 维可分核；分帧、矩阵乘、窗/plan 乘之间需要跨引擎同步。

> STFT 当前作为组合方案在设计层覆盖；独立模板、tiling 与适配层条目待补充。

## 10 plan 获取方式

| 方案 | 做法 | 优点 | 约束 |
|---|---|---|---|
| 外部 plan 输入 | 把 DFT/终止矩阵作为算子输入或常量参数 | Kernel 不生成系数；plan 可复用/缓存 | 公开接口暴露 plan，调用方需保证矩阵布局与长度语义 |
| Host 预计算上传 | Host 生成 DFT/twiddle 并写入 GM workspace | Kernel 无需三角生成；实现简单 | H2D 成本、workspace 布局与缓存需设计 |
| 设备侧生成 | Kernel 生成 plan（内部 workspace） | 公开接口简单；按 shape 精确申请 | 启动成本、跨核发布同步与 workspace 预算需设计 |

设计选择需与接口契约、plan 缓存策略、workspace 容量和目标平台三角生成能力一起决定；任一方案都必须在设计中写明 plan 布局、对齐与发布方式。
