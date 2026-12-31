<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 场景模型

## 1 术语

| 术语 | 含义 |
|---|---|
| `n` | 变换轴长度（末轴长度），`n ≥ 1` |
| batch | 末轴之前各维展平后的样本数 `B`；shape 为 `[B..., n]` |
| forward / inverse | 正变换 / 逆变换；R2C 恒为正向，C2R 走逆 |
| norm | `1` backward（不缩放）、`2` forward（`1/n`）、`3` ortho（`1/√n`） |
| 实虚交错 | 复数以 `[R0, I0, R1, I1, ...]` 连续存储 |
| DFT 矩阵 | `W_{jk} = exp(-j2πjk/n)` 及其共轭/归一化变体 |
| twiddle | 分解阶段之间的相位旋转因子 |
| plan | 由 DFT/twiddle/chirp 系数组成的内部系数包，位于 workspace |
| FastDFT | 小 N 的直接 DFT 矩阵乘路径 |
| Cooley–Tukey | 按 radix 因子分解的 FFT 路径 |
| Bluestein | 任意长度 chirp-z 路径 |
| 半频谱 | R2C 输出 `[⌊n/2⌋+1]` 个复数；C2R 从半频谱恢复 `n` 个实数 |

## 2 数学语义

对输入信号 `x[0..n-1]`，正向 DFT 为：

```text
Y[k] = s * Σ_{t=0}^{n-1} x[t] * exp(-j2πkt/n)
```

反向 DFT 为：

```text
x[t] = (1/s) * Σ_{k=0}^{n-1} Y[k] * exp(+j2πkt/n)
```

`s` 由 norm 决定：`norm=1 → 1`，`norm=2 → 1/n`，`norm=3 → 1/√n`。

## 3 算子族与输出形状

| 族 | 输入 | 输出 shape（末轴） | 输出布局 |
|---|---|---|---|
| C2C | 复数 `n` | `n` | 实虚交错或分平面，由目标接口约定 |
| R2C | 实数 `n` | `⌊n/2⌋+1` 个复数 | 逻辑末轴为频点数；实虚交错存储可为 `[..., bins, 2]` 或展平为 `2*bins` 个元素 |
| C2R | 半频谱 `⌊n/2⌋+1` 个复数 | `n` | 实数连续 |
| 2D C2C | 复数 `[N1,N2]` | `[N1,N2]` | 实虚交错 |
| 2D R2C | 实数 `[N1,N2]` | `[N1, ⌊N2/2⌋+1]` 个复数 | 实虚交错存储按接口约定展开 |
| STFT | 实数/复数 `[L]` 或 `[B,L]` | `[N,T]` / `[B,N,T]`（可选实虚末维） | `N = nfft` 或 `nfft//2+1`（onesided）；`T = (L-nfft)//hop + 1` |

## 4 准入与不支持

**准入**：

- 输入沿末轴（或 2D 的两个轴）执行变换，输出为频域表示。
- 存在相位旋转（twiddle / chirp）或等价的复数加权求和。
- `n ≥ 1`；`x` 为 ND Tensor，末轴与 `n` 一致。

**不支持 / 待补充**：

| 项 | 状态 | 说明 |
|---|---|---|
| scalar `x` | 不支持 | 必须有末轴长度 `n` |
| `x.shape[-1] != n` | 不支持 | 接口契约要求一致 |
| 非连续 stride | 待补充 | 首批只覆盖 ND 连续；stride 需单独设计 |
| 3D+ FFT | 待补充 | 需扩展行列分离或分维模板 |
| DCT/IDCT、NTT | 待补充 | 变换核与输出契约不同；需补充独立算法与模板 |
| STFT 独立模板 | 待补充 | 组合方案已在 transform-model 覆盖；模板、tiling 与适配层条目待补 |
| FP16/BF16、双精度 | 待补充 | 首批 FP32；半精度需独立精度路径 |
| plan 获取方式 | 设计可选 | 外部 plan 输入、Host 预计算上传或设备侧生成均可，按接口、布局与缓存契约选择 |
| 跨调用 plan 缓存 | 待补充 | 缓存属 Host 设计与跨调用契约，不在首批模板内承诺 |

## 5 能力边界

- 目标平台：仅支持 Ascend 950（arch35）及之后设备；更早平台不支持。
- 首批计算以 FP32 完成输入/输出与 plan 生成；复数拆成实部/虚部平面或实虚交错。
- 逻辑输出长度与物理存储布局分别定义：R2C 逻辑输出为 `⌊n/2⌋+1` 个复数，物理上可按实虚交错或分平面存储。
- 执行模型由语言适配层声明：FastDFT 可采用矩阵乘 + 向量/SIMT 前处理；Cooley-Tukey/Bluestein 可采用矩阵乘 + SIMT/向量混合；具体平台能力见适配层。
- 平台容量（片上存储）、SIMT 线程上限、跨核同步能力必须从目标平台或语言适配层取得，不写死；核数、UB/L0/L1 容量与系统 workspace 在代码运行期从平台接口查询，Cube:Vector 配比在生成设计/代码时从目标平台信息获取并固化。
- 任意长度支持要求能分解为候选因子，或落入 Bluestein 的 M 搜索区间；无法满足时应报告缺口，不静默改路。
- STFT 组合形态需分帧/窗与 DFT 矩阵乘的分工；具体工作区与跨引擎同步由适配层设计。
