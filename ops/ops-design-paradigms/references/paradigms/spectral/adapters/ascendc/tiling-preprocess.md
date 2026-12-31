<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral AscendC Host 侧设计预处理

> 本文件描述 Host Tiling 的**设计步骤与决策**，不绑定具体类/函数名；实现可映射到目标框架的 tiling 接口与共享头文件。

## 1 输入与平台事实

### 1.1 需要获取的事实

| 事实 | 用途 |
|---|---|
| 逻辑任务组数（`CORE_NUM`，混合执行为 AIC 组数；代码运行期查询） | batch 分核、每核任务量、同步参与集 |
| Cube/Vector 核数及配比（`CUBE_VECTOR_RATIO`，1:1 或 1:2；生成期平台事实） | 执行模型、Cube/Vector 核映射、任务分配 |
| UB 可用预算（代码运行期查询） | 临时区、TBuf、SIMT 运行上下文预留 |
| L0A/L0B/L0C/L1 容量（代码运行期查询） | Matmul tile 与装载分块 |
| 系统 Matmul workspace（代码运行期查询） | workspace 总量中的平台系统段 |
| 目标平台 SIMT/Cube/Matmul 能力 | 路径是否可用（见 capability-mapping） |

`CUBE_VECTOR_RATIO` 必须在生成设计/代码时从目标平台信息获取并固化；核总数、AIC/AIV 核数、UB/L0/L1 容量与系统 workspace 必须在代码运行期从平台接口查询，禁止写死通用值；缺失时按错误处理。

### 1.2 输入契约校验

| 项 | 校验要点 |
|---|---|
| 输入 `x` | 非 scalar、ND、dtype 在支持域、末轴长度 == `n` |
| `n` | `n ≥ 1`，在目标路径/plan 容量支持域内 |
| `norm` | 取值合法（backward/forward/ortho） |
| 方向 | forward/inverse 与算子族一致（R2C 恒正向） |
| 输出 | 输出 shape/dtype/布局与接口契约一致（R2C 逻辑输出 `⌊n/2⌋+1` 个复数，实虚交错物理元素数 `2*(⌊n/2⌋+1)`；C2R `n`；C2C `n` 个复数/实虚交错 `2n`） |
| batch | 末轴之前各维乘积 `B` 合法；空 batch 按接口约定处理 |

## 2 batch 展平与输出 shape

```text
x.shape = [d0, ..., d_{r-2}, n]
B = d0 * ... * d_{r-2}
outLen = n//2+1（R2C）| n（C2C/C2R）
```

- 2D 输入按行/列语义展开：行 FFT 以 `N1` 为 batch；列 FFT 需先转置或调整轴映射。
- STFT 组合形态：帧数 `T = (L - nfft)//hop + 1`；输入 `[L]` 或 `[B,L]`；输出按 `onesided`/`return_complex` 组织。

## 3 路径判定与因子/M 搜索

### 3.1 路径判定（设计伪码）

```text
if n 在 FastDFT 支持域 and n 不在小长度 CT 白名单:
    path = FastDFT
else if n 可按候选因子分解:
    path = CooleyTukey
else:
    path = Bluestein（若 M 搜索成功）
```

判据中的阈值（FastDFT 上限、白名单、候选因子范围、M 区间）是设计取值，需按目标设备与目标 shape 标定；若目标平台只支持部分路径，不支持时返回明确错误。

### 3.2 因子分解

```text
factors = 对 n 在候选因子集合内分解，最多保留 3 级
若 factors 乘积 == n：可走 CT
否则进入 Bluestein 候选
```

设计要点：

- 因子选择不只追求“能分解”，还要考虑逐级 Matmul 规模、重排跨步、plan 大小与中间 batch 开销；
- 允许小长度白名单（如某些固定长度）走 CT，即使 `n` 在 FastDFT 上限内；
- 因子不足 3 级时补 1，保证模板统一；三级、每级因子位于 `[2,64]` 时存在支持上界 `64^3`，超出时需扩展级数/因子范围或在适配层声明不支持；实现扩展第一级 radix 时须在设计中标明支持域。

### 3.3 Bluestein M 搜索

```text
M_min = 2n - 1
M_max = 2 * next_pow2(n)
在 [M_min, M_max] 内搜索可分解 M；找不到则回退 M_max
若 M_max 在当前级数/因子支持域内仍不可分解，返回明确“不支持”错误
```

`lengthPad = M`，输出仍截取 `⌊n/2⌋+1` 个复数；M 影响 CT 因子、plan 布局与 workspace，需在 Host 统一计算。

### 3.4 plan 获取方式

| 方案 | Host 责任 |
|---|---|
| 外部 plan 输入 | 校验输入矩阵形状/语义（DFT 或终止矩阵）；不生成系数 |
| Host 预计算上传 | 生成 DFT/twiddle/chirp 并放入 GM；计算布局与对齐 |
| 设备侧生成 | 计算 plan 尺寸/偏移、workspace；Kernel 生成并发布 |

方案选择见 [generic/transform-model.md](../../generic/transform-model.md) §10；Host 的 plan 布局必须与 Kernel 消费一致。

## 4 plan 布局与 workspace 设计

### 4.1 plan 布局

- CT plan：DFT 实/虚矩阵 + twiddle 实/虚矩阵，按三级偏移组织；
- Bluestein 追加：反向 pack、alpha、conjBeta、ctBeta 等；
- plan 按目标对齐粒度起始对齐后与计算区分开；`planAlignedBytes` 写入 TilingData。

### 4.2 每核临时区

```text
每核临时区 >= 2*M + r*T + 1（按目标对齐粒度取整，单位为 float 元素）
总临时区 = 核数 * 每核临时区
```

`T = 2 * ((⌊n/2⌋ + 1) - ⌊r/2⌋ * (n/r))` 为末级尾部差异，`r` 为末级 radix（整数除法）；实现若只支持偶数末级 radix 需明确声明，否则须验证奇数末级 radix。batch 循环复用临时区，不乘 batch。Bluestein 另需 real/imag 双平面与 ctBeta 临时区，按 M 与核数计算。

### 4.3 总 workspace

```text
workspace = planAlignedBytes + 每核临时区总量 + Bluestein 追加区 + 平台系统段
```

所有中间计算用 64 位，写入 32 位字段前检查范围；平台系统段从平台信息获取，不写死。

## 5 TilingData 填充与一致性

按 [overview.md](overview.md) §4 的字段组填充：

1. 输入/路径：`n`、方向、norm、路径标志；
2. 长度/因子：`lengthPad`、`factors`、`outLength`、`tailSize`；
3. batch 分核：每核基数/尾数或等价区间；
4. plan：各段尺寸/偏移、对齐长度；
5. workspace：每核临时区长度、总量；
6. UB：扣除运行上下文后的预算，Host 与 Kernel 同源；
7. norm：缩放与补偿系数。

一致性：Host 与 Kernel 共用字段定义；字段单位明确；同一设计参数（因子/M/tile/临时区）不在两处独立推导。

## 6 失败路径

- 输入不合法：返回具体字段错误；
- 路径不支持（质因子/长度/平台能力/布局）：返回明确“不支持”错误，不静默改路或截断；
- 资源超限（plan/workspace/UB）：返回错误；
- 空 batch：按接口契约返回空输出或不启动计算。
