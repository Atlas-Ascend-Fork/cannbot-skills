<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Bluestein Kernel 设计

## 1 数据流

```text
x → 乘 alpha（real/imag 双平面，补零到 M）
  → 正向 CT
  → 乘 ctBeta（并拆分平面）
  → 反向 CT（反向 pack 含 1/M）
  → 乘 conjBeta
  → 截取 2*(⌊n/2⌋+1) → y
```

- 复用 Cooley-Tukey 的三级 Matmul 与 SIMT 复数乘；
- 额外维护 alpha/conjBeta/ctBeta 系数与 real/imag 双平面工作区；
- 输出截取只覆盖有效频率区间。

## 2 阶段设计

### 2.1 输入 chirp

```text
real[i] = x[i] * alpha_real[i]
imag[i] = x[i] * alpha_imag[i]
```

直接生成 real/imag 两平面并在 `[n, M)` 补零，避免先生成交错中间区再拆分。

### 2.2 正向 CT

使用正向 DFT/twiddle 系数做长度 M 的 Cooley-Tukey；中间结果按 CT 设计在 GM 临时区 ping-pong。

### 2.3 ctBeta 乘与平面拆分

按 ctBeta 实/虚部做复数乘，同时输出 real/imag 两平面，供反向 CT 使用；避免“写回交错区再拆分”的额外 GM 往返。

### 2.4 反向 CT

使用反向 DFT 系数，反向 pack 预先包含 `1/M` 缩放。

### 2.5 输出系数乘与截取

用 conjBeta 实/虚部做最终复数乘，只写前 `2*(⌊n/2⌋+1)` 个元素到输出。

### 2.6 ctBeta 生成与发布

- `ctBeta` 是包装后的 β 序列的频谱，由一次内部正向 CT 生成；
- 生成复用 CT kernel 与临时区，不独立启动大 kernel；
- 基础 plan 与 `ctBeta` 分开发布：基础 plan 走全核发布；`ctBeta` 用独立跨核标志/等待，避免重复全核同步。

## 3 地址与尾核

- 每核输入/输出偏移按 batch 分核设计计算；双平面/chirp 区按核号与 M 偏移；
- 输出只截取有效区间；尾部单位矩阵/补零区域不写输出；
- 所有偏移 64 位；按实际核数计算布局，不写死核数。

## 4 同步

```text
plan 生成 → 等待生成完成 → 全核发布 → 重置上下文
ctBeta 生成 → 独立跨核发布 → 主计算
```

- 正/反向 CT 与复数乘之间保留 MTE/Vector 同步；
- 跨 pipe 的解锁/锁定形态若目标平台不成立，回退适配层声明的可用形态；
- 未证实的同步形态不得写成已验证事实。

## 5 设计自检

- [ ] M 在搜索区间内且可分解；`lengthPad`/`factors`/`tailSize` 同源；
- [ ] alpha/conjBeta/ctBeta 的 plan 偏移与布局一致；
- [ ] 双平面与 CT 临时区不重叠；按核数计算布局；
- [ ] `ctBeta` 独立发布，不与基础 plan barrier 混用；
- [ ] 输出只截取 `2*(⌊n/2⌋+1)` 个元素；
- [ ] norm 与 `1/M` 缩放只施加一次。
