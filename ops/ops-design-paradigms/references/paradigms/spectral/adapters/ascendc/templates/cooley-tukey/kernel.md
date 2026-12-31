<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Cooley-Tukey Kernel 设计

## 1 数据流

```text
x → 第一级 DFT (a) → 中间结果
  → 重排 + twiddle 复数乘 → 第二级 DFT (b)
  → twiddle 复数乘 + 第三级 DFT (c) → 尾部/输出
```

- 三级 DFT 由 Matmul 完成；重排、复数乘、解交织由 Vector/SIMT 完成；
- 中间结果存 GM 临时区，阶段间按依赖交替读写（ping-pong）；
- 执行模型为 Cube + Vector/SIMT 混合；Bluestein 复用本流程作为内部 CT。

## 2 阶段设计

### 2.1 第一级

- 输入 × 首级 DFT 矩阵 → 中间结果；
- 首级输出按 radix a 组织，尾部补齐到对齐粒度；
- Bluestein 复用时按内部 radix 调整 Matmul 的 M/N/K 组织。

### 2.2 中间级（存在第三级时）

1. **重排**：中间结果按下一级 radix 分组；非对齐行需要对齐/分块搬运；
2. **复数乘**：twiddle 实/虚部与中间结果搬入 UB，SIMT/Vector 完成复数乘后写回 GM；
3. **下一级 DFT**：Matmul 完成；实部覆盖写、虚部按累加方式合并到同一输出（由 Matmul 配置决定）。

### 2.3 末级

- twiddle 复数乘 + 末级 DFT；
- 尾部处理：只保留非负频率区域，按 `tailSize`/`outLength` 截取；R2C 逻辑输出为 `⌊n/2⌋+1` 个复数；
- 输出实虚交错或接口约定布局。

### 2.4 复数乘与布局

```text
Zr = Ar*Br - Ai*Bi
Zi = Ar*Bi + Ai*Br
```

- 复数乘可按“乘实部 → 实虚交换/符号 → 乘虚部 → 合并”组织；
- 解交织/交织只改变实虚位置，不替代 MTE/Vector 同步；
- 输出保留接口约定的实虚交错或分平面，不在阶段间混用布局。

## 3 地址与尾核

- 每核 batch 区间按 Host 分核设计计算；输入/输出偏移用 64 位；
- 每核临时区按核号偏移，batch 循环内复用；
- Bluestein 复用时以 `lengthPad` 作为 `fftLength`，输出长度按 Bluestein 的 `outLength` 处理；
- 尾核只处理实际 batch；非活跃核不启动 Matmul。

## 4 同步

- 阶段间 GM 读写依赖：MTE 搬运与 Vector 计算之间用事件/标志保护；Matmul 与前后处理之间保留同步；
- 重排/复数乘前后保留外层同步，不能因指令合并省略；
- 同步形态按目标平台/框架确认，未证实形态不得写成已验证事实。

## 5 设计自检

- [ ] 三级 Matmul 的 M/N/K 与因子/长度一致；
- [ ] 中间结果布局在三级之间一致，尾部/截取正确；
- [ ] 每核临时区不重叠、batch 复用，偏移 64 位；
- [ ] 非对齐行有重排/对齐路径；
- [ ] 复数乘/重排的同步完整；
- [ ] Bluestein 复用时使用 `lengthPad` 与专用因子。
