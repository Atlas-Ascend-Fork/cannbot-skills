<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral AscendC 设计陷阱与定位

## 1 资源预算

- 平台 UB 总量不是可用预算：需扣除运行上下文/Data Cache 预留；Host 通过运行期 `GetCoreMemSize(UB)`/`ReserveLocalMemory` 获取可用量，Kernel 可用 `GetRuntimeUBSize()` 核对，两端必须同源，不手工写死预留值。
- 临时区总字节数（含对齐填充）不得超过预算；复用临时区时释放/回退逻辑要保证不会与在途数据重叠。
- 核数、UB/L0/L1 容量、系统 Matmul workspace 在代码运行期从平台接口查询；Cube:Vector 配比（1:1 或 1:2）在生成设计/代码时从目标平台信息获取并固化；均不写死；配比/核数变化时核映射与 workspace 布局必须重算。

## 2 plan 与 workspace

- plan 与计算区必须分离：plan 从 user workspace 起始按对齐长度占位，计算区从其后的偏移开始；否则相对寻址会错位。
- plan 长度按路径分别设计（FastDFT / CT / Bluestein / STFT 扩展）；Bluestein 追加 pack 不能混入普通 CT 布局。
- workspace 按 shape/路径精确计算，不做固定大块预留；每核临时区在 batch 循环中复用，不乘 batch。
- 外部 plan 方案需校验输入矩阵的语义（DFT 还是终止矩阵）、布局与对齐；内部生成方案需覆盖生成阶段 workspace 与发布同步。
- 所有偏移/尺寸中间计算用 64 位，写入较小字段前检查范围。

## 3 同步与发布

- plan 生成后需要全核可见时，所有需要参与的核（含未参与生成的核）必须到达同一发布点；否则会出现读到未初始化 plan 或死锁。
- Bluestein 的 `ctBeta` 建议与基础 plan 分开发布，使用独立跨核标志/等待，避免重复全核同步。
- 跨 pipe 的解锁/锁定形态在不同架构/编译模式下可能不可用；设计需给出备选同步形态，不把未证实形态写成事实。
- 实虚解交织/交织只改变布局，两侧仍需保留搬运/计算同步。

## 4 路径与因子

- 不要假定因子分解一定成功或 radix 一定非零；异常值需防护，失败返回明确错误。
- 因子候选、小长度白名单、FastDFT 上限与 M 搜索区间是联动设计取值；一处改动需同步路径判据、plan 布局与 workspace。
- Bluestein 的 M/`lengthPad` 必须传入所有 CT/Bluestein 尺寸计算，不能复用普通 CT 的 M。
- 非对齐首级输出行需要重排/对齐路径；不能假定中间结果全部对齐。
- R2C/C2R/C2C 的可用路径集合可能不同；设计需按族声明路径与错误返回。

## 5 搬运与布局

- 奇数长度、非对齐尾块使用 pad/非对齐搬运能力；不要用普通对齐搬运直搬。
- 尾部补零/截取长度与 `tailSize`/`outLength` 一致；R2C 输出逻辑上写 `⌊n/2⌋+1` 个复数，实虚交错物理元素数为 `2*(⌊n/2⌋+1)`。
- 实虚交错与分平面不能混用；plan 系数、中间结果、输出三处布局必须一致。
- STFT 组合形态需分开规划分帧/窗工作区、Matmul 临时区与输出区，避免跨阶段覆盖。

## 6 路径编码与 dtype

- 结构性路径用编译期模板参数/声明表达，不用运行期数值分支；纯参数差异留在 TilingData。
- dtype 通常不进入路径 Key（由编译期注入或接口声明处理），format 由运行时决定；接口要求不同时需显式设计实例。
- 每个 Key 必须有对应 Kernel 实例与可达条件；Host 与 Kernel 的路径编码必须一致。

## 7 精度与数值

- plan 生成精度（FP32/FP64）与近似零值置零阈值需写入设计，并与接口/golden 对齐。
- Bluestein 涉及 chirp/卷积和反向缩放，长质数序列需单独定义容差并给出验证义务；不预设其精度必然低于其他路径。
- norm 的折叠位置必须与 PyTorch backward/forward/ortho 对齐；R2C 恒正向，C2R 走逆，避免重复/遗漏缩放。
- 独立 golden 优先使用 `torch.fft.*`；kernel 算法端口只作调试辅助，不作唯一 oracle。

## 8 平台差异

- 仅支持 Ascend 950（arch35）及之后设备；不同 950+ 设备的核数、UB/L0/L1 容量与系统 workspace 从运行期平台接口获取；配比在生成设计/代码时从目标平台信息获取并固化，不写死。
- 2D 固定尺寸 DD 与行列分离的可用性按目标设备能力核定；arch35 2D 需另行设计。
- STFT 的分帧/窗与 DFT 矩阵乘是组合方案，跨引擎协作需按目标平台确认同步与工作区布局。
