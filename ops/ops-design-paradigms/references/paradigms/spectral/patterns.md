<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式入口（语言中立）

> 本文件是 Spectral 范式的**统一入口**：场景判定 + 语言路由 + 通用层索引 + 消费规则。
>
> - **通用知识层** `generic/` — 语言无关的频域变换数学、算法方案、形状/切分与同步模型
> - **语言适配层** `adapters/<lang>/` — 面向具体语言/硬件的设计方案与约束（AscendC：FastDFT / Cooley-Tukey / Bluestein 三模板；DSL：设计方法、能力真值与落地约束）
>
> 范式路由（`routes.yaml` → 本文件）与语言路由（本文件 → 适配层）分离：范式路由由 `op.paradigms` 决定，语言路由由开发语言决定。

---

## 1 场景判定

Spectral 范式覆盖**频域变换**算子：把信号从时域（或空域）变换到频域，核心是沿一个或多个轴做 DFT/FFT，而不是逐元素计算。

### 准入条件

1. **变换语义**——输出由输入沿轴集合做线性相位加权求和得到，公式含 `exp(±j2πkn/N)` 或等价旋转因子
2. **跨元素混频**——每个输出位置依赖同一轴上的多个输入位置，存在 twiddle / chirp 相位项；逐元素算子不属本范式
3. **频域输出**——输出为复数或等价实虚交错存储；支持 forward / inverse 与 norm 三模式

### 算子族

| 族 | 语义 | 设计覆盖 |
|---|---|---|
| 1D C2C | 复数序列沿末轴 FFT/IFFT | 通用设计覆盖；AscendC 示例当前仅展示 R2C |
| 1D R2C | 实数输入 → 半频谱（`⌊n/2⌋+1` 个复数） | 覆盖：FastDFT / Cooley-Tukey / Bluestein |
| 1D C2R | 半频谱 → 实数输出 | 通用设计覆盖；适配层模板待补 |
| 2D C2C | 沿两个轴变换 | 通用设计覆盖；适配层模板待补 |
| 1D DFT | 直接 DFT 矩阵乘 | FastDFT 模板（示例为 R2C） |
| 任意长度 FFT | 混合基 / Bluestein | Cooley-Tukey / Bluestein 模板（示例为 R2C） |
| STFT | 滑动分帧 + 窗 + 帧内 DFT | 通用组合方案覆盖；适配层模板待补 |

### 边界

- **适用**：沿轴执行相位加权求和、输出为频域表示的变换算子；计算公式需满足准入条件。
- **当前不覆盖/待补充**：DCT / IDCT、NTT、3D FFT、非连续 stride、FP16/BF16 与双精度；STFT 以组合方案覆盖，独立模板待补。这些在场景判定中报告为不支持或待补充，不按本范式自动展开。
- **接口约束**：输入 `x` 为 ND 连续 Tensor，末轴长度等于 `n`；`n ≥ 1`；batch 维为末轴之前的各维乘积；不支持 scalar `x` 与 `n` 不匹配。归一化 `norm ∈ {1 backward, 2 forward, 3 ortho}`。plan 获取方式可为外部输入、Host 预计算或设备生成（见 transform-model §10）。

---

## 2 语言路由

按开发语言选择适配层。当前仅支持 `ascendc` 与 `dsl` 两种形态；语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|---|---|---|
| `ascendc` | 通用知识层 + AscendC 适配层（仅支持 Ascend 950 / arch35 及之后；FastDFT / Cooley-Tukey / Bluestein 三模板） | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl`（CANNBotDSL） | 通用知识层 + DSL 设计方法、能力真值与落地约束 | [adapters/dsl/index.md](adapters/dsl/index.md) |
| 其他语言 | 仅提供通用知识层；不提供适配层 | 当前仅支持 `ascendc` 与 `dsl`，其他语言不支持，不读取任何语言适配层或代码模板 |

**互斥规则**：一次任务只加载命中语言的适配层，其他语言的适配层不加载、不参考其 API 或模板。

> DSL 能力以 [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md) 为准；标注“待确认”的窄项须在产出中声明假设与验证义务，不携带 example 目录。

---

## 3 通用知识层索引

语言无关的算法与模型，按需展开（完整检索表见 [generic/index.md](generic/index.md)）：

| 文档 | 覆盖 |
|---|---|
| [generic/scene.md](generic/scene.md) | 变换语义、算子族、准入与边界、能力边界 |
| [generic/capability-contract.md](generic/capability-contract.md) | 能力谓词定义（复数布局、三角精度、Cube 矩阵乘、SIMT、片上容量、跨核同步等） |
| [generic/transform-model.md](generic/transform-model.md) | DFT 数学、norm、共轭对称、DFT 矩阵、Cooley-Tukey、Stockham、Bluestein、2D 行列分离、算法路由、STFT 组合方案、plan 获取方式 |
| [generic/shape-preprocessing.md](generic/shape-preprocessing.md) | batch 展平、`n` 校验、因子分解与 M 搜索、输出 shape 与对齐/padding |
| [generic/splitting.md](generic/splitting.md) | batch 多核切分、UB 与 workspace 预算、Matmul tile、尾核与空任务、STFT 组合切分 |
| [generic/sync-model.md](generic/sync-model.md) | plan 生成与发布、stage 间 GM 依赖、MTE/Vector/Cube 同步点 |
| [generic/verification.md](generic/verification.md) | 独立 golden、精度口径、边界用例矩阵与验证义务 |

---

## 4 消费规则

1. **按需加载**：先读命中语言适配层的 index，再展开当前问题需要的叶子文档；单个子问题最多展开 5 份叶子文档，仍未闭环则拆分为更小的子问题。
2. **能力真值**：通用层引用的能力谓词以命中语言适配层的 `capability-mapping.md` 为准；标注“待验证”的项作为假设输出并附验证义务，不得写成已验证事实。
3. **互斥语言**：DSL 方案只读通用层与 DSL 适配层；AscendC 方案只读通用层与 AscendC 适配层，不跨语言套用 API、模板或示例实现。
4. **设计依据**：按当前规格选择变换路径（FastDFT / Cooley-Tukey / Bluestein，STFT 组合形态按分帧+DFT 方案）与 plan 获取方式（外部/Host/设备生成），给出数学、切分、workspace、同步与验证结论；阈值与能力以目标设备和语言适配层核定。
5. **方案而非实现**：范式文档主要提供设计方法与取舍；具体类/函数/字段/常量以实现和示例为准，不把单一实现的细节当作通用约束。
6. **范式优先级**：本范式的专用知识优先于通用算子知识；同一设计点结论冲突时，以本范式指向的必读文件为准。

### 设计文档章节映射

| 设计文档章节 | 优先读取 |
|---|---|
| Overview.md / InferShapeDtype.md | [generic/scene.md](generic/scene.md) + [generic/transform-model.md](generic/transform-model.md) + [generic/shape-preprocessing.md](generic/shape-preprocessing.md) |
| Interface.md | [adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md)（或 DSL [implementation-guide.md](adapters/dsl/implementation-guide.md)） |
| Validation.md | [generic/verification.md](generic/verification.md) |
| DevView.md / TilingKey.md / TilingData.md | [adapters/ascendc/overview.md](adapters/ascendc/overview.md) + [adapters/ascendc/kernel-entrance.md](adapters/ascendc/kernel-entrance.md) |
| BranchRoute.md | [generic/transform-model.md](generic/transform-model.md) §算法路由 + [generic/scene.md](generic/scene.md) |
| HostTiling.md | [adapters/ascendc/tiling-preprocess.md](adapters/ascendc/tiling-preprocess.md) + 对应模板 `tiling.md`（或 DSL [implementation-guide.md](adapters/dsl/implementation-guide.md)） |
| Kernel.md | [adapters/ascendc/kernel-entrance.md](adapters/ascendc/kernel-entrance.md) + 对应模板 `kernel.md` |
| API.md | [adapters/ascendc/capability-mapping.md](adapters/ascendc/capability-mapping.md) + [adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md)（DSL 用 [capability-mapping.md](adapters/dsl/capability-mapping.md)） |

## 5 Host-side Tiling 设计入口

1. 先读 [adapters/ascendc/tiling-preprocess.md](adapters/ascendc/tiling-preprocess.md)：平台信息、输入校验、batch 展平、因子/M 搜索、路径判定、plan 获取方式与 workspace/TilingData 分组设计。
2. 再按路径读对应模板的 tiling：FastDFT → [templates/fast-dft/tiling.md](adapters/ascendc/templates/fast-dft/tiling.md)；CT → [templates/cooley-tukey/tiling.md](adapters/ascendc/templates/cooley-tukey/tiling.md)；Bluestein → [templates/bluestein/tiling.md](adapters/ascendc/templates/bluestein/tiling.md)；STFT 组合方案见 [generic/transform-model.md](generic/transform-model.md) §9 与 [generic/splitting.md](generic/splitting.md) §6。
3. 阈值、tile 与 workspace 按目标设备标定；DSL 侧按 [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md) 的 params Tensor 与 workspace 规划落地。

## 6 Kernel-side 设计入口

1. 先读 [adapters/ascendc/kernel-entrance.md](adapters/ascendc/kernel-entrance.md)：入口职责、编译期模板分发、plan 发布、Matmul 注册/初始化顺序与 workspace 划分。
2. 再按路径读对应模板的 kernel：FastDFT → [templates/fast-dft/kernel.md](adapters/ascendc/templates/fast-dft/kernel.md)；CT → [templates/cooley-tukey/kernel.md](adapters/ascendc/templates/cooley-tukey/kernel.md)；Bluestein → [templates/bluestein/kernel.md](adapters/ascendc/templates/bluestein/kernel.md)。
3. 阶段间的 DAG 与 buffer 生命周期见对应模板 `dag-buffers.md`；同步模型见 [generic/sync-model.md](generic/sync-model.md)。

## 7 API 与验证入口

1. API 映射与待验证项：[adapters/ascendc/capability-mapping.md](adapters/ascendc/capability-mapping.md) / [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md)。
2. 设计约束与一致性检查：[adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md)（或 DSL [implementation-guide.md](adapters/dsl/implementation-guide.md)）。
3. golden、容差与边界：[generic/verification.md](generic/verification.md)。
4. 陷阱定位：[adapters/ascendc/pitfalls.md](adapters/ascendc/pitfalls.md)；DSL 陷阱与自检见 [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md) §8。
