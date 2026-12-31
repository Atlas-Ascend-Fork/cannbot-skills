<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral AscendC 设计概览

## 1 设计术语

| 术语 | 设计含义 |
|---|---|
| 路径（path） | 算法结构分支：FastDFT / Cooley-Tukey / Bluestein；可扩展 STFT 组合形态 |
| 执行模型 | FastDFT 采用 Cube + Vector/SIMT 混合；CT/Bluestein 采用 Matmul + Vector/SIMT 混合；Cube:Vector 配比（1:1 或 1:2）在生成设计/代码时从目标平台信息获取并固化，不写死 |
| plan | DFT/twiddle/chirp 系数集合；来源可为外部输入、Host 预计算或设备生成 |
| matmulTmps | CT/Bluestein 的每核 GM 临时区，batch 循环内复用 |
| lengthPad | Bluestein 内部变换长度 M |
| tailSize | 末级输出与完整 radix 输出之间的尾部差异 |
| 分核基数/尾数 | batch 按核均分时的每核基数与尾核余数 |

## 2 模板划分（设计）

| 模板 | 适用形态 | 设计重点 | 文档 |
|---|---|---|---|
| FastDFT | 小 N，直接 DFT 矩阵乘 | 系数矩阵布局、norm 折叠、单 Matmul 分核与尾行 | [templates/fast-dft/](templates/fast-dft/tiling.md) |
| Cooley-Tukey | 可分解长 N，最多三级混合基数 | 因子选择、三级数据流、中间布局、复数乘/重排、GM ping-pong | [templates/cooley-tukey/](templates/cooley-tukey/tiling.md) |
| Bluestein | 不可分解长 N，chirp-z | M 选择、chirp/ctBeta 系数、正反向 CT、独立 workspace | [templates/bluestein/](templates/bluestein/tiling.md) |
| STFT（扩展） | 滑动分帧 + 窗 + 帧内 DFT | 分帧/窗与 DFT 矩阵乘的分工、onesided/normalized/return_complex | [generic/transform-model.md](../../generic/transform-model.md) §9 |

**划分原则**：

1. 按“结构/数据流差异”分模板，不按纯参数差异分模板；norm、方向、batch、shape 等尽量参数化。
2. 每个模板只声明自己的数据流、资源与同步模型；公共的数学、切分与验证在 generic 层。
3. 模板是设计指导，不是唯一实现；不同平台/接口可只实现其中部分路径，设计文档需声明支持范围与错误返回。

## 3 TilingKey 设计

### 3.1 设计原则

- **编译期路径分派**：TilingKey 表达结构性路径（FastDFT / CT / Bluestein，可扩展 STFT），Kernel 用编译期分支选择实例，不做运行期算法分支。
- **禁止运行期 Key 分支**：AscendC 使用编译期模板参数/声明表达路径，不使用运行期 Key 数值分支。
- **dtype/format 不进 Key**：dtype 由编译期注入或接口声明处理，format 由运行时决定；若目标接口要求不同，需在设计文档中显式说明并重新划分实例。
- **纯参数差异进 TilingData**：N、batch、因子、长度、norm、workspace 等参数放 TilingData，不为每个 shape 建新 Key。
- **Key 集合是单一来源**：TilingKey.md、BranchRoute.md、BranchCatalog.md 的 key 集合必须一致；每个 key 都有可达条件和对应实例。

### 3.2 路径分发表（设计）

| 路径 | 触发条件（设计判据） | 对应模板 |
|---|---|---|
| FastDFT | `n` 在 FastDFT 上限内，且不命中小长度 CT 白名单 | `templates/fast-dft/` |
| Cooley-Tukey | `n` 可按候选因子分解，或命中明确的小长度 CT 白名单 | `templates/cooley-tukey/` |
| Bluestein | 不可按候选因子分解，或 M 搜索落入 chirp-z 区间 | `templates/bluestein/` |

> 具体阈值与白名单是设计取值，需按目标设备与目标 shape 标定；若平台/接口只实现部分路径，应在设计文档中声明不支持范围与错误返回。

## 4 TilingData 设计

TilingData 只承载 Kernel 需要、Host 可计算的参数；按职责分组，具体字段名/顺序/大小由实现与共享头文件确定（示例见 [example/rfft1d_package/op_kernel/arch35/custom_rfft1d_tiling_data.h](example/rfft1d_package/op_kernel/arch35/custom_rfft1d_tiling_data.h)）。

| 字段组 | 设计用途 | Host 责任 | Kernel 消费 |
|---|---|---|---|
| 输入/路径 | `n`、方向、norm、路径标志 | 校验并写入 | 路径判断、norm 系数 |
| 长度/因子 | `length`、`lengthPad`、`factors`、`outLength`、`tailSize` | 因子分解、M 搜索、输出 shape | 各级 radix、尾部、截取 |
| batch 分核 | 每核基数、尾核余数（或等价区间描述） | 按 batch 与核数计算 | 每核起始/数量、越界保护 |
| plan 布局 | dft/twiddle/chirp 各区尺寸与偏移 | 按路径计算并写入 | 各级系数寻址 |
| workspace/临时区 | plan 对齐长度、每核临时区长度/总大小 | 按 shape/核数计算 | 临时区基址与复用 |
| UB 预算 | 扣除运行上下文后的可用 UB 字节数 | 从平台信息计算并同步 Host/Kernel 口径 | TBuf/临时区分配上限 |
| 归一化系数 | norm 缩放及补偿 | 由 norm 映射 | 系数生成/输出缩放 |

**一致性要求**：

- Host 与 Kernel 共用同一结构定义/布局，字段单位（元素/字节/块）明确；
- 字段之间存在推导关系（如临时区长度与 tile/因子）时，Host 与 Kernel 使用同一组设计参数，避免双份公式漂移；
- 实现可增加静态断言/布局检查，但设计文档只描述字段职责与一致性要求。

## 5 平台与路线差异（设计取舍）

| 维度 | 设计选择 | 取舍 |
|---|---|---|
| 平台范围 | 仅支持 Ascend 950（arch35）及之后设备；更早设备不支持 | 生成期从平台信息获取 Cube:Vector 配比；代码运行期查询核数、UB/L0/L1 容量与系统 workspace |
| 执行模型 | Cube+Vector/SIMT 混合 vs 纯 SIMT/Vector | 小 N/固定矩阵乘用 Cube；Stockham/复数乘/重排用 SIMT；同步形态按平台核实 |
| plan 获取方式 | 外部输入 / Host 上传 / 设备生成 | 见 [generic/transform-model.md](../../generic/transform-model.md) §10 |
| 2D | 固定尺寸 DD vs 行列分离 | DD 适合固定小尺寸；一般尺寸走行列分离；转置成本需评估 |
| STFT | 分帧/窗 + DFT 矩阵乘 | 作为组合形态复用 1D DFT；独立模板待补 |

## 6 设计自检

- [ ] 模板划分基于结构差异，参数化项进入 TilingData；
- [ ] TilingKey 只表达路径结构，编译期分发，无运行期算法分支；
- [ ] 每条路径有可达条件、Kernel 实例和边界说明；
- [ ] TilingData 字段分组覆盖输入/路径、因子/长度、分核、plan、workspace、UB、norm；
- [ ] 目标平台/接口不支持的路线已声明并返回明确错误；
