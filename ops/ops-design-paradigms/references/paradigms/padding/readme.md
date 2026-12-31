<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式算子档案

Padding（边界扩充）范式覆盖「按 paddings 在输入各维两端填充、输出 shape 逐维扩大」的算子：输出每个元素由**位置**（而非元素值）映射回一个源元素或填充常量。覆盖 constant / edge / reflect（镜像不含边界）/ symmetric（镜像含边界）/ circular（循环绕回）五种填充模式、任意维（最高 8 维）、最后 1~3 维的专用 aclnn 封装、以及负 padding（裁剪）变体。核心是「输出驱动 + 逐维源索引映射 + 按模板搬运/写回」，无数据相关冲突。

## 典型算子族

- **五模式边界填充算子**：constant / edge / reflect / symmetric / circular 五模式边界填充（可选裁剪），范式最小样例
- **镜像填充算子**：reflect（镜像不含边界）/ symmetric（镜像含边界）两模式镜像填充，paddings 形状 `[rank, 2]`
- **二维循环填充算子**：对输入最后两维做循环填充，paddings 长度 4（左右上下），支持负 padding（裁剪）
- **三维循环填充算子**：对输入最后三维做循环填充，paddings 长度 6（左右上下前后），支持负 padding（裁剪）

## 典型生成耗时与性能

| 算子名称 | 模型类型 | 平均性能 | 最差性能 | 算子生成时长 |
|---------|---------|---------|---------|-------------|
| PadV3 | 内部模型 | 1.0倍库上已有算子 | 0.8倍库上已有算子 | 约2天（不包含性能优化阶段） |

总体情况：Padding 类算子按规模收敛到两条实现路线——**SIMT 逐元素路线**（小 shape / 高维 / 负 padding，输出驱动 grid-stride + 逐维源索引映射 + GM 直拷）与 **SIMD regbase 向量路线**（大 shape，输出分 tile 沿切分轴 + DataCopyPad 批量搬运 + 边界列 Reg mask 补齐 / Reg Gather / Scatter 收集展开）。两条路线由 host tiling 按 shape 规模与尾维宽度分派（`outShapeSize ≤ SIMT_BRANCH_SIZE` 分派阈值默认 4096 元素、需实际测试优化，或高维（edge `dimNum > 4`、reflect/circular `dimNum > 5`）走 SIMT，否则按尾维 vs 片上 buffer 容量选 huge-width / normal-width / gather / scatter）。

## 支持范围

- **开发语言**：AscendC（混合 SIMT VF + SIMD regbase 向量模板）；CANNBotDSL（混合 SIMD VF `cb.vf(mode="simd")` + SIMT VF `cb.vf(mode="simt")`）
- **芯片**：Ascend 950 及以上（950PR / 950DT，arch35）；约束与 SIMT 依赖详见 [patterns.md](patterns.md) 前置约束
- **版本**：DSL 0.8.5；SIMT（含混合）需 CANN ≥ 9.2.0（cannbot-dsl 仓配套 9.2.1）
- **覆盖算子族**：五模式边界填充 / 镜像填充 / 二维与三维循环填充算子；constant / edge / reflect / symmetric / circular 五模式、最高 8 维、行主序/列主序 paddings 布局（`paddings_contiguous`）、负 padding 裁剪、空 tensor 坍缩、单位维坍缩、零 pad 连续维合并、fp8/fp4 packed dtype
- **能力边界**：SIMD regbase 向量模板依赖 DataCopyPad/Duplicate/Reg mask/Gather/Scatter/Ascend950 Loop 模式；需要 MTE2/Scalar/Vector 三级更复杂软件流水或非 tile 化的细粒度 index 计算时本范式不覆盖；纯 SIMD regbase（无 SIMT 内核）与混合 SIMT VF（含 SIMT 内核）均为本范式覆盖形态，但 AscendC 侧两条路线不可混用。

## 未来支持计划

暂无
