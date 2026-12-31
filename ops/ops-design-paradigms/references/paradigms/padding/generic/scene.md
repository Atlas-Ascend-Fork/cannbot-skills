<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 场景模型

> 本文件给出 Padding 范式的准入条件、术语、两形态骨架与能力边界。语言无关；具体 API 真值见 [capability-contract.md](capability-contract.md) 与对应语言适配层的 `capability-mapping.md`。

## 1 准入条件

算子同时满足以下三点即属于本范式，判定细节见 [../patterns.md](../patterns.md) §场景判定——边界扩充语义（`outShape[d] = inShape[d] + padFront[d] + padBack[d]`）、输出坐标→源坐标映射由位置决定（无数据相关冲突）、填充模式取自 constant/edge/reflect/symmetric/circular 且 paddings 为 `[rank, 2]`/`[2, rank]`。维度 `D` 为输入张量秩（`1 ≤ D ≤ 8`）。

## 2 术语

| 术语 | 含义 |
|------|------|
| **paddings** | `[rank, 2]` 配置，每行 `[padFront_d, padBack_d]` 表示第 d 维首/尾填充数；列主序（`paddings_contiguous=false`）为 `[2, rank]` 转置布局 |
| **padFront / padBack / leftPad / rightPad** | 某维首（低下标）端 / 尾（高下标）端填充数 |
| **mode** | 填充模式：`constant`（常量，空 `constant_values` 即 0）、`edge`（边缘钳制复制）、`reflect`（镜像不含边界，`pad ≤ n-1`）、`symmetric`（镜像含边界，`pad ≤ n`）、`circular`（循环绕回，`pad ≤ n`） |
| **输出驱动** | 以输出元素为遍历主体，每个输出元素反推源元素（gather 语义），区别于以输入为遍历主体的 scatter 展开 |
| **源索引映射** | `i_d = ModeIndex(o_d - padFront_d, n_d)`，逐维独立（见 [index-mapping.md](index-mapping.md)） |
| **SIMT 逐元素模板** | SIMT VF 内输出驱动 grid-stride 遍历输出元素，逐维解码 + 源索引映射 + GM 直拷 |
| **SIMD 分 tile 模板** | 沿切分轴把输出切成 UB tile，`` `DATA_COPY_PAD` `` 批量搬输入 + `` `DUPLICATE_FILL` `` 填常量 + 边界列 `` `REG_MASK_PAD` ``/`` `REG_GATHER` ``/`` `REG_SCATTER` `` 处理 |
| **切分轴 ubAxis / 切分因子 ubFactor** | SIMD 分 tile 时在 `ubAxis` 维按 `ubFactor` 个元素切一块，`ubAxis` 及以上维整段装入 UB |
| **尾维宽度 / 对齐** | 最后一维 `outShape[D-1]` 的字节宽与 32B 对齐（`` `ALIGN_GRANULARITY` ``）决定 huge-width/normal-width/gather 分派 |
| **负 padding（裁剪）** | `pad < 0` 表示先裁剪再填充：全负 pad 统一走 slice 合成路径（`10000` 系列），其中 circular 子键用「有效尺寸 + 偏移」取模映射；约束 `inShape + padFront + padBack > 0` |
| **dtype improve** | SIMT 模板尾维无 pad 且字节宽可整除 8/4/2 时，把小 dtype 重解释为大宽（int8→int64 等）提升带宽 |
| **D_T / T** | 输入与输出元素 dtype（一致）；fp8/fp4 packed 需特殊低位复制 |

> **paddings 两族接口边界**：`[rank, 2]`（或 `[2, rank]`）为通用 pad 算子的 paddings 张量形态，`paddings_contiguous` 标志对 `[rank, 2]` **全 rank 无条件生效**（无 numel∈{4,6} 例外）；原生 1-D `[4]`/`[6]`（`[l,r,t,b]` / `[l,r,t,b,f,b]`）属循环填充族（host 展开前导维补 0、固定行主序、无该标志），为 aclnn 接口层适配，**DSL 入口仅接受 `[rank, 2]`**。判别依据：算子族（通用 pad 族 vs 循环填充族）与 paddings 张量形态。

## 3 两形态骨架

无论具体算子形态（五模式任意组合），实现收敛到两条路线——**SIMT 逐元素模板**（小 shape/高维/负 padding）与 **SIMD 分 tile 模板**（大 shape），由 host tiling 按 [template-selection.md](template-selection.md) 边界条件分派。

**SIMT 逐元素模板**：输出驱动 grid-stride 遍历输出元素 → 快除解码输出多维坐标 → 逐维 ModeIndex 映射源坐标 → GM 直拷（源在界内拷贝输入、constant 越界填常量）。无片上 buffer、无阶段切换、无同步点。

**SIMD 分 tile 模板**：输出沿切分轴 `ubAxis` 切 tile；仅边界 tile 需填常量 + 搬入界内输入 + 边界列补齐，界内 tile 走纯搬运直拷旁路（见 [optimization.md](optimization.md) §1），小尾维改 gather/scatter 收集/展开，双缓冲重叠 MTE2/V/MTE3 流水。分 tile 切分与组织见 [work-mapping.md](work-mapping.md) §2，双缓冲流水见 [sync-model.md](sync-model.md) §2。

**两模板同构**：输出驱动的逐维坐标解码与源索引映射（[index-mapping.md](index-mapping.md)）完全一致；差异仅在「搬运方式」——SIMT 逐元素 GM 直拷，SIMD 批量搬入 + 边界列补齐。两模板均要求输出在写入前由模板自身填充完整（constant 填常量、其余 mode 搬入 + 边界列补齐），不存在需要 host 预清零的输出。

三个维度的同步点、分 tile、源索引映射分别由 [sync-model.md](sync-model.md)、[work-mapping.md](work-mapping.md)、[index-mapping.md](index-mapping.md) 展开。

## 4 能力边界

- **模板由边界条件决定**：`outShapeSize ≤ SIMT_BRANCH_SIZE`（分派阈值，默认 4096 元素，需实际测试优化）或高维（reflect/circular `dimNum > 5`、edge `dimNum > 4` 或 `dimNum==4 && padFront[0]!=0`）走 SIMT；否则按尾维对齐宽 vs 片上 buffer 容量分派 huge-width（切尾轴）/ normal-width（big-last-dim）/ gather / scatter（small-last-dim）。元素数超 `INT32_MAX` 走 BIG_SIZE 分支（64 位索引）。
- **SIMD 分 tile 模板的片上约束**：单 tile `(outTileSize + additionTileSize)` 受 `` `UB_CAPACITY` `` 约束，双缓冲翻倍；`ubAxis`/`ubFactor` 由 host tiling 动态求切分轴与因子（见 [pad-model.md](pad-model.md) §5）。
- **负 padding / 裁剪**：全负 pad 统一走 slice 合成路径（`10000` 系列，见 [template-selection.md](template-selection.md) §4），其中 circular 子键映射用「有效尺寸 + 偏移」表达；mirror/circular 的切尾轴模板索引数组静态展开最多 5 维，超 5 维走 SIMT（Ascend 950 及以上）。
- **数据规模下限**：数据规模极小时 SIMT 线程调度开销可能超过计算收益；SIMD 分 tile 的 tile 数少时用核率低（80% 用核率门槛）。
- **fp8/fp4 packed dtype**：packed 视图归一须在 host tiling**各模式路径**执行（每模式一律归一，仅 constant 路径归一 = 缺陷，见 [pad-model.md](pad-model.md) §4）；宿主 dtype 校验必须基于**原始 dtype**（打包重解释之前），打包表示 dtype（`DT_INT8`/torch.uint8）不得进入真实 dtype 校验集合（防真 uint8 被误套 fp4 约束）；fp4 常量低位复制（两半字节相同）；fp8/fp4 不做 dtype improve。
- **需要更细粒度 index 计算或三级全重叠**：需要 MTE2/Scalar/Vector 更复杂多阶段软件流水或非 tile 化的细粒度 index 计算时，本范式不覆盖（SIMD 模板已提供 `` `DATA_COPY_PAD` `` + `` `REG_MASK_PAD` `` 的 MTE2/V/MTE3 双缓冲重叠）。
- **窄浮点 dtype 构造缺口（工具能力边界）**：`hifloat8`、`float8_e8m0`、`float4_e2m1`、`float4_e1m2` 在 torch 2.10.0 中无对应构造 API（`torch.float8_e8m0fnu`/`float4_e2m1fn_x2` 命名或打包方式不同），spec/TDD/黑盒无法物化这些 dtype 的测试输入。实现 `SUPPORTED_DTYPES` 仅接受可构造 dtype；这 4 个 dtype 无 active 用例属环境/工具能力缺口，非实现算法错误。DSL 适配层实现时须在能力声明中记录此缺口。
