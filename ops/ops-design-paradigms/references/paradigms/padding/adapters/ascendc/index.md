<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 Ascend C 适配层（混合 SIMT VF + SIMD regbase）

> **层级**：Ascend C 语言适配层（adapters/ascendc/），覆盖 **Ascend C 混合编程**两形态：SIMT VF（输出驱动逐元素直拷）与 SIMD regbase（分 tile 批量搬运）。
> 语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。

## 1 定位

本目录承载 Padding 范式中**强耦合 Ascend C** 的知识：API 真值、kernel 骨架与两形态落地、访存与调优，覆盖：

- **SIMT VF（输出驱动逐元素直拷）**：regbase 框架（`op_host` TilingFunc + `__global__ __aicore__` 入口）+ SIMT VF（`__simt_vf__` + `asc_vf_call`）。
- **SIMD regbase（分 tile）**：`__aicore__` + `TBuf/TQue` + `DataCopyPad`/`Duplicate`/`Reg`。

> **模型边界**：两形态都属本范式覆盖，但**不可混用**——SIMT 逐元素形态走 GM 直拷、无片上 buffer；SIMD 分 tile 形态走 DataCopyPad + Reg mask、无双 SIMT。SIMD 模板可用 `kernel_operator.h`（regbase 框架编译环境）。

## 2 能力映射

本语言对通用层能力谓词的真值与 API 实体见 [capability-mapping.md](capability-mapping.md)。通用层算法引用的谓词（`` `UINT_DIV_FAST` ``、`` `DATA_COPY_PAD` ``、`` `DUPLICATE_FILL` ``、`` `REG_MASK_PAD` ``、`` `REG_GATHER` ``、`` `REG_SCATTER` ``、`` `HARD_EVENT_SYNC` ``、`` `DTYPE_IMPROVE` `` 等）一律以该文件填值为准。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| API 真值 | [capability-mapping.md](capability-mapping.md) | SIMT 内核 API（`asc_vf_call`/`Simt::UintDiv`/`GetUintDivMagicAndShift`/`__gm__ volatile`）+ SIMD API（`DataCopyPad`/`Duplicate`/`Reg::Gather`/`Reg::Scatter`/`SetFlag`/`WaitFlag`/`SetLoopModePara`）+ regbase 框架 API（`GetBlockIdx`/`SetBlockDim`/`ASCENDC_TPL_*`/`GET_TPL_TILING_KEY`/`REGISTER_TILING_DEFAULT`/`GET_TILING_DATA_WITH_STRUCT` 等） |
| Kernel 落地 | [kernel-skeleton.md](kernel-skeleton.md) | SIMT 逐元素骨架（§SIMT，含五种 mode 分支 + 每维特化）、SIMD 分 tile 骨架（§SIMD，huge-width/normal-width/gather/scatter + 边界列补齐）、镜像/循环/裁剪落地、工程框架 |

## 4 公共知识依赖

| 主题 | 位置 |
|------|------|
| UintDiv 快除 | [../../../common/uintdiv-rules.md](../../../common/uintdiv-rules.md) |
| DataCopyPad 规则 | [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) |
| SIMT 硬件模型 | [../../../common/simt-hardware-model.md](../../../common/simt-hardware-model.md) |
| Cast 规则 | [../../../common/cast-rules.md](../../../common/cast-rules.md) |
| 同步与一致性 | [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) |

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载其他语言适配层。
2. 按 [capability-mapping.md](capability-mapping.md) 核实 API 存在性与签名，按 [kernel-skeleton.md](kernel-skeleton.md) 落地两形态骨架，不提供当前算子的算法或资源默认值（由用户规格决定）。

全局消费规则（按需加载、叶子文档限额、能力真值）见 [../../patterns.md](../../patterns.md) §消费规则。

## 6 kernel 级测试基础设施

- tiling 注册流程与 ASC eager-launch 互扰 → 采用 tiling/kernel **split-process** 模式（tiling 侧 `--tiling-dump` 纯 CXX 对拍；kernel 侧 ASC-pure bench）。
- fp4 packed 输出字节数 = `outElems / 2`。
