<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式 AscendC 语言适配层

> **层级**：AscendC 语言适配层（adapters/ascendc/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> 本适配层以**设计方案**为主：模板划分、路径选择、资源/同步模型与约束；具体代码组织见示例实现。
>
> **平台范围**：仅支持 Ascend 950（arch35）及之后设备；更早设备不支持。
>
> 执行模型为：
>
> - FastDFT：Cube + Vector/SIMT 混合（Cube:Vector 配比在生成设计/代码时从目标平台信息获取并固化，1:1 或 1:2，不写死；示例以 Ascend 950 1:2 为目标）；
> - Cooley-Tukey：Cube Matmul 完成各级 DFT，Vector/SIMT 完成复数乘、重排与尾部；
> - Bluestein：复用 Cooley-Tukey 结构，追加 chirp-z 系数与 `ctBeta` 发布。

## 1 定位

本目录承载 Spectral 范式中**强耦合 AscendC** 的知识：TilingKey/TilingData 模板化、Host Tiling、Kernel 入口、三条算法路径的 tiling/buffer/kernel 模板、API 真值与陷阱。开发语言为 `ascendc` 时，与通用层组合消费：

```text
通用算法/模型（generic/）× AscendC 实现细节（本目录）→ AscendC 设计与代码产出
```

## 2 能力映射

语言对通用层能力谓词的真值与 API 实体见 [capability-mapping.md](capability-mapping.md)。通用层引用的谓词（`TRIG_GEN`、`CUBE_MATMUL`、`SIMT_VF`、`UB_BUDGET`、`SYNC_ALL`、`CROSS_CORE_SYNC`、`NONALIGNED_COPY` 等）一律以该文件为准；标注 **待验证** 的项必须在产出中声明假设并给出验证义务。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|---|---|---|
| 全局心智模型 | [overview.md](overview.md) | 术语、三模板分类、TilingKey 路径维度与 TilingData 分组设计 |
| 设计输入与约束 | [design-spec.md](design-spec.md) | 输入输出、领域约束与一致性检查 |
| Host 侧 Tiling | [tiling-preprocess.md](tiling-preprocess.md) → 对应模板 [templates/{T}/tiling.md](templates/cooley-tukey/tiling.md) | 平台信息、输入校验、batch 展平、因子/M 搜索、路径选择与 workspace |
| Kernel 入口与分发 | [kernel-entrance.md](kernel-entrance.md) → 对应模板 [templates/{T}/kernel.md](templates/cooley-tukey/kernel.md) | 入口、编译期模板分发、注册/初始化顺序、plan 发布、阶段实现 |
| Buffer/DAG | 对应模板 [templates/{T}/dag-buffers.md](templates/cooley-tukey/dag-buffers.md) | plan、matmulTmps、UB 临时区与生命周期 |
| 陷阱与定位 | [pitfalls.md](pitfalls.md) | UB 预留、plan 对齐、workspace、同步、对齐搬运、异常长度等 |
| 示例 | [example/rfft1d_package/](example/rfft1d_package/) → [example/README.md](example/README.md) | opdef/tiling/kernel 实现（仅源码，不含构建与测试产物；以 Ascend 950 1:2 为目标） |

## 4 公共知识依赖

| 主题 | 位置 |
|---|---|
| Cube Matmul 接口与 tile 构造 | [example/rfft1d_package/op_kernel/arch35/kernel_rfft_fast_dft.h](example/rfft1d_package/op_kernel/arch35/kernel_rfft_fast_dft.h) |
| SIMT VF 与复数乘/重排 | [example/rfft1d_package/op_kernel/arch35/custom_rfft1d_complex_simt.h](example/rfft1d_package/op_kernel/arch35/custom_rfft1d_complex_simt.h) |
| 同步与一致性 | [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) |
| 搬运与对齐 | [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) |
| TilingKey 模板编程 | `ascendc-build-system` skill 的 `references/tiling-key-encoding.md` |

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**，不加载 DSL 适配层，不参考其他语言 API 或模板。
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
3. 能力谓词以 [capability-mapping.md](capability-mapping.md) 为真值；“待验证”项在产出中声明假设与验证义务。
4. 编码前必须检视示例中的 opdef/tiling/kernel 组织方式；具体算法、tile 参数与阈值按当前算子规格和目标平台重新核定。
5. 范式优先于通用算子知识；同一设计点冲突时以本适配层的必读文件为准。
