<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层（`../adapters/<lang>/`）组合消费：先经 [../patterns.md](../patterns.md) 的语言路由确定适配层，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when | keywords |
|------|---------|-----------|----------|
| [scene.md](scene.md) | 场景模型：准入条件、术语、两形态骨架（SIMT 逐元素 / SIMD 分 tile）、能力边界 | 判断算子是否属于本范式；建立全局心智模型 | 填充、padding、mode、constant、edge、reflect、symmetric、circular、输出驱动、源索引映射、分 tile、切分轴、gather、scatter、负 padding、裁剪 |
| [capability-contract.md](capability-contract.md) | 能力谓词定义：通用层算法引用的硬件/语言能力参数 | 编写新语言适配层；理解算法中的能力依赖 | 谓词、能力、GM 直拷、快除、批量搬运、常量填充、掩码补齐、收集、展开、硬事件同步、双缓冲、dtype improve、片上容量、对齐粒度、硬件循环 |
| [pad-model.md](pad-model.md) | padding 规格模型：paddings 布局、shape/stride 推导、维度坍缩、空 tensor、dtype improve | 设计 tiling 字段与 shape/stride 推导；range 校验；维度坍缩 | paddings_contiguous、padFront、padBack、inShape、outShape、inStride、outStride、坍缩、unit dim、零 pad 合并、空 tensor、dtype improve、fp8/fp4、negative padding |
| [index-mapping.md](index-mapping.md) | 逐维源索引映射：constant/edge/reflect/symmetric/circular 五种公式、负 padding 处理 | 设计输出坐标 → 源坐标映射与越界/镜像/取模处理 | 源索引、映射、reflect、symmetric、circular、edge、clamp、abs、取模、越界、负 padding |
| [template-selection.md](template-selection.md) | 模板分派：SIMT vs SIMD regbase 边界条件，huge-width/normal-width/gather/scatter 选择 | 设计 host tiling 的 tilingKey 分派与模板选择 | 模板、SIMT、regbase、向量、切尾轴、big-last-dim、small-last-dim、gather、scatter、tilingKey、buffer 容量、尾维宽度、INT32_MAX |
| [work-mapping.md](work-mapping.md) | 工作映射与分 tile 组织：SIMT grid-stride 输出驱动、SIMD 切分轴分 tile、并行度 | 设计元素/线程映射与 tile 切分 | grid-stride、线程、block、core、输出驱动、切分轴、ubAxis、ubFactor、每核分块、负载均衡 |
| [sync-model.md](sync-model.md) | SIMD 双缓冲硬件事件同步点、RAW/WAR 依赖、搬运/向量/写回流水可见性 | 同步设计；从持有法则推导同步点 | 硬件事件、搬运→向量、向量→搬运、写回完成、双缓冲、RAW、WAR |
| [optimization.md](optimization.md) | 优化与性能：界内 tile 快速路径、全填充短路、零 pad 直拷、dtype improve、gather 复用、双缓冲、核率调优、阈值标定、DSL 大 shape 边界、性能基线 | 设计性能优化与选型；排查性能瓶颈 | 优化、性能、界内 tile、直拷旁路、短路、dtype improve、index 复用、双缓冲、核率调优、阈值标定、DSL 边界、基线 |

## 使用规则

1. 通用层结论中的能力依赖一律引用 [capability-contract.md](capability-contract.md) 的谓词；具体真值以命中语言适配层的 `capability-mapping.md` 为准。
2. 通用层不含任何具体语言 API；具体语言的实现（代码骨架、API 真值、调优方法）在适配层，不在本文档族内。

全局消费规则（按需加载、叶子文档限额、能力真值、范式优先级）见 [../patterns.md](../patterns.md) §消费规则。
