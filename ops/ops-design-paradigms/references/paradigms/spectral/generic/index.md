<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 范式通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层（`../adapters/<lang>/`）组合消费：先经 [../patterns.md](../patterns.md) 的语言路由确定适配层，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when | keywords |
|------|---------|-----------|----------|
| [scene.md](scene.md) | 变换语义、算子族、准入/边界、能力边界 | 判断算子是否属于本范式；建立频域变换心智模型 | DFT、FFT、IFFT、实数/复数、半频谱、共轭对称、norm、batch、1D/2D、STFT、边界 |
| [capability-contract.md](capability-contract.md) | 能力谓词定义表与使用示例 | 编写语言适配层；理解算法中的硬件/语言依赖 | 复数布局、系数生成、矩阵乘、SIMT、片上容量、GM workspace、跨核同步、对齐、双缓冲 |
| [transform-model.md](transform-model.md) | DFT 数学、norm、共轭对称与 R2C/C2R、DFT 矩阵、Cooley-Tukey、Stockham、Bluestein、2D 行列分离、算法路由、STFT 组合方案、plan 获取方式 | 设计算法路径与数据流；生成参数与验证口径 | DFT 公式、twiddle、chirp、radix、Stockham、Bluestein、行列分离、路由阈值、STFT、plan 获取 |
| [shape-preprocessing.md](shape-preprocessing.md) | batch 展平、`n` 校验、因子分解与 Bluestein M 搜索、输出 shape 与对齐/padding | 设计 Host 预处理、路径/参数分组与输出布局 | batch 展平、末轴校验、因子分解、Bluestein M、输出 shape、padding、对齐 |
| [splitting.md](splitting.md) | batch 多核切分、UB 与 workspace 预算、Matmul tile、尾核与空任务 | 设计 HostTiling 与 Kernel 分派 | 多核切分、每核 batch、片上预算、workspace 公式、tile M/N/K、尾核、STFT |
| [sync-model.md](sync-model.md) | plan 生成与发布、stage 间 GM 依赖、MTE/Vector/Cube 同步点 | 设计同步与跨核协作；排查依赖缺口 | 全核发布、跨核标志、搬运/计算同步、实虚解交织、workspace ping-pong、STFT |
| [verification.md](verification.md) | 独立 golden、精度口径、边界用例矩阵与验证义务 | 设计验收与测试；核对分支覆盖 | torch.fft、容差、边界、非 2 幂、质数、大 batch、STFT、plan 获取、NaN/Inf |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 通用层结论中的能力依赖一律引用 [capability-contract.md](capability-contract.md) 的谓词；具体真值以命中语言适配层的 `capability-mapping.md` 为准。
3. 通用层不含具体语言 API；算法与公式可在换语言时保留，API/资源/同步落地由适配层承接。
4. 具体语言的实现（代码骨架、API 真值、模板参数）在适配层，不在本文档族内。
