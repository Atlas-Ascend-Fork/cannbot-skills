<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You should not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Spectral 同步模型

## 1 plan 生成与发布

### 1.1 通用发布流程

```text
[设备生成 plan 时]
  生成阶段全部完成
  → 全核发布点（所有参与核到达）
  → 重置/切换执行上下文
  → 进入计算
```

- 发布点必须覆盖所有需要看到 plan 的核；未参与生成的核也不能缺席；
- plan 与计算区分开：plan 位于 workspace 起始并按对齐长度占位，计算区从其后偏移开始。

### 1.2 Bluestein 的 ctBeta 发布

`ctBeta` 在基础 plan 之后生成，设计上应与基础 plan 分开：

```text
ctBeta 生成完成 → 通过独立的跨核标志/等待发布 → 主计算消费
```

使用独立标志/等待避免重复全核发布点造成等待或死锁；具体跨核同步原语由语言适配层提供（谓词 `CROSS_CORE_SYNC`）。

## 2 阶段间 GM 依赖

Stockham ping-pong：

```text
CopyIn 写 workspace[0]
阶段 i 读 workspace[i%2]，写 workspace[1-i%2]
阶段 i+1 读 workspace[1-i%2]，写 workspace[i%2]
阶段 i+2 读 workspace[i%2]，写 workspace[1-i%2]
```

同一核内阶段串行即可满足依赖；不同 batch 区间互不重叠，不需要跨核数据同步。

CT 中间级：

```text
重排写中间区 → 复数乘读中间区 → 下一级 Matmul 读中间区
```

搬运与计算之间按“写入完成才读、读取完成才覆盖”建立依赖（谓词 `MTE_COPY` 与对应同步能力）。

## 3 同步点设计

| 同步点 | 语义 | 典型位置 |
|---|---|---|
| 搬运到达 → 计算 | GM 数据到达片上后再计算 | twiddle/中间结果搬入 |
| 计算完成 → 写回 | 计算结果完成后再写回 GM | 复数乘/重排结果 |
| 写回完成 → 再读取 | GM 写回完成后再读 | ping-pong 阶段切换 |
| 拷贝完成 → 再搬运 | 中转区可复用 | 中转区复用 |
| 写回完成 → 进入计算 | 结果合并/二次处理 | 结果后处理 |
| 全流水完成 | 矩阵乘/向量/搬运全部完成 | plan 生成后、阶段切换前 |

具体事件/标志名称与语义由语言适配层的 `capability-mapping.md` 映射；通用层只定义依赖关系。

## 4 实虚解交织/交织与同步

实虚解交织/交织（谓词 `DEINTERLEAVE`）只负责位置交换与符号处理，不替代数据依赖保护：

```text
搬运到达 → 解交织 → 计算 → 交织 → 写回
```

调用前后仍需保留搬运/计算同步；不能因为指令合并而省略依赖保护。

## 5 Cube↔Vector 协作

- FastDFT：Cube/矩阵乘单元执行 DFT 矩阵乘，Vector/SIMT 完成 plan 生成、打包与尾部处理；混合执行组共享 batch 区间。
- CT/Bluestein：各级 DFT 由矩阵乘完成，复数乘与重排由 Vector/SIMT 完成；同步形态以目标平台可用原语为准，未证实形态回退到适配层声明的方案。
- 矩阵乘对象的注册与初始化顺序按路径确认；具体调用顺序由目标框架/API 约束决定，在语言适配层记录并验证，不在通用层写死。
- STFT 组合形态：分帧/窗提取写入工作区后，矩阵乘单元才能读取并做 DFT 矩阵乘；结果再由 Vector/SIMT 做窗/plan 乘或输出整理。跨引擎交接使用适配层提供的跨核标志/事件，并保证写入对消费方可见。

## 6 同步设计检查

1. 每个 GM 读写都有对应的到达/完成同步保护；
2. plan 生成后所有需要参与的核到达同一发布点；
3. Bluestein 的 `ctBeta` 发布使用独立跨核标志，不与基础 plan 发布混用；
4. 实虚解交织/交织两侧同步保留；
5. 不同 batch 区间不重叠，不引入不必要的跨核数据同步；
6. STFT 组合形态的分帧/窗工作区、矩阵乘临时区、输出区之间不重叠，跨引擎交接有同步；
7. 同步形态以语言适配层的能力映射为准，未证实形态不得写成已验证事实。
