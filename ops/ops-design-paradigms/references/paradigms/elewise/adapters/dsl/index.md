# EleWise 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层（adapters/dsl/）。语言中立的场景与切分算法见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> **适用范围**：CANNBotDSL **0.8.0 及以后版本**（Ascend 950PR/950DT，arch35）。本文资料已在 0.8.0 核对；后续版本、其他 SoC 或架构须复核 API 与能力真值，禁止未核实直接外推。

## 1 定位

本目录承载 EleWise 中强耦合 DSL 的知识：能力谓词真值、DSL 实体映射，以及通用切分和 Compute 分支到公开入口 / Host launcher / Kernel 的落地约束。

```text
通用场景与切分（generic/）× DSL 实现细节（本目录）→ EleWise DSL 设计与代码产出
```

## 2 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 场景判定 | [../../generic/scene.md](../../generic/scene.md) | shape 完全相同、无跨元素依赖、直算/升精度分支 |
| 能力填值 | [capability-mapping.md](capability-mapping.md) | generic 谓词的 DSL 真值、DSL 实体与版本边界 |
| 切分设计 | [../../generic/tiling.md](../../generic/tiling.md) → [implementation-guide.md](implementation-guide.md) | 多核/UB 切分公式的 DSL 参数分层与 Buffer 静态 shape 落地 |
| Kernel 设计 | [implementation-guide.md](implementation-guide.md) | 公开入口、Host、Kernel 三层职责，直算/升精度、尾块与空输入 |

## 3 知识边界

DSL 任务只消费 generic 通用知识与 `adapters/dsl/`。DSL 的 ComputePath 与实际 FP32 UB Buffer 份数分别确定，见 [implementation-guide.md](implementation-guide.md) §3。

## 4 补充输入与证据边界

具体算子的运算 API、dtype 组合、目标设备能力和 Launch 形式，以调用方提供的 0.8 公开资料或目标工程证据为准。只有职责类目证据时不得写成能力已验证；缺少证据的结论列入待验证清单，不编造 API 签名、参数或硬件阈值。

## 5 消费规则

1. 语言路由命中本适配层后，只读通用层与本目录，并结合 `references/paradigms/general-methodology-dsl.md` 组织设计产出。
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
3. 能力真值以 [capability-mapping.md](capability-mapping.md) 为准；引用待验证项时必须声明假设和验证义务。
4. 每个实现决策给出适用前提、最小代码位置或伪代码、生命周期/同步不变量及对应测试。
