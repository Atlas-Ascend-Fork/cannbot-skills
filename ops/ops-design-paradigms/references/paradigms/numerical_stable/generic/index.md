# NumericalStable 通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层组合消费：先经 [../patterns.md](../patterns.md) 的语言路由确定适配层，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [stabilization-techniques.md](stabilization-techniques.md) | 数值风险理论（上溢/下溢/相消/累积误差）、浮点精度约束、T1~T6 六大稳定化技术的数学原理、组合规律与场景决策树、常见误区 | 技术识别后理解"为什么这么稳定化"；确定 eps 取值与累加器策略；校验是否落入常见误区 |
| [logdomain-flow.md](logdomain-flow.md) | logdomain 场景（T1+T3）数据流：two-pass / online pass 选型、稳定化 buffer 配置要求、backward 稳定化数据流 | formula 含 log/exp/softmax/logsumexp，设计 pass 结构与 buffer 清单时 |
| [normdenom-flow.md](normdenom-flow.md) | normdenom 场景（T2+T3）数据流：仅均方 / 两遍 / Welford 三种子场景、buffer 配置要求、eps 来源 | formula 含归一化分母，设计均值方差计算路线时 |
| [ub-budget.md](ub-budget.md) | 稳定化 UB 预算增量模型：各技术新增 buffer 的字节开销 | 主范式 UB 预算上叠加稳定化开销时 |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 本层只定义语言中立的稳定化模型（公式、数据流、buffer 语义、预算）；具体语言的 Compute 代码与编译期/tiling 参数决策在适配层（`../adapters/<lang>/`），不在本层重复。
3. 文中算子名（Softmax、LayerNorm 等）仅作语义角色举例，判定依据是算子自身 formula。
