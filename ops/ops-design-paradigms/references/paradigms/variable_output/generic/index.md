# VariableOutput 通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层组合消费：先经 [../patterns.md](../patterns.md) 的语言路由确定适配层，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [outshape-contract.md](outshape-contract.md) | shape 定形链路契约：四阶段生命周期总览、输出声明（op-def）、range 推导（min/max）、计数 workspace（workspace）、yshape 回传协议（yshape）、常见误区与自包含声明 | 设计四阶段任一阶段前；核对契约一致性与常见误区时 |
| [counting-skeletons.md](counting-skeletons.md) | kernel 计数定形算法：两遍法（排他前缀和）、免同步重复扫描、前序决策依赖的定序骨架、退化与兜底分支、与主范式 Compute 的分工、测试要点 | Step 4 选定"kernel 计数定形"后设计计数结构；编写测试要点时 |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 本层只定义语言中立的契约与算法（阶段契约、协议语义、计数骨架）；具体语言的声明 API、代码模板、写法分歧证据与 ACLNN 变体在适配层（`../adapters/<lang>/`）。
3. 文中算子名（DynamicPartition、NonZero 等）仅作形态举证举例，不是"参考实现"；判定依据是信息层级判据与四阶段契约。
