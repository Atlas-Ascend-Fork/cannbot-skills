# Stateful 通用知识层索引

> **层级**：通用知识层（generic/），语言中立。本层约束以能力谓词表述，对语言中立；DSL 适配层见 [../adapters/dsl/index.md](../adapters/dsl/index.md)，AscendC 适配层待补充。具体语言的能力真值以对应适配层为准。

## 检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [inplace-constraints.md](inplace-constraints.md) | in-place（assign 语义）数据流约束：片上存储 in-place 读改写禁令（硬件能力边界）、buffer 物理独立要求、CopyOut 顺序约束、多核写回顺序、tiling 参数约束 | 场景判定为场景 A 后，把约束叠加到主范式的 CopyIn/CopyOut/tiling 设计时 |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 本层只声明**约束**（哪一步叠加什么顺序/独立性要求），不定义计算逻辑与数据流——这些由主范式承载。
3. 文中"片上存储"为能力谓词表述（目标平台的不经 global memory 的编程可见存储，如 UB）；DSL 的存储层级命名、API 形态与 in-place 能力真值见 [../adapters/dsl/capability-mapping.md](../adapters/dsl/capability-mapping.md)，AscendC 待补充。
