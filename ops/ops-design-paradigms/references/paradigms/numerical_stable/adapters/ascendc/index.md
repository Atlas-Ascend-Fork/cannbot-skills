# NumericalStable AscendC 语言适配层

> **层级**：AscendC 适配层。语言中立的稳定化模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> 本目录承接 generic 模型在 AscendC 下的落地：Compute 代码模板、编译期分支与 TilingData/TilingKey 决策、UB 预算代码。算法与公式只在 generic 定义，本文只写落地形态，不重新推导。

## 1 文档索引

| 文档 | purpose | read_when |
|------|---------|-----------|
| [compute-implementation.md](compute-implementation.md) | logdomain / normdenom / 值域保护 / backward 的 Compute 代码模板、编译期常量 vs TilingData 决策表、UB 预算代码 | AscendC 编码阶段落地稳定化公式时 |

## 2 消费规则

1. 语言路由命中本适配层后，只读本适配层 + 通用层，不加载其他语言适配层。
2. 代码模板中的 T1~T6 标记对应 [../../generic/stabilization-techniques.md](../../generic/stabilization-techniques.md) 的技术条目；偏离 generic 模型须写明差异与原因。
3. 单个子问题最多展开 5 个叶子文档。
