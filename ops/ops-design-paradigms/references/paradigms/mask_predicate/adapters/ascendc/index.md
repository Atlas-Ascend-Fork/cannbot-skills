# MaskPredicate 范式 AscendC 语言适配层

> **层级**：AscendC 语言适配层（adapters/ascendc/）。语言中立的 mask 极性与逐元素对应契约见 [../../generic/index.md](../../generic/index.md)；范式入口（门禁校验 / 基础范式路由 / 语言路由）见 [../../patterns.md](../../patterns.md)。

## 1 定位

本目录承载 MaskPredicate 补充范式中**强耦合 AscendC 语言**的知识：向基础范式（AscendC 形态）设计文档注入 mask 判定逻辑的位置、产出形式（regbase 代码块）与数量校验表达。基础范式的设计文档骨架与实现规范由所选基础范式决定，本目录不重复。

## 2 阅读路径

```
门禁校验 + 基础范式路由  ──►  ../../patterns.md（§1/§2）
        │
        ▼
按基础范式产出完整设计文档（禁止中途注入）
        │
        ▼
注入 mask 判定逻辑      ──►  mask-vf-injection.md（VF 代码之前 / regbase 代码块 / 数量校验）
  （契约依据                ──►  ../../generic/mask-polarity-contract.md）
```

## 3 文档索引

| 文档 | purpose | read_when |
|------|---------|-----------|
| [mask-vf-injection.md](mask-vf-injection.md) | AscendC 注入实现：VF 代码之前新增 `##### mask 极性分析与逐元素对应` 子节、regbase 代码块产出要求、CopyIn/StoreAlign 数量校验表达、集成指引速查 | 基础范式设计文档完整产出后、注入 mask 判定逻辑时 |

## 4 公共知识依赖

MaskPredicate 自身不引入新的跨范式公共依赖：注入目标章节的搬运、同步、内存管理等实现规范由所选基础范式（及其适配层）决定，按该基础范式的公共依赖加载。

## 5 消费规则

| # | 规则 |
|---|------|
| 1 | 语言路由命中本适配层后，只读本适配层 + 通用层，不加载其他语言适配层 |
| 2 | 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题 |
| 3 | 注入产物标 `regbase`，禁止伪码替代；契约结论以通用层为准，本文档只写 AscendC 表达 |
| 4 | 未被 [mask-vf-injection.md](mask-vf-injection.md) 集成指引列出的骨架章节完全由基础范式负责，本适配层不介入 |
