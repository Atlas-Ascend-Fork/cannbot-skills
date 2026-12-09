# DynamicShape 通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层组合消费：先经 [../patterns.md](../patterns.md) 的语言路由确定适配层，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [value-dependency-analysis.md](value-dependency-analysis.md) | 值依赖分析方法：变值不变形思想实验、读值侧两条获取路线、参数角色分类、属性 vs 张量输入决策、四元组结论 | 判定某输入是否值依赖、定档位与读值侧时 |
| [contract-model.md](contract-model.md) | 值依赖契约模型：数据驻留、失败根因、OPTIONAL/REQUIRED 确切语义、未知维回退与运行期补齐、各层表示总览、常见误区 | 设计契约声明与回退分支；排查"host 拿不到数据"类失败 |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 本层只定义语言中立的机制与契约模型（数据驻留、档位语义、回退粒度、声明侧别）；具体语言的声明 API、读值代码模板在适配层（`../adapters/<lang>/`），本层不出现语言 API（文中标注"AscendC"处仅为示例指向适配层）。
3. 文中算子名（MirrorPad、Trilu 等）仅作语义角色举例，判定依据是规格语义。
