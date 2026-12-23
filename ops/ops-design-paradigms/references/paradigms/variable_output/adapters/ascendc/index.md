# VariableOutput AscendC 语言适配层

> **层级**：AscendC 适配层。语言中立的四阶段契约与计数骨架见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> 本目录承接契约在 AscendC 工程下的落地：输出声明与注册代码、计数 workspace 具体布局、yshape 编码写法与存量分歧、ACLNN 变体、案例库。契约与算法只在 generic 定义，本文只写落地形态与举证，不重新推导。

## 1 文档索引

| 文档 | purpose | read_when |
|------|---------|-----------|
| [op-def-and-registration.md](op-def-and-registration.md) | 输出声明（`OutputShapeDependOnCompute`/`ParamType`）与动态能力开关代码、infershape 两种注册风格、IMPL 注册块可选声明 | 写 op_def 与 infershape 注册代码时 |
| [workspace-layouts.md](workspace-layouts.md) | 各算子计数缓冲具体布局（DynamicPartition/masked_select_v3/UniqueDim）、`GetWorkspaceSizes(n)` 槽位对齐、`GetUserWorkspace` 起用契约 | tiling 规划计数 workspace 时 |
| [kernel-impl.md](kernel-impl.md) | yshape 隐藏形参签名、B64 标记与编码写法、存量分歧、计数骨架 AscendC 实现要点、ACLNN `OP_OUTSHAPE` 变体、`ListTensorDesc` 列表访问 | 写 kernel 计数与 shape 写出代码时 |
| [cases.md](cases.md) | 案例库：正例/反例/退化分支的形态举证与溯源位置 | 核对判定法则、写法分歧、退化分支真实存在性时（仅举证，不作设计依据） |

## 2 公共知识依赖

以下跨范式 AscendC 公共知识位于范式外，按需展开：

| 主题 | 位置 |
|------|------|
| 值依赖三处契约摘要（组合场景的值依赖侧） | [../../../common/value-depend-process.md](../../../common/value-depend-process.md) |

## 3 消费规则

1. 语言路由命中本适配层后，只读本适配层 + 通用层，不加载其他语言适配层。
2. 单个子问题最多展开 5 个叶子文档。
3. 案例库是**形态举证**（佐证判定法则、写法分歧与退化分支真实存在），不是参考实现；写法分歧处的决策规则见 [../../generic/outshape-contract.md](../../generic/outshape-contract.md#yshape)。
