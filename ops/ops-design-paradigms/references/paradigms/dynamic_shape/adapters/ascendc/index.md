# DynamicShape AscendC 语言适配层

> **层级**：AscendC 适配层。语言中立的契约模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> 本目录承接契约模型在 AscendC 工程下的落地：三处契约声明的具体 API、infershape/tiling 读值代码模板、读值辅助 API 与版本选择、动态 shape 能力开关、L2 宿主值转张量。机制与档位语义只在 generic 定义，本文只写落地形态，不重新推导。

## 1 文档索引

| 文档 | purpose | read_when |
|------|---------|-----------|
| [host-contract-apis.md](host-contract-apis.md) | 三处契约声明 API（def `ValueDepend` / `InputsDataDependency` / `TilingInputsDataDependency`）、infershape/tiling 读值代码模板、读值 API 汇总与版本选择、`OpAICoreConfig` 动态能力开关 | 完成四元组分析后写 AscendC 契约与读值代码时 |
| [l2-host-value-bridge.md](l2-host-value-bridge.md) | L2 aclnn 宿主参数（aclIntArray/aclScalar）经 `ConvertToTensor` 转张量喂 L0 kernel 的机制与约束 | L2 实现里宿主参数进 L0 前；排查 L2/L0 参数类型不匹配 |

## 2 公共知识依赖

以下跨范式 AscendC 公共知识位于范式外，按需展开：

| 主题 | 位置 |
|------|------|
| 分阶段值依赖契约摘要 | [../../../common/value-depend-process.md](../../../common/value-depend-process.md) |

## 3 消费规则

1. 语言路由命中本适配层后，只读本适配层 + 通用层，不加载其他语言适配层。
2. 单个子问题最多展开 5 个叶子文档。
3. 读值辅助 API 的可用版本以当前工程头文件为准；两版同名 API 行为差异见 [host-contract-apis.md](host-contract-apis.md#5-读值-api-汇总与版本选择)。
