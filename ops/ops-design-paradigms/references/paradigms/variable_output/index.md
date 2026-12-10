# VariableOutput 根索引

> VariableOutput 是修饰范式；本表回答"哪段知识挂在主范式开发的哪一步"。步骤为固定词：`formula` / `infershape` / `buffer` / `tiling` / `kernel`。范式入口见 [patterns.md](patterns.md)。

| 开发步骤 | 知识 | 说明 |
|----------|------|------|
| `infershape` | [generic/outshape-contract.md#op-def](generic/outshape-contract.md#op-def) | 输出声明：依赖计算声明 / 列表形态（op_def 声明并入 infershape） |
| `infershape` | [generic/outshape-contract.md#range](generic/outshape-contract.md#range) | `InferShapeRange` 的 min/max 推导与预分配契约 |
| `tiling` | [generic/outshape-contract.md#workspace](generic/outshape-contract.md#workspace) | 计数 workspace 布局与槽位契约 |
| `kernel` | [generic/outshape-contract.md#yshape](generic/outshape-contract.md#yshape) | `yshape` 写回协议 + 单写者原则 |
| `kernel` | [generic/counting-skeletons.md](generic/counting-skeletons.md) | 两遍法/重复扫描/定序骨架与退化分支（计数定形算法） |
| `infershape` | [adapters/ascendc/op-def-and-registration.md](adapters/ascendc/op-def-and-registration.md) | 输出声明与注册的 AscendC 代码、注册风格与 IMPL 侧可选声明 |
| `tiling` | [adapters/ascendc/workspace-layouts.md](adapters/ascendc/workspace-layouts.md) | 各算子计数缓冲具体布局、`GetWorkspaceSizes(n)` 槽位对齐、用户 workspace 起用 |
| `kernel` | [adapters/ascendc/kernel-impl.md](adapters/ascendc/kernel-impl.md) | yshape 隐藏形参、编码写法分歧、计数实现要点、ACLNN 变体与 ListTensorDesc |
| `kernel` | [adapters/ascendc/cases.md](adapters/ascendc/cases.md) | 案例库（形态举证：正例/反例/退化分支） |
