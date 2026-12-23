# DynamicShape 根索引

> DynamicShape 是修饰范式；本表回答"哪段知识挂在主范式开发的哪一步"。步骤为固定词：`formula` / `infershape` / `buffer` / `tiling` / `kernel`。范式入口见 [patterns.md](patterns.md)。

| 开发步骤 | 知识 | 说明 |
|----------|------|------|
| `infershape` | [generic/value-dependency-analysis.md](generic/value-dependency-analysis.md) | 值依赖输入识别（变值不变形）、读值侧确定与四元组 |
| `infershape` | [generic/value-dependency-analysis.md#5-属性与张量输入的表示决策](generic/value-dependency-analysis.md#5-属性与张量输入的表示决策) | 值依赖参数建为张量 Input 还是属性 |
| `infershape` | [generic/contract-model.md#1-数据驻留模型](generic/contract-model.md#1-数据驻留模型) | 数据驻留与"不声明契约读值失败"的根因 |
| `infershape` | [generic/contract-model.md#3-optional-与-required-的确切语义](generic/contract-model.md#3-optional-与-required-的确切语义) | 档位语义与选择依据（def 层声明） |
| `infershape` | [generic/contract-model.md#4-未知维回退与运行期补齐](generic/contract-model.md#4-未知维回退与运行期补齐) | 未知维回退（-1/-2）与运行期补齐执行链 |
| `infershape` | [adapters/ascendc/host-contract-apis.md#3-infershape-读值模板](adapters/ascendc/host-contract-apis.md#3-infershape-读值模板) | infershape 读值 + 常量判定回退的代码模板 |
| `tiling` | [generic/value-dependency-analysis.md#3-读值侧的确定与两条获取路线](generic/value-dependency-analysis.md#3-读值侧的确定与两条获取路线) | 直读值 / 读补齐后输出 shape 两条路线选型 |
| `tiling` | [adapters/ascendc/host-contract-apis.md#4-tiling-读值模板](adapters/ascendc/host-contract-apis.md#4-tiling-读值模板) | tiling 侧依赖声明与读值落地 |
| `kernel` | [adapters/ascendc/l2-host-value-bridge.md](adapters/ascendc/l2-host-value-bridge.md) | L2 宿主值（aclIntArray/aclScalar）转张量喂 L0 kernel |
| `infershape` | [adapters/dsl/value-dependency.md](adapters/dsl/value-dependency.md) | DSL Eager wrapper 显式读值与输出分配；不提供图层未知维推导 |
| `kernel` | [adapters/dsl/example/dynamic_prefix/README.md](adapters/dsl/example/dynamic_prefix/README.md) | 值依赖输出长度、Host shape 派生与 SIMT 搬运示例 |
