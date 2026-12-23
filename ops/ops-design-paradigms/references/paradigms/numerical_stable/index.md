# NumericalStable 根索引

> NumericalStable 是修饰范式；本表回答"哪段知识挂在主范式开发的哪一步"。步骤为固定词：`formula` / `infershape` / `buffer` / `tiling` / `kernel`。范式入口见 [patterns.md](patterns.md)。

| 开发步骤 | 知识 | 说明 |
|----------|------|------|
| `formula` | [generic/stabilization-techniques.md](generic/stabilization-techniques.md) | 数值风险理论、T1~T6 稳定化技术原理、eps 取值表、组合规律与决策树 |
| `formula` | [generic/logdomain-flow.md](generic/logdomain-flow.md) | logdomain（T1+T3）场景数据流与 pass 选型（two-pass / online） |
| `formula` | [generic/normdenom-flow.md](generic/normdenom-flow.md) | normdenom（T2+T3）三种子场景数据流与 Welford 判据 |
| `buffer` | [generic/logdomain-flow.md#4-buffer-配置要求](generic/logdomain-flow.md#4-buffer-配置要求) | m/s/d/exp 各稳定化 buffer 的精度与必需性判定 |
| `buffer` | [generic/normdenom-flow.md#2-buffer-配置要求](generic/normdenom-flow.md#2-buffer-配置要求) | mean/M2 等 buffer 的配置判定 |
| `buffer` | [generic/ub-budget.md](generic/ub-budget.md) | 稳定化 UB 预算增量模型 |
| `kernel` | [adapters/ascendc/compute-implementation.md](adapters/ascendc/compute-implementation.md) | 稳定化公式的 AscendC Compute 落地与编译期/tiling 参数决策 |
| `kernel` | [adapters/dsl/compute-implementation.md](adapters/dsl/compute-implementation.md) | T6 Sigmoid 的 DSL 分段计算、类型与边界约束 |
| `kernel` | [adapters/dsl/example/stable_sigmoid/README.md](adapters/dsl/example/stable_sigmoid/README.md) | 保留 shape/dtype 的稳定 Sigmoid 示例与设备验证 |

> 本范式不影响 `infershape` 与 `tiling` 步骤（至多增加 eps 字段，见适配层），故无对应行。
