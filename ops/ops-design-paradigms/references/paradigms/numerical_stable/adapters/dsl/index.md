# NumericalStable CANNBotDSL 适配层

算法与 T1～T6 技术定义见 [../../generic/index.md](../../generic/index.md)。本层提供 T6 分段公式的 DSL 落地示例，沿用库中 Python wrapper → `@host` → `@kernel` 的组织格式。

| 文档 | purpose | read_when |
|---|---|---|
| [compute-implementation.md](compute-implementation.md) | T6 的 SIMT 分支、FP32 中间计算、出口类型转换与能力依据 | 把分段稳定化公式落到 DSL 时 |
| [example/stable_sigmoid/README.md](example/stable_sigmoid/README.md) | stable_sigmoid 接口、支持范围与设备验证 | 需要参考可执行的数值稳定化示例时 |

只加载本适配层与通用层。该示例不提供 T1～T5、归约累加、Welford 或通用 UB 预算模板；相应设计仍按通用层与主范式选择，再核实目标 DSL API。单个子问题按需展开最多 5 份叶子文档。
