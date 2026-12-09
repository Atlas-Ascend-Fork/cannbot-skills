# DynamicShape CANNBotDSL 适配层

语言中立的值依赖分析见 [../../generic/index.md](../../generic/index.md)。本层说明值依赖如何落到 Python wrapper、DSL Host 与 Kernel，并提供输出长度由输入值决定的示例。

| 文档 | purpose | read_when |
|---|---|---|
| [value-dependency.md](value-dependency.md) | 设备值与 shape 元数据的区别、显式读值、输出分配、编译复用与同步边界 | 完成值依赖输入判定，选择 DSL 参数传递路线时 |
| [example/dynamic_prefix/README.md](example/dynamic_prefix/README.md) | dynamic_prefix 的接口、代码组织与验证方式 | 需要参考可执行的值依赖输出示例时 |

代码组织参考库内 [IndexGather DSL 示例](../../../indexgather/adapters/dsl/example/README.md)：Python wrapper → `@host` → `@kernel`。它只作为组织格式参考，不改变 IndexGather，也不把普通动态尺寸等同于值依赖。

只加载本适配层与通用层。示例是 Eager 接口；不提供 GE/ACLNN 注册、未知维推导或图捕获适配。每个子问题按需展开最多 5 份叶子文档。
