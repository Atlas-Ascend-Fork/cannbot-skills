# Reduction DSL 参考示例

从 [reduction_dsl/](reduction_dsl/README.md) 选择示例。设备脚本演示 DSL 调用，纯 Python 脚本可独立检查轴处理与缓存树算法。

| 要检查的内容 | 脚本 | 对应知识 |
|---|---|---|
| Base 的 tail-R、tail-A，Group 的两阶段归约和 Empty 分流 | [entry.py](reduction_dsl/entry.py) | [模板组织](../scenarios.md)、[Buffer 与同步](../buffer-sync.md) |
| f16/bf16 扩位求和、有符号 int16 求和及 datablock 归约 | [dtype_paths.py](reduction_dsl/dtype_paths.py) | [归约原语](../reduce-primitives.md) |
| axes 归一化、空维分类、合轴与模板选择 | [host_preprocess.py](reduction_dsl/host_preprocess.py) | [Host 预处理](../tiling-preprocess.md) |
| 标量 partial 的主尾配对、缓存层吸收与覆盖写 | [tree_reduction_check.py](reduction_dsl/tree_reduction_check.py) | [二分树顺序](../binary-tree.md) |

设备脚本需要目标布局参数；dav-3510 的实测取值与运行命令见 [运行说明](reduction_dsl/README.md#运行)，全部用例已在 Ascend950PR 上通过。
