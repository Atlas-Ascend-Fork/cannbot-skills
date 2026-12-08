# Reduction DSL 示例

| 文件 | 用途 |
|---|---|
| [entry.py](entry.py) | 连续 f32 张量的 Base tail-R、Base tail-A、Group 求和及 Empty 处理 |
| [dtype_paths.py](dtype_paths.py) | f16/bf16 在 f32 域求和，int16 在 int32 域求和，以及按 datablock 求和 |
| [host_preprocess.py](host_preprocess.py) | 校验设备示例的显式布局参数；用 shape 和 axes 演示合轴与模板选择，纯 Python |
| [tree_reduction_check.py](tree_reduction_check.py) | 检查标量 partial 的主尾配对、缓存写入，以及 M=1..1024 时树根恰好消费每个块一次，纯 Python |

## 运行

在本目录执行。两个 CPU 示例可直接运行：

```bash
python host_preprocess.py
python tree_reduction_check.py
```

设备脚本使用已选中的 NPU 和与编译目标匹配的 CANNBotDSL 环境。参数单位均为**字节**：

| 参数 | 含义 | dav-3510 取值 |
|---|---|---|
| `--vector-bytes` | 一个向量寄存器的宽度。脚本据此计算不同元素类型的 lane 数 | 256（64 个 f32 lane） |
| `--ub-alignment-bytes` | `entry.py` 所用 UB 向量访存指令的地址对齐要求 | 32 |
| `--datablock-bytes` | `dtype_paths.py` 中 datablock 归约每个部分结果覆盖的源数据字节数 | 32 |

已实测环境：Ascend950PR（`DAV_3510`）、CANN 9.3.0、cannbotdsl 0.8.4、PyTorch 2.10.0 + torch_npu 2.10.0.post1。加载 CANN 环境脚本后，在本目录执行：

```bash
python entry.py --vector-bytes 256 --ub-alignment-bytes 32
python dtype_paths.py --vector-bytes 256 --datablock-bytes 32
```

各设备用例与 PyTorch 参考结果逐项核对，成功后分别打印 9 行和 4 行 `PASS`。CPU 脚本也可从技能根目录的单测之外单独执行。

换目标时按该目标的 SDK 或指令契约重新取参数，并用上面两条命令的结果校准。`--vector-bytes` 取错会直接得到错误结果：dav-3510 上传 32 时首个用例即不匹配。

## 设备路径

- **Base tail-R** 按行分核，逐个 R chunk 归约，把 scalar partial 写入 UB 后再归约。当前两遍实现要求一行的 partial 能放进一个 f32 寄存器。更长的 R 需要[分段合并](../../binary-tree.md)。
- **Base tail-A** 对连续的输出列沿 R 做向量加法。该示例的非空路径要求 A0 满足 UB 行对齐且最多占一个寄存器。更宽或非对齐的行见[多段 tail-A 配方](../../reduce-primitives.md)。
- **Group** 让各 block 沿 R 写入 workspace，对所有参与者同步后再合并。单波启动受执行 stream 有效核配额约束。该示例一次读取一列 partial，组数还受 f32 寄存器 lane 数限制。
- **dtype** 的 f16/bf16 路径分别将两段输入扩为 f32，再合并两个块内和。int16 路径在符号扩展后求和，或直接使用 int16 求和的 datablock 扩位结果。每条路径使用自己的输出与参考值。

## CPU 示例的覆盖范围

`host_preprocess.py` 用 A/R 总元素数演示模板选择。正式规划应使用 UB 切分后的 `aOuter/rOuter`。其 `EMPTY_R` 的 `num_blocks` 不能直接用于启动填充 kernel；Copy 还需满足前后处理和 dtype 均允许透传。

`tree_reduction_check.py` 验证缓存层写入顺序。多 lane 浮点主尾配对还需逐步按计算 dtype 舍入，并与[冻结的树顺序](../../binary-tree.md)对照。
