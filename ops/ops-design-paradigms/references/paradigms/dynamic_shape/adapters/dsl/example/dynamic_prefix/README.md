# DynamicShape DSL：dynamic_prefix

值依赖示例：`y = x[:count]`，其中 `count` 是 NPU 输入张量的值。Python wrapper 先显式读值并分配输出，DSL Host 读取输出 shape，再发射 SIMT 搬运 Kernel。执行边界见 [value-dependency.md](../../value-dependency.md)。

| 文件 | 职责 |
|---|---|
| [dynamic_prefix.py](dynamic_prefix.py) | 输入校验、显式读值、输出分配、动态编译缓存、Host 与 Kernel |
| [tests/test_device.py](tests/test_device.py) | 值变化导致 shape 变化、程序复用、空输出、按位搬运与非法输入检查 |

## 支持范围

- `x`：一维连续 FP32 NPU 张量。
- `count`：与 `x` 同设备的 int32/int64 单元素张量；取值范围为 `[0, x.numel()]`。
- 调用前将当前 NPU device 设为输入所在设备。核数从平台信息读取；示例使用 256 个 SIMT 线程，不作为性能最优配置。
- `count.item()` 是显式同步点；接口用于 Eager，不支持直接图捕获。空输出不编译、不 launch。

```python
import torch
import torch_npu
from dynamic_prefix import dynamic_prefix, clear_program_cache

torch.npu.set_device(0)
x = torch.arange(8, dtype=torch.float32, device="npu:0")
count = torch.tensor(3, dtype=torch.int64, device=x.device)
try:
    y = dynamic_prefix(x, count)
    print(y.cpu())  # tensor([0., 1., 2.])
finally:
    clear_program_cache()
```

## 验证

需要可用的 SIMT NPU、CANN 环境、CANNBotDSL、PyTorch 和 torch_npu。在本目录执行：

```bash
source <CANN>/set_env.sh
export CANNBOT_TEST_DEVICE=0
python tests/test_device.py -v
```

设备测试按位比较输出与 CPU 输入切片，包含 NaN、Inf 和正负零；验证同 shape 的 `count` 变值、输入长度变化、int32/int64 计数和空输入。普通仓库测试只验证资料路由，不替代设备验收。设备测试不在普通 CI 中执行。

2026-11-30 设备记录：Ascend950PR、CANN 9.3.0、安装包版本标识为 0.7.0 的 CANNBotDSL，6 项设备测试通过。该记录只覆盖上述示例与测试范围，不代表其他平台或版本的兼容性。
