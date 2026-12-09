# NumericalStable DSL：stable_sigmoid

本例将 [T6 分段稳定化](../../../../generic/stabilization-techniques.md#t6-分段公式) 落为 SIMT Kernel，使有限输入在实际执行的分支中始终计算非正指数。实现约束见 [compute-implementation.md](../../compute-implementation.md)。

| 文件 | 职责 |
|---|---|
| [stable_sigmoid.py](stable_sigmoid.py) | wrapper、按设备/dtype 缓存的动态程序、Host 调度与分段计算 |
| [tests/test_device.py](tests/test_device.py) | 三种 dtype、有限极值、NaN/Inf、尾块、动态尺寸复用、空输入与重复执行 |

## 支持范围

连续 FP16/BF16/FP32 NPU 张量，含标量与空张量；输出保留 shape/dtype。调用前将当前 NPU device 设为输入所在设备。中间计算为 FP32，无归约、无 eps、无额外 workspace；示例线程数为 256，不作为性能最优配置。

```python
import torch
import torch_npu
from stable_sigmoid import stable_sigmoid, clear_program_cache

torch.npu.set_device(0)
x = torch.tensor([-100.0, 0.0, 100.0], device="npu:0")
try:
    print(stable_sigmoid(x).cpu())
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

Golden 使用 CPU float64 Sigmoid，输入先量化为实际 dtype。逐元素容差 `(rtol, atol)` 为 FP16 `(2^-9, 2^-9)`、BF16 `(2^-6, 2^-6)`、FP32 `(2^-10, 2^-16)`，要求全部元素通过；NaN、Inf、零点另行核对。程序缓存按设备与 dtype 区分，张量尺寸变化通过 `Dim` 处理。结果计算异步，`clear_program_cache()` 会先等待再释放程序。

设备测试不在普通 CI 中执行。普通资料路由测试不代表编译或设备精度验收。

2026-11-30 设备记录：Ascend950PR、CANN 9.3.0、安装包版本标识为 0.7.0 的 CANNBotDSL，6 项设备测试通过，覆盖 FP16/BF16/FP32。该记录只覆盖上述示例与测试范围，不代表其他平台或版本的兼容性。
