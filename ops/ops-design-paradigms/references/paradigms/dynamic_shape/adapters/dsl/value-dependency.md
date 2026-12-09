# DSL 值依赖的执行边界

判定方法与四元组见 [通用分析](../../generic/value-dependency-analysis.md)。DSL 的 `Dim` 描述运行时张量尺寸；仅更换 shape 并不证明存在输入值依赖。

## dynamic_prefix 的契约

`dynamic_prefix(x, count)` 返回独立存储的 `x[:count]`，输出 shape 为 `(count,)`。保持 `x`、`count` 的 shape/dtype 不变，只改变 `count` 的值，输出 shape 即改变，因此它是值依赖示例。

| 阶段 | 获取的信息与责任 |
|---|---|
| Python wrapper | 校验设备、类型、布局；通过 `count.item()` 显式读设备值；检查 `0 <= count <= x.numel()`；分配真实长度的输出 |
| DSL `@host` | 从输出 shape 读取已解析的长度，依据当前流的可用 AIV 核数决定 launch；不读取 `count` 的设备数据 |
| DSL `@kernel` | 按真实输出长度执行 grid-stride 搬运；不进行图层契约注册或 shape 推导 |

读值发生在输出分配前，并产生设备到 Host 的同步。这是示例主动选择的 Eager 路线，不能把 `item()` 放进 DSL 构图函数，也不能把它当作无同步的图捕获实现。

## 编译与空输入

- 输入、输出分别使用独立的 `Dim`；输出长度不进入编译缓存键。同一设备复用程序，运行期尺寸通过 Tensor 元数据传递。
- `count=0` 时返回空输出，不编译、不 launch；`x` 为空时仅接受 `count=0`。
- 数据复制无数值计算，按位保持输入值；输出不与输入共享存储。
- `count` 必须在调用前由当前流完成生产；跨流生产时由调用方建立依赖。结果计算异步，读取结果或清理程序缓存前须等待设备完成。

AscendC 的 `ValueDepend`、`InputsDataDependency` 与 `TilingInputsDataDependency` 不是本 Python 接口的 API；本示例也不注册 OPTIONAL/REQUIRED。需要 GE/ACLNN 或运行期调度器接入时，应另行确定该接入层的依赖与 shape 契约。

## 依据与待扩展项

Host shape 派生、动态 TensorSpec 与编译调用参考 [custom_index_select.py](../../../indexgather/adapters/dsl/example/custom_index_select/custom_index_select.py)；单元素读值依据 [PyTorch Tensor.item](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.item.html)。本例只覆盖一维连续 FP32 数据、同设备 int32/int64 单元素计数，不承诺其他 dtype、非连续布局或图模式。
