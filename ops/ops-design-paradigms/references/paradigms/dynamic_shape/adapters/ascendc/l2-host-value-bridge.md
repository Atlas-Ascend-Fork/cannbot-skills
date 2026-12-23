# L2 宿主值转张量（ConvertToTensor）

> 路径 B：L2 aclnn 接口的宿主参数喂给只吃 tensor 的 L0 kernel。与路径 A（host 读 device 值）方向相反，经常在同一算子的不同层同时出现。范式入口见 [../../patterns.md](../../patterns.md)；值依赖契约模型见 [../../generic/contract-model.md](../../generic/contract-model.md)。

---

## 1 机制

L2（aclnn）与 L0（kernel/Ascend C）对同一参数的类型要求不同：

- L2 接口签名面向用户，小参数用宿主类型：`aclIntArray* pad`、`aclScalar* value`
- L0 算子执行到 kernel 时**所有输入必须是 tensor**

弥合机制（`aclOpExecutor::ConvertToTensor`，声明于 `aclnn/opdev/op_executor.h`）：

```cpp
// aclnnConstantPadNdGetWorkspaceSize 内
const aclTensor* padTensor = executor->ConvertToTensor(noneNegPad, DataType::DT_INT32);   // 数组→tensor
const aclTensor* valueTensor = executor->ConvertToTensor(value, self->GetDataType());    // 标量→tensor
auto result = l0op::PadV3(selfCasted, padTensor, valueCasted, MODE, true, executor);
```

模板版实现：

```cpp
const aclTensor* ConvertToTensor(const T* value, uint64_t size, op::DataType dataType) {
    tensor = new aclTensor(value, size, dataType);      // placement = host
    allocatedTensorList_.push_back(tensor);             // executor 管理生命周期
    return tensor;
}
```

- `ConvertToTensor` 在 host 侧 new 一个包装该值的 `aclTensor`（placement=host），加入 executor 托管列表；launch 时由框架做 H2D 拷贝，生命周期由 executor 管理。
- 支持重载：`aclIntArray/aclBoolArray/aclFloatArray/aclFp16Array/aclBf16Array/aclScalar/T*`（`aclnn/opdev/op_executor.h`）。
- L2 头文件参数类型与 L0 输入类型的差异，正是靠这个机制弥合：**L2 声明非 tensor 类型 ≠ kernel 不需要 tensor，而是 L2 内部必然调用了 ConvertToTensor**。
- 典型调用：`PadV3` 的 `pad` 数组、`value` 标量、`StridedSlice` 的 begin/end/strides 全部 `ConvertToTensor` 后才进 `l0op::`。

## 2 反方向禁止

反方向（L2 `GetWorkspaceSize` 里读 device tensor 的值）**没有**等价的通用机制：L2 `GetWorkspaceSize` 运行在 host，禁止解引用 `aclTensor` 的 device 地址。确需 device 值参与 L2 决策时，把逻辑下沉到 infershape/tiling（值依赖，见 [../../generic/contract-model.md](../../generic/contract-model.md)）或拆成两个阶段。

## 3 排查技巧

- **L2 头文件里某参数不是 `aclTensor*`，则 L2 实现里必有一处 `ConvertToTensor`**（或 L0 算子该参数声明为 scalar 输入）。
- 反之，用户传 device tensor 而实现里直接 `*value` 读 host 值，即为方向搞反的 bug。
