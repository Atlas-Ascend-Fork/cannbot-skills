# DSL 分段稳定化：T6 Sigmoid

公式依据 [stabilization-techniques.md 的 T6](../../generic/stabilization-techniques.md#t6-分段公式)：

```text
x >= 0: sigmoid(x) = 1 / (1 + exp(-x))
x <  0: sigmoid(x) = exp(x) / (1 + exp(x))
```

两条有限值分支的指数参数均不大于零，避免直接计算负大数的 `exp(-x)`。不引入 eps、不截断输入，不改变 Sigmoid 的数学定义。

## DSL 表达

| 位置 | 实现 |
|---|---|
| wrapper | 检查连续 NPU 张量，分配同 shape/dtype 输出，展平后调用动态程序 |
| `@host` | 从 shape 元数据读取元素数，查询当前可用 AIV 核数并计算 launch |
| SIMT VF | `simt.cast(..., dtype=dtypes.float32)` → 按符号的实际 `if` 分支 → `simt.exp` → 除法 → 转回输出 dtype |

这里使用运行期 SIMT 分支，不能改成同时求两条指数后再选择结果的表达，否则会重新计算可能溢出的 `exp(-x)`。`simt.exp`、`simt.cast` 与转换参数以安装包 `cannbotdsl/ops/simt.py` 为依据；编译和 Host 组织参考库内 [IndexGather DSL 示例](../../../indexgather/adapters/dsl/example/README.md)。

FP16/BF16 在 FP32 中间域计算并在出口转换；FP32 路径直接使用原值，通过 `const_expr` 避免同类型 `simt.cast`。结果在动态分支内写回，不让分支局部值逃逸。这是本示例的计算精度选择；示例没有归约，不能把它称为 T3 累加器，也没有额外的归约 Buffer、Pass 或跨核同步。

## 边界与验证

- 输入支持连续 FP16/BF16/FP32 张量，输出保留 shape/dtype；空输入不编译、不 launch。
- `+Inf → 1`、`-Inf → 0`、正负零均输出 `0.5`，NaN 传播；这些行为由设备用例单独核对。
- CPU Golden 对实际量化后的输入转为 float64 再计算 Sigmoid；不能拿量化前输入作为标杆。
- 精度参考 [浮点计算类标准](../../../../../../ops-precision-standard/references/float_compute.md)。设备用例采用对应 dtype 的 atol/rtol，并要求全部元素通过；非有限值单独匹配。
- 参考实现展示稳定公式，不承诺最优吞吐率；向 SIMD 或融合主范式迁移时，应重新核对公式求值次序、类型、尾块及同步。
