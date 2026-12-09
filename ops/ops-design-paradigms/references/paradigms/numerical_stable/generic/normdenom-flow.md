# normdenom 场景数据流（T2+T3）

> formula 含归一化分母（rsqrt、x/‖x‖ 等）时的三种子场景数据流、buffer 配置要求、eps 来源与 Welford 适用判据。技术原理见 [stabilization-techniques.md](stabilization-techniques.md)；范式入口见 [../patterns.md](../patterns.md)。

---

## 1 三种子场景数据流

**场景 A: 仅均方（RMSNorm、L2Normalize 类）**
```
sum_x2 = ReduceSum_fp32(x²)            // [T3] fp32 累加
rms = Sqrt(sum_x2 / N + eps)           // [T2] eps 保护
y = x / rms  或  x * rsqrt(...)
```

**场景 B: 两遍均值+方差（LayerNorm 类）**
```
Pass 1: mean = ReduceSum_fp32(x) / N
Pass 2: var = ReduceSum_fp32((x-mean)²) / N
rstd = Rsqrt(var + eps)                // [T2] eps 保护
y = (x - mean) * rstd * γ + β
```

**场景 C: Welford 单遍（LayerNorm 优化）**
```
foreach x[i]:
    δ = x[i] - mean_old
    mean_new = mean_old + δ / n
    M2_new = M2_old + δ * (x[i] - mean_new)
var = M2 / n
rstd = Rsqrt(var + eps)
y = (x - mean) * rstd * γ + β
```

## 2 Buffer 配置要求

| 场景 | 新增 Buffer | 精度 | 用途 |
|------|------------|------|------|
| 仅均方（A） | 无 | - | 累加器融入主范式 sum |
| Welford（C） | meanBuf, m2Buf | fp32 | 每个独立归约状态的运行均值和 M2；不等于每个输入元素一份 |
| 两遍（B） | meanBuf, varBuf（按物化计划） | fp32 | 每个归约结果的均值/方差；复用已有槽时不新增独立分配 |

buffer 命名与布局由主范式统一规划。标量递推的 mean/M2 各为一个逻辑状态；多行、分 lane 或并行组合时按实际独立状态数计。只将物化到 UB 的状态计入 `mean_elems` / `m2_elems`，寄存器状态不计 UB；物理对齐与工作区见 [ub-budget.md](ub-budget.md)。

## 3 eps 来源与关键约束

- **eps 来源**：算子属性（运行期下发到 tiling 参数）或算子固定值（编译期常量）；**禁止硬编码**在 Compute 中。
- **Welford 判据**：`needs_welford = (需要方差) AND (非纯均方)`。RMSNorm 只计算 `E[x²]`，无相消风险，**不需要** Welford（常见误区，见 [stabilization-techniques.md](stabilization-techniques.md) §4）。
- **累加器精度**：所有归约累加器必须 fp32（T3）。
- 参数是否编译期决定、是否进入 tiling 参数，属语言落地决策，见适配层（[../adapters/ascendc/compute-implementation.md](../adapters/ascendc/compute-implementation.md)）。
