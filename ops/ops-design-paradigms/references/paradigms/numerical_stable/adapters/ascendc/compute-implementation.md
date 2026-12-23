# 稳定化 Compute 的 AscendC 实现

> 依据 generic 数据流落地 AscendC Compute 代码。算法依据：logdomain 见 [../../generic/logdomain-flow.md](../../generic/logdomain-flow.md)，normdenom 见 [../../generic/normdenom-flow.md](../../generic/normdenom-flow.md)，技术原理见 [../../generic/stabilization-techniques.md](../../generic/stabilization-techniques.md)，预算模型见 [../../generic/ub-budget.md](../../generic/ub-budget.md)。本文不重复定义算法。

---

## 1 编译期常量 vs TilingData 决策

| 参数 | 位置 | 原因 |
|------|------|------|
| needs_welford | `if constexpr` | formula 静态决定 |
| needs_dbuf / needs_expbuf | 模板或所选实现的静态分支 | 由实际独立 UB 物化、复用与重算计划决定，Compute 与预算同步 |
| logsumexp_pass | `if constexpr` | UB/轴长静态决定 |
| range_guard | `if constexpr` | formula 静态决定 |
| eps | TilingData 或 `constexpr` | attribute→TilingData；固定值→编译期 |
| accumulator_dtype | 模板参数 | dtype 静态决定 |
| **禁止** | **TilingKey** | 稳定化不膨胀 key（TilingKey 约束见仓内范式开发规则 §5.5.4） |

## 2 logdomain Compute 代码（Softmax / LogSoftmax）

以下是整 tile 驻留方案的**语义伪代码**，不表示同名 AscendC API 的可编译签名。两条分支均独立物化 expBuf，故 `NeedsExpBuf=true`；LogSoftmax 分支另保留 dBuf。若选择 `NeedsExpBuf=false`，须改写成复用已有槽或重算/融合的实现，不能只删掉 §6 的预算。公式分支用 `IsLogSoftmax` 区分，不用缓冲区预算标志选择数学语义。

```cpp
// [T1] Pass 1: max-shift
LocalTensor<fp32> mBuf = ReduceMax<fp32>(xBuf);

// [T1+T3] Pass 2: LogSumExp
if constexpr (IsLogSoftmax) {
    LocalTensor<fp32> dBuf = Sub<fp32>(xBuf, mBuf);
    LocalTensor<T> expBuf = Exp(dBuf);
    LocalTensor<fp32> sBuf = ReduceSum<fp32>(expBuf);  // [T3] fp32 累加

    // LogSoftmax: y = d - log(s)
    yBuf = Sub(dBuf, Log(sBuf));
} else {
    LocalTensor<T> tmpBuf = Sub(xBuf, mBuf);
    LocalTensor<T> expBuf = Exp(tmpBuf);
    LocalTensor<fp32> sBuf = ReduceSum<fp32>(expBuf);  // [T3] fp32 累加

    // Softmax: y = exp(d) / s
    yBuf = Div(expBuf, sBuf);
}
```

**关键点**:
- Softmax 分母 ≥ 1，**不加 eps**
- s 必须 fp32 累加器（T3）
- two_pass / online 选择依据 generic 的 pass 选型（归约轴长度 vs UB 容量）

## 3 normdenom Compute 代码（RMSNorm / LayerNorm）

```cpp
// ---- 场景 A: 仅均方（RMSNorm）----
if constexpr (!NeedsWelford) {
    LocalTensor<fp32> sum_x2 = ReduceSum<fp32>(Mul(xBuf, xBuf));  // [T3]
    fp32 rms = Sqrt(sum_x2 / N + eps);  // [T2] eps 保护
    yBuf = Mul(xBuf, Rsqrt(sum_x2 / N + eps));
}

// ---- 场景 B: 两遍（LayerNorm）----
else if constexpr (UseTwoPass) {
    // Pass 1
    LocalTensor<fp32> meanBuf = ReduceSum<fp32>(xBuf) / N;  // [T3]

    // Pass 2
    LocalTensor<fp32> centered = Sub<fp32>(xBuf, meanBuf);
    LocalTensor<fp32> varBuf = ReduceSum<fp32>(Mul(centered, centered)) / N;

    // [T2] eps 保护
    fp32 rstd = Rsqrt(varBuf + eps);
    yBuf = Mul(Mul(centered, rstd), gammaBuf);  // 简化，实际含 beta
}

// ---- 场景 C: Welford 单遍 ----
else {
    fp32 mean = 0.0f, m2 = 0.0f;  // 一组标量状态；不自动对应两份 tile UB
    for (int i = 0; i < N; i++) {
        fp32 delta = xBuf[i] - mean;
        mean += delta / (i + 1);
        m2 += delta * (xBuf[i] - mean);
    }
    fp32 var = m2 / N;
    fp32 rstd = Rsqrt(var + eps);  // [T2]
    yBuf = Mul(Mul(Sub(xBuf, mean), rstd), gammaBuf);
}
```

**关键点**:
- eps 来自 TilingData 或编译期常量，禁止硬编码
- RMSNorm 不需要 Welford（常见误区）
- 所有累加器必须 fp32（T3）

## 4 值域保护实现代码（T5/T6）

```cpp
// [T5 log_eps]
yBuf = Log(Max(xBuf, eps));  // eps: fp32=1e-12, fp16=1e-7

// [T5 exp_clamp]
yBuf = Exp(Clamp(xBuf, lo, hi));  // fp32:(-88,88), fp16:(-10,10)

// [T5 sqrt_eps]
yBuf = Sqrt(Max(xBuf, 0.0f));

// [T5 zero_mask] 特定位置
yBuf = Select(xBuf == 0.0f, 0.0f, Log(xBuf));
```

```cpp
// [T6 Sigmoid] 两个分支都复用 exp_neg_abs，确保全值域 exp 参数 ≤ 0
LocalTensor<T> exp_neg_abs = Exp(Neg(Abs(xBuf)));
yBuf = Select(
    xBuf >= 0,
    Reciprocal(Add(1.0f, exp_neg_abs)),
    Mul(exp_neg_abs, Reciprocal(Add(1.0f, exp_neg_abs)))
);
```

```cpp
// [T6 SoftMarginLoss] log(1+exp(-t*x)) → max(0,-t*x) + log(1+exp(-|t*x|))
LocalTensor<T> neg_tx = Neg(Mul(tBuf, xBuf));
yBuf = Add(Max(0, neg_tx), Log1p(Exp(Neg(Abs(neg_tx)))));
```

## 5 Backward Compute 代码

```cpp
// LogSoftmax Backward
// Input: grad_y (梯度输入), y (forward 输出); Output: grad_x

// [T3] Pass 1: fp32 累加 sum(grad_y)
LocalTensor<fp32> sum_grad_y = ReduceSum<fp32>(grad_yBuf);

// Pass 2: 计算梯度
LocalTensor<T> exp_y = Exp(yBuf);  // 复用 forward 的 y
grad_xBuf = Sub(grad_yBuf, Mul(exp_y, sum_grad_y));  // grad_y - exp(y)*sum
```

```cpp
// Softmax Backward
// Input: grad_y (梯度输入), y (forward 输出); Output: grad_x

// [T3] Pass 1: fp32 累加 sum(grad_y * y)
LocalTensor<fp32> sum_grad_y_mul_y = ReduceSum<fp32>(Mul(grad_yBuf, yBuf));

// Pass 2: 计算梯度
grad_xBuf = Mul(yBuf, Sub(grad_yBuf, sum_grad_y_mul_y));  // y*(grad_y - sum)
```

**关键点**:
- **必须复用 forward 输出 y**，避免重复计算 exp
- **归约必须 fp32 累加器**（T3）
- LogSoftmax backward 需要计算 `exp(y)`，Softmax backward 直接用 `y`

## 6 UB 预算代码

下例对齐 [generic 预算模型](../../generic/ub-budget.md)：所有 `*_elems` 来自主范式的实际物化布局，只包含新增独立 UB 槽；复用已有槽或驻留寄存器时相应数量为 0。`ub_alignment` 取平台分配要求，`main_plan_bytes` 已含主范式自身的物理对齐与工作区。expBuf 按 §2 的 `T` 类型计费，改变其存储 dtype 时须同步修改字节宽度。

```cpp
// 仅演示新增独立槽；共享槽的方案由主范式按存活区间统一复算。
const auto ub_bytes = [ub_alignment](size_t elems, size_t elem_bytes) {
    const size_t bytes = elems * elem_bytes;
    return bytes == 0 ? size_t{0}
                      : ((bytes + ub_alignment - 1) / ub_alignment) * ub_alignment;
};
size_t ub_main = main_plan_bytes;
size_t ub_stable = 0;
if (logdomain) {
    ub_stable += ub_bytes(m_elems, sizeof(fp32));
    ub_stable += ub_bytes(s_elems, sizeof(fp32));
    if (needs_dbuf) ub_stable += ub_bytes(d_elems, sizeof(fp32));
    if (needs_expbuf) ub_stable += ub_bytes(exp_elems, sizeof(T));
}
if (normdenom) {
    ub_stable += ub_bytes(mean_elems, sizeof(fp32));
    if (needs_welford && !use_two_pass) {
        ub_stable += ub_bytes(m2_elems, sizeof(fp32));
    }
    if (use_two_pass) ub_stable += ub_bytes(var_elems, sizeof(fp32));
}
if (needs_compensation) {
    ub_stable += ub_bytes(compensation_elems, sizeof(fp32));
}
size_t ub_total = ub_main + ub_stable;
```

- `m_elems` / `s_elems` 是归约结果或部分结果的物化数量，逐行归约通常对应行数，不是输入元素数。
- §3 场景 C 的一组标量 mean/M2 若驻留寄存器，`mean_elems=m2_elems=0`；若分别物化到 UB，逻辑数量各为 1，再分别对齐。向量化实现按独立状态数与布局取值。
- 两遍法按实际保留的 mean/var 计数；centered、归约工作区、计数状态等实际 UB 分配仍须在完整清单中覆盖，并避免与 `ub_main` 重复计费。
- `needs_expbuf=false` 仅表示没有新增独立 exp 槽；临时物化若复用主范式已计费的槽，原槽预算仍有效。§2 所示独立 expBuf 分配必须取 true。
