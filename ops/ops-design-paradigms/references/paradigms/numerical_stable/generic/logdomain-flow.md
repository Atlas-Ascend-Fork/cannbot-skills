# logdomain 场景数据流（T1+T3）

> formula 含 exp/log/softmax/logsumexp 时的场景数据流、pass 选型、稳定化 buffer 配置要求与 backward 稳定化。技术原理见 [stabilization-techniques.md](stabilization-techniques.md)；范式入口见 [../patterns.md](../patterns.md)。

---

## 1 场景判据与 pass 选型

- **场景判据**：formula 含 `log(Σexp(·))`、`exp(·)/Σexp(·)` 形态（Softmax / LogSoftmax 及其 backward）→ T1 max-shift 必选；归约求和叠加 fp16/bf16 输入 → T3 fp32 累加器必选。
- **pass 选型**：归约轴长度 ≤ 片上缓存单遍容量 → `two_pass`；归约轴长度超出 → `online`（单遍流式，维护 running-max/running-sum）。
- **dBuf 判定**：末尾表达式消费 `d = x - m` 时需要缓存 d（LogSoftmax 消费 d → 需要；Softmax 消费 e=exp(d) → 不需要）。

## 2 Two-Pass 数据流

```
Pass 1: m = ReduceMax(x)              // fp32 或输入精度
Pass 2: d = x - m                     // fp32，可选缓存 d
        e = Exp(d)                    // 输入精度
        s = ReduceSum_fp32(e)         // T3: fp32 累加器
        y = 末尾表达式(d, e, s)
```

- Softmax：`y = e / s`；e 同时用于归约求 s 和末尾归一化，整 tile 驻留方案需要保留 e，或明确选择复用/重算方案。
- LogSoftmax：`y = d - log(s)`；末尾用 d，整 tile 驻留方案保留 d。e 仅用于求 s，但 Exp→ReduceSum 是否需要独立 UB 临时量仍由所选实现决定。

**关键点**:
- Softmax 分母 ≥ 1，**不加 eps**
- s 必须 fp32 累加器（T3）
- two_pass 与 online 的选择看归约轴长度 vs 片上缓存容量

## 3 Online 单遍数据流（长轴优化）

```
running_max = -Inf; running_sum = 0
for chunk:
    chunk_max = ReduceMax(chunk)
    running_sum *= Exp(running_max - chunk_max)  // 修正旧 sum
    running_max = Max(running_max, chunk_max)
    running_sum += ReduceSum(Exp(chunk - running_max))
```

适用于归约轴超长、无法整轴驻留片上缓存的场景；代价是每个 chunk 需对旧 sum 做一次指数修正。

## 4 Buffer 配置要求

| Buffer | 精度 | 用途 | 必需性 |
|--------|------|------|--------|
| mBuf | fp32 | 存 max | 需要归约状态；是否独立 UB 物化及结果数按主范式布局 |
| sBuf | fp32 | 存 sum(exp(x-m)) | 需要归约状态；是否独立 UB 物化及结果数按主范式布局 |
| dBuf | fp32 | 存 d=x-m | `needs_dbuf`：所选实现需要额外独立 UB 槽保留 d；复用或重算方案另行说明 |
| expBuf | 实际 exp 存储精度 | 存 exp(d) | `needs_expbuf`：所选实现独立物化 e 时计入；不能仅按末尾消费次数判定 |

buffer 命名、物化与复用由主范式统一规划。`m_elems` / `s_elems` 按归约结果或部分状态的实际布局计数，`d_elems` / `exp_elems` 按实际保留的数据计数；字节开销与对齐见 [ub-budget.md](ub-budget.md)。

## 5 Backward 稳定化数据流（训练算子）

**LogSoftmax Backward**:
```
输入: grad_y（梯度输入）, y（forward 输出）

// [T3] Pass 1: fp32 累加 sum(grad_y)
sum_grad_y = ReduceSum_fp32(grad_y)
// Pass 2: 计算梯度
grad_x = grad_y - exp(y) * sum_grad_y
```

**Softmax Backward**:
```
输入: grad_y（梯度输入）, y（forward 输出）

// [T3] Pass 1: fp32 累加 sum(grad_y * y)
sum_grad_y_mul_y = ReduceSum_fp32(grad_y * y)
// Pass 2: 计算梯度
grad_x = y * (grad_y - sum_grad_y_mul_y)
```

**Backward buffer 配置**:

| Buffer | 精度 | 用途 | 说明 |
|--------|------|------|------|
| yBuf | 输入精度 | 存 forward 输出 | 必须保留，backward 复用 |
| sum_buf | fp32 | 存归约结果 | T3: fp32 累加器 |
| grad_xBuf | 输入精度 | 输出梯度 | 与输入精度一致 |

**关键点**:
- **必须复用 forward 输出 y**，避免重复计算 exp
- **归约必须 fp32 累加器**（T3），sum(grad_y) 或 sum(grad_y·y) 均是
- LogSoftmax backward 需要计算 `exp(y)`，Softmax backward 直接用 `y`
