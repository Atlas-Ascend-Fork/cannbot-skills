# 多核原子归约模式

> **关联**：SyncAll 核间同步机制与 host 端 SetScheduleMode 配合见 [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) §1；本文聚焦多核原子归约模式本身。

## 1. 原子操作API速查

### 1.1 支持的原子操作

| API | 用途 |
|-----|------|
| `SetAtomicAdd<T>()` | 原子加法 |
| `SetAtomicMax<T>()` | 原子最大值 |
| `SetAtomicMin<T>()` | 原子最小值 |
| `SetAtomicNone()` | 关闭原子操作 |

### 1.2 支持的数据类型

| 架构 | 支持类型 |
|------|---------|
| Arch35 | `float`, `half`, `int16_t`, `int32_t`, `int8_t`, `bfloat16_t` |

## 2. 多核Reduce完整流程

### 2.1 流程概览

```
┌─────────────────────────────────────────────────────────────┐
│ 阶段1：核0清零输出GM                                         │
│   if (blockIdx == 0) {                                       │
│       InitGlobalMemory(outputGm, size, 0.0f);               │
│   }                                                          │
│   SyncAll();  // 确保所有核同步                              │
├─────────────────────────────────────────────────────────────┤
│ 阶段2：每个核独立计算并原子写入                              │
│   1. 计算partial sum（向量累加 + ReduceSum）                 │
│   2. partial sum写入UB                                       │
│   3. SetAtomicAdd<T>()                                       │
│   4. DataCopyPad(outputGm, ubLocal, params)  ← 原子加        │
│   5. SetAtomicNone()                                         │
├─────────────────────────────────────────────────────────────┤
│ 结果：outputGm = 所有核的partial sum之和                     │
│ 无需workspace、无需GlobalReduce函数                          │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 完整代码模板

```cpp
__aicore__ inline void Init(...) {
    blockIdx_ = GetBlockIdx();

    // 核0清零输出GM
    if (blockIdx_ == 0) {
        InitGlobalMemory<float>(outputGm_, 1, 0.0f);  // size必须精确
    }

    // ... 其他初始化 ...

    SyncAll();  // 确保清零完成
}

__aicore__ inline void Process() {
    // 计算partial sum
    ComputePartialSum();

    // 原子写入
    AtomicWriteReduce();
}

__aicore__ inline void AtomicWriteReduce() {
    LocalTensor<float> ubLocal = outputQueue_.DeQue<float>();

    DataCopyExtParams params = {1, sizeof(float), 0, 0, 0};

    SetAtomicAdd<float>();
    DataCopyPad(outputGm_[0], ubLocal, params);
    SetAtomicNone();

    outputQueue_.FreeTensor(ubLocal);
}
```

## 3. 输出Queue管理

### 3.1 推荐模式：用Queue替代PipeBarrier

```cpp
// 类成员
// depth=1：官方推荐值，编译器对 depth=1 有专项优化，性能通常更优（连续入队次数=1，非 buffer 数）
TQue<QuePosition::VECOUT, 1> outputQueue_;

// Init中
// num=2 在 InitBuffer 控制 Double Buffer，与 depth 无关；depth=1 时仍可开 DB
pipe_.InitBuffer(outputQueue_, 2, 32);  // num=2 开 Double Buffer，每个32字节

// Compute 中（Vector 单元写入）：先由 asc_vf_call 启动 VF，再在 VF 函数体内写
__simd_vf__ inline void ResultVf(__ubuf__ float* ubAddr, /* ... */) {
    // ... 向量计算 ...
    Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(ubAddr, vResult, vl1Mask);
}
outputQueue_.EnQue(ubLocal);  // 入队

// AtomicWriteReduce中（MTE单元读取）
LocalTensor<float> ubLocal = outputQueue_.DeQue<float>();  // 出队（自动等待Vector完成）
DataCopyPad(outputGm_[0], ubLocal, params);
outputQueue_.FreeTensor(ubLocal);
```

**优势**：Queue的EnQue/DeQue机制天然保证Vector写完后MTE才能读，无需`PipeBarrier<PIPE_ALL>()`。

### 3.2 对比：不推荐用PipeBarrier

```cpp
// ❌ 不推荐：手动PipeBarrier
__aicore__ inline void AtomicWriteReduce() {
    AscendC::PipeBarrier<PIPE_ALL>();  // 手动同步
    DataCopyPad(outputGm_[0], ubLocal_, params);
}
```

**问题**：需要手动管理同步，容易出错。

## 4. 关键注意事项

### 4.1 InitGlobalMemory的size参数

```cpp
// ✅ 正确：size精确等于实际元素数
InitGlobalMemory<float>(outputGm_, 1, 0.0f);  // 输出1个float

// ❌ 错误：size过大
InitGlobalMemory<float>(outputGm_, 8, 0.0f);  // 清零8个float，可能越界！
```

**原因**：`InitGlobalMemory`会清零`size * sizeof(T)`字节，size过大会破坏相邻GM数据。

### 4.2 SyncAll的时机

```cpp
__aicore__ inline void Init(...) {
    if (blockIdx_ == 0) {
        InitGlobalMemory<float>(outputGm_, 1, 0.0f);
    }

    // ... 其他初始化（InitBuffer等）...

    SyncAll();  // 必须在Init末尾，确保核0清零完成
}
```

**原因**：`SyncAll()`确保所有核执行到同一点，核0的清零操作对其他核可见。

**host 侧配合**：调用 `SyncAll()` 的算子，Tiling 必须同时设置 `context->SetScheduleMode(1)`（所有核同时启动），见 [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) §1 与本文 §5.2。

### 4.3 非确定性

AtomicAdd的累加顺序由硬件调度决定，**不保证确定性**。

- 对于FP32：通常精度足够，非确定性影响可忽略
- 对于FP16/BF16：累加顺序不同可能导致精度差异
- 如需确定性：回退到workspace + 固定顺序累加方案

## 5. 架构限制与解决方案

### 5.1 floorf在Device侧不可用

```cpp
// ❌ 错误：Device侧无floorf
float result = floorf(value);

// ✅ 正确：手动实现floor
int intPart = (int)value;
if (value < 0.0f && value != (float)intPart) {
    intPart -= 1;
}
float result = (float)intPart;
```

### 5.2 SyncAll 的语义边界与成本

依据 [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md) §1：

- `SyncAll()` 是多核全局屏障，**自带 fence 语义**：屏障前各核的写在屏障后对所有核可见。因此 §2.1 / §4.2 的"`blockIdx_ == 0` 清零 → `SyncAll()` → 各核原子写"是正确模式，其他核在 `SyncAll()` 之后读到的核 0 结果是保证的。
- 约束 1：**所有被启动的核都必须执行到** `SyncAll()`，否则挂死；不能只在部分核的分支里调用。
- 约束 2：host 侧 Tiling 必须同时 `context->SetScheduleMode(1)`（batch mode，等 `usedCoreNum` 个核同时启动）；本模式的 tiling 必须写这一行。
- 约束 3：它是全核屏障，开销随核数增长；主循环内逐迭代跨核交换数据不应依赖 `SyncAll()`，应改为 workspace + 固定顺序归约或原子操作。

```cpp
// ✅ 正确：一次性屏障（Init 末尾，所有核都执行到）
if (blockIdx_ == 0) { InitGlobalMemory<float>(outputGm_, 1, 0.0f); }
SyncAll();                       // 核 0 的清零对全部核可见
// ...
AtomicWriteReduce();             // 各核独立原子写，不再需要核间顺序

// ❌ 错误：只在部分核的分支里调用
if (blockIdx_ < halfCores) { SyncAll(); }   // 挂死：不是所有核都到达屏障

// ⚠️ 不推荐：主循环内每迭代一次全核屏障（功能正确，代价高）
for (...) { Compute(); SyncAll(); }
```

## 6. 与workspace方案的对比

| 特性 | AtomicAdd方案 | Workspace方案 |
|------|--------------|---------------|
| Workspace需求 | 0字节 | `2 * numCore * sizeof(T)` |
| 核间同步 | 不需要（SyncAll仅用于清零） | 需要SyncAll + GlobalReduce |
| 代码复杂度 | 低 | 高 |
| 确定性 | 不保证 | 保证（固定顺序累加） |
| 适用场景 | 精度要求不苛刻 | 精度要求严格 |

## 7. 调试技巧

### 7.1 验证清零是否生效

```cpp
__aicore__ inline void Init(...) {
    if (blockIdx_ == 0) {
        InitGlobalMemory<float>(outputGm_, 1, 0.0f);

        // 调试验证
        float val = outputGm_.GetValue(0);
        AscendC::printf("[Core 0] After clear: outputGm=%f\n", val);
    }
    SyncAll();
}
```

### 7.2 验证原子写入

```cpp
__aicore__ inline void AtomicWriteReduce() {
    LocalTensor<float> ubLocal = outputQueue_.DeQue<float>();

    float localSum = ubLocal.GetValue(0);
    AscendC::printf("[Core %d] Before atomic: local=%f\n", blockIdx_, localSum);

    SetAtomicAdd<float>();
    DataCopyPad(outputGm_[0], ubLocal, params);
    SetAtomicNone();

    outputQueue_.FreeTensor(ubLocal);
}
```

### 7.3 累加所有partial sum

在Host侧（golden或测试代码）累加所有核的partial sum，与最终输出对比：

```python
# Python示例
kernel_partial_sums = [...]  # 从kernel打印收集
total = sum(kernel_partial_sums)
golden_value = ...  # 从golden计算
print(f"Kernel sum: {total}, Golden: {golden_value}, Diff: {abs(total - golden_value)}")
```
