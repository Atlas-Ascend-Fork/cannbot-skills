# VF MicroAPI 操作模式与最佳实践

> **范围**：量化类算子的向量寄存器（VF）操作模式，涵盖具名 `__simd_vf__` 函数 + `asc_vf_call` + RegTensor + MicroAPI 三段式写法、LoadDist / StoreDist 选择、Cast 链与 CastTrait、ReduceSum、UpdateMask 机制、mask 陷阱与 VF 编码规则。
>
> **前置阅读**：[common-constraints.md](common-constraints.md) §一（VF 编码规则约束表）
>
> **适用文件**：所有量化 kernel 文件（[static-quant-kernel.md](static-quant-kernel.md)、[broadcast-quant-kernel.md](broadcast-quant-kernel.md)、[mx-quant-kernel.md](mx-quant-kernel.md)、[mx-quant-tail-axis-fp8.md](mx-quant-tail-axis-fp8.md)）的 VF 相关内容均引用本文档。
>
> **关联**：跨范式 VF 编程规则（Load/Store 选型、UpdateMask、硬约束公共版）见 [../../../common/vf-programming-rules.md](../../../common/vf-programming-rules.md)。

---

## 0. 写法口径（KERNEL-12 强制，必读）

**禁止 `__VEC_SCOPE__`；VF 任务必须以具名 VF 函数（`__simd_vf__` / `__simt_vf__`）+ `asc_vf_call` 实现。** 依据 `ascendc-code-review` KERNEL-12（严重级别：高；`__VEC_SCOPE__` 为现行官方文档已淘汰的旧写法，检视时 `grep "__VEC_SCOPE__"` 命中即报）。

参考实现 [example/fake_quant_with_min_max_args_package](example/fake_quant_with_min_max_args_package/README.md) 已按此改造：具名 `FakeQuantWithMinMaxArgsVf`（`op_kernel/arch35/fake_quant_with_min_max_args_regbase.h:51-114`）由 `Compute` 内一次 `asc_vf_call<...>` 启动（`:245`），bisheng dav-3510 语义编译通过。

> ops-nn 上游 quant kernel（`fake_quant_affine_cachemask`、`dynamic_mx_quant`、`ascend_quant`）仍使用 `__VEC_SCOPE__` 内联块，属旧写法。本目录描述这些 kernel 时只取其**指令链**；生成代码时必须把指令链原样移入具名 `__simd_vf__` 函数，不得照抄 `__VEC_SCOPE__`。

| 项 | 规定 |
|---|---|
| 函数形态 | `__simd_vf__ inline void XxxVf(__ubuf__ T* outAddr, __ubuf__ T* inAddr, uint32_t count, ...)`，返回 `void`；自由函数，不能是类成员函数（不能捕获 `this`） |
| 入参 | 仅内置数据类型及其指针，指针必须 `__ubuf__` / `__gm__` 修饰；不得传 `LocalTensor` / `GlobalTensor` / `TilingData*`；类成员标量在调用侧取成临时变量再传入 |
| 启动点 | `Compute` 先 `DeQue`/`AllocTensor`，用 `LocalTensor::GetPhyAddr()` 取 `__ubuf__` 地址，再 `asc_vf_call<XxxVf>(args...)`，最后 `FreeTensor`/`EnQue`。`__simd_vf__` 走**无 dim3** 的重载（CANN `utils/base/helpers.h`）；带 `dim3 threadNums` 的重载属于 `__simt_vf__` |
| 体内约束 | 只允许 `if constexpr`（运行时 `if/else`、`switch`、三目均为 KERNEL-13 禁止）；只能调用 `__simd_callee__` / `__callee__` 函数（编译器强制：调用普通函数报 "no matching function"）；循环变量 `uint16_t`、从 0 起；规则表见 §7 与 [common-constraints.md](common-constraints.md) VF-01~10 |
| 分段循环 | VL 分块循环（`repeatTimes = ceil(count / VL)`）放在 VF 体内，摊薄启动开销；一次 `asc_vf_call` 处理整块 UB 数据 |
| SIMT 例外 | `__simt_vf__` + `asc_vf_call<F>(dim3(THREAD_NUM), ...)` 仅用于 SIMT 线程模型，量化类逐元素/归约算子不适用 |

> example 的 `Compute` 形态（照抄模板）：`DeQue/AllocTensor → GetPhyAddr 转 __ubuf__ float* → 从 TilingData 读 5 个标量到局部变量 → asc_vf_call<Vf>(yAddr, xAddr, count, repeatTimes, 5 标量) → FreeTensor/EnQue`。

---

## 1. 三段式 Compute 骨架

任何量化 kernel 的 Compute 都遵循同一套骨架：**整条计算链收敛到一个具名 `__simd_vf__` 函数，由 `Compute` 一次 `asc_vf_call` 启动**（KERNEL-12）：

```cpp
// ① 具名 VF（KERNEL-12）：只接收 __ubuf__ 裸指针与内置标量；返回 void；非类成员
template <typename T>
__simd_vf__ inline void XxxVf(__ubuf__ U* outAddr, __ubuf__ T* inAddr,
                              uint32_t count, uint32_t vlSize, uint16_t repeatTimes,
                              float scale, float bias)
{
    using namespace AscendC::Reg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {          // VL 分块循环放在 VF 内，循环变量 uint16_t
        MaskReg mask = UpdateMask<float>(count);          // 按链中最宽类型（此处 float）更新，尾段自动裁剪

        RegTensor<T>     vregX;
        RegTensor<float> vregFloatX, vregFloatS, vregFloatY, vregTmp;
        RegTensor<U>     vregY;

        // 段 1: Load + Cast（UB → 寄存器）
        LoadAlign<T, LoadDist::DIST_NORM>(vregX, inAddr + i * vlSize);
        Cast<float, T, CAST_TRAIT_*_TO_FP32>(vregFloatX, vregX, mask);

        // 段 2: Compute（寄存器内 fp32 / 原 dtype）
        Muls<float>(vregTmp, vregFloatX, scale, mask);
        Adds<float>(vregFloatY, vregTmp, bias, mask);

        // 段 3: Cast + Store（寄存器 → UB）
        Cast<U, float, CAST_TRAIT_FP32_TO_*>(vregY, vregFloatY, mask);
        StoreAlign<U, StoreDist::DIST_NORM_B32>(outAddr + i * vlSize, vregY, mask);
    }
}

// ② Compute：只做搬运、取地址、启动 VF、入队
template <typename T>
__aicore__ inline void QuantKernel::Compute(int64_t dataCount)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
    __ubuf__ T* xAddr = reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr());
    __ubuf__ T* yAddr = reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr());

    // VL 按链中最宽类型折算：含 fp32 的链固定 64 元素/寄存器（256B）
    constexpr uint32_t vlSize = static_cast<uint32_t>(AscendC::VECTOR_REG_WIDTH / sizeof(float));
    const uint32_t count = static_cast<uint32_t>(dataCount);
    asc_vf_call<XxxVf<T>>(yAddr, xAddr, count, vlSize, static_cast<uint16_t>((count + vlSize - 1) / vlSize),
                          scale_, bias_);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(yLocal);
}
```

**关键约束**：

- 整条链在**一个 VF 体**内，VF 编译器在函数作用域内看到完整数据流并分配寄存器；跨函数只传裸指针与标量
- `count = dataCount` + `mask = UpdateMask<float>(count)` 是 VF 内尾段裁剪机制
- **VL 与掩码按链中最宽类型取**：含 fp32 计算的链固定 `VECTOR_REG_WIDTH / sizeof(float) = 64` 元素/寄存器，不随输入 dtype 变宽；掩码按输入/输出中 `sizeof` 较大者更新（[cast-api.md](cast-api.md) §7）。输入为 fp16/bf16 时的搬入模式（`DIST_UNPACK_B16` 或 `DIST_NORM` + 两寄存器）按 [cast-vf.md](cast-vf.md) §2 选择
- 行循环（如 baseN 行）建议在 `Compute` 内多次 `asc_vf_call`，或在 VF 入参里带 `rows/baseN` 由 VF 内层循环处理；两种都要保证每行元素数从 `TilingData` 解成标量后再传入

---

## 2. 数据加载模式（LoadDist）

### 2.1 两级加载模式

```
GM ──DataCopyPad──→ UB ──Reg::DataCopy<DIST_NORM>──→ 向量寄存器（逐元素）
                        ──Reg::DataCopy<DIST_BRC_B32>──→ 向量寄存器（标量广播）
```

### 2.2 LoadDist 完整选择表

| 场景 | dtype | LoadDist | 含义 |
|------|-------|----------|------|
| 逐元素加载 | 任意 | `DIST_NORM` | 连续元素加载 |
| 标量广播 | fp32 | `DIST_BRC_B32` | 1 元素 → 全 VL |
| 标量广播 | fp16/bf16 | `DIST_BRC_B16` | 1 元素 → 8 lane |
| 标量广播 | int8/uint8 | `DIST_BRC_B8` | 1 元素 → 8 lane |
| 向量解包 | fp16/bf16 | `DIST_UNPACK_B16` | 2B → 4B lane |
| 向量解包 | int8/uint8 | `DIST_UNPACK4_B8` | 1B → 4B lane（4 倍展开）|
| 向量（已是 32-bit） | int32/fp32 | `DIST_NORM` | 无需解包 |

**记忆口诀**：标量 → `DIST_BRC_*`（width-suffix）；向量按列 → `DIST_NORM`；窄 dtype 向量 → `DIST_UNPACK_*`。

### 2.3 StoreDist 选择表

| 场景 | StoreDist | 说明 |
|------|-----------|------|
| fp16/bf16 打包存储 | `DIST_PACK_B32` | 4B → 2B 打包 |
| int8/uint8 打包存储 | `DIST_PACK4_B32` | 4B → 1B 打包 |
| fp32/int32 直接存储 | `DIST_NORM_B32` | 无打包 |

> ⚠️ `DIST_PACK4_B32` **仅用于 8bit 类型**，禁止在 fp16/bf16 中使用。

---

## 3. Cast 链与 CastTrait

### 3.1 input → fp32 Cast 链

| 输入 dtype | Cast 链 | 备注 |
|---|---|---|
| fp32 | 无（直接 `DIST_NORM` 加载 `RegTensor<float>`） | 最快 |
| fp16 | 一跳：`Cast<float, half, HALF_TO_FP32>` | |
| bf16 | 一跳：`Cast<float, bf16, BF16_TO_FP32>` | |
| int8 | 两跳：`Cast<half, int8, INT8_TO_HALF>` → `Cast<float, half, HALF_TO_FP32>` | int8 没有直 cast 到 fp32 |
| uint8 | 两跳：`Cast<half, uint8, UINT8_TO_HALF>` → `HALF_TO_FP32` | |
| int32 | 一跳：`Cast<float, int32, INT32_TO_FP32>` | |

### 3.2 fp32 → output Cast 链

| 输出 dtype | Cast 链 | 备注 |
|---|---|---|
| int8/uint8 | 三跳：`fp32 → int16 → half → int8/uint8` | round 默认 RINT |
| int32 | 一跳：`Cast<int32, float, FP32_TO_INT32>` | |
| int4 | 多跳 + Pack：`fp32 → int16 → half → Pack(uint16) → int4x2` | 半字节需 Pack 合并 |
| hifloat8/fp8_e4m3fn/fp8_e5m2 | 一跳：`Cast<U, float, FP32_TO_*>` | 原生支持 |
| fake-quant mask (uint8/bool) | 三跳：`fp32 → int16 → half → uint8` | 一跳直 cast 会出 0/255 |

> **数值陷阱**：fp32 → int8 一跳直 cast 会溢出且不做 round；必须三跳走 int16/half 中转。

### 3.3 CastTrait 集中定义

不同 (src, dst) 对的 round/saturate/relu 行为通过 **CastTrait** 编译期常量传入 `Cast<dst, src, CAST_TRAIT>`：

```cpp
// int32→fp32
constexpr CastTrait CT_I32_TO_F32 = {
    RegLayout::UNKNOWN, SatMode::UNKNOWN,
    MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// bf16→fp32（unpack 加载后零开销）
constexpr CastTrait CT_BF16_TO_F32 = {
    RegLayout::ZERO, SatMode::UNKNOWN,
    MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// fp32→bf16
constexpr CastTrait CT_F32_TO_BF16 = {
    RegLayout::ZERO, SatMode::NO_SAT,
    MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// fp32→fp16
constexpr CastTrait CT_F32_TO_F16 = {
    RegLayout::ZERO, SatMode::NO_SAT,
    MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
```

**最优实践**：

1. **集中放在 base 类**，所有派生 kernel `using` 引用
2. **half ↔ fp32 用 `ZERO + UNKNOWN`**（无 round 语义，仅做位宽变换）
3. **凡涉及 round 的 cast 用 `CAST_RINT`**（round-half-to-even），避免 `CAST_FLOOR` 与 PyTorch 行为差异
4. **不要对 CastTrait 用宏防护**——`constexpr` 是变量不是宏，`#ifndef #define` 无效；改用单点 base 头定义

---

## 4. 向量归约模式（ReduceSum）

### 4.1 基本用法

```cpp
__simd_vf__ inline void ReduceVf(__ubuf__ float* ubAddr, /* 其余入参：xAddr / loopCount ... */) {
    Reg::RegTensor<float> vAcc, vReduceSum;
    Reg::MaskReg allMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    for (uint16_t i = 0; i < loopCount; i++) {
        Reg::Add(vAcc, vAcc, vInput, allMask);
    }

    Reg::ReduceSum(vReduceSum, vAcc, allMask);

    Reg::MaskReg vl1Mask = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(ubAddr, vReduceSum, vl1Mask);
}
```

### 4.2 多块归约模式

```cpp
__simd_vf__ inline void MultiBlockReduceVf(__ubuf__ float* ubAddr, __ubuf__ float* xAddr,
                                           uint16_t blockCount) {
    Reg::RegTensor<float> vAcc, vReduceSum, vInput;
    Reg::MaskReg allMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(vAcc, 0.0f);

    for (uint16_t i = 0; i < blockCount; i++) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vInput, ubAddr + i * VL);
        Reg::Add(vAcc, vAcc, vInput, allMask);
    }

    Reg::ReduceSum(vReduceSum, vAcc, allMask);
    Reg::MaskReg vl1Mask = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(ubAddr, vReduceSum, vl1Mask);
}
```

---

## 5. UpdateMask 自动递减机制

`UpdateMask` 在循环中会**自动递减** mask 覆盖的元素数量，无需手动维护 remaining 计数：

```cpp
__simd_vf__ inline void MaskLoopVf(/* __ubuf__ 指针 + loopCount / totalCount ... */) {
    Reg::MaskReg mask;
    uint32_t count = totalCount;

    for (uint16_t i = 0; i < loopCount; i++) {
        mask = Reg::UpdateMask<float>(count);  // 自动递减
        // 迭代0: mask覆盖min(count, VL)个元素
        // 迭代1: mask覆盖min(count-VL, VL)个元素
    }
}
```

**示例**（数据量=80, VL=64）：

```cpp
uint32_t count = 80;
for (uint16_t i = 0; i < 2; i++) {
    mask = Reg::UpdateMask<float>(count);
    // 迭代0: mask覆盖64个元素
    // 迭代1: mask覆盖16个元素
}
```

**注意事项**：

- **无需手动递减**：不需要 `count = (count > VL) ? count - VL : 0;`
- **内部状态**：`UpdateMask` 维护内部状态，每次调用自动减少 VL
- **跨调用保持**：状态在同一个具名 VF 函数（同一次 `asc_vf_call`）内保持

---

## 6. 跨迭代累加的 Mask 完整性陷阱

### 6.1 问题场景

数据量不是 VL（64）的整数倍时，最后一次迭代的 mask 不完整：

```
数据量=80, VL=64:
- 迭代0: mask覆盖64 lane，累加到vAcc[0:63]
- 迭代1: mask只覆盖16 lane，累加到vAcc[0:15]
```

### 6.2 关键发现：Select 对 mask 外 lane 写 0

```cpp
Reg::Select<float>(vDst, vSrc1, vSrc2, mask);
// mask内的lane: vDst = vSrc1
// mask外的lane: vDst = 0  ← 关键特性！
```

### 6.3 错误模式

```cpp
// ❌ 错误：用反向比较 + mask累加
Reg::CompareScalar<float, Reg::CMPMODE::GE>(cmpMask, vX, threshold, mask);
Reg::Select<float>(vBelow, vZero, vG, cmpMask);  // mask外被清零
Reg::Add(vAcc, vAcc, vBelow, mask);              // mask外被清零，丢失前序数据！
```

### 6.4 正确模式

```cpp
// ✅ 正确：用正向比较 + ALL mask累加
Reg::CompareScalar<float, Reg::CMPMODE::LT>(cmpMask, vX, threshold, mask);
Reg::Select<float>(vBelow, vG, vZero, cmpMask);  // mask内=vG, mask外=0
Reg::Add(vAcc, vAcc, vBelow, allMask);           // ALL mask，安全累加所有lane
```

**原理**：
1. 正向比较（LT/GT）确保语义正确
2. `Select(vSrc, vZero, mask)` 确保 mask 外 lane 为 0
3. Add 用 ALL mask，安全累加所有 lane（因为 mask 外已经是 0）

### 6.5 完整示例

```cpp
__simd_vf__ inline void MaskSafeAccVf(__ubuf__ float* ubAddr, __ubuf__ float* xAddr,
                                      __ubuf__ float* gAddr, uint32_t totalCount, uint16_t loopCount) {
    Reg::RegTensor<float> vAccMin, vBelow, vX, vG;
    Reg::MaskReg mask, cmpMask;
    Reg::MaskReg allMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::Duplicate(vAccMin, 0.0f);

    uint32_t count = totalCount;
    for (uint16_t i = 0; i < loopCount; i++) {
        mask = Reg::UpdateMask<float>(count);

        Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vX, xAddr + i * VL);
        Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vG, gAddr + i * VL);

        Reg::CompareScalar<float, Reg::CMPMODE::LT>(cmpMask, vX, threshold, mask);
        Reg::Select<float>(vBelow, vG, vZero, cmpMask);
        Reg::Add(vAccMin, vAccMin, vBelow, allMask);
    }

    Reg::RegTensor<float> vSumMin;
    Reg::ReduceSum<float>(vSumMin, vAccMin, allMask);
    Reg::MaskReg vl1Mask = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(ubAddr, vSumMin, vl1Mask);
}
```

---

## 7. VF 内编码规则

### 7.1 禁止项

| 规则 | 说明 |
|------|------|
| **禁止 if 判断** | VF 函数内不允许 `if/else` 分支（运行时条件只能在 `Compute` 内分发） |
| **禁止标量下标读取 UB** | 不允许 `ubAddr[i]` 方式逐元素读取 |
| **禁止 GetValue/SetValue** | 减少 GM 标量读写，改用 DataCopyPad 批量搬运 |

### 7.2 运行时条件处理

```cpp
// ❌ 错误：VF 函数内判断运行时变量
__simd_vf__ inline void WrongVf(__ubuf__ float* out, /* ... */) {
    if (runtimeFlag) {  // 禁止！
    }
}

// ✅ 正确：在 Compute 内按运行时条件分发（VF 外观测，再各调一个 VF）
if (runtimeFlag) {
    ComputePathA();
} else {
    ComputePathB();
}
```

### 7.3 编译期条件

```cpp
// ✅ 正确：VF 函数内用 if constexpr
__simd_vf__ inline void ConstExprVf(__ubuf__ float* out, /* ... */) {
    if constexpr (TemplateParam > 8) {
        // 编译期分支
    }
}
```

---

## 8. 标量 API → VF MicroAPI 迁移对照

| 标量 API | MicroAPI VF |
|---|---|
| `Muls(dst, src, 1/scale, count)` | `Mul(vregTmp, vregX, vregFloatS, mask)` |
| `Adds(dst, src, zp, count)` | `Add<float, ZEROING>(vregY, vregTmp, vregFloatO, mask)` |
| `Mul(dst, x, scaleBuf, count)` | `Mul(vregTmp, vregX, vregFloatS, mask)`（vregFloatS 是 `DIST_NORM` 加载的向量寄存器）|
| `Cast(int32, fp, RoundMode::CAST_RINT, count)` | `Cast<int16, float, CAST_TRAIT_FP32_TO_INT16>(...)` + 后续两跳 |
| `Compare(maskBuf, q, qmin, GE, count)` | `MaskReg + Cmp<float, GE>(mask, vregX, vregBound)` |
| `Select(dst, mask, trueVal, falseVal, ...)` | `Select<float>(vregY, vregTrue, vregFalse, mask)` |
| `PipeBarrier<PIPE_ALL>()` | VF 函数内不需要（VF 自动调度）；`asc_vf_call` 返回后与 CopyOut 之间用 Queue 自动同步 |

> Round 模式必须按语义选，不可默认。PyTorch fake-quant 是 round-half-to-even = `CAST_RINT`。

---

## 9. 标量 host 端预算（仅 scale 为 host 已知标量时成立）

| scale 来源 | 写法 | 依据 |
|---|---|---|
| 属性 / host 计算值（AscendQuant 的 `scale`/`offset`；属性驱动 fake-quant 的 Nudge 常量） | 写入 TilingData，kernel 读成局部标量后 `Muls`/`Adds`；AscendQuant 语义本身即 `x × scale + offset`，无需取倒数 | ops-nn `ascend_quant_regbase.h`（`ATTR_SCALE = tilingData_->scale` → `Muls`） |
| 输入张量（`[1]` 的 scale/zp 张量，如 FakeQuantAffineCachemask） | kernel 从 GM 搬入 UB，VF 内 `Div<float>`（PT/PC/PH 同） | ops-nn `fake_quant_affine_cachemask_{pt,pc,ph}.h` 均为 `Reg::Div<float>` |

> `MicroAPI::Reciprocal` 不存在；host 侧读不到设备张量的值，所以"host 预算 `1/scale`"只对属性/host 计算的 scale 成立。

---

## 10. 调试技巧

### 10.1 打印 partial sum

```cpp
__aicore__ inline void DebugPrintPartialSum() {
    float sum = minLocal_.GetValue(0);
    AscendC::printf("[Core %d] partial sum: %f\n", blockIdx_, sum);
}
```

### 10.2 对比 golden 值

1. 在 kernel 中打印每个 core 的 partial sum
2. 在 golden 中按相同分块计算 partial sum
3. 逐 core 对比，定位计算错误的 core
4. 检查该 core 的输入数据和计算逻辑
