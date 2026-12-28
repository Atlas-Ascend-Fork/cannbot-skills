---
doc_type: technique_design
bottleneck: startup-and-balance
technique: eliminate_giant_class_escape
applicable_archs: [dav3003, dav3113]
verified_archs: [dav3113]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# 消除巨型类/引用上下文逃逸（纯标量 Ctx + 平坦自由函数 + 瘦分派按值传参）

> 适用边界：仅对 `applicable_archs` 有效；实测收益仅覆盖 `verified_archs`（`dav3113`），其余代际须重验。

## 1. 目标症状与量化收益

- **针对瓶颈**：`startup-and-balance`——内核向量/MTE 管线早已达标，却被启动段标量税拖死。根因是 ccec（LLVM）的 SROA 寄存器提升被逃逸的 `this` 指针或 `const Ctx&` 引用阻断：巨型类成员与热点函数内大栈数组全部溢出到慢速 DDR 栈，启动段无向量事件掩盖、纯串行烧 cycles。诊断判据：**`vec_busy` 已低于基线而 `total_cycles` 超线，且首事件（首条 MTE2/向量指令）前烧 >2k cyc** ⇒ 病在上下文逃逸/启动税，继续抠向量路径无效。
- **量化对照**（均为 camodel `sim_verified`，Kirin9030 / DAV_3113）：

| 目标 SoC / Arch | 算子与用例（Shape / Dtype / Layout） | 优化前 (cycles) | 优化后 (cycles) | 相对收益 | 关键流水指标变化 | 验证级别 |
|----------------|------------------------------------|---------------:|---------------:|------:|-----------------|---------|
| `Kirin9030 / DAV_3113` | `MatmulV2` fp16 `1×1×1 NN`（nTail，分支 A+C） | 13,440（巨类 this 逃逸版） | 5,562（平坦函数；再叠加单 Tile 极速分派 **2,282**，对多模式模板版合计 **7.55×**） | **2.4×** | 消除 2,017 条连续 `SHL/OR/ST` 栈拷贝（6,798 cyc）；SCALAR 事件 3,257→172 | `sim_verified` |
| `Kirin9030 / DAV_3113` | `MatmulV2` fp16 `16×16×16 NN`（分支 A+C） | 12,181 | 4,615（含极速分派 **2,141**，合计 **7.29×**） | **2.6×** | 同上；`.text` 全程 999,317 B→191,090 B（−80.9%） | `sim_verified` |
| `Kirin9030 / DAV_3113` | `ResizeBilinear` uint8 512×384→256×192 CACHE（分支 A+B） | 305,389 | 170,000 | **1.8×** | 启动空等 21.8k cyc 消除；对原版基线合计 3.1× | `sim_verified` |
| `Kirin9030 / DAV_3113` | `ResizeBilinear` uint8 下采样 DUP（分支 A+B） | 111,973 | 74,800 | **1.5×** | 标量税清零后带宽主导；对原版合计 3.2× | `sim_verified` |
| `Kirin9030 / DAV_3113` | `ResizeBilinear` uint8 小 shape DUP（分支 C） | 6,933 | 6,069 | **−12.5%** | 冷启动回落 ~900 cyc，门禁新过线（8→9） | `sim_verified` |

## 2. 原理与实施要点

- **硬件机理**：SROA（Scalar Replacement of Aggregates）要求聚合体不逃逸；一旦 `this`/引用被 `noinline` 函数捕获，全部成员只能落栈，而端侧内核栈在 DDR，标量访存比寄存器慢 2–3 个数量级。启动段（首条 MTE2/向量指令前）无其他管线事件掩盖，栈往返按 cycles 全额计入。短/中核上该税占比可达 30%~60%。
- **分支选型条件**（按顺序判定）：
  - **条件 A（类封装内核存在 this 逃逸）**：类含数组成员 / `LocalTensor` 句柄 + `noinline` 成员函数 → 拆 **<128B 纯标量上下文结构**（仅标量与 `GM_ADDR`，严禁任何数组/Tensor 成员）+ 平坦自由函数；Tensor 与数组在执行函数内就地局部构造。
  - **条件 B（热点函数内大栈数组溢出）**：`CopyIn` 等热点函数内数 KB 级临时栈数组 + 逐 1 递减搜索式 `Plan()` → **流式零栈数组**（3~4 个标量寄存器推进整数 DDA，边去重边发射 `DataCopyPad`）+ **O(1) 闭式计划**（一步算出 tile 尺寸，至多 1~2 次预算微调）。
  - **条件 C（多路径巨入口拖冷启动 / 引用再逃逸）**：全部执行路径内联进单个 `__global__`（`.text` 膨胀、小 case 也要走过无关代码布局），或子核接收 `const Ctx&` 重新逃逸 → **顶层 ~20 行瘦分派** + 独立 `noinline` 顶层子核，标量**按值传寄存器**（子核内部重建 Ctx）。
  - **禁选**：给高频热路径函数加 `noinline`（调用开销 + 破坏 SROA）；向 `noinline` 子函数传 `const Ctx&`、`LocalTensor` 引用或指针（拆类收益被一笔勾销）。
- **关键参数与约束**：上下文结构控制在 **<128B**（保证寄存器容纳）；`__attribute__((noinline, cold))` 必须位于 `__aicore__` 之后（否则 ccec 误判 host 函数编译失败）；多路径 run 表可用单字 `uint64_t` 位域压缩（消费函数局部声明、无零初始化）。

## 3. 核心代码对照（Before / After）

共性反模式：巨型类 + `noinline` 成员函数（或 `const Ctx&` 传参）使上下文逃逸上栈，SROA 失效、成员与栈数组溢出 DDR 栈（完整实现见 §5 各支撑 Case）：

```cpp
// Before（共性反模式）:
class KernelFoo {
    uint16_t runS0_[256], runS1_[256], runRow0_[256];   // 数组成员 → 禁 SROA
    AscendC::LocalTensor<uint8_t> in_, out_;              // Tensor 成员 → 栈拷贝税
    __aicore__ __attribute__((noinline)) void Process();  // this 逃逸，35 个 this-> 标量全走 DDR 栈
};
```

```cpp
// After-A（对应条件 A，见 MatmulV2 / ResizeBilinear）: <128B 纯标量 Ctx + 平坦自由函数
struct FooCtx { uint32_t inH, inW, outH, outW, rt, mode; GM_ADDR x, y; };  // 纯标量，无数组/Tensor
__aicore__ inline void RunRow(const FooCtx& c) { AscendC::LocalTensor<uint8_t> in = /* 函数局部构造 */; }
```

```cpp
// After-B（对应条件 B，见 ResizeBilinear）: 流式零栈数组 CopyIn + O(1) 闭式计划
__aicore__ inline void RbFillRowsStreaming(const FooCtx& c) {
    uint32_t runGmRow = 0, runUbRow = 0, runLen = 0;    // 寄存器推进，边去重边合并连续源行
    /* rt = min(outH, MAX_RT, availBytes / bytesPerRow); —— 不再逐 1 递减搜索 */
}
```

```cpp
// After-C（对应条件 C，见 MatmulV2 / ResizeBilinear）: 顶层瘦分派 + 标量按值传 noinline 子核
extern "C" __global__ __aicore__ void foo_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling) {
    const __gm__ FooTilingData* t = reinterpret_cast<const __gm__ FooTilingData*>(tiling);
    if (t->mode == 0U) { RunCopyKernel(x, y, t->inH, t->inW); return; }   // 各子核 noinline、标量按值
    RunGenericKernel(x, y, t->inH, t->inW, t->outH, t->outW);             // Ctx 在子核内部重建
}
```

## 4. 边界、退化条件与副作用

- **适用范围**：存在多执行模式/冷尾块分支的 Vector 或 Cube 算子，尤其是 `total_cycles < 50,000` 的短/中核（启动税占比最敏感）；面向类封装且成员持有数组或 Tensor 句柄的内核；`.text` 显著大于原版的「巨入口」内核。
- **失效或反劣化条件**：
  - **热路径加 `noinline` 反劣化**：仅冷分支可标 `__aicore__ __attribute__((noinline, cold))`；高频内层 tile 函数加 `noinline` 引入调用开销并破坏 SROA。
  - **引用传参再逃逸**：向 `noinline` 子核传 `const Ctx&` 会重建上下文上栈，拆类收益归零（ResizeBilinear case 18 实证：修正后 −12.5% 过线）。
  - **建表函数 inline 化有内联代价**：消逃逸的同时把建表代码复制进热路径，中 shape 实测 +792 cyc（scalar +1,207 / mte2 +871），净账因 shape 而异；贴线 case 改动后必须回归复测。
  - **代码布局微扰**：新增顶层冷函数可能改变链接布局，对极少数非目标长核引起数百 cycle 级固定偏移。
- **关联瓶颈转移**：启动税消除后，瓶颈通常转移到 `mte2`（带宽饱和）或 `vector`（吞吐占满），此时转攻搬运/计算重叠或向量化选型，而非继续调启动路径。

## 5. 支撑 Case

- 关联实测 Case：
  - [20261215-dav3113-matmul_v2-flat_free_func_sroa_prologue](../../cases/20261215-dav3113-matmul_v2-flat_free_func_sroa_prologue.md)（分支 A + C：纯标量 MmCtx 平坦函数 + 单 Tile 极速分派）
  - [20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill](../../cases/20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill.md)（分支 A + B：RbCtx 拆类 + 流式零栈数组 CopyIn + O(1) 闭式 Plan）
  - [20261216-dav3113-resize_bilinear-thin_dispatch_scalar_value](../../cases/20261216-dav3113-resize_bilinear-thin_dispatch_scalar_value.md)（分支 C + §4 边界反例：`const RbCtx&` 再逃逸与建表 inline 化代价）
