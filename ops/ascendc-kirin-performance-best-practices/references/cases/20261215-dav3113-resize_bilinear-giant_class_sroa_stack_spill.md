---
doc_type: case_record
case_id: 20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill
op: ResizeBilinear
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: multi_path_generic_resample
primary_bottleneck: startup-and-balance
secondary_bottlenecks: [scalar, mte2]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：ResizeBilinear — 拆 4.8KB 巨型类消 SROA 阻断与栈数组 DDR 溢出，通用重采样 4 例塌缩 3× 以上

## 1. 场景与瓶颈现象

- **测试规格**：uint8 通用双线性重采样（COPY / BOX 2x / DUP 上采样 / CACHE 下采样 / Ratio23 多路径分派），冻结 20 例性能门禁 + 86 例功能门禁（`run_tests.py` 官方 runner）。原版实现比冻结基线慢 3~4×（如 case 5 原版 1,139k vs 基线 327,320），目标为逐例 cycles ≤ baseline。
- **优化前瓶颈**：V4 camodel 流水 JSON 实证——**向量管线早已达标、内核被启动标量税拖死**：
  1. case 13 仅 1 tile / 1 次 `mte2`，却在 `mte2` 发射前烧掉 **13,757 cyc**、vector 启动前烧 **21,030 cyc**，而 `vec_busy` 仅 **9,314 < 基线 11,396**；case 9 vector 启动前烧 **15,905 cyc**（`vec_busy` 12,464 < 基线 15,003）；case 4/5/7 启动空等 **16.7k~21.8k cyc**。
  2. 根因与 [20261215-dav3113-matmul_v2-flat_free_func_sroa_prologue](20261215-dav3113-matmul_v2-flat_free_func_sroa_prologue.md) 完全同构（**SROA 阻断第二实例、首次在 Vector 多路径算子上复现**）：4.8KB 巨型类 `KernelResizeBilinear`（`runS0/S1/Row0/Len/IsHalf[2][256]` 数组成员 + `LocalTensor/GlobalTensor` + 35 标量）阻断 LLVM SROA，`this->` 成员全部溢出到慢速 DDR 栈。
  3. 叠加两处放大器：`CopyIn` 内 `rows[512]/uniq[512]/kaArr[256]/kbArr[256]/halfArr[256]` 临时栈数组同样溢出；`Plan()` 从 `rt=256` 逐 1 递减搜索跑 **~250 轮循环**。
- **诊断信号（可复用判据）**：`vec_busy < 基线` 而 `total_cycles` 超线且启动段（首事件前的 scalar 区）占比高 ⇒ 病在 SROA/标量税，继续抠向量路径无效。

## 2. 优化过程与关键改动

V5 架构级重构（复刻 matmul_v2 平坦自由函数范式到 Vector 多路径算子）：

1. **轻量纯标量上下文 `struct RbCtx`（<128B）**：仅保留标量参数与 `GM_ADDR`，严禁任何数组 / `LocalTensor` / `GlobalTensor` 成员；Tensor 一律在执行函数内就地局部构造。
2. **拆平坦自由函数**：`InitPlanFree/RunCopyFree/RunBoxFree/RunGenericDupFree/RunGenericCacheFree`；冷路径标 `__aicore__ __attribute__((noinline, cold))`（属性必须位于 `__aicore__` 之后）。
3. **O(1) 闭式 `Plan()`**：不再逐 1 递减搜索，直接 `rt = min(outH, RB_MAX_RT, availBytes/bytesPerRow)` 一步算出（至多 1~2 次预算微调）。
4. **流式零栈数组 `CopyIn`**：删光 5 个临时栈数组，3 个标量寄存器（`runGmRow/runUbRow/runLen`）流式推进整数 DDA，边去重边合并连续源行直接发射 `DataCopyPad`；run 表压缩为单字 `uint64_t`（`s0 | (s1<<16) | (row0<<32) | (rLen<<48) | (isHalf<<63)`），仅在消费函数局部声明、无零初始化。

```cpp
// Before：巨型类成员 + noinline 成员函数 → this 逃逸，SROA 失效，成员/栈数组溢出 DDR 栈
class KernelResizeBilinear {
    uint16_t runS0_[RB_MAX_RT], runS1_[RB_MAX_RT], runRow0_[RB_MAX_RT], runLen_[RB_MAX_RT];
    uint8_t  runIsHalf_[2][RB_MAX_RT];          // 数组成员 → 禁 SROA
    AscendC::LocalTensor<uint8_t> in_, out_;     // Tensor 成员 → 栈拷贝税
    __aicore__ __attribute__((noinline)) void Process();  // 35 个 this-> 标量全走 DDR 栈
};
// After：<128B 纯标量 RbCtx + 平坦自由函数；Tensor/数组全部局部化
struct RbCtx { uint32_t inH, inW, outH, outW, rt, vertMode; GM_ADDR x, y; };  // 纯标量
__aicore__ inline void RbFillRows(const RbCtx& c) { /* 局部 LocalTensor 就地构造 */ }
__aicore__ __attribute__((noinline, cold)) void RunGenericCacheFree(const RbCtx& c);
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel 逐用例独立 `CAMODEL_LOG_PATH` 串行采集，`camodel_pipeline.py` 解析 `total_cycles`；判定 median ≤ baseline（基线 = kirin9030_cycles.json，µs×1850 @1.85GHz）。功能 86/86 PASS、冻结 20 例逐字节 byte-exact。

| 用例 | 基线 | 原版 .orig | V4（巨类版） | V5（平坦函数版） | V5/原版 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---:|---:|---|---|
| `case 4` (512×384→256×192 CACHE) | 223,073 | ~525k | 305,389 | **170k** | **3.1×** | 启动空等 21.8k→消失；V6 收口后 169,877 正式过线 | PASS (byte-exact) |
| `case 6` (下采样 DUP) | 153,568 | ~243k | 111,973 | **74.8k** | **3.2×** | 标量税清零后带宽主导 | PASS (byte-exact) |
| `case 5` (720→1080 上采样) | 327,320 | 1,139k | 394,135 | **345k** | **3.3×** | 四条向量流水全部 < 基线，剩 +5.4% 属 Ratio23 结构性缺口（见后续版本） | PASS (byte-exact) |
| `case 7` (461×344 CACHE) | 379,454 | 1,127k | 668,204 | **442k** | **2.5×** | 1,297 个 VF 爆炸与 357k 标量税消除 | PASS (byte-exact) |

- 冻结 20 例门禁：V4 6/20 → V5 6/20（FAIL 例全部大幅改善 0.5~0.8×，无一回退）→ V6 收口（O(1) CopyInCache + 无分支 DDA）8/20。
- 与 matmul_v2 SROA 案例交叉验证：同一根因（巨型类阻断 SROA）在 Cube 单路径与 Vector 多路径两类算子上收益量级一致（3~7×），范式可迁移。

## 4. 适用边界与副作用

- **适用范围**：成员中持有数组成员或 `LocalTensor` 句柄、且存在 `noinline` 成员函数的类封装内核；`vec_busy` 已低于基线但 `total_cycles` 超线的「启动税型」内核；`total_cycles < 50,000` 的短/中核收益最敏感。
- **退化条件**：拆类本身无性能反例；但后续给 `noinline` 子函数传 `const RbCtx&` 会重新引入逃逸（见 [20261216-dav3113-resize_bilinear-thin_dispatch_scalar_value](20261216-dav3113-resize_bilinear-thin_dispatch_scalar_value.md)）。
- **额外代价**：子函数签名需显式传入所需标量与 Tensor，源码行数增加；`uint64_t` 压缩 run 表要求消费侧按位域解码（一次解码 amortize 到整行 run）。

## 5. 升格记录

- **升格状态**：`已升格至 ../bottlenecks/startup-and-balance/technique-eliminate_giant_class_escape.md`（分支 A + B：纯标量 RbCtx 平坦自由函数 + 流式零栈数组 CopyIn 与 O(1) 闭式 Plan）。
