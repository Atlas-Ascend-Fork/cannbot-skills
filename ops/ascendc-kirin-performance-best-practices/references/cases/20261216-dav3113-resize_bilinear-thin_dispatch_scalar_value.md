---
doc_type: case_record
case_id: 20261216-dav3113-resize_bilinear-thin_dispatch_scalar_value
op: ResizeBilinear
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: small_shape_cold_start
primary_bottleneck: startup-and-balance
secondary_bottlenecks: [scalar]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：ResizeBilinear — 3,120 行单 `__global__` 拆 20 行瘦分派 + 标量按值传子核，小 case 冷启动回落 2.5k

## 1. 场景与瓶颈现象

- **测试规格**：同 [giant_class_sroa_stack_spill](20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill.md)（uint8 通用重采样，冻结 20 例门禁 + 86 例功能）。聚焦小 shape（`outH≤64`、总耗 < 8,000 cyc）冷启动路径。
- **优化前瓶颈**（V6 平坦函数版残余病灶，camodel 流水实证）：
  1. **单入口巨函数**：V5/V6 把全部 5 条路径 3,120 行内联进单个 `__global__ resize_bilinear_custom`，`.text` 膨至 **149KB**（原版 103KB），小 case 冷启动 `mte2_first` 全用例卡在 **3,315~3,868 cyc**（原版 `orig10` 的 `vec_first` 仅 **1,444**）——分派/建表代码把首次搬运推迟了近 2.5k cyc。
  2. **`const RbCtx&` 逃逸反例**：`RbBuildHorizontal/RbBuildVertical` 标 `noinline` 且接收 `const RbCtx&`，拆类后的上下文**重新逃逸上栈**——SROA 修了一半。
  3. 后果：case 18（6,933 vs 基线 6,549，+5.9%）、case 3/16/10/11/12 等贴线小 case 全部被启动税挡在门外。

## 2. 优化过程与关键改动

V7 改造 1（两步拆分）：

1. **建表函数改 `inline`**：取消 `RbBuildHorizontal/RbBuildVertical` 的 `noinline`，消除 `RbCtx` 逃逸上栈。
2. **`__global__` 拆 20 行瘦分派入口 + 独立 `noinline` 顶层子核**：6 个标量 `(x, y, inH, inW, outH, outW)` **按值传寄存器**（严禁传 `const RbCtx&`）；小分块判定 `outH≤64 && outW≤64 && inH≥2*outH` 命中 `RunSmallDupKernel`（单 tile 零多块/CACHE/Ratio23 死代码，case 10/11/18 走极简路径）。

```cpp
// Before：3,120 行单 __global__ 全内联 + noinline 建表传 const RbCtx&（上下文逃逸上栈）
extern "C" __global__ __aicore__ void resize_bilinear_custom(GM_ADDR x, GM_ADDR y, ...) {
    /* 全部 5 路径 3,120 行内联于此；小 case 也要走过巨量无关代码布局 */
}
// After：20 行瘦分派 + 按值传参独立子核
extern "C" __global__ __aicore__ void resize_bilinear_custom(GM_ADDR x, GM_ADDR y, ...) {
    const __gm__ RbTilingData* t = ...;
    if (t->mode == COPY)     { RunCopyKernel(x, y, t->inH, t->inW); return; }
    if (t->mode == BOX)      { RunBoxKernel(x, y, t->inH, t->inW, t->outH, t->outW); return; }
    if (isSmallDup(t))       { RunSmallDupKernel(x, y, t->inH, t->inW, t->outH, t->outW); return; }
    if (t->useCache)         { RunGenericCacheKernel(x, y, ...); return; }
    RunGenericDupKernel(x, y, ...);   // 各子核 noinline，标量按值，RbCtx 内部重建
}
```

## 3. 量化收益与精度验证

> 采集口径：同上条 Case；V7r2 终版经官方 `run_tests.py` 全量 86/86 PASS（56 simulator + 30 validation_ok，elapsed 190.4s）+ 冻结 20 例串行实测。

| 用例 | 基线 | V6（单巨入口） | V7r2（瘦分派） | 判定变化 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|---|
| `case 18` (小 shape DUP) | 6,549 | 6,933 (+5.9%) | **6,069** | **FAIL → PASS 新过线** | 冷启动回落 ~900 cyc | PASS (byte-exact) |
| `case 1` (COPY 2x) | 16,650 | 3,792 | **3,784** | PASS 保持且更优 | 冷路径分派不再拖首次搬运 | PASS (byte-exact) |
| `case 3` (中 shape) | 19,888 | 20,927 (+5.2%) | 21,719 (+9.2%) | FAIL（恶化，见边界） | inline 化后 scalar +1,207 / mte2 +871（内联代价） | PASS (byte-exact) |

- 冻结 20 例门禁：V6 8/20 → **V7r2 9/20**（新增 case 18）。
- 反向验证：`mte2_first` 恢复至原版量级（~1.5k 档），证实冷启动税来源即单巨入口 + 上下文逃逸两宗。

## 4. 适用边界与副作用

- **适用范围**：多执行路径合一入口、`total_cycles < 10,000` 的小 shape 占比高的算子；`.text` 显著大于原版的「巨入口」内核。
- **退化条件与反例边界**：
  - **建表函数 inline 化有内联代价**：中 shape case 3 实测 +792 cyc（scalar +1,207 / mte2 +871）——inline 消除逃逸的同时把建表代码复制进热路径，净账因 shape 而异；贴线 case 改动后必须回归复测。
  - **严禁向 `noinline` 子核传 `const RbCtx&`**：拆类收益会被引用传参一笔勾销（上下文重建逃逸）；标量按值或子核内部重建。
- **额外代价**：5 个子核各自内部重建 `RbCtx`（~10 条标量赋值），分派判定与 Plan 必须用同一共享 helper 保证路由一致。

## 5. 升格记录

- **升格状态**：`已升格至 ../bottlenecks/startup-and-balance/technique-eliminate_giant_class_escape.md`（分支 C：顶层瘦分派 + 标量按值传 `noinline` 子核；另贡献该手法 §4 边界：`const RbCtx&` 再逃逸与建表 inline 化代价反例）。
