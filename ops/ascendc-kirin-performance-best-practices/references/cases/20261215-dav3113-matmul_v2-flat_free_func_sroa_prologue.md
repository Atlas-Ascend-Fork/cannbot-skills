---
doc_type: case_record
case_id: 20261215-dav3113-matmul_v2-flat_free_func_sroa_prologue
op: MatmulV2
chip: Kirin9030
npu_arch: dav3113
dtype: fp16
shape_pattern: small_and_medium_gemm_prologue
primary_bottleneck: startup-and-balance
secondary_bottlenecks: [scalar]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulV2 — 平坦自由函数消除 `this` 逃逸、零 `TPipe` 与单 Tile 极速分派消除 9K Prologue

## 1. 场景与瓶颈现象

- **测试规格**：通用 2D fp16 GEMM（`y[M,N] = x1[M,K] @ f(x2) + bias`，支持 NN/NT 与可选 1D bias，fp32 累加、fp16 输出），单 AICore（`blockNum=1`，Cube 基础 API：`Nd2Nz` + `LoadData2DParamsV2` + `Mmad` + `Fixpipe`）；精度门槛 `MERE < 2^-9`、`MARE < 10*2^-9`。重点聚焦小/中 shape（`1×1×1`、`16×16×16`、`128×128×128`、`127×512×512`），同时全量回归 25 个覆盖 `1×1×1` 至 `1024³` / `128×2048×4096` 的多形态用例。
- **优化前瓶颈**：多路径扩展版本出现严重标量/启动回归，所有用例叠合约 **+7,800 cycles** 固定开销，小 shape 标量占比高达 **50%~61%**，根因拆解为两层：
  1. **8 路模板并存三套循环致 `.text` 膨胀 4.86×**：入口先按 `<TR_X2, HAS_BIAS, A_KFULL>` 做 8 路全量模板实例化，把常规 `m-outer`、外积 `n-outer`、K 分段 `k-outer` 与合并冷路径全部复制 8 份，`.text` 膨胀至 **999 KB**（原单路径基线约 208 KB），被迫给热路径函数加 `noinline` 以规避链接期 range-extension-thunk，引起热路径反内联与指令缓存压力。
  2. **巨型类 `this` 指针逃逸阻断 LLVM SROA（指令级实证）**：即使去掉 8 路模板（`.text` 降至 328 KB），只要把 13 个 `LocalTensor` 与 45+ 标量封装在单个 `KernelMatmulV2` 类中并存在 `noinline` 成员函数，编译器便无法对 `this` 做 SROA 寄存器提升。`16×16×16` 的 camodel 指令日志直接实证：总耗 `12,181 cycles` 中，tick `327→2,514`（`2,187 cyc`）在写成员标量到栈，tick `2,514→9,312`（**`6,798 cyc` / 2,017 条连续 `SHL/OR/ST` 指令**）在把 `BindBuffers()` 里的 13 个 `LocalTensor` 按字节逐一拷进 `this` 栈帧，而真正的 `Load/Split/Mmad/Fixpipe` 仅耗 **`2,869 cycles`**。
  3. **默认 `-O2` + `TPipe/TBuf` 构造 + 非对齐尾块 GM scratch 往返**：`1×1×1` 额外承担 `TPipe` 初始化与 `Fixpipe(L0C→GM scratch) → DataCopyPad(GM→UB→GM)` 两跳往返。

## 2. 优化过程与关键改动

分三步剥离启动与标量固定开销：

1. **零 `TPipe` + `-O3 -ffunction-sections` + 尾块直写 UB**：
   - 将构建选项由 `-O2` 调整为 `-O3 -ffunction-sections`；彻底删除 `AscendC::TPipe` 与 `TBuf`，UB 仅在冷尾块路径按需用 `LocalTensor<half>(TPosition::VECCALC, 0U, ...)` 直接构造。
   - 非 16 对齐 N 尾块（如 `1×1×1`、`64×1000×1000`）改用 `Fixpipe<half, half, CFG_ROW_MAJOR>(ubLocal, cLocal, fp)` 直接 `L0C→UB` 再 `DataCopyPad(UB→GM)`，省去 GM scratch 往返。
2. **拆除巨型类为平坦自由函数，根除 `this` 逃逸与栈字节拷贝**：
   - 废除 1 KB+ 的 `KernelMatmulV2` 类，改为仅含标量与 `GM_ADDR` 的轻量只读上下文 `MmCtx`（**不含任何 `LocalTensor`**）+ 独立自由函数；各执行路径内的 `LocalTensor` 全部在函数局部按需声明、绝不向 `noinline` 子函数传递 `LocalTensor` 引用或指针。
   - 冷路径（`RunNOuterFree`、`RunKChunkFree`、`RunMOuterNeitherFree`、`CopyOutNTailFree`、`LoadBTileRowsFree`）单份标注 `__aicore__ __attribute__((noinline, cold))`（注意属性须位于 `__aicore__` 之后），消除 8 路模板重复实例化，恢复常规 `A-KFull` 热路径全内联；同步将内层循环的 5 处运行期 `/`、`%` 替换为增量计数器 `j/sub/g`。
3. **顶层单 Tile 极速分派（跳过通用多块计划构造）**：
   - 在 `__global__` 入口直接读取 `tiling` 标量：当满足通用单块条件（`loopMode==MOUTER && l1Scheme==A_KFULL && !hasBias && !trX2 && m<=baseM && n<=baseN && k<=baseK`）时，不构造 `MmCtx`、不执行多面板/PA 计划搜索，直接进入仅含 5 个局部 `LocalTensor` 的 `RunSingleTileFastFree` 完成单块计算与写回。

```cpp
// Before：巨型类 + 8 路模板全量实例化 + noinline 成员函数导致 this 逃逸与 6,798 cyc 栈拷贝
template <bool TR_X2, bool HAS_BIAS, bool A_KFULL>
class KernelMatmulV2 {
    AscendC::TPipe pipe_;
    AscendC::LocalTensor<half> a1S0_, a1S1_, b1S0_, b1S1_, a2S0_, a2S1_, b2S0_, b2S1_, cLocal_; // ...
    __aicore__ __attribute__((noinline)) void ProcessMOuter();   // this 逃逸，阻断 SROA
    __aicore__ __attribute__((noinline)) void ProcessNOuter();   // 被复制 8 份，text 膨至 999 KB
};

// After：顶层标量极速分派 + 纯标量 MmCtx + 零 this 逃逸平坦自由函数（LocalTensor 局部就地构造）
extern "C" __global__ __aicore__ void matmul_v2_custom(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    const __gm__ MatmulV2TilingData *t = reinterpret_cast<const __gm__ MatmulV2TilingData *>(tiling);
    if (t->loopMode == 0U && t->l1Scheme == 1U && t->hasBias == 0U && t->transposeX2 == 0U &&
        t->m > 0U && t->m <= t->baseM && t->n > 0U && t->n <= t->baseN && t->k > 0U && t->k <= t->baseK) {
        RunSingleTileFastFree(x1, x2, y, t);   // 零 MmCtx、零计划循环，仅 5 个局部 LocalTensor
        return;
    }
    MmCtx c;                                   // 纯标量 + GM_ADDR，不含任何 LocalTensor
    InitPlanFree(c, x1, x2, bias, y, workspace, t);
    if (c.loopMode == 1U)      RunNOuterFree(c);        // 单份 noinline, cold
    else if (c.loopMode == 2U) RunKChunkFree(c);        // 单份 noinline, cold
    else if (c.aKFull)         RunMOuterHotFree(c);     // 热路径全内联，LocalTensor 局部构造
    else                       RunMOuterNeitherFree(c); // 单份 noinline, cold
}
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel 逐用例独立 `CAMODEL_LOG_PATH` 串行采集，`camodel_pipeline.py` 解析 `total_cycles`；NPU `-O3 -ffunction-sections`。小 shape 复跑结果逐 cycle 一致无抖动；二进制 `.text` 由 `999,317 B` 压降至 `191,090 B`（−80.9%）。

| 用例 (M×K×N, layout) | 多模式模板版 (cycles) | 巨类 `this` 逃逸版 (cycles) | 平坦自由函数版 (cycles) | +单 Tile 极速分派 (cycles) | 总加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---:|---:|---|---|
| `1×1×1 NN` (nTail) | 17,223 | 13,440 | 5,562 | **2,282** | **7.55×** | SCALAR `8,667→1,488`（事件 `3,257→172`）；去掉 GM scratch 往返 | PASS (`MERE=0`) |
| `16×16×16 NN` | 15,601 | 12,181 | 4,615 | **2,141** | **7.29×** | SCALAR `6,432→1,260`（事件 `3,182→149`）；消除 2,017 条栈拷贝 | PASS (`MERE=0`) |
| `128×128×128 NN` | 14,951 | 14,833 | 8,699 | **8,238** | **1.81×** | SCALAR `6,284→2,754`（事件 `2,593→800`）；叠加单块 `bKTile=64` | PASS (`MERE<2^-9`) |
| `127×512×512 NN` | 47,250 | 41,635 | 36,073 | **34,950** | **1.35×** | SCALAR `13,309→6,193`（配合大面板 `bKTile=256` 折中） | PASS (`MERE<2^-9`) |

- 对照原单路径流水基线（未引入多模式膨胀前的 `-O2` + `TPipe` 版本：`1×1×1` 为 `6,564`、`16³` 为 `4,525`），终版仍实现 **2.88×** 与 **2.11×** 净加速；全量 121 条功能/精度/白盒/Host 校验用例 100% PASS。

## 4. 适用边界与副作用

- **适用范围**：存在多执行模式/冷尾块分支的 Ascend C Cube 或 Vector 算子，尤其是 `total_cycles < 50,000` 的短/中核，以及成员中持有大量 `LocalTensor` 句柄的面向类封装内核。
- **退化条件与反例边界**：
  - **热路径加 `noinline` 反劣化**：仅能将冷分支（如尾块、少见模式）标注 `__aicore__ __attribute__((noinline, cold))`；给高频内层 tile 函数加 `noinline` 会引入调用开销并破坏 SROA。
  - **属性顺序硬约束**：`__attribute__((noinline, cold))` 必须放在 `__aicore__` 之后，否则会被 `ccec` 误判为 host 函数导致编译失败。
  - **代码布局微扰**：新增顶层冷函数可能轻微改变链接布局（实测对极少数非目标长核引起数百 cycle 级固定偏移），改动后应对贴线小 shape 做回归复测。
- **额外代价**：将类成员拆为纯标量上下文 `MmCtx` + 局部 `LocalTensor` 后，子函数签名需显式传入所需 `LocalTensor` 或标量偏移，源码行数略有增加，但 `.text` 体积反降 80.9%。

## 5. 升格记录

- **升格状态**：`已升格至 ../bottlenecks/startup-and-balance/technique-eliminate_giant_class_escape.md`（分支 A + C：纯标量 MmCtx 平坦自由函数 + 顶层单 Tile 极速分派）。
