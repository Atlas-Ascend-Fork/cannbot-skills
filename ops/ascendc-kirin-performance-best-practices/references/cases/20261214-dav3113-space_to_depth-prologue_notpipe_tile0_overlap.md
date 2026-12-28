---
doc_type: case_record
case_id: 20261214-dav3113-space_to_depth-prologue_notpipe_tile0_overlap
op: SpaceToDepth
chip: Kirin9030
npu_arch: dav3113
dtype: mixed
shape_pattern: bandwidth_saturated_short_kernel
primary_bottleneck: startup-and-balance
secondary_bottlenecks: [scalar]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：SpaceToDepth — 零 TPipe 直构 UB、冷路径隔离与首块 MTE2 提前发射，压降头尾开销 1,885 cycles

## 1. 场景与瓶颈现象

- **测试规格**：`NCHW`、`DCR` 通道序、单 AICore（`Kirin9030 / DAV_3113`）；典型短核带宽打满用例 `[8, 16, 128, 128]`（`fp16, bs=8`，双边数据量 8 MB，28 B/cyc 理论下界 `299,593 cycles`），同步在 `[4, 32, 160, 160]`（`fp32, bs=2`）与 `[6, 64, 336, 242]`（`fp32, bs=2`）复核头尾绝对降幅。
- **优化前瓶颈**：
  - 在三输入槽显式事件流水已将稳态 DMA 窗口压到 28 B/cyc 物理极限 `99.92%`（`299,842 cycles`）后，`[8, 16, 128, 128]` 总耗时仍为 `304,601 cycles`，超出理论下界约 `5,008 cycles`，全部集中在 **prologue（首条 MTE2 之前）与 epilogue（末条 MTE3 之后）**。
  - 逐条拆解 camodel 指令流水日志定位出 4 项头尾根因：
    1. 类成员 + 模板封装导致热标量落栈，引发标量栈（位于 GM 延迟域，单次 miss `~150~320 cycles`）多次 `ST`/`LD` 停顿；
    2. 全程未使用 `TQue` 却构造/析构了 `TPipe` + `TBuf`（`ResetPool`/`InitBuffer`/`Destroy`），仅尾排水就占 ~600 cycles；
    3. 入口为跳过内联的冷路径（非 2 次幂 `bs` 分支）向后跳越 `+8 KB`，产生 `+294 cycles` 冷 ICache 惩罚；
    4. prologue 含 8 处冗余整数除法，且 `yGm`、输出规划、`SetFlag`、游标初始化全部阻塞在首块 `MTE2` 发射之前（首条 `MTE2` 完成推迟至 tick `3,872`）。

## 2. 优化过程与关键改动

保持稳态 tile 几何与三级流水不变，分三阶段精准削减头尾开销（每阶段均独立实测验证）：

1. **阶段 A：单平坦函数 + SROA 标量按值传递**
   - 将热路径从类成员方法改写为单平坦函数，入口直接从 `__gm__` 读取 7 个 `uint32_t` tiling 标量按值传参；增量游标 `TileRef` 替代逐 tile 除法/取模，消除跨成员栈往返。
2. **阶段 B：零 `TPipe/TBuf` 直构 `LocalTensor` + 仅冷路径 `noinline, cold`**
   - 直接用 `AscendC::LocalTensor<uint8_t> ubBase(AscendC::TPosition::VECCALC, 0U, totalUbBytes)` 获取 UB 偏移 0 视图，彻底移除 `TPipe`/`TBuf` 构造与析构开销；
   - **仅对冷路径**（非 2 次幂 `bs` 分支）加 `__aicore__ __attribute__((noinline, cold))` 并配合入口 `__builtin_expect(routeP, 1)`，保持热路径函数全内联，消除入口 `+8 KB` 跳页。
3. **阶段 C：消除 8 处 prologue 除法 + Tile 0 `MTE2` 提前发射掩盖初始化**
   - 消除 `niCount` 单核除法、`budgetElems` 运行时除法（改编译期常量）、`bhMax`/`bcMax` 乘法快路径、`(bh==outH)||` 短路、`hChunks`/`cChunks` 一次算好复用、`/es` 改移位 `>> (es >> 1U)`；
   - 在 `(bh, bc)` 刚算完后，**立刻向天然空闲的 0 号 UB 槽发射 Tile 0 的 `DataCopyPad` + `SetFlag<MTE2_V>(0)`**（无需 `WaitFlag<V_MTE2>(0)`），随后再执行 `yGm`、输出侧标量、`SetFlag<V_MTE2>(1..inDepth-1)`、`SetFlag<MTE3_V>(0/1)` 与游标初始化，使其与首块 16 KB DMA 传输并行掩盖；主循环从 `step = 1`、`preInS = 1` 启动。

```cpp
// Before：完整初始化（含 TPipe/TBuf、yGm、全部 SetFlag 与游标）结束后才发射首条 MTE2
AscendC::TPipe pipe;
AscendC::TBuf<AscendC::TPosition::VECCALC> ubPool;
pipe.InitBuffer(ubPool, totalUbBytes);
auto ubBase = ubPool.Get<uint8_t>();
// ... yGm / outBytes / 全部 SetFlag / cur & pre 初始化 ...
for (uint32_t step = 0U; step < totalTiles + lead; ++step) { /* step=0 才发首块 MTE2 */ }
```

```cpp
// After：算完 (bh, bc) 立即直构 UB 偏移 0 提前发 Tile 0 MTE2，剩余初始化被首块 DMA 掩盖
{
    const AscendC::LocalTensor<uint8_t> ubSlot0(AscendC::TPosition::VECCALC, 0U, ubInBytes);
    CopyInP(ubSlot0, t0, xGm, ...);                              // 0 号槽起始空闲，免 WaitFlag
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
}
// 被首块 DMA 并行掩盖：yGm / planeOut / inDepth / ubBase / k=1..inDepth-1 的 V_MTE2 预置 / cur & pre
const AscendC::LocalTensor<uint8_t> ubBase(AscendC::TPosition::VECCALC, 0U, totalUbBytes);
for (uint32_t k = 1U; k < inDepth; ++k) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(k);
// 主循环从 step=1、preInS=1 启动；冷路径函数独立标记 __aicore__ __attribute__((noinline, cold))
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`，NPU `-O3`；各阶段共享同一稳态三级流水结构，仅叠加头尾优化；`[8,16,128,128]` 终态经 5 次独立连测确认稳定性（`302,711 / 302,716 / 302,716 / 302,725 / 302,739`，极差 `28 cycles`）。

| 用例 (NCHW, dtype, bs) | 优化前 (稳态已满) | 阶段 A (平坦+SROA) | 阶段 B (+零 TPipe+冷隔离) | 阶段 C (+去除法+Tile0 提前) | 头尾净降幅 | 精度校验 |
|---|---:|---:|---:|---:|---:|---|
| `[8, 16, 128, 128]`, `fp16`, `bs=8` | 304,601 | 303,505 | 302,854 (8 连测中位) | **302,716** (5 连测中位) | **−1,885 cyc** | PASS (`mismatch=0`) |
| `[4, 32, 160, 160]`, `fp32`, `bs=2` | 940,560 | 940,015 | 939,172 | **938,956** | **−1,604 cyc** | PASS (`mismatch=0`) |
| `[6, 64, 336, 242]`, `fp32`, `bs=2` | 8,930,689 | 8,930,164 | 8,929,263 | **8,928,704** | **−1,985 cyc** | PASS (`mismatch=0`) |

- **关键流水变化（`[8, 16, 128, 128]`）**：首条 `MTE2` 完成时刻从 tick `3,872` 提前至 `3,382`（阶段 B）并在阶段 C 进一步提前发射；末条 `MTE3` 到核退出的尾排水耗时压至仅 **`2 cycles`**；49 条全量功能用例（34 仿真 + 15 参数校验）100% PASS。

## 4. 适用边界与副作用

- **适用范围**：稳态已接近带宽/算力天花板、剩余差距集中在 `1,000~3,000 cycles` 头尾预算的短/中耗时 Kernel；且热路径完全不依赖 `TQue` / `GetTPipePtr()`。
- **退化与实测反例边界**：
  - **热函数加 `noinline` 反劣化**：实测给热路径函数加 `noinline` 企图缩小代码体积时，冷函数调用开销大于 ICache 节省，首条 `MTE2` 反由 `3,733` 推迟至 `4,972`（`+1,239 cycles`）。**只能隔离冷路径，热路径必须保持内联**。
  - **编译选项退化**：平坦化后的 kernel 上 `-O2`（`+483 cycles`）与 `-Os`（`+596 cycles`）均劣于 `-O3`。
  - **零 `TPipe` 的适用前提**：仅当热路径只使用 `DataCopyPad`/`DeInterleave`/显式 `SetFlag`/`WaitFlag` 且不依赖 `TPipe` 构造中隐式初始化的 SOC 状态（如部分旧版 Vector mask/TQue 状态）时适用；跨算子复用必须先过全量 bit-exact 验证。
  - **Tile 0 外提前提**：要求 `totalTiles ≥ 2` 且 `inDepth ≥ 2`（否则 `step = 1` / `preInS = 1` 需加边界保护），且须把 `V_MTE2` 初始预置循环改为 `k = 1..inDepth-1` 保持事件计数守恒。
  - **模拟器运行间抖动**：Kirin9030 camodel 在短核上存在约 `30~63 cycles` 的运行间抖动（阶段 B 8 连测 `302,841~302,904`），百 cycle 级头尾优化必须采用 5 次以上连测的中位数与最坏值判定。
- **额外代价**：属性 `__attribute__((noinline, cold))` 必须放在 `__aicore__` 之后，否则会被编译器误判为 host 函数导致编译失败。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
