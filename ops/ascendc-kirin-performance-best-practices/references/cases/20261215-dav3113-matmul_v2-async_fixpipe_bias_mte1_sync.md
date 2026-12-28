---
doc_type: case_record
case_id: 20261215-dav3113-matmul_v2-async_fixpipe_bias_mte1_sync
op: MatmulV2
chip: Kirin9030
npu_arch: dav3113
dtype: fp16
shape_pattern: gemm_with_bias_and_writeback_overlap
primary_bottleneck: sync
secondary_bottlenecks: [fixpipe, mte2]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulV2 — 异步 `FIXP`、即时释放 `MTE1_MTE2` 与 Bias 全载 L1 + `PIPE_MTE1` 同步消除流水空档

## 1. 场景与瓶颈现象

- **测试规格**：fp16 GEMM（`y[M,N] = x1[M,K] @ f(x2) + bias`，支持 NN/NT、可选 1D `bias[N]` 经 L1→BT 随路注入及非对齐 N 尾块），单 AICore，编译选项 `--cce-auto-sync=off` 手工显式事件同步。重点聚焦带 bias 用例（`256×1024×512 NN+bias`、`128×2048×1024 NN+bias`、`128×1024×8192 NT+bias`、`64×1000×1000 NN+bias`）及外积写回边界（`1024×1×1024 NN`）。
- **优化前瓶颈**：尽管主 K 循环已有 L1/L0 双缓冲，但 camodel trace 暴露三处严重同步气泡：
  1. **`Fixpipe` 后立即 `WaitFlag<FIX_M>` 致写回全串行**：每输出 tile 末在 `Fixpipe(L0C→GM)` 后紧跟 `WaitFlag<FIX_M>`，使全部写回（如 `1024³` 的 `85,873 cyc`、`128×1024×8192` 的 `76,864 cyc`）完全阻塞下一 tile 的 `MTE2/MTE1` 预取。
  2. **K 循环延迟释放 `MTE1_MTE2` 产生每步 ~92 cyc MTE2 空窗**：`SplitB(b1[s])` 结束后未立即释放槽 `s`，拖到下一轮 `LoadBTile/SplitB` 之后才 `SetFlag<MTE1_MTE2>(s)`，trace 显示每次 `LOAD_2Dv2` 期间 MTE2 均被迫停顿约 50 ns（~92 cycles）。
  3. **`LoadBiasTile` 每 `nBlk` 执行 3×`PipeBarrier<PIPE_ALL>`**：由于未明确 `L1→BT`（`copy_cbuf_to_bt`）所属硬件管线，每次装载 `baseN` 片段 bias 都触发 1 次 GM→L1 零碎搬运与 3 次全芯片屏障，导致带 bias 用例 SCALAR 占比高达 35%~40%、吞吐显著落后无 bias 同规模矩阵。

## 2. 优化过程与关键改动

1. **异步 `FIXP`（延迟 `WaitFlag<FIX_M>` 至下 tile 首次 `Mmad` 前）**：
   - 开局预置 1 次 `SetFlag<HardEvent::FIX_M>(EV_FIX)`；每个对齐 tile 末仅执行 `SetFlag<M_FIX> → WaitFlag<M_FIX> → Fixpipe → SetFlag<FIX_M>` 即刻返回进入下一 tile 的 `MTE2/MTE1` 预取；将 `WaitFlag<FIX_M>` 推迟到下一 tile `kBlk==0` 的 `Mmad` 之前（内核收尾统一配平 1 次 `WaitFlag<FIX_M>`）。
   - 非对齐 N 尾块（如 `64×1000×1000`）改走 `Fixpipe(L0C→UB) → DataCopyPad(UB→GM)`，省去 GM scratch 中转与 1 次 `PIPE_ALL`。
2. **即时释放 `MTE1_MTE2`**：
   - `SplitB(b1[s], b2[s])`（及流式 A 下的 `SplitA`）发射后**紧邻下一行**即执行 `SetFlag<HardEvent::MTE1_MTE2>(evCur)`，消除 MTE2 与 MTE1 的假串行。
3. **实证 `MOV_L1_TO_BT` 管线归属 + Bias 一次性全载 L1 + 双 BT 槽同步**：
   - 解析 camodel trace 确认 `copy_cbuf_to_bt`（ISA `MOV_L1_TO_BT`）运行在 **`PIPE_MTE1`**（与 `LoadData` 同管线！）。
   - 当 `AlignUp(N,16)*2 ≤ 32 KB`（覆盖 `N≤8192` 的全部常见隐藏层宽度，仅占 1~16 KB L1）时，开局 1 次 `Nd2Nz` 将整条 `bias[0..N]` 预载至 L1 并 `SetFlag<MTE2_MTE1>`；循环内彻底不再触发 `MTE2` 搬运 bias，改为利用 1 KB BT 拆 2 个 256 B 槽（`btS0`/`btS1`）在 `PIPE_MTE1` 上直接 `DataCopy(btSlot, biasL1[nOff], nAligned)`，并通过 `MTE1_M` / `M_MTE1` 与 `Mmad(k=0)` 握手（短 K 连续切槽竞争保护见 §4）。

```cpp
// Before：Fixpipe 同步阻塞 + 每 nBlk 3 次 PIPE_ALL 装载 bias
PipeBarrier<PIPE_ALL>();
DataCopy(biasL1, biasGm[nOff], pBias);           // 每 tile 零碎 GM->L1
PipeBarrier<PIPE_ALL>();
DataCopy(bt, biasL1, nAligned);
PipeBarrier<PIPE_ALL>();
// ... K 循环 ...
SetFlag<M_FIX>(EV_FIX); WaitFlag<M_FIX>(EV_FIX);
Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[yBase], cLocal, fp);
SetFlag<FIX_M>(EV_FIX); WaitFlag<FIX_M>(EV_FIX); // 立即死等写回完成，阻塞下 tile 预取！

// After：Bias 开局一次性全载 L1 + 异步 FIXP（WaitFlag<FIX_M> 推迟至下 tile Mmad 前）
DataCopy(biasL1Full, biasGm[0], pBiasFull);      // 开局仅 1 次 MTE2
SetFlag<MTE2_MTE1>(EV_BT0);
SetFlag<FIX_M>(EV_FIX);                          // 预置 L0C 空闲
for (uint32_t nBlk = 0; nBlk < nCnt; ++nBlk) {
    // PIPE_MTE1 上搬运 biasL1Full[nOff] -> btSlot，SetFlag<MTE1_M>(evBt)
    // ... SplitB 后立即 SetFlag<MTE1_MTE2>(evB) ...
    if (kBlk == 0U) {
        WaitFlag<FIX_M>(EV_FIX);                 // 仅在覆写 L0C 前等待上一 tile Fixpipe 完成
        WaitFlag<MTE1_M>(evBt);
    }
    Mmad(cLocal, a2[s], b2[s], btSlot, mmParams);
    // tile 末：异步发射 Fixpipe，立即开始下 tile MTE2/MTE1
    SetFlag<M_FIX>(EV_FIX); WaitFlag<M_FIX>(EV_FIX);
    Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[yBase], cLocal, fp);
    SetFlag<FIX_M>(EV_FIX);                      // 不立即 Wait！
}
WaitFlag<FIX_M>(EV_FIX);                         // 收尾配平
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）独立串行 `CAMODEL_LOG_PATH` 采集，`camodel_pipeline.py` 解析 `total_cycles`；`-O3 -ffunction-sections`（叠加同期大 `bKTile` 与平坦化）。

| 用例 (M×K×N, attrs) | 优化前基线 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `256×1024×512 NN+bias` | 153,447 | **126,235** | **1.22× (−17.7%)** | MTE2 `122,171→108,706`；SCALAR `24,589→22,800`；去循环内 bias MTE2 | PASS |
| `128×2048×1024 NN+bias` | 413,247 | **324,559** | **1.27× (−21.5%)** | MTE2 `352,269→301,664`；SCALAR `47,722→43,678` | PASS |
| `128×1024×8192 NT+bias` | 1,060,931 | **822,946** | **1.29× (−22.4%)** | MTE2 `822,671→734,447`；SCALAR `197,629→160,141`；64 块写回异步重叠 | PASS |
| `64×1000×1000 NN+bias` (nTail) | 131,796 | **99,325** | **1.33× (−24.6%)** | MTE2 `103,683→84,564`；尾块直走 `L0C→UB→GM` | PASS |

- 同步验证 121 条全量回归（含极短 K 带 bias `1×1×1024+bias` 与 K 分段带 bias 回归用例）100% PASS，最大 `MERE=1.682e-3 < 1.953e-3`、最大 `MARE=8.784e-3 < 1.953e-2`。

## 4. 适用边界与副作用

- **适用范围**：`--cce-auto-sync=off` 下的 `dav3113` Cube 算子；所有具备多输出 tile 的对齐写回路径与 `N ≤ 16384` 的 1D bias 随路注入路径。
- **三条 `dav3113` 硬件同步与写回实测反例边界（高价值避坑）**：
  1. **短 K 多 tile 连续切换双 BT 槽的标量下发竞争**：在 `1×1×1024 NN+bias`（`kCnt=1`, `nCnt=8`）极短 K 场景下，纯靠 `M_MTE1` 与 `PipeBarrier<PIPE_M>` 无法阻断标量侧连续切 BT 槽造成的相邻块 bias 错位（`PIPE_M` 仅阻塞 M 队列不阻塞标量发射），实测在 `LoadBTSlot` 的 `DataCopy` 前置单次同步屏障即可 100% 根治且对中大 shape 开销可忽略。
  2. **`MTE3_V` 事件在 `dav3113` 仅保指令退休而非 DMA 数据相结束**：在分段 UB 归约调试中实测发现，仅靠 `SetFlag/WaitFlag<MTE3_V>` 复用同一 UB 输出缓冲时，下一段 Vector `Cast` 会在前一段 `MTE3` DMA 尾流读完前覆写前 2 行（逐点身份核对表现为精确 `+16 行` 偏移坏点）；复用 UB 输出槽必须拆两阶段并配真排空屏障或使用完全不重叠的双槽缓冲。
  3. **`FIXP + MTE3` 双管线并发写回不能突破 28 B/cyc DDR 共享上限**：在外积 `1024×1×1024 NN`（输入仅 4 KB、输出 `Y = 2,097,152 B`，28 B/cyc 写出下界 `74,898 cycles`）上，纯异步 `FIXP` 实测 **`91,607 cycles`**（`FIXP=77,376` 达 `27.10 B/cyc` = 96.8% 硬顶，`MTE2=734`）；而尝试偶 tile 走 `FIXP`、奇 tile 走 `FIXP→UB→MTE3` 双管线并发写回，实测反劣化至 **`114,816 cycles`**（`FIXP 77,376→54,057` 但 `MTE3 +37,440`、`SCALAR +35.7k`），证实模拟器 `FIXP` 与 `MTE3` 共享 DDR 写带宽，写回主导算子不应拆分双管线写回。
- **额外代价**：Bias 全量预载需从 L1 扣除 `AlignUp(N,16)*2 B`（如 `N=8192` 占 16 KB），大 `N` 场景须先做 L1 余量判定并在超限时回退按 tile 装载；硬件事件 ID 仅 0~7 共 8 个，异步 `FIXP` 与双 BT 槽须统一规划通道 ID 防冲突。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
