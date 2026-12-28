---
doc_type: case_record
case_id: 20261215-dav3113-matmul_v2-bktile_panel_pa2_startup_tradeoff
op: MatmulV2
chip: Kirin9030
npu_arch: dav3113
dtype: fp16
shape_pattern: gemm_nn_nt_l1_panel_and_startup_bound
primary_bottleneck: mte2
secondary_bottlenecks: [cube, memory-capacity, sync]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulV2 — 大 `bKTile` 整面板 `Nd2Nz`、PA 双 A 面板缓存与启动延迟 U 型边界

## 1. 场景与瓶颈现象

- **测试规格**：fp16 GEMM（`y[M,N] = x1[M,K] @ f(x2)`，覆盖 NN 与 NT 两种布局，fp32 累加、fp16 输出），单 AICore（Kirin9030 无 L2、L1=512 KB、DDR=28 B/cyc）。代表性用例：`64×768×768 NN`、`512×512×512 NN`、`1024×1024×1024 NN`、`1×1024×4096 NT`、`127×512×512 NN`、`128×128×128 NN`。
- **优化前瓶颈**：基线 `A-KFull` 流水版虽已实现 `overlap(MTE2∩CUBE) > 96%`，但 MTE2 仍主导且存在三层结构性浪费：
  1. **`baseK=64` 碎片 `DataCopy(Nd2Nz)` 致有效带宽塌陷**：无论 L1 余量多大，B 始终按 `64×128×2B = 16 KB` 切碎搬运；尤其在 **NT（`x2` 物理 `[N,K]`）** 布局下，每行仅读 `64×2B = 128 B` 跨步短突发，导致 `1×1024×4096 NT` 有效读带宽仅 `21.2 B/cyc`（MTE2 达 `395,824 cycles`）。
  2. **单 A 面板驻留致方阵 B 反复回读**：`512³ NN` 每次仅驻留 1 个 `128×512` A 条带（128 KB），4 个 M 块迫使 512 KB 的 B 从 GM 重读 **4 遍**（总读 2.5 MB，MTE2 `133,556 cycles`）。
  3. **内层除模 + 组首装载错序 + 盲目放大 `bKTile` 的启动空等**：面板索引使用运行期 `/`、`%` 消耗标量；PA 双面板若按 `A0→A1→B0→B1` 发射会把 `g0` 首块 Cube 堵在 `A1` 之后；而对 `mCnt=1` 且 `nCnt` 较小的 Cube 敏感 shape（如 `127×512×512`），`bKTile=512`（128 KB）让 Cube 开局空等 **4,690 cycles** 才发首条 `MMAD`。

## 2. 优化过程与关键改动

1. **自适应大 `bKTile` 双缓冲整面板 `Nd2Nz` + 零除模增量切片**：
   - 在 `A-KFull` 且 L1 余量充足时，将单次 B 面板搬运 K 深度由 `baseK=64` 放大至 L1 双缓冲可容纳的最大 `baseK` 倍数 `bKTile`（如 `64×768×768` 取整 K `768` 双缓冲 `2×192 KB`、`1×1024×4096 NT` 取 `512` 使 NT 行突发由 128 B 放大至 **1,024 B**、`1024³` 取 `256` 使 DMA 粒度放大 4×），并支持跨 `nBlk` 无缝预取。
   - L1→L0B 阶段按 `baseK=64` 切窗取块（NT 按偏移 `sub*baseK*baseN`，NN 按 `LoadData2DParamsV2::mStartPosition = (sub*baseK)/16`），内层用增量计数器 `j/sub/g` 彻底清除 5 处运行期 `/`、`%`。
2. **PA 双 A 面板分组驻留（`G=2`）+ 修正组首 `A0→B0→A1→B1` 发射序**：
   - 当 `mCnt ≥ 2` 且 `2*A_strip + 2*B_fullK ≤ 512 KB`（如 `512³ NN`：`2×128 KB + 2×128 KB = 512 KB` 精确满配 `effBaseN=128`）时，一次驻留 2 个 A 条带，内层对每个双缓冲整 K B 面板连续复用计算 `g=0` 与 `g=1`，将 B 重读由 4 遍压为 **2 遍（总读 2.5 MB→1.5 MB，−40%）**。
   - 关键时序修正：组首 MTE2 发射序必须为 **`A0 → B0 → A1 → B1`**（而非 `A0 → A1 → B0 → B1`），使 `WaitFlag(A0, B0)` 最早解阻塞、`g0` 立刻启动 Cube，将 `A1` 与 `B1` 的 DMA 隐藏在 `g0` 计算窗口内。
3. **小 `nCnt` 启动延迟 `bKTile` 封顶（避开 U 型退化区）**：
   - 当 `mCnt==1 && m>=64 && !trX2` 时：单输出块（`nCnt==1`，如 `128³`）保持 `bKTile=baseK=64` 让次片与首条 `MMAD` 重叠；小 `nCnt` 且 `K≤512`（`nCnt≤4`，如 `127×512×512`）将 `bKTile` 封顶为 **`256`**（实测 `512` 空等首块、`128` 分块过多 MTE2 反弹、`256` 处于 U 型谷底最优）。

```cpp
// Before：按 baseK=64 切碎搬运 B（16 KB/次，NT 仅 128 B/行），且单 A 驻留重读 B mCnt 遍
for (uint32_t mBlk = 0; mBlk < mCnt; ++mBlk) {
    LoadAStrip(a1, mBlk * baseM, 0, curM, K);
    for (uint32_t nBlk = 0; nBlk < nCnt; ++nBlk)
        for (uint32_t kBlk = 0; kBlk < kCnt; ++kBlk)
            LoadBTile(b1[kBlk & 1], nBlk * baseN, kBlk * 64, curN, 64); // 碎片事件
}

// After-A：大 bKTile 双缓冲 + 小 nCnt 启动延迟封顶（零除模增量 j/sub）
if (mCnt == 1U && !trX2 && m >= 64U) {
    if (nCnt == 1U)                bKTile = baseK;                      // 128^3 避免首块空等
    else if (nCnt <= 4U && k<=512) bKTile = (bKTile > 256U) ? 256U : bKTile; // U 型折中 256
}

// After-B：PA 双 A 面板（512^3）组首严格按 A0 -> B0 -> A1 -> B1 发射，隐藏 A1/B1
LoadAStrip(a1S0, mOff0, 0, curM0, k);  SetFlag<MTE2_MTE1>(EV_A0);
LoadBPanel(b1S0, 0,     0, curN0, k);  SetFlag<MTE2_MTE1>(EV_B0);       // B0 必须先于 A1！
LoadAStrip(a1S1, mOff1, 0, curM1, k);  SetFlag<MTE2_MTE1>(EV_A1);
LoadBPanel(b1S1, effBN, 0, curN1, k);  SetFlag<MTE2_MTE1>(EV_B1);
WaitFlag<MTE2_MTE1>(EV_A0); WaitFlag<MTE2_MTE1>(EV_B0);                 // 立即启动 g0 Cube
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）独立串行 `CAMODEL_LOG_PATH` 采集，`camodel_pipeline.py` 解析 `total_cycles`；`-O3 -ffunction-sections`。

| 用例 (M×K×N, layout) | 优化前基线 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `64×768×768 NN` | 71,265 | **56,425** | **1.26×** | `bKTile=768` 整 K 双缓冲，MTE2 `61,784→48,914`（−20.8%） | PASS |
| `512×512×512 NN` | 148,018 | **112,925** | **1.31×** | PA `G=2`（`A0→B0→A1→B1`, `effBaseN=128`），MTE2 `133,556→65,257`（−51.1%） | PASS |
| `1024×1024×1024 NN` | 1,029,673 | **819,162** | **1.26×** | `bKTile=256` 双缓冲（+异步 FIXP），MTE2 `938,891→786,389` | PASS |
| `1×1024×4096 NT` | 442,728 | **314,152** | **1.41×** | `bKTile=512`（1024 B/行突发），MTE2 `395,824→306,787`（**27.35 B/cyc**） | PASS |
| `127×512×512 NN` | 39,403 | **34,950** | **1.13×** | `bKTile=256` U 型折中，MTE2 `32,510→27,818`（复跑零抖动） | PASS |

- **专项对照实验实测证据**：
  - `512³ NN` 演进阶梯：基线 `148,018` → 仅大 `bKTile` `135,522`（MTE2 `107,458`）→ PA2 错序 `A0→A1→B0→B1` + `effBaseN=112` `127,172`（MTE2 `64,730`，160 次 MMAD）→ PA2 `A0→B0→A1→B1` + `effBaseN=128` **`112,925`**（128 次 MMAD，单步再降 `14,247 cycles`）。
  - `127×512×512 NN` `bKTile` U 型三档对照：`bKTile=512`（4 块）总耗 `36,073`（MTE2 `26,014`，首块空等 `4,690 cyc`）→ `bKTile=128`（16 块）总耗反升至 **`36,199`**（MTE2 反弹至 `29,421`）→ `bKTile=256`（8 块）总耗 **`34,950`**（最优）。
  - `128×128×128 NN`（`nCnt=1`）：`bKTile=128` 为 `8,699` → 封顶 `bKTile=64` 降至 **`8,238`**。

## 4. 适用边界与副作用

- **适用范围**：Kirin9030 无 L2 下的中大 fp16 NN/NT GEMM；NT 布局（K 为连续内维）下放大 `bKTile` 对行突发带宽提升尤为显著（可逼近 27.35 B/cyc 接近 28 B/cyc 上限）；`M≥256` 且 `2*A + 2*B_fullK ≤ 512 KB` 的方阵/近方阵显著受益于 PA `G=2`。
- **退化条件与反例边界**：
  - **短 `nCnt` 盲目拉大 `bKTile` 反劣化**：当总 tile 数少且 Cube 耗时接近或大于后续 MTE2 时（如 `127×512×512`、`128³`），过大 `bKTile` 拉长首块冷启动延迟，过小 `bKTile` 又放大 `Nd2Nz` 分块开销，需按 U 型折中封顶。
  - **PA2 组首发射顺序敏感**：将 `A1` 排在 `B0` 之前会人为增加一整条 A 条带的串行等待（实测损失 ~14k cycles）；若 `effBaseN` 收缩导致 `N` 块数上升（如 `512/112=5` 对比 `512/128=4`），会额外引入 +25% `MMAD` 与 `MTE1` 次数。
- **额外代价**：PA2 独立成冷路径自由函数，需在无 bias、非尾块且容量精确满足 `≤512 KB` 时启用；大 `bKTile` 的 NN 切窗要求 `bKTile` 与 `baseK` 对齐至 16 的倍数。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
