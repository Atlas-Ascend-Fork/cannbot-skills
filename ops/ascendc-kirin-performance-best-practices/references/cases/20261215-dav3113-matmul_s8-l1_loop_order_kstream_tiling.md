---
doc_type: case_record
case_id: 20261215-dav3113-matmul_s8-l1_loop_order_kstream_tiling
op: MatmulS8
chip: Kirin9030
npu_arch: dav3113
dtype: int8
shape_pattern: large_gemm_and_deep_k
primary_bottleneck: mte2
secondary_bottlenecks: [memory-capacity, sync]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulS8 — 驻留环序修正、L1 kStream `<8 KB` 合并阈值与统一物理 Tiling，大/深 K GEMM 再降 24.6%～56.9%

## 1. 场景与瓶颈现象

- **测试规格**：纯整数矩阵乘 `y[M,N] = x1[M,K] @ x2[K,N]`（NN，`int8 × int8 → int32`，`atol=0, rtol=0, mismatch=0`），单 AICore（`Kirin9030 / DAV_3113`，L1 可用预算 `508 KB`，无 L2 Cache）。聚焦大矩阵与深 K 场景：`2048³`、`1024×2048×1024`、`2048×512×1024`、`256×1024×2048`、`512×512×2048`、`16×2048×2048`、`128×1024×1024`。
- **优化前瓶颈**：
  - 虽已有面向部分中等 shape 的 L1 面板缓存，但上述 6 条超大/深 K 用例仍落回传统 `A-KFull` / `B-KFull` 或单缓冲面板路径，**MTE2 占比高达 98.0%～99.2%**：
    1. **`A-KFull` 外内环序颠倒导致驻留完全失效**：`A-KFull` 路径误将 `nBlk` 放在 `mBlk` 外层，导致每个 `nBlk` 都重装整条 `A[mBlk, 0:K]` 面板；`2048³` 实际读入 `128 MB`（`64 MB A + 64 MB B`，理论只需 `A` 读 `4 MB`），实测 `5,486,190 cycles`；`1024×2048×1024` 读入 `32 MB` 耗时 `1,545,755 cycles`；
    2. **形状白名单割裂选型**：原 Tiling 仅对少数历史失败形状硬编码开启面板缓存，`1024×2048×1024` / `2048×512×1024` 未能自动受益；
    3. **流式 L1 分块受 L0 `baseK` 绑定 & 单缓冲面板重叠缺失**：`512×512×2048` 选 `48×64×256 m4g3PB` 塞满 L1 被迫单缓冲 A（CUBE/MTE2 重叠仅 5.7%）；`2048³` 取大 `baseM` 时 `baseK` 受 L0A 限制降至 `64`，流式 B 单分片偏小。

## 2. 优化过程与关键改动

1. **修正 `A-KFull` 外内环序**：
   - 将 `A-KFull`（`l1Mode=1`）改为 **`mBlk` 外层、`nBlk` 内层**：每个 `mBlk` 仅 `LoadAPanel` 一次并在 L1 驻留，遍历全部 `nBlk` 复用后再释放 `evARes`；`B-KFull`（`l1Mode=2`）保持 `nBlk` 外层、`mBlk` 内层，彻底消除驻留侧重复 GM 读。
2. **L1 流式大块 `kStream` 解耦与 `< 8 KB` 合并阈值**：
   - 当流式侧单分片字节数 `< 8 KB`（处于 MTE2 低带宽碎片档）时，利用 L1 剩余预算放大 `kStream = kMult * baseK` 一次 `Nd2Nz` 搬入，内层再按 `baseK` 切片 `LoadData` 到 L0；L0A/L0B 槽位按连续全局 `kStep & 1U` 独立乒乓（与 L1 chunk 槽解耦），chunk 末片 `LoadData` 发出后才 `SetFlag<MTE1_MTE2>` 释放 L1 槽。
   - **关键阈值修订**：当流式分片本身已 `≥ 8 KB`（进入中高带宽档）时保持 `kMult = 1`，避免放大 `kStream` 至等于整 `K` 而退化为单 chunk 串行。
3. **淘汰硬编码白名单，升级统一物理建模 Tiling 搜索 + `M6-PB` 首面板早启动**：
   - 删除固定形状白名单，统一在全网格上联合搜索 `mode ∈ {0, 1, 2, 3, 4(PB/PA)}`；
   - 成本模型按实测锚点校准：计入真实 GM 读量、单事件粒度分档带宽、窄条带 B 面板实际带宽（`~12.5 B/cyc`）、单 chunk（`kStream == K`）无重叠惩罚、面板缓存单缓冲（`nbufA==1`/`nbufB==1`）串行惩罚以及双 32 KB L0C 乒乓重叠；
   - `M6-PB` 组头先发 `B[0]` + `A[0]` 再发 `B[1..panels-1]`，首行按需逐面板 `WaitFlag`，让首块计算与后续 B 面板加载重叠。

```cpp
// Before：A-KFull 误将 nBlk 放外层，A[mBlk] 在每个 nBlk 都被重复从 GM 搬入
for (uint32_t nBlk = 0U; nBlk < nCnt; ++nBlk) {
    for (uint32_t mBlk = 0U; mBlk < mCnt; ++mBlk) {
        LoadAPanel(a1Off, m0, validM, K);   // 重复读 nCnt 次！
        // 流式 B 按 baseK（受 L0 限制）逐小片搬运
    }
}
```

```cpp
// After：A-KFull 改为 mBlk 外层一次驻留 + 仅对 <8KB 碎分片放大 L1 kStream + L0 全局 kStep 乒乓
const uint32_t kMult = (bChunkBytes < 8192U)
    ? Min(kCnt, Max(1U, (L1_BUDGET - aPanelBytes) / (2U * bChunkBytes)))
    : 1U;
for (uint32_t mBlk = 0U; mBlk < mCnt; ++mBlk) {
    WaitFlag<HardEvent::MTE1_MTE2>(evARes);
    LoadAPanel(a1Off, m0, validM, K);       // 仅搬一次，全 nBlk 复用
    SetFlag<HardEvent::MTE2_MTE1>(evARes);
    WaitFlag<HardEvent::MTE2_MTE1>(evARes);
    for (uint32_t nBlk = 0U; nBlk < nCnt; ++nBlk) {
        // KLoop 外层按 kStream 双缓冲预取 B chunk，内层按 baseK 切片，L0 按全局 kStep&1 乒乓
    }
    SetFlag<HardEvent::MTE1_MTE2>(evARes);
}
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`（单次串行采集，NPU `-O3`），优化前为原面板缓存初版（`-O2`）；全量 73 条功能/白盒/校验用例与 25 条性能用例 100% PASS（`mismatch=0`）。

| 用例 (M×N×K) | 优化前 (配置 / cycles) | 优化后 (配置 / cycles) | 加速比 | 关键变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `1024×2048×1024` | `128×128×128` m1 / **1,545,755** | `48×128×128` m4g3PB / **666,569** | **2.32×** (−56.9%) | 统一搜索自动切入 3 面板 PB + 双 L0C，GM 读 32 MB → 8.4 MB | PASS (`mismatch=0`) |
| `256×1024×2048` | `128×128×128` m1 / **344,790** | `128×128×128` m1 / **209,456** | **1.65×** (−39.3%) | 同 tile 仅修 A-KFull 环序即消 A 面板 8× 重复读（8→4.7 MB） | PASS (`mismatch=0`) |
| `2048×2048×2048` | `128×128×128` m1 / **5,486,190** | `240×32×64` m1 / **3,544,321** | **1.55×** (−35.4%) | 修环序 + 大 `baseM=240` + `kStream` + 双 L0C，GM 读 128 MB → 42 MB | PASS (`mismatch=0`) |
| `2047×2048×2048` | `128×128×128` m1 / **5,484,743** | `240×32×64` m1 / **3,549,673** | **1.55×** (−35.3%) | 非对齐 M 尾块同幅提速 | PASS (`mismatch=0`) |
| `2048×512×1024` | `128×128×128` m2 / **471,833** | `64×128×128` m4g2PB / **344,145** | **1.37×** (−27.1%) | 统一搜索切入 2 面板 PB + 双 L0C，GM 读 9 MB → 4.7 MB | PASS (`mismatch=0`) |
| `512×512×2048` | `48×64×256` m4g3PB / **317,770** | `208×64×64` m1 / **239,499** | **1.33×** (−24.6%) | 避开单缓冲 A 串行（原重叠 5.7%），A 驻留 + B 双缓冲全重叠，GM 读保持 4.2 MB | PASS (`mismatch=0`) |
| `16×2048×2048` | `16×128×128` m1 / **179,571** | `16×256×64` m1 / **158,247** | **1.13×** (−11.9%) | 修环序 + 窄条带带宽校准选更宽 `baseN=256` | PASS (`mismatch=0`) |
| `128×1024×1024` | `128×128×128` m4g1PA / **66,967** | `128×128×128` m1 / **63,984** | **1.05×** (−4.5%) | `<8 KB` 阈值防单 chunk 退化（未加阈值时曾劣化至 92,658） | PASS (`mismatch=0`) |

## 4. 适用边界与副作用

- **适用范围**：`dav3113` 无 L2 架构下所有 MTE2 受限的 Cube GEMM（含整矩阵放不下 L1 的大矩阵、深 K 矩阵与窄长矩阵）。
- **退化条件与实测反例**：
  - **`kStream` 合并的 `< 8 KB` 硬阈值反例**：在 `128×1024×1024`（`128×128×128 m1`，单分片已 `16 KB ≥ 8 KB`）上，若仍放开 `kMult` 将 `kStream` 放大到等于整 `K=1024`，双缓冲预取退化为单 chunk 串行，实测耗时反而从 `66,967` 暴涨至 **`92,658 cycles`（+38.4%）**；因为 `≥ 8 KB` 事件已进入 MTE2 中高带宽档（合并增益 `≤ 35%`），抵不过失去 L1 双缓冲重叠的损失。必须限制仅在单分片 `< 8 KB` 时放大 `kMult`。
  - **窄条带 B 面板的实际带宽折扣**：当 `baseN` 较窄且 `N` 跨步较大时，ND2NZ 搬入整 K B 面板的实际带宽显著低于理想大事件带宽（实测锚点约 `12.5 B/cyc`），成本模型若高估为 `25 B/cyc` 会误选 M6-PA/PB 导致窄矩阵次优。
  - **大 `baseM` 挤占流式 L1 预算**：如 `2048³` 选 `baseM=240`（A 占 `480 KB`）时剩余 L1 仅 `28 KB`，需同步平衡 `baseM` 带来的 `mCnt` 缩减与流式 B 单事件粒度。
- **额外代价**：L1 chunk 与 L0 切片双层循环下，L0A/L0B 槽位必须使用连续全局 `kStep & 1U`（不可在每个 chunk 内归零），且 `cmatrixInitVal` 仅在全局首步（`chunkIdx == 0 && subK == 0`）置 `true`，否则会发生跨 chunk 踩槽或累加清零错。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
