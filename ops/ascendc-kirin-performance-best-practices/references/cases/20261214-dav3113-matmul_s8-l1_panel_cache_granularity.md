---
doc_type: case_record
case_id: 20261214-dav3113-matmul_s8-l1_panel_cache_granularity
op: MatmulS8
chip: Kirin9030
npu_arch: dav3113
dtype: int8
shape_pattern: large_gemm_l1_reuse
primary_bottleneck: mte2
secondary_bottlenecks: [cube, memory-capacity, sync]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulS8 — L1 跨块面板缓存、整面板大事件搬运与 baseN 32 对齐消除 MTE2 饥饿

## 1. 场景与瓶颈现象

- **测试规格**：纯整数矩阵乘 `y[M,N] = x1[M,K] @ x2[K,N]`（NN，无 bias/scale/dequant），输入 `int8 × int8`，输出 `int32`；单 AICore（Cube 基础 API：`DataCopy(Nd2Nz)` + `LoadData(2D V2)` + `Mmad` + `DataCopy(L0C→GM, nz2ndEn=true)`）；精度口径为整型逐元素精确（`atol=0, rtol=0, mismatch=0`）。优化聚焦 7 个大/深 K 典型 shape（`512³`/`511×512×512`、`1024³`/`1009×1024×1024`/`1023×1024×1024`、`128×1024×1024`、`512×512×2048`），同时回归其余 18 个全谱用例（小 shape 至 `2048³`）。
- **优化前瓶颈**：7 例均为 **MTE2 严重主导（94.0%~98.7%）**，Cube 长期等待 GM 数据，根因叠加三层：
  1. **L1 跨输出块无复用导致 GM 重复回读**：Kirin 无 L2、L1 仅 512 KB；基线 `A-KFull` 模式仅驻留当前 `baseM×K` 的 A 面板，B 按 `baseK` 分片流式流入且每个输出行块重读一遍（`GM读 = aSize + mCnt·bSize`），`1024³` 类 shape 读量达 9.44 MB（理论下界约 2 MB）。
  2. **碎片搬运事件导致 MTE2 有效带宽塌陷 + 常量带宽模型误导 Tiling**：基线选型使用常量理论带宽估算，仅按 GM 字节数选 tile，未计入单事件粒度对有效带宽的影响。实测 `1.65~2.73 KB/事件` 吞吐仅 `6.25~6.86 B/cycle`，`8 KB/事件` 约 `12.4~12.7 B/cycle`，远低于大事件的 `20.7~25.5 B/cycle`。例如 `512³` 选 `256×64×64`（2.73 KB/事件）吞吐减半。
  3. **`dav3113` b8 转置 L0B 的 `Mmad.n` 32 对齐放大器**：`dav3113` 上 int8 L0B 转置布局要求 `Mmad.n` 为 32 的倍数；基线 Tiling 允许 `baseN % 16 == 0`（如 `512×512×2048` 选 `baseN=80`），kernel 被迫拆 32 对齐子块并补零到 96 列，产生约 +20% 冗余 B 搬运与额外 `MMAD`（1248 次）。

## 2. 优化过程与关键改动

本案例为一轮组合落地（面板缓存 + 整面板大事件 + 粒度感知选型 + `baseN % 32 == 0` + 模式隔离；其中 `128×1024×1024` 在 GM 总字节不变下单独验证了大事件粒度收益）：

1. **新增独立 L1「面板缓存」模式（PB / PA）**：
   - **PB（B 面板分组驻留 + 流式 A）**：每次在 L1 驻留 `G` 个整 K 的 B 面板（`K×baseN`），内层遍历全部 `mCnt` 个流式 A 面板（`baseM×K`），GM 读量降为 `bSize + ceil(nCnt/G)·aSize`；当 L1 预算允许时对流式侧开双缓冲（`nbuf=2`），在计算当前面板时预取下一面板。
   - **PA（A 全驻留 + 流式 B）**：适用于 `M` 较小的宽矩阵（如 `128×1024×1024`），驻留全部 A 面板、双缓冲流式搬入整 K 的 B 面板，GM 读量达 `aSize + bSize` 下界。
   - **容量与重叠权衡**：对 `1024³`（`112×128×128`），`G=3` 会占满 L1 迫使 A 面板单缓冲；改选 **`G=2` + A 面板双缓冲**（L1 占用 491 KB ≤ 508 KB 预算），兼顾 GM 降幅（9.44 MB→5.24 MB）与 CUBE/MTE2 重叠。
2. **整 K 面板一次 `DataCopy(Nd2Nz)` 大事件 + 粒度感知带宽 Tiling**：
   - 将逐 `baseK` 的小分片 `DataCopy` 改为整 K 面板一次 `DataCopy(Nd2Nz)` 搬入 L1（事件由 `1.65~8 KB` 放大至 `32~65 KB`），L1→L0 阶段通过 `LoadData2DParamsV2` 的 `mStartPosition`/`kStartPosition` 按 `baseK` 切片取块。
   - Tiling 选型废弃常量带宽假设，改按事件粒度分档估算有效吞吐并约束单事件粒度 ≥8 KB，避免为略少 GM 字节选中低粒度小块。
3. **源头硬约束 `baseN % 32 == 0`**：
   - 面板缓存路径强制 `baseN` 取 32 的倍数（`512×512×2048` 从 `176×80×64` 改 `48×64×256`），直接消除 `80→96` 补列与冗余 `MMAD`（窄 `N=16` 末块仍由 ND2NZ 自动补零、`WriteBack` 按 `validN` 写回）。
4. **L1 驻留模式编译期特化隔离**：
   - 将既有 4 种驻留模式从单函数运行时分支拆为模板特化 `ProcessLegacyT<0..3>()`，并与独立 `ProcessMode6()` 在入口分派，既降低分支耦合又保证未切换的 18 条基线用例零回归。

```cpp
// Before：A-KFull 下每个 mBlk 重复流式搬入 B 的 baseK 小分片（1.65~8 KB/事件）
for (uint32_t mBlk = 0; mBlk < mCnt; ++mBlk) {
    LoadAPanel(a1Off, m0, validM, K);                      // 仅驻留当前 A 行块
    for (uint32_t kIdx = 0; kIdx < kCnt; ++kIdx) {
        LoadBStream(kIdx * baseK, n0, validK, nCalc, nxt); // 每个 mBlk 重读整列 B，且按 baseK 切碎
        // L1->L0 + Mmad ...
    }
}
```

```cpp
// After：独立面板缓存 PB（每组驻留 G 个整 K B 面板 + 双缓冲预取整 K A 面板，32~65 KB/事件）
for (uint32_t g = 0; g < numGroups; ++g) {
    for (uint32_t j = 0; j < panels; ++j) {
        WaitFlag<HardEvent::MTE1_MTE2>(EV_M6_BASE + j);
        LoadBPanel(aRegionBytes + j * bPanelBytes, (firstN + j) * baseN, validN); // 整 K 一次搬入
        SetFlag<HardEvent::MTE2_MTE1>(EV_M6_BASE + j);
    }
    for (uint32_t j = 0; j < panels; ++j) WaitFlag<HardEvent::MTE2_MTE1>(EV_M6_BASE + j);

    // 流式 A 面板双缓冲（nbufA == 2）：先消费 prologue 预置标志再载入首面板
    WaitFlag<HardEvent::MTE1_MTE2>(EV_M6_S0);
    LoadAPanel(0, 0, Min(baseM, M), K);
    SetFlag<HardEvent::MTE2_MTE1>(EV_M6_S0);
    for (uint32_t mi = 0; mi < mCnt; ++mi) {
        const uint32_t cur = mi & 1U, nxt = (mi + 1U) & 1U;
        if (mi + 1U < mCnt) {                              // 预取下一整 K A 面板与当前计算重叠
            WaitFlag<HardEvent::MTE1_MTE2>(nxt == 0U ? EV_M6_S0 : EV_M6_S1);
            LoadAPanel(nxt * aPanelBytes, (mi + 1U) * baseM, nextValidM, K);
            SetFlag<HardEvent::MTE2_MTE1>(nxt == 0U ? EV_M6_S0 : EV_M6_S1);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(cur == 0U ? EV_M6_S0 : EV_M6_S1);
        a1Off = cur * aPanelBytes;
        for (uint32_t j = 0; j < panels; ++j) {            // 复用已驻留的 G 个 B 面板
            b1Off = aRegionBytes + j * bPanelBytes;
            ComputeM6Block(mi * baseM, (firstN + j) * baseN, validM, validN); // LoadData 按 kStartPosition 切片
        }
        SetFlag<HardEvent::MTE1_MTE2>(cur == 0U ? EV_M6_S0 : EV_M6_S1);
    }
    for (uint32_t j = 0; j < m6G; ++j) SetFlag<HardEvent::MTE1_MTE2>(EV_M6_BASE + j);
}
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`（首事件→末事件，warmup=0 / formal=1，单次运行；边缘用例已做 2 次重复性复核，差异 ≤4 cycles）；保留默认 `--cce-auto-sync` 与显式 `SetFlag/WaitFlag` 组合。CUBE 利用率取同次 `msopprof` trace 口径。

| 用例 (M×N×K) | 优化前配置 / cycles | 优化后配置 / cycles | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---|---|---|---|---|
| `512×512×512` | `256×64×64` A-KFull / **132,784** | `128×128×128` PB-G4 / **86,145** | **1.54×** (−35.1%) | GM 786→524 KB；事件 288(2.7KB)→16(32KB)；带宽 6.25→21.77 B/c；MTE2% 94.7%→28.0% | PASS (`mismatch=0`) |
| `511×512×512` | `256×64×64` A-KFull / **132,612** | `128×128×128` PB-G4 / **86,073** | **1.54×** (−35.1%) | GM 786→524 KB；事件 288→16；带宽 6.26→21.78 B/c；MTE2% 94.7%→28.0% | PASS (`mismatch=0`) |
| `1024×1024×1024` | `128×128×128` A-KFull / **774,194** | `112×128×128` PB-G2 / **479,876** | **1.61×** (−38.0%) | GM 9.44→5.24 MB；事件 1152(8KB)→96(54.6KB)；带宽 12.43→20.74 B/c；MTE2% 98.1%→52.7%，CUBE 55.1% | PASS (`mismatch=0`) |
| `1009×1024×1024` | `128×128×128` A-KFull / **767,622** | `112×128×128` PB-G2 / **478,394** | **1.60×** (−37.7%) | GM 9.44→5.24 MB；事件 1152→96；带宽 12.53→20.95 B/c；MTE2% 98.1%→52.3%，CUBE 55.3% | PASS (`mismatch=0`) |
| `1023×1024×1024` | `128×128×128` A-KFull / **773,761** | `112×128×128` PB-G2 / **479,732** | **1.61×** (−38.0%) | GM 9.44→5.24 MB；事件 1152→96；带宽 12.44→20.76 B/c；MTE2% 98.1%→52.7%，CUBE 55.2% | PASS (`mismatch=0`) |
| `128×1024×1024` | `128×128×128` A-KFull / **98,821** | `128×128×128` PA-G1 / **66,967** | **1.48×** (−32.2%) | **GM 1.18 MB 不变**；事件 144(8KB)→18(64KB)；带宽 12.69→20.82 B/c；MTE2% 94.0%→84.6%，CUBE 49.2% | PASS (`mismatch=0`) |
| `512×512×2048` | `176×80×64` A-KFull / **619,563** | `48×64×256` PB-G3 / **317,770** | **1.95×** (−48.7%) | GM 4.19 MB 不变；事件 2538(1.65KB)→82(51.2KB)；带宽 6.86→25.49 B/c；`MMAD` 1248→704；MTE2% 98.7%→51.8% | PASS (`mismatch=0`) |

- **回归验证**：其余 18 条沿用原模式的用例（经模板特化隔离）全部通过精度校验，大 shape cycles 变化在 ±0.1% 以内，小 shape（`16³`~`64³`）因分支精简还有 1.8%~2.4% 微降。
- **关键归因说明**：`128×1024×1024` 在 GM 读量完全不变时仍降 32.2%，直接证实 Kirin 无 L2 下“合并小事件为 ≥32 KB 整面板大事件”本身的带宽收益；其余大 shape 为「减 GM 字节 + 放大事件粒度（+ 去 32 对齐补列）」叠加收益。

## 4. 适用边界与副作用

- **适用范围**：
  - `dav3113`（及具备独立 L1/L0A/L0B/L0C 的同代组架构）单核 Cube GEMM 类算子，尤其适合 `M、N、K` 中等至偏大、L1 放不下整矩阵但放得下多个整 K 面板（`G·panel + streamPanel ≤ L1 预算`）的 MTE2 受限场景。
  - `baseN % 32 == 0` 约束针对 `dav3113` b8 转置 L0B 布局；其他 dtype 或目标代际硬件规格不同时须重新核对，不可直接照搬。
- **退化与约束条件**：
  - **L1 容量与流式双缓冲冲突**：当 `K` 极大导致单面板很重（如 `512×512×2048` 取 `G=3` 占 491 KB），流式侧被迫退回单缓冲，实测 CUBE 与 MTE2 重叠仅 5.7%（面板装载与计算部分串行）；通常应优先保证流式侧双缓冲，再最大化 `G`。
  - **非 MTE2 主导场景无收益**：短 K 写回主导（如 `2048×2048×32`，FIXP 占比 93.0%、MTE2 仅 0.8%）或小 shape 启动/标量主导场景不应启用面板缓存。
  - **超大 `K` 无法整面板驻留**：当 `align16(baseM)·K + align32(baseN)·K` 超过 L1 容量时无法整 K 驻留，须回退 K 分片流式模式。
- **额外代价与实现坑点**：
  - **双缓冲 prologue 标志消费坑**：流式面板双缓冲在 prologue 预置 `MTE1_MTE2`「可覆盖」标志后，首次装载前必须先 `WaitFlag<MTE1_MTE2>` 消费该标志，否则残留标志会与后续释放合并，导致预取覆写仍在被 MTE1 读取的面板而引发单块精度错。
  - **代码体积与 Tiling 契约**：模式隔离与新增面板缓存会增加 kernel 代码量，Tiling 需额外传递面板组数 `G` 与方向位（PB/PA）并在 Host 端校验 L1 预算。

## 5. 升格记录

- **升格状态**：`未升格`（`mte2` / `cube` 分册首条实测 Case；待后续在第二个算子或独立场景复现同类 L1 面板缓存与大事件粒度优化收益后，由维护者评审升格至 [mte2/guide.md](../bottlenecks/mte2/guide.md) 或 [cube/guide.md](../bottlenecks/cube/guide.md)）。
