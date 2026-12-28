---
doc_type: case_record
case_id: 20261215-dav3113-matmul_s8-l0c_double_buffer_fixpipe
op: MatmulS8
chip: Kirin9030
npu_arch: dav3113
dtype: int8
shape_pattern: fixpipe_bound_and_medium_gemm
primary_bottleneck: fixpipe
secondary_bottlenecks: [sync, cube]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：MatmulS8 — 全模式双 32 KB L0C 乒乓写回与窄列写突发，写回主导与中等 GEMM 降 31.3%～51.0%

## 1. 场景与瓶颈现象

- **测试规格**：纯整数矩阵乘 `y[M,N] = x1[M,K] @ x2[K,N]`（NN，`int8 × int8 → int32`，精度 `atol=0, rtol=0, mismatch=0`），单 AICore（`Kirin9030 / DAV_3113`，Cube 基础 API：`DataCopy(Nd2Nz)` + `LoadData(2D V2)` + `Mmad` + `DataCopy(CO1→GM, NZ2ND, NoQuant)`）；L0C 总容量 `64 KB`（`16,384` 个 `int32` 元素）。
- **优化前瓶颈**：
  - 在完成 L1 面板缓存消除 MTE2 饥饿后，中等规模与短 K 大输出矩阵暴露出明显的 **FIXP（L0C→GM 写回）与 Cube 串行瓶颈**：
    - `2048×2048×32`（输出 `16 MB int32`）：`128×128×32` 单 L0C 占满 `64 KB`，**FIXP 占比 93.0%**，实测 `653,445 cycles`，每个输出块必须等 `Mmad` 完成后再 `DataCopy(CO1→GM)`、写完后再启动下一块 `Mmad`；
    - `512×512×512`：`128×128×128` 单 L0C 下 CUBE（38.5%）与 FIXP（44.4%）无法重叠，总耗时 `86,145 cycles`；
    - `1024×1024×1024`：`112×128×128` 单 L0C 占用 `56 KB > 32 KB`，FIXP 占 32.7%（`156,715 cycles`）在每个输出块末尾与下一块 Cube 串行。

## 2. 优化过程与关键改动

1. **全模式自适应双 32 KB L0C 乒乓写回（`nbufC = 2`）**：
   - 将 `64 KB` L0C 均分为两块 `32 KB` 槽位（偏移 `0` 与 `32768 B`，均满足 `Mmad` 对 L0C 目的地址 `1024 B` 对齐约束）。
   - 在 kernel `Init()` 中判断 `AlignUp16(baseM) * Min(AlignUp32(baseN), nChunkCap) <= 8192`（即单块输出 `≤ 32 KB`）：满足即启用 `nbufC = 2` 与双 `FIX_M`/`M_FIX` 事件号（`EV_FIX_0 = 0`, `EV_FIX_1 = 1`），跨输出块按单调递增 `cBlockIdx & 1U` 交替执行 `Mmad` 与 `WriteBack`，实现上一块 `DataCopy(CO1→GM)` 与下一块 `Mmad` 全程重叠；超 `32 KB` 时无缝退回单缓冲 `nbufC = 1`，无需改动 Host-Device Tiling 接口契约。
   - 将 `SetFixpipeNz2ndFlag(1U, 0U, 0U)` 提至入口仅配置一次，减少高频写回下的标量发射。
2. **Tiling 选型纳入 L0C 双缓冲重叠与写回形态优化**：
   - 成本模型对 `Align16(baseM) * Align32(baseN) * 4 <= 32768` 的候选按 `max(cube, fixp)` 建模（单缓冲按串行相加），自动将 `512³` 切换至 `128×64×128`（`32 KB` 双 L0C）、`1024³` 切换至 `48×128×128`（`24 KB` 双 L0C + 3 面板 PB）、`2048×2048×32` 切换至 `256×32×32`（`32 KB` 双 L0C，`nSize=32` 窄列高行写突发使 `16 MB` 写回等效带宽跃升至 `~52 B/cyc`）。
   - 配套开启 NPU 编译 `-O3`（原 `-O2`）与 `AlignUp` 位运算化。

```cpp
// Before：64 KB 单 L0C，每个输出块 Mmad 与 DataCopy(CO1->GM) 严格串行
WaitFlag<HardEvent::FIX_M>(EV_FIX);
KLoop(m0, n0, nDone, validM, validK0, nCalc);     // 写固定 L0C[0..64KB)
SetFlag<HardEvent::M_FIX>(EV_FIX);
WaitFlag<HardEvent::M_FIX>(EV_FIX);
WriteBack(m0, n0 + nDone, validM, nWrite);        // 写完前下一块不能开始 Mmad
SetFlag<HardEvent::FIX_M>(EV_FIX);
```

```cpp
// After：单块 <= 32 KB 时全模式自动启用双 32 KB L0C 乒乓，Mmad 与 FIXP 写回重叠
const uint32_t cBuf = (nbufC == 2U) ? (cBlockIdx & 1U) : 0U;
const int32_t evFix = (cBuf == 0U) ? EV_FIX_0 : EV_FIX_1;
WaitFlag<HardEvent::FIX_M>(evFix);
KLoop(m0, n0, nDone, validM, validK0, nCalc, cBuf);   // 写 L0C[cBuf * 32768]
SetFlag<HardEvent::M_FIX>(evFix);
WaitFlag<HardEvent::M_FIX>(evFix);
WriteBack(m0, n0 + nDone, validM, nWrite, cBuf);      // 写回槽 0 时，下一轮直接 Mmad 槽 1
SetFlag<HardEvent::FIX_M>(evFix);
++cBlockIdx;
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）camodel `total_cycles`（单次串行采集，NPU `-O3`），优化前为单 L0C 面板缓存版（`-O2`）；全量 73 条功能/白盒/校验用例（45 仿真 + 28 校验拒绝）100% PASS。

| 用例 (M×N×K) | 优化前 (配置 / cycles) | 优化后 (配置 / cycles) | 加速比 | 关键变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `2048×2048×32` | `128×128×32` m0 / **653,445** | `256×32×32` m4g8PA / **320,197** | **2.04×** (−51.0%) | 双 32 KB L0C 乒乓 + `nSize=32` 高带宽写突发，16 MB 写回等效 ~52 B/cyc | PASS (`mismatch=0`) |
| `512×512×512` | `128×128×128` m4g4PB / **86,145** | `128×64×128` m4g4PA / **47,478** | **1.81×** (−44.9%) | 消除 CUBE(38.5%) 与 FIXP(44.4%) 串行，A-Full + 双 L0C 全重叠 | PASS (`mismatch=0`) |
| `511×512×512` | `128×128×128` m4g4PB / **86,073** | `128×64×128` m4g4PA / **47,452** | **1.81×** (−44.9%) | 非对齐 M 尾块同幅提速 | PASS (`mismatch=0`) |
| `1024×1024×1024` | `112×128×128` m4g2PB / **479,876** | `48×128×128` m4g3PB / **329,843** | **1.45×** (−31.3%) | 双 24 KB L0C 乒乓叠加 3 面板 PB 降 GM 读（5.24→4.19 MB） | PASS (`mismatch=0`) |
| `1009×1024×1024` | `112×128×128` m4g2PB / **478,394** | `48×128×128` m4g3PB / **329,127** | **1.45×** (−31.2%) | 非对齐 M 尾块同幅提速 | PASS (`mismatch=0`) |
| `1023×1024×1024` | `112×128×128` m4g2PB / **479,732** | `48×128×128` m4g3PB / **329,789** | **1.45×** (−31.3%) | 非对齐 M 尾块同幅提速 | PASS (`mismatch=0`) |

## 4. 适用边界与副作用

- **适用范围**：`dav3113`（及具备 L0C 的同代组架构）单核 Cube GEMM 算子，尤其适合 **FIXP 写回占比 ≥ 25%** 的短 K 大输出矩阵（如 `2048×2048×32`）以及中大型多输出块 GEMM；跨代至无 L0C 的架构不可直接套用。
- **退化条件（实测反例边界）**：
  - **单 tile 微小 shape 固定事件开销上升**：在仅 1 个输出块、总耗时 `≤ 6,700 cycles` 的极小用例上（`16×16×32` `2,674 → 3,952` +47.8%、`32×32×32` `2,733 → 3,951` +44.6%、`64×64×64` `2,996 → 4,017` +34.1%、`128×128×128` `5,771 → 6,634` +15.0%），双 L0C 事件预置/回收序列带来约 `900~1,280 cycles` 固定开销（A/B 实测 `-O2` 下 `16×16×32` 为 `3,653` 仍高 36.6%，`-O3` 布局仅占 299 cycles）。若极小 shape 门禁敏感，应在 `totalOutputBlocks == 1` 时跳过第二路 `EV_FIX_1` 事件或强制 `nbufC = 1`。
  - **过窄 `baseM`/`baseN` 的计算与写回权衡**：将 L0C 减半会缩小单块输出面积，须配合 Tiling 模型平衡 MTE2 复用次数（如 `baseM=48` 增加 `mCnt`），不可无条件拆小块。
- **额外代价**：epilogue 必须按 `nbufC` 回收全部已预置 `FIX_M` 事件（`EV_FIX_0` 及 `nbufC==2` 时的 `EV_FIX_1`），防止硬件事件泄漏。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
