---
doc_type: case_record
case_id: 20261204-dav3113-resize_bilinear-scalar_to_vf_gather
op: ResizeBilinear
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: 2x_box_and_general_bilinear
primary_bottleneck: scalar
secondary_bottlenecks: [sync]
verify_level: sim_verified
toolchain_version: CANN 9.2.0 (mobile-station)
---

# Case：ResizeBilinear — 标量预取链改 VF Gather + PipeBarrier 改精细同步，5 例门禁全达标（15.5%～62.7%）

## 1. 场景与瓶颈现象

- **测试规格**：Kirin9030 / `DAV_3113`，单核，CANN 9.2.0 mobile-station camodel Simulator，仅 `uint8`，RegBase（SIMD/RegBase，`__VEC_SCOPE__` + `RegTensor`），逐字节精度 `atol=0 / rtol=0`。
- **5 条门禁 case + 1 条诊断 case**：

| case | 输入 → 输出 | 路径 | 首版基线 `total_cycles` | 门禁目标（×0.9） |
|---|---|---|---:|---:|
| P1 | 16×16 → 8×8 | B2 精确 2x 盒式 | 15,012 | 13,510 |
| P2 | 64×64 → 128×128 | B3 通用双线性 | 2,106,586 | 1,895,927 |
| P3 | 299×299 → 300×300 | B3 通用双线性 | 10,881,124 | 9,793,011 |
| P4 | 112×640 → 224×320 | B3 通用双线性 | 8,648,972 | 7,784,074 |
| P6 | 720×1280 → 360×640 | B2 精确 2x 盒式 | 12,883,318 | 11,594,986 |
| P5 | 1080×1920 → 720×1280 | B3 诊断，不参与门禁 | 59,615,661（partial） | — |

- **优化前瓶颈（优化前首版）**：
  - **主瓶颈为 `scalar`**：`scalar_issue` 达 1.14M～1.51M，`blocked/issue` 0.57～0.67；P1 的标量 opcode 中 `BAR` 4,221、`ADD` 3,226、`CMP` 2,790、`SET_FLAG` 1,959，直接反映 `PipeBarrier<PIPE_ALL>` 与逐元素标量链。
  - **B2 路径**：每像素 4 次 `GetValue`（a/b/c/d）→ 标量 `ADD` 串行链 → `SetValue`，标量发射被依赖链卡住。
  - **B3 路径**：逐像素标量权重乘加（`MUL`/`ADD`/`LD_XD_XN` 为 top opcode），水平/垂直两段都在标量侧完成。
  - **同步**：`PipeBarrier<PIPE_ALL>` 作为全流水栅栏，MTE2/V/MTE3 之间缺少精细重叠；次瓶颈为 `sync`。

## 2. 优化过程与关键改动

多轮迭代后保留 **R3 候选 `CAND-R3-B2GATHER-O3`**；前 3 轮中的 R2 方案（Cast fallback）因未消除 B2 标量预取链而回滚，属于重要反模式记录。

### 2.1 B3 路径：标量逐像素 → VF 水平/垂直 pass + 精细同步

- 水平 pass 在 int32 域做 `p0*w0 + p1*w1`：每 64 输出像素 `4×LoadAlign + 2×Mul + 1×Add + 1×StoreAlign`。
- 垂直 pass 融合 `>>4` 截断、`Muls`、`>>16`、`Add/Adds/>>2`、`Cast` 与 `StoreAlign<DIST_PACK4_B32>`，直接输出 uint8。
- 标量侧只保留 int32 像素预取与坐标表；坐标表改 uint16，`PipeBarrier<PIPE_ALL>` 改为 `SetFlag/WaitFlag` 精细事件。
- 该路径在 R1 落地后使 B3 的 P2/P3/P4 相对首版降低约 **56%**，R2/R3 期间保持不变（交叉核对差异 <0.1%）。

```cpp
// B3 水平 pass（节选）
LoadAlign(p0Reg, p0Addr + i * VL_INT32);
LoadAlign(w0Reg, w0Addr + i * VL_INT32);
Mul(t0, p0Reg, w0Reg, mask);
LoadAlign(p1Reg, p1Addr + i * VL_INT32);
LoadAlign(w1Reg, w1Addr + i * VL_INT32);
Mul(t1, p1Reg, w1Reg, mask);
Add(hReg, t0, t1, mask);
StoreAlign<int32_t>(hAddr + i * VL_INT32, hReg, mask);

// B3 垂直 pass（节选）
ShiftRights(t0, h0Reg, 4, mask);
ShiftRights(t1, h1Reg, 4, mask);
Muls(s0, t0, b0, mask);  Muls(s1, t1, b1, mask);
ShiftRights(s0, s0, 16, mask);  ShiftRights(s1, s1, 16, mask);
Add(sumReg, s0, s1, mask);  Adds(sumReg, sumReg, 2, mask);
ShiftRights(yReg, sumReg, 2, mask);
Cast<uint8_t, int32_t, castTrait>(yU8Reg, yReg, mask);
StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(outAddr + i * VL_INT32, yU8Reg, mask);
```

### 2.2 B2 路径：标量 GetValue/SetValue → VF Gather（R3 关键改动）

- **Before（R0/R1/R2 反复证伪的标量链）**：每像素 4 次 `GetValue` + 标量加法 + `SetValue`；R2 尝试用 Cast `ZERO/ONE` 前后半分离，但仍未消除标量预取，P1/P6 反而回归。
- **After（R3）**：一次性构建 even/odd 索引 `[0,2,...,254]` / `[1,3,...,255]`，用 `Gather<uint16_t, uint8_t, uint16_t>` 从 UB 的 uint8 源行按索引离散收集 a/b/c/d 到 `RegTensor<uint16>`，VF 内完成 `Add/Adds/ShiftRights`，标量侧只做轻量 `uint16→uint8` 转换（2 ops/pixel），同步用 4 对 `SetFlag/WaitFlag`（`MTE2_V` / `V_S` / `S_MTE3` / `MTE3_MTE2`）。

```cpp
// After (R3 B2): VF Gather 直接按索引从 UB uint8 源收集，不经标量预取中转
LoadAlign(evenIdxReg, evenIdxAddr);   // [0,2,...,254]
LoadAlign(oddIdxReg, oddIdxAddr);     // [1,3,...,255]
Gather<uint16_t, uint8_t, uint16_t>(aReg, srcRow0Addr, evenIdxReg, mask);
Gather<uint16_t, uint8_t, uint16_t>(bReg, srcRow0Addr, oddIdxReg, mask);
Add(sum0Reg, aReg, bReg, mask);
Gather<uint16_t, uint8_t, uint16_t>(cReg, srcRow1Addr, evenIdxReg, mask);
Gather<uint16_t, uint8_t, uint16_t>(dReg, srcRow1Addr, oddIdxReg, mask);
Add(sum1Reg, cReg, dReg, mask);
Add(totalReg, sum0Reg, sum1Reg, mask);
Adds(totalReg, totalReg, (uint16_t)2, mask);
ShiftRights(resultReg, totalReg, (int16_t)2, mask);
StoreAlign<uint16_t>(resultAddr, resultReg, mask);
// 同步: SetFlag/WaitFlag<MTE2_V/V_S/S_MTE3/MTE3_MTE2> 4 对
```

- **R3 效果**：B2 的 P6 `scalar_issue` 由 R1 的 1,135,526 降至 971,110（-14.4%），`total_cycles` 由 R1 的 12,733,579 降至 4,801,123（-62.3%）；P1 由 R2 的 17,954 降至 12,689（PASS）。

## 3. 量化收益与精度验证

> 采集口径：camodel `total_cycles`（首事件→末事件），warmup=0、formal=1，单次运行；无影响性能口径的非默认编译选项。

同基线 camodel 仿真（`Kirin9030`）：

| 用例 | 基线 (cycles) | 目标 (cycles) | 优化后 (cycles) | 相对基线降幅 | 关键流水指标变化 | 精度校验 |
|------|-------------:|-------------:|---------------:|-------------:|----------------|---------|
| P1 (16×16→8×8) | 15,012 | 13,510 | 12,689 | **15.5%** | B2 VF Gather 上线；scalar_issue 12,369 与 R1 持平，靠 O3 精细同步达标 | PASS |
| P2 (64×64→128×128) | 2,106,586 | 1,895,927 | 922,192 | **56.2%** | B3 scalar_issue 主导；B3 路径不变 | PASS |
| P3 (299×299→300×300) | 10,881,124 | 9,793,011 | 4,750,433 | **56.3%** | B3 mixed；与 R1 差异 <0.1% | PASS |
| P4 (112×640→224×320) | 8,648,972 | 7,784,074 | 3,779,033 | **56.3%** | B3 mixed；与 R1 差异 <0.1% | PASS |
| P6 (720×1280→360×640) | 12,883,318 | 11,594,986 | 4,801,123 | **62.7%** | B2 Gather 消除 GetValue→ADD 串行链；non-issue 由 88.5%→72.5% | PASS |
| P5（诊断） | 59,615,661 (partial) | — | 46,760,069 | — | B3 诊断，不参与门禁 | 通过 |

- **汇总**：门禁 5/5 PASS，达标率 100%；P1 最小余量 821 cycles，确定性仿真无翻转风险。
- **精度**：5 条门禁 case 全部 `verify_result.py` exact match，0 mismatch；`atol=0 / rtol=0`，golden/阈值未改。
- **同步**：B3/B2 均改为 4 对 `SetFlag/WaitFlag`；R3 P6 残余 non-issue 72.5% 为行间 WaitFlag 同步等待，但总 cycles 已远低于目标。

## 4. 适用边界与副作用

- **适用范围**：Kirin9030 / `dav3113`、`uint8`、单核 ResizeBilinear；B2 精确 2x 盒式下采样与 B3 通用定点双线性均验证。其他代际/其他 dtype 需重新核对 VF Gather、`DIST_PACK4_B32` 与事件支持。
- **退化条件与代价**：
  - **小 shape P1**：VF Gather 有固定开销（index buffer 构建 256 ops、`LoadAlign 256B` 仅用 16B、约 12 VF ops/128 像素），P1 比 R1 的 12,065 高 5.2%，但凭 O3 同步收益仍达标（≤13,510）。
  - **P6**：B2 大 shape 的剩余瓶颈为 4 对 WaitFlag 行间同步（non-issue 72.5%）；若继续优化需减少同步对数或加行间双缓冲，属 `sync` 分册后续方向。
  - **反模式**：R2 的 Cast `ZERO/ONE` fallback 不能消除 B2 标量预取链，且带来 VF/sync/buffer 开销膨胀，P1=17,954、P6=20,494,186 均未达标；复现时不要复用该路线。
  - **B2/B3 隔离**：B2 的 Gather 修改不影响 B3 code path（P2/P3/P4 与 R1 差异 <0.1%），可按分支独立回退/归因。
- **额外代价**：even/odd 两个 uint16 索引 buffer（各 256B）、uint16 结果 buffer；4 个事件 ID；无 workspace、无额外 GM 往返。

## 5. 升格记录

- **升格状态**：`已并入 ../bottlenecks/scalar/technique-eliminate_scalar_setvalue_reorder.md`（对应条件 B2：静态偶/奇索引 + VF `Gather` 变体及小 shape 固定开销边界）；其「`PipeBarrier<PIPE_ALL>` → 精细 `SetFlag/WaitFlag`」部分待在 [sync/guide.md](../bottlenecks/sync/guide.md) 独立升格。
