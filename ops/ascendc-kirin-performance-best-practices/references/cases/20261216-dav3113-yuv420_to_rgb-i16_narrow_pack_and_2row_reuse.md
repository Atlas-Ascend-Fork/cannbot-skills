---
doc_type: case_record
case_id: 20261216-dav3113-yuv420_to_rgb-i16_narrow_pack_and_2row_reuse
op: Yuv420ToRgb
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: 2d_color_convert_fixedpoint_rgb_interleave
primary_bottleneck: vector
secondary_bottlenecks: [sync, mte3]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：Yuv420ToRgb — `int16` 高半字精确窄化、`DIST_UNPACK_B8` 去 `VMOV`、两行色度复用与输出双缓冲使大中图提速 2.37×～2.70×

## 1. 场景与瓶颈现象

- **测试规格**：I420（YU12）平面 `uint8` 输入 `[3H/2, W]` 转 RGB 交错 `uint8` 输出 `[H, W, 3]`，BT.601 limited range 20-bit 定点整数公式（与 OpenCV `cvtYuv42xxp2RGB8` 逐字节一致，精度要求严格 `np.array_equal` 零误差）；单 AICore（`blockNum=1`），纯 SIMD-RegBase（`VL=256 B`，`int32` 64-lane / `int16` 128-lane）+ MemBase `DataCopyPad`，不使用硬件转置指令；覆盖 `16×64` 至 `1080×1920` 共 22 个冻结性能用例及 64 条全量功能/校验用例。
- **优化前瓶颈**：DDR 物理下界仅 `4.5 B/px ÷ 28 B/cyc = 0.161 cyc/px`，而原 RegBase 基线在 `1080×1920` 达 `1,252,467 cycles`（`0.604 cyc/px`），`720×1280` 达 `567,190 cycles`（`0.615 cyc/px`），主瓶颈完全在 **Vector EX 指令数过高** 与 **输出单缓冲同步阻塞**：
  1. **每 64 像素高达 25.52 条 RVECEX 指令**（`720×1280` 共 `14,400` 个 64-px 子块，实测 `367,460` 条 `RVECEX`）：
     - **两行重复算色度**：外层按单行循环，相邻两行共享同一色度行却重复做 U/V 载入、`-128` 偏置、系数乘加与 3×`Interleave`（占 `~4.5 ops/64px`）；
     - **隐性 `RV_VMOV` 与内层 `Duplicate`**：`LoadAlign<DIST_UNPACK4_B8>` 在当前框架实现中固定伴随一条 `RV_VMOV`（720p 实测 `21,600+` 条），且 Luma 偏置 `Duplicate(YUV_BIAS)` 写在子块内层，合计 `RV_VMOV = 3.00 ops/64px`；
     - **运行时满/尾掩码分支触发 `RV_PAND`**：内层 `if (isFull)` 分支引发 `2.00 ops/64px` 的 `RV_PAND`；
     - **全链路 `int32` 64-lane 后段 + 2×`Or` 拼装**：`ShiftRights(20)` + `Cast<u8,i32,SAT>` + 2×`Or` + `Squeeze<STORE_REG>` + `StoreUnalign(AR)` 占 `9.0 ops/64px`，且 `AR` 寄存器强制按单流顺序落盘，阻断两行并行写回。
  2. **输出单缓冲致 MTE3 阻塞 ~25%**：输入已做双槽预取，但输出单槽使 `total_cycles ≈ 1.25 × vector_busy`（`1080×1920` 中 `MTE3 = 234,876 cyc` 与 VF 串行）。

## 2. 优化过程与关键改动

先经数学穷举验证 `256³`（16,777,216）组 `(Y, U, V)`：直接将公式近似到 `int16`（Q4～Q16）在 R/G/B 均产生数千～数万失配，`fp32` 虽在 R/B 零误差但在 G 通道仍有 `147/16,777,216` 处失配。因此在**严格保持 20-bit `int32` 精确语义**的前提下，实施五项结构性改动：

1. **两行色度融合 + 全常量折叠**：
   - 外层按行对步进（`rr += 2`），同一色度行仅融合并 `Interleave` 一次，同时服务 `row 2r` 与 `row 2r+1`；
   - 将 `-16*CY + HALF` 与 `-128*C*` 全部折入三个 `int32` 色度偏置常数（中间最大绝对值 `~5.6×10⁸ << 2³¹`，零溢出），消除 2×`Adds(-128)` 与内层 `Duplicate(YUV_BIAS)`，Luma 简化为 `max(Y, 16) * CY`。
2. **`DIST_UNPACK_B8` + 128-lane `Maxs<uint16_t>` + `UnPack<LOWEST/HIGHEST>` 替代 `DIST_UNPACK4_B8`**：
   - `LoadAlign<DIST_UNPACK_B8>` 单条指令载入 128 字节并零扩展为 `uint16_t[128]`，**零 `RV_VMOV`**；
   - 紧接 1 条 128-lane `Maxs<uint16_t>(y_u16, 16)` 同时钳位两个 64-px 块，再用 `UnPack<uint32_t, uint16_t, LOWEST/HIGHEST>` 拆成前后 64-lane `int32`，使 Y 侧 `RVECLD` 与 `RV_VMAXS` 双双减半。
3. **`int16` 128-lane 精确高半字右移 + 窄化交织后段**：
   - 利用有符号两补码精确恒等式：对任意 `int32_t x`，`((int16_t)(x >> 16)) >> 4 == (x >> 20)`（本算子 `x >> 16 ∈ [-4125, +8559]` 远在 `int16_t` 范围内）；
   - 将同列两行 `r0, r1`（共享同一组展开色度）经 `DeInterleave<int16_t>` 一次抽取高 16 位拼为 128-lane `int16`，随后 `ShiftRights<int16_t>(4)`、`Cast<uint8_t, int16_t, SAT>`、`Or` 合成 `[R,G]` 与 `Interleave<uint16_t>` 产出两行 `RGBA`，全部在 128-lane 吞吐下完成。
4. **UB 输出行 `AlignUp32(3W)` + `Squeeze<NO_STORE_REG>` + `StoreAlign`**：
   - 每个 64-px 块输出 `64 × 3 = 192 B = 6 × 32 B` 恒为 32B 对齐；将 UB 输出行距对齐至 `AlignUp32(3W)` 后，两行可直接按偏移 `StoreAlign` 写出，彻底取消 `StoreUnalign` / `AR` 序列化；
   - `CopyOut` 走 `DataCopyPad` UB→GM：`(3W)%32==0` 时单描述符连续写回，否则 `blockCount=rtCur, blockLen=3W, srcStride=0, dstStride=0`（利用 `DataCopyPad` UB→GM `srcStride=0` 时自动按 `AlignUp32(blockLen)` 步进 UB 源行、紧凑落盘 GM 的硬件语义）；
   - 将满 128-px 块对循环与残余尾块拆离，消除内层 `if (isFull)` 与 `2.00 ops/64px` 的 `RV_PAND`。
5. **输入+输出 4 事件真双缓冲（`IN0/IN1/OUT0/OUT1`）+ 单 Tile 优先判据**：
   - 多 tile 场景为输入输出均配非重叠双槽，把 MTE2 与 MTE3 完全重叠隐藏于 VF 之后；整图可单槽驻留的小 shape 优先走单 tile 无预取快路径。

```cpp
// Before：单行重复算色度 + UNPACK4_B8(隐含VMOV) + int32 64-lane Shift/Cast + 2×Or + StoreUnalign(AR) + 输出单缓冲
LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>(yRaw, yAddr);
Duplicate(y00, YUV_BIAS); MulAddDst(y00, yReg, cCY, mask); Maxs(y00, y00, YUV_HALF, mask);
Add(t, y00, rC, mask); ShiftRights(t, t, 20, mask); Cast<uint8_t, int32_t, traitR>(rU8, t, mask);
// ... G/B 同理 ...
Or(rg, rU8, gU8, maskAll); Or(rgba, rg, bU8, maskAll);
Squeeze<uint8_t, GatherMaskMode::STORE_REG>(sqz, rgba, maskSq);
StoreUnalign<uint8_t>(outBase, sqz, ureg);

// After：128px u16 Y 一次钳位 + 两行共享色度 + DeInterleave<i16> 128-lane 精确右移/窄化 + StoreAlign + 输出双槽
LoadAlign<uint8_t, LoadDist::DIST_UNPACK_B8>(y0Raw, y0p);
Maxs<uint16_t>(y0U16, y0U16, static_cast<uint16_t>(16), mask16);      // 1 op 钳位 128px，零 RV_VMOV
UnPack<uint32_t, uint16_t, HighLowPart::LOWEST>(y0A, y0U16);
UnPack<uint32_t, uint16_t, HighLowPart::HIGHEST>(y0B, y0U16);
// 行0/行1 共享 rA/gA/bA 得 (r0,r1), (g0,g1), (b0,b1)，再合并为 128-lane int16：
DeInterleave<int16_t>(loDiscard, r16, (RegTensor<int16_t>&)r0, (RegTensor<int16_t>&)r1); // 高 16 位
ShiftRights<int16_t>(r16, r16, static_cast<int16_t>(4), mask16);                         // == x >> 20
Cast<uint8_t, int16_t, traitZeroSatZ>(rOnly, r16, mask16);
Cast<uint8_t, int16_t, traitOneSatZ>(gOnly, g16, mask16);
Cast<uint8_t, int16_t, traitZeroSatZ>(bU8, b16, mask16);
Or(rg, rOnly, gOnly, maskU8);
Interleave<uint16_t>(rgba0, rgba1, (RegTensor<uint16_t>&)rg, (RegTensor<uint16_t>&)bU8);
Squeeze<uint8_t, GatherMaskMode::NO_STORE_REG>(sqz0, (RegTensor<uint8_t>&)rgba0, maskSqz);
StoreAlign<uint8_t>(out0, sqz0, maskSt);   // 32B 对齐直写，去 AR 串行
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）逐用例独立 `CAMODEL_LOG_PATH` 串行采集，官方 `cubecore0` 事件窗口径（`last - first + 1` cycles，已与优化前基线同口径交叉校准逐位一致）；NPU 编译选项 `-O3 -std=c++17`；全部 64 条功能/校验用例（55 simulator + 9 validation）严格 `np.array_equal`（`0 mismatch`）PASS。

| 用例 (`H×W`) | 优化前 (cycles) | 优化后 (cycles) | 加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---|---|
| `1080×1920` (1080p) | 1,252,467 | **490,148** | **2.56×** | 单像素 `0.604 → 0.236 cyc/px`（−60.9%）；MTE3 隐藏于 VF | PASS (`0 mismatch`) |
| `794×1920` | 921,910 | **361,393** | **2.55×** | 单像素 `0.605 → 0.237 cyc/px`（−60.8%） | PASS (`0 mismatch`) |
| `720×1280` (720p) | 567,190 | **219,765** | **2.58×** | `RVECEX` 由 `367,460 (25.52/64px)` 压至 `~15.0/64px`，`RV_VMOV`/`RV_PAND` 归零，VF IPC `0.814 → ~0.97` | PASS (`0 mismatch`) |
| `756×1198` (非对齐宽) | 581,560 | **215,096** | **2.70×** | 非 32B 对齐宽图同样走 `AlignUp32(3W)` + `DataCopyPad` 多行紧凑写出（−63.0%） | PASS (`0 mismatch`) |
| `256×256` (中图) | 49,772 | **21,040** | **2.37×** | `Maxs<u16>` + 输出双缓冲 + `CopyIn` 前置并行掩码构建（−57.7%） | PASS (`0 mismatch`) |

## 4. 适用边界与副作用

- **适用范围**：所有需要 `int32` 定点累加、移位 `>= 16` 位后饱和窄化至 `uint8`/`int8` 并做通道交织的 SIMD-RegBase 视觉/后处理/量化算子（如 YUV↔RGB、定点色彩变换、多通道定点滤波）。
- **退化条件与硬件实测边界**：
  - **`DeInterleave<int16_t>` 高半字提取前提**：要求右移位数 `S >= 16` 且移位前 `int32` 值满足 `(x >> 16) ∈ [-32768, 32767]`（即 `|x| < 2³¹` 无高半字截断）；若 `S < 16` 或需舍入位跨越 bit 15 边界则不可直接拆移。
  - **`Cast<uint8_t, int16_t, MERGING>` 行为**：在 `dav3113` 实测采用 `ZEROING` 分别写入 `RegLayout::ZERO/ONE` 后加 1 条 128-lane `Or` 合并 `[R,G]` 最稳妥（仅增加 `0.5 op/64px`），不依赖非目标 `RegLayout` 字节位置的保留语义。
  - **UB 容量与读余量**：输入+输出双缓冲使每行 UB 占用由 `2*(Wpad+uvslot)+3W` 升至 `2*(Wpad+uvslot+outRowPad)`，大宽图单 tile 行数略减（1080p `Rt=10→6`），实测 MTE2/MTE3 仍可完全隐藏，最大 UB 占用 `118,720 B ≤ 120,832 B`；`LoadAlign<DIST_UNPACK_B8>` 固定读 128B，须在 Y 槽尾保留 ≥128B 安全读余量。
  - **不能替代窄图专用路径**：当 `W <= 32` 时宽图按行循环 lane 利用率过低，需配独立窄图路径（另见配套窄图 Case）。
- **额外代价**：输出双缓冲与 4 事件令牌需严格配平（循环内 `Compute` 前等 `MTE2_V` 与 `MTE3_V`，退出前 drain 全部 4 事件并 `PipeBarrier<PIPE_ALL>()`）；实测若误将 `WaitFlag<MTE2_V>` 写成 `V_MTE2` 会触发 `execute_set_flag already has same set_flag` 死锁。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
