---
doc_type: case_record
case_id: 20261216-dav3113-yuv420_to_rgb-narrow_gather_even_odd_copyout
op: Yuv420ToRgb
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: tall_skinny_narrow_width_2d
primary_bottleneck: vector
secondary_bottlenecks: [scalar, mte3]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：Yuv420ToRgb — 窄行图像去 `scratch` 屏障、源分辨率 1× 融合与 `DataCopyPad` 奇偶跨步写回提速 6.35×

## 1. 场景与瓶颈现象

- **测试规格**：I420 `uint8` 转 RGB 交错 `uint8`，窄宽瘦高图像典型规格 `512×16`（及 `16×16`、`18×16`、`1080×16` 等 `W=16` 全偶数高形态，严格 `np.array_equal` 逐字节校验）；单 AICore，SIMD-RegBase（`VL=256 B`）。
- **优化前瓶颈**：窄宽图像按行处理会浪费 75% 向量 lane；两代早期跨行实现均暴露出显著结构性瓶颈：
  1. **原基线（`uvDup` UB 预复制 + 内层软件除法）**：`512×16` 高达 **`36,451 cycles`**（与同像素数 `16×512` 的 `8,192 cycles` 相比慢 4.45×）。指令级日志实证两大主因：
     - `YuvBuildUvDup` 逐色度行（256 行）做 4 次 `StoreAlign` 预拷贝色度（`1,024 RV_VSTI` + `512 RV_VZUNPACK`）；
     - 跨行主循环内每 64-px chunk 执行运行时 `rr = pbasePix / w`，在 `RVECSU` 被编译为软件除法循环（`RV_SADD 3,815` / `RV_SSHRI 3,247` / `RV_SOR 2,899`），导致 **`RVECSU` 占总向量时长 88%、VF IPC 仅 0.142**；
     - U/V 行距补齐 `uvslot=32` 导致 4× UB 膨胀，整图被迫拆成 2 tile。
  2. **中间版（`Gather<u8,u8>` 先 4× 展开色度再写 UB `scratch` 回读）**：虽消除除法并将 `512×16` 压降至 **`9,856 cycles`**，但仍比目标慢 48%。指令日志实证三个次生缺陷：
     - **色度 4× 重复算**：先将 64 样本 U/V 展开为 256 字节再按 4 个 64-px chunk 重复做 4 次色度融合（`RV_VMULS=512`、`RV_VADDS=384`、`RV_VZUNPACK=384`）；
     - **`scratch` 往返触发 65 次 `RV_SMEM_BAR`**：`StoreAlign` 落 UB `scratch` 后同 VF 立刻 `LoadAlign` 回读，引入大量 UB 内存屏障，VF IPC 仅 `0.601`；
     - 256 行零散 `uvslot=32` 读入 + 内层尾块分支引发 `192 RV_PAND`，且 `BuildIndex()` 在首条 `CopyIn` 前串行执行占 `~2,760 cyc` 前导。

## 2. 优化过程与关键改动

彻底翻转数据流方向——**在源色度分辨率做 1× 计算，把 2×2 适配推给 Y 侧与输出 `DataCopyPad` 奇偶跨步写回**：

1. **紧致单块输入 + `CopyIn` 前置隐藏索引构建**：
   - 对 `W=16`（色度每行 8B），Y 与 U/V 在 `CopyIn` 均走单描述符连续大块（`blockCount=1, blockLen=rtCur*16` / `rcCur*8`），彻底取消 `uvslot=32` 的 4× 膨胀，`512×16`（~46 KB）乃至 `1080×16`（~97 KB）全部单 tile 驻留；
   - `Process()` 第一时间发射 `CopyIn(0, 0)`，趁 MTE2 搬运并行以纯 `uint64_t` 常量偏移公式写入 3 张 256B `uint8_t` 索引表（零内层循环、零除法）。
2. **8 色度行（256 px）1× 色度融合 + `Gather<u8,u8>` 抽奇偶 Y（零 `scratch`、零 `RV_SMEM_BAR`）**：
   - 每段覆盖 16 个 Luma 行（= 8 个连续色度行 = 64B U/V = 256B Y）：1 次 `LoadAlign` + 1 次色度融合 + `Interleave` 产出 `rA`（行 0/2/4/6 & 1/3/5/7 共用）与 `rB`（行 8/10/12/14 & 9/11/13/15 共用），色度算力直降 4×；
   - 1 次 `LoadAlign` 载入 256B 连续 Y → 1 条 256-lane `Maxs<uint8_t>(16)` 钳位 → 2 条 `Gather<uint8_t, uint8_t>` 直接将 16 行拆成偶行 `yEven[0..127]` 与奇行 `yOdd[0..127]`，在寄存器内经 `UnPack<u16,u8>` + `UnPack<u32,u16,LOWEST/HIGHEST>` 直出 4 个 64-lane `int32`（**彻底消除 `scratch` 与 `RV_SMEM_BAR`**）。
3. **`Gather<u8,u8>` 直接 `RGBA→48B+16B pad` 替代 `Squeeze` + `DataCopyPad` 奇偶双描述符 `dstStride=48` 写出**：
   - `int16` 融合后段产出的 `rgbaEven`（4 个偶行 × 16 像素 × 4B = 256B）与 `rgbaOdd`（4 个奇行 = 256B），各用 1 条 `Gather<uint8_t, uint8_t>`（表 `ixRgba48To64`）同时完成 `4→3` 压缩与每行 48B→64B 32B 对齐补白（1-for-1 替代 `Squeeze`，零额外 op），连续写入 `outEven` / `outOdd` 两块分离缓冲；
   - `CopyOut` 仅发 2 条 `DataCopyPad` UB→GM 描述符：`blockCount=rtCur/2, blockLen=48, srcStride=0, dstStride=48`（偶行起址 `0`，奇行起址 `+48`），UB 自动按 `AlignUp32(48)=64B` 步进、GM 侧自动奇偶交错落盘；
   - 对非 16 行整数倍的高度（如 `18×16`、`1080×16`），因缓冲尾部预留 256B 安全余量，主循环保持**单一无分支循环**，`CopyOut` 按精确 `rtCur/2` 截断写出。

```cpp
// Before（中间版反例）：先 Gather 4× 展开 U/V 落 scratch，再 4 次回读重复算色度（+65 RV_SMEM_BAR）
Gather<uint8_t, uint8_t>(uExp, uSrc, ixReg);
StoreAlign<uint8_t>(scratchBase, uExp, maskU8All);       // 写 UB scratch → 后续 Load 触发 RV_SMEM_BAR
// 循环 4× 调 YuvFuseChroma(Load(scratch))               // 色度算力浪费 4×

// After（终版）：源分辨率 1× 融合 + 寄存器内 Gather 奇偶 Y + Gather 替 Squeeze + 奇偶 dstStride CopyOut
YuvLoadUnpackI32(uReg, uP); YuvLoadUnpackI32(vReg, vP);  // 64B = 8 色度行 = 256px
YuvFuseChroma(uReg, vReg, cCUG, ruv, guv, buv, maskFull);
Interleave(rA, rB, ruv, ruv);                            // rA 服务 0..7 行，rB 服务 8..15 行
LoadAlign<uint8_t, LoadDist::DIST_NORM>(y256, yP);
Maxs<uint8_t>(y256, y256, static_cast<uint8_t>(16), maskU8); // 1 op 钳位 256px
Gather<uint8_t, uint8_t>(yE, y256, ixYEven);             // 偶行 0,2,4,6,8,10,12,14
Gather<uint8_t, uint8_t>(yO, y256, ixYOdd);              // 奇行 1,3,5,7,9,11,13,15
UnPack<uint16_t, uint8_t, HighLowPart::LOWEST>(yE16, yE); // 全程驻留寄存器，零 scratch/屏障
// ... 产 rgbaE/rgbaO 后，Gather 一步完成 RGBA→48B RGB + 16B pad：
Gather<uint8_t, uint8_t>(outE, (RegTensor<uint8_t>&)rgbaE, ixRgba48To64);
StoreAlign<uint8_t>(outEP, outE, maskU8);
// CopyOut：偶行/奇行各 1 条 DataCopyPad(blockCount=rtCur/2, blockLen=48, srcStride=0, dstStride=48)
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）官方 `cubecore0` 事件窗口径（`last - first + 1` cycles），独立 `CAMODEL_LOG_PATH` 串行采集；`-O3 -std=c++17`；`W=16` 全形态（`512×16`、`16×16`、`18×16`、`1080×16`）严格 `np.array_equal` 0 mismatch。

| 用例 (`H×W`) | 基线 `uvDup`+除法 (cycles) | 中间版 `Gather+scratch` (cycles) | 终版 1×融合+奇偶写回 (cycles) | 总加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---:|---|---|
| `512×16` | 36,451 | 9,856 | **5,741** | **6.35×** | 总降 84.3%（相对 `scratch` 版再降 41.8%）；消除 65 次 `RV_SMEM_BAR`、192 次 `RV_PAND` 与全部内层软件除法，色度算力降 4×，2 tile 变 1 tile | PASS (`0 mismatch`) |

## 4. 适用边界与副作用

- **适用范围**：窄行 2D 图像处理/采样算子（行宽 `W` 整除 SIMD lane 数且单行像素远小于向量宽度，如 `W=16`），尤其存在 2×2 下采样复用（相邻偶/奇行共享辅助信息）或非 32B 对齐行写出（`16×3=48B`）的场景。
- **退化条件与硬件约束**：
  - **Kirin9030 `Gather` 索引位宽限制**：`dav3113` 的 `Reg::Gather` 仅支持 `uint8_t` / `uint16_t` 索引，不支持 `uint32_t` 索引，因此必须在 `uint8_t` 域（输入 Y 或输出 RGBA）执行 `Gather`，不可在 `int32` 域尝试。
  - **严禁在高频内层做 UB `Store→Load` `scratch` 往返**：即使同在 `__VEC_SCOPE__` 内，连续写 UB 再立刻读回会插入 `RV_SMEM_BAR` 并拉低 VF IPC，应优先用寄存器内 `UnPack`/`Interleave`/`DeInterleave` 完成解包与重组。
  - **多 Tile 高度步长约束**：当极高窄图（如 `H > 1200`）超出单 tile UB 容量时，多 tile 的 `rt` 必须按 16 行对齐，保证中间 tile 无尾段跨界，仅末 tile 消费 256B 安全尾余量。
  - **仅适用于整除段宽的窄图**：对不整除 64 的窄图（如 `W=18..30`）不可强行跨行拼接，应回退按行宽图路径。
- **额外代价**：需额外分配 768B（3×256B）索引表 UB 空间，且 `outEven/outOdd` 每行由 48B 补齐到 64B（+33% 输出 UB），但在 `W=16` 下整体 UB 需求极小（`1080×16` 仍 < 98 KB 单 tile 可纳）。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
