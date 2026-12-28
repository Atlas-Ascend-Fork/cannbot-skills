---
doc_type: case_record
case_id: 20261216-dav3113-yuv420_to_rgb-wide_tail_induction_and_w64_unroll
op: Yuv420ToRgb
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: non_aligned_medium_width_and_w64_multi_row
primary_bottleneck: scalar
secondary_bottlenecks: [vector, startup-and-balance]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：Yuv420ToRgb — 消除 VF 内 `RVECSU` 编址与分支拖垮 IPC（含 `W=176`/`W=76`/`W=64` 与负收益反例）

## 1. 场景与瓶颈现象

- **测试规格**：I420 `uint8` 转 RGB 交错 `uint8`（BT.601 定点，严格逐字节 `np.array_equal`），单 AICore SIMD-RegBase（`VL=256 B`）。重点覆盖三类中等/非整倍宽度的典型痛点形状：`790×176`（`W=128+48`，残余 48 px）、`80×76`（`W=64+12`，零满 128-px 块对）、`1024×64` 与 `16×64`（`W=64`，单行恰等于 1 个 64-lane 向量）。
- **优化前瓶颈**：即使已完成核心 VF 指令降 op（`720×1280` 的 VF IPC 已达 `0.967`），上述三类形状仍出现严重的 **VF 内部 `RVECSU` 编址/控制流开销导致 `RVECEX` 气泡与 IPC 坍塌**：
  1. **`790×176`（初版优化态 `55,330 cyc`，原基线 `133,058 cyc`）**：VF 耗时 `50,915 cyc` 中 `RVECEX` 仅 `39,153` 条（**VF IPC 跌至 `0.769`，空耗 `11,762 cyc` 气泡**），指令日志实证 `RVECSU` 高达 **`15,813` 条**（`SU/EX = 0.404`，为 720p 的 2.8×）：
     - 行对循环 `for (rp = 0; rp < nRowPair; ++rp)` 内每轮执行 3 次乘法计算 `yRow0/outRow0/uRow` 行址（**`RV_SMUL = 1,185`**）；
     - 循环内同时混入动态 `for (bp = 0; bp < nFullPair; ++bp)`（仅跑 1 轮）与三路 `if (resR > 0) / if (resR >= 64)` 分支，导致编译器每行对将标量寄存器溢出至栈并重载（**`RV_SLDI = 395`**），阻断跨行对软件流水。
  2. **`80×76`（初版优化态 `8,013 cyc`，原基线 `10,867 cyc`）**：`nFullPair = 0, resR = 76`，`40` 个行对每轮都穿过空 `bp` 循环与多层 `resR` 判据，**VF IPC 仅 `0.612`**（`2,484 EX` 耗 `4,058 cyc`），叠加 `BuildMasks()` 串行在首条 `CopyIn` 前再耗 `~2,533 cyc` 前导。
  3. **`1024×64`（原基线 `88,540 cyc` → 初版 `W=64` 路径 `23,178～24,229 cyc`）**：
     - 原宽图路径每行按 128-px 算色度再丢弃后半 `rB`，且两行重复算，浪费 75% 色度算力（`32,788 EX`、`IPC = 0.465`）；
     - 初版 `W=64` 路径虽改为一次载入 2 个色度行（64B）服务 4 个 Luma 行，但把 `rA..bB` 声明在 `for (rp)` 循环体内配合 `if ((rp & 1) == 0)` 与 `(rp & 1) ? rB : rA` 运行时分支，且循环内仍做 `(2U*rp)*outRowPad` 乘法编址，导致同为 65,536 像素的 `1024×64` 比 `256×256` 多出近 **3,900 条 `RVECEX`**（`19,781` vs `15,896`）。

## 2. 优化过程与关键改动

1. **宽图按 `resR` 外提分型 + 行对固定步进指针归纳化**：
   - 将 `YuvComputeWide` 顶层（`rp` 循环之外）按 `resR == 0`、`nFullPair == 0 && resR > 64`（覆盖 `W ∈ (64, 128)` 如 `80×76`）、通用残余三路拆离；通用残余冷路径标注 `__aicore__ __attribute__((noinline, cold))` 且严格保持**单顶层循环**；
   - 所有行对指针 `yRow0/yRow1/outRow0/outRow1/uRow/vRow` 改为循环外初始化 + 循环尾**编译期常量/固定步长递增**（`+= 2*wpad`、`+= 2*outRowPad`、`+= uvslot`），彻底消灭 `RV_SMUL` 与 `RV_SLDI`；
   - `nFullPair == 0 && resR > 64` 分支直接复用 128-px `Maxs<uint16_t>` + `UnPack<LOWEST/HIGHEST>`，单次 Y 载入与单次 `Maxs` 同时覆盖前 64-px 满块与尾部 12-px 块；
   - `CopyIn(0, 0)` 前置到 `BuildMasks()` 之前发射，将掩码构建完全隐藏于 Tile 0 搬运窗口内，并把满块掩码改为 4 字常量直写、尾掩码去嵌套循环。
2. **`W==64` 显式四行展开 + 常量步进归纳化**：
   - 取消 `for (rp)` 内的 `if ((rp & 1) == 0)` 与三元选择，改为按 4 个 Luma 行（2 个行对 = 256 px）显式展开，无条件产出 `rA`（行对 0）与 `rB`（行对 1）静态消费，彻底消除跨迭代保活开销；
   - 指针按编译期常量步进（`yP += 256, uP += 64, vP += 64, outP += 4 * outRowPad`），配合 `LoadAlign<DIST_UNPACK_B8> + UnPack<LOWEST>` 零 `RV_VMOV` 载入，消灭循环内乘法编址。
3. **同布线负优化对照实验（证伪并淘汰）**：
   - **反例 A（双行对 `Gather` 打包尾色度）**：在 `790×176` 上尝试一次步进 2 行对、用 `LoadAlign + Gather<u8,u8> + 4×UnPack` 把相邻两行尾部的 24+24 色度样本合并成 1 次色度融合，同布线开关对照实测：**开启 `49,705 cyc` vs 关闭 `45,338 cyc`（净亏 `+4,367 cyc`）**。根因：引入额外 `Gather` + 4×`UnPack` + 寄存器压力与两倍循环体，反而抵消了色度节省，而单纯消除 `RV_SMUL` 与内层分支即已净赚 `−3,061+ cyc`。
   - **反例 B（运行时变步进 `rp += dp`）**：为合并单/双行对循环引入运行时步长变量 `dp`，导致编译器无法做彻底的指针归纳化，固定 `++rp` 后多条宽图用例再赚 `0.6k～5.5k cyc`。

```cpp
// Before：行对循环内乘法编址 + 动态循环 + 多路残余分支（致 RV_SMUL=1,185 / RV_SLDI=395）
for (uint32_t rp = 0U; rp < nRowPair; ++rp) {
    uint8_t* yRow0   = yBase   + (2U * rp) * wpad;      // 每行对乘法编址
    uint8_t* outRow0 = outBase + (2U * rp) * outRowPad; // 每行对乘法编址
    uint8_t* uRow    = uBase   + rp * uvslot;
    for (uint32_t bp = 0U; bp < nFullPair; ++bp) { ... }
    if (resR > 0U) { if (resR >= 64U) { ... } else { ... } } // 混在热循环内致栈溢出
}

// After：循环外按 resR 分型 + 固定步进指针归纳化 + W=64 四行显式展开
// 1) W∈(64,128) 无分支直跑路径（零 bp 循环、零内层 if、1 次 Y 载入覆盖 64+tail）
const uint32_t yStep = 2U * wpad, outStep = 2U * outRowPad;
for (uint32_t rp = 0U; rp < nRowPair; ++rp) {
    YuvWideFusePair(uRow, vRow, cCUG, maskFull, rA, gA, bA, rB, gB, bB);
    YuvWidePairFull128(yRow0, yRow0 + wpad, outRow0, outRow0 + outRowPad,
                       rA, gA, bA, rB, gB, bB, maskFull, mask16, maskU8,
                       sqzFull, stFull, sqzTail, stTail);
    yRow0 += yStep; outRow0 += outStep; uRow += uvslot; vRow += uvslot;
}
// 2) W=64 显式四行展开（去 if(rp&1) 与循环内乘法，静态消费 rA/rB + 常量步进）
for (uint32_t q = 0U; q < nQuad; ++q) {
    YuvLoadUnpackI32(uReg, uP); YuvLoadUnpackI32(vReg, vP);
    YuvFuseChroma(uReg, vReg, cCUG, ruv, guv, buv, maskFull);
    Interleave(rA, rB, ruv, ruv); // g/b 同理
    // pair0(yP, rA, outP, outP+192) + pair1(yP+128, rB, outP+384, outP+576)
    yP += 256U; uP += 64U; vP += 64U; outP += 768U;
}
```

## 3. 量化收益与精度验证

> 采集口径：Kirin9030 Simulator（CANN 9.2.0）官方 `cubecore0` 事件窗口径（`last - first + 1` cycles），独立 `CAMODEL_LOG_PATH` 串行采集；`-O3 -std=c++17`；`790×176`、`80×76`、`1024×64` 独立复跑 4～8 次确定性零抖动，64/64 功能逐字节 0 mismatch。

| 用例 (`H×W`) | 原基线 (cycles) | 未分型/未展开过渡版 (cycles) | 优化后 (cycles) | 总加速比 | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---:|---|---|
| `790×176` (`resR=48`) | 133,058 | 55,330 | **45,395** | **2.93×** | 相对过渡版再降 18.0%（−9,935 cyc）；消除 `RV_SMUL=1,185` 与 `RV_SLDI=395` | PASS (`0 mismatch`) |
| `80×76` (`resR=76`) | 10,867 | 8,013 | **5,948** | **1.83×** | 相对过渡版再降 25.8%（−2,065 cyc）；无分支直跑 + 128px `Maxs<u16>` + `CopyIn` 前置 | PASS (`0 mismatch`) |
| `1024×64` (`W=64`) | 88,540 | 24,229 | **21,546** | **4.11×** | 相对过渡版再降 11.1%（−2,683 cyc）；四行展开 + 静态消费 rA/rB + 常量步进消除循环内分支 | PASS (`0 mismatch`) |
| `16×64` (`W=64` 小图) | 4,297 | 3,832 | **3,568** | **1.20×** | 同步受益于四行展开与前导重叠（−17.0%） | PASS (`0 mismatch`) |

## 4. 适用边界与副作用

- **适用范围**：SIMD-RegBase 中等宽度非整倍向量行（`W` 为 1～3 个向量宽加残余尾块）及行宽恰等于单向量宽（如 `W=64`）的 2D 算子，尤其 `RVECSU / RVECEX > 0.25` 或 `IPC_vf < 0.80` 的场景。
- **退化条件与编译器约束（实测坑点）**：
  - **bisheng `noinline` 多顶层循环约束**：在 CANN 9.2.0 工具链下，标注 `noinline` 的设备端被调函数若内部并列**两个及以上顶层循环**可能触发编译器段错误；冷路径通用残余函数应保持单顶层循环结构。
  - **固定步进优于运行时变步进**：循环步进量应保持编译期常量或外提标量，引入 `rp += dp` 动态步进会破坏指针归纳化。
  - **警惕重度尾块打包负收益**：对中等宽度尾块（如 24 样本色度尾），额外引入 `Gather + UnPack` 打包往往得不偿失，应优先做分支外提与指针归纳化并同布线对照验证。
  - **紧裕度场景的代码布局敏感性**：`ccec`/bisheng 对整核全局寄存器分配较敏感，大幅改写某分支代码体可能连带改变其他无关联热路径的寄存器分配与数百 cycle 偏移；对仅余 1%～2% 裕度的贴线用例（如 `80×76`）改动后务必做回归抽测。
- **额外代价**：外提分型会增加 2～3 份特化循环代码，但将通用残余段标为 `noinline, cold` 后总二进制仅约 128 KB，且无额外 UB/workspace 需求。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
