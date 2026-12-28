---
doc_type: technique_design
bottleneck: scalar
technique: eliminate_scalar_setvalue_reorder
applicable_archs: [dav3003, dav3113]
verified_archs: [dav3113]
verify_level: sim_verified
toolchain_version: CANN 9.2.0 (mobile-station)
---

# 消除逐元素 SetValue/GetValue 标量重排（Tiling 让重排不发生，或向量整块搬替代）

> 适用边界：仅对 `applicable_archs` 有效；实测收益仅覆盖 `verified_archs`（`dav3113`），其余代际须重验。

## 1. 目标症状与量化收益

- **针对瓶颈**：`scalar` 流水被「逐元素标量读写 UB」拖满——典型是建表（`idxLocal.SetValue(...)`）、布局重排/对齐 staging（`scPadL_.SetValue(r*32+c, scL_.GetValue(...))`）等用 `GetValue/SetValue` 在标量侧搬字节。表现为 SCALAR 占比 >50% 且出现周期性大突发，其余单元空泡。
- **量化对照**（均为 camodel `sim_verified`）：

| 目标 SoC / Arch | 算子与用例（Shape / Dtype / Layout） | 优化前 (cycles) | 优化后 (cycles) | 相对收益 | 关键流水指标变化 | 验证级别 |
|----------------|------------------------------------|---------------:|---------------:|------:|-----------------|---------|
| `Kirin9030 / DAV_3113` | `SpaceToDepth` NCHW fp16，bs=8 / 2 / 4（3 case） | 327,681 / 1,935,787 / 3,695,191 | 82,016 / 1,405,657 / 1,938,310 | **4.00× / 1.38× / 1.91×** | SCALAR 60.0/53.7/77.2%→38.8/30.2/37.2%；VF 数降 77%~83% | `sim_verified` |
| `Kirin9030 / DAV_3113` | `ResizeBilinear` uint8（B2 2× box：P1 16×16→8×8 / P6 720×1280→360×640；5 例门禁全达标） | 15,012 / 12,883,318 | 12,689 / 4,801,123 | **−15.5% / −62.7%**（P6 **2.68×**） | B2 标量预取改 VF `Gather`（配精细事件同步），P6 较 R1（12,733,579）`scalar_issue` −14.4%、cycles −62.3% | `sim_verified` |

## 2. 原理与实施要点

- **硬件机理**：`GetValue/SetValue` 是标量侧对 UB 元素的逐次访存，而向量/MTE 一次指令可处理 32/128 字节，吞吐相差 2–3 个数量级。故凡是「用标量逐元素搬字节做重排/建表」都是隐藏主瓶颈。
- **分支选型条件**（按顺序判定）：
  - **条件 A（首选，让重排不发生）**：重排源于 tile 切分导致的布局不连续/对齐 staging。改 host tiling，使 tile 覆盖完整连续段（如 `tileS = S ⇒ sTiles = 1`，`sp_ == ng`），kernel 走整块线性 `DataCopy/DataCopyPad`，直接删除标量重排分支。需保留小 shape 回退分支（批数 < 核数时仍切分，避免负载失衡）。
  - **条件 B1（规则 2^k 重排，用多级向量去交织）**：`block_size = 2^k` 等规则重排用紧凑 2D `DataCopy` + `log2(bs)` 级 `DeInterleave` 替代逐元素 `SetValue` 建表与 Gather。
  - **条件 B2（固定小索引重排，用静态索引 + VF Gather）**：2× 下采样等固定偶/奇索引重排，一次性预置静态索引表后用 VF `Gather<uint16_t, uint8_t, uint16_t>` 整块收集替代逐元素 `GetValue/SetValue` 预取链。
  - **禁选**：继续用标量 `SetValue/GetValue` 在热点路径搬字节（数据量「小」不等于「非热点」，`≤512B/tile × 每 tile` 累积即可吃满 SCALAR）。
- **关键参数与 Tiling 约束**：`tileS/tileHD` 必须使 `St*HDt*dtype_size` 落在 UB 预算内（`PlatformAscendC` 运行期查询，禁止硬编码）；`tileS=S` 时若 UB 放不下，降 `tileHD` 保 tile 数 ≥ 核数。

## 3. 核心代码对照（Before / After）

三种场景共性反模式都是在热点路径用标量 `GetValue/SetValue` 逐元素搬字节、预取或建表；按 §2 分支条件分别对应三条精简替代路径（完整实现见 §5 各支撑 Case）：

```cpp
// Before（共性反模式）：热点循环内逐元素标量搬运 / 建表 / 预取（拖满 SCALAR）
for (uint32_t i = 0; i < count; ++i) {
    dstLocal.SetValue(dstIdx(i), srcLocal.GetValue(srcIdx(i)));
}
```

```cpp
// After-A（改 Tiling 免重排，见 TransposeMxQuant）：host 令 tileS=S ⇒ ng==sp_，走整块线性 MTE3，重排整段删除
DataCopyPad(scaleGm, scL_, { static_cast<uint16_t>(hdT), static_cast<uint16_t>(St / 32u),
                             0, static_cast<uint16_t>(S / 32u - St / 32u) });
```

```cpp
// After-B1（规则 2^k 重排，见 SpaceToDepth）：紧凑 2D DataCopy + log2(bs) 级 DeInterleave，零建表零 Gather
AscendC::DataCopy(inLocal, xGm[srcElem], readParams);
AscendC::DeInterleave(dst, dstHalf, src, len);   // 级联去交织，输出落位即连续
```

```cpp
// After-B2（固定小索引重排，见 ResizeBilinear）：静态偶/奇索引表 + VF Gather 整块收集
LoadAlign(evenIdxReg, evenIdxAddr);   // [0, 2, ..., 254]
LoadAlign(oddIdxReg, oddIdxAddr);     // [1, 3, ..., 255]
Gather<uint16_t, uint8_t, uint16_t>(aReg, srcRowAddr, evenIdxReg, mask);
Gather<uint16_t, uint8_t, uint16_t>(bReg, srcRowAddr, oddIdxReg, mask);
```

## 4. 边界、退化条件与副作用

- **适用范围**：staging/建表/布局重排完全由 tile 切分或规则下标决定的场景（量化对齐补齐、SpaceToDepth/PixelShuffle 类规则重排）。
- **失效或反劣化条件**：`tileS=S` 超 UB 被迫切碎 tile，反而放大固定开销；批数 < 核数走回退分支时重排回归；极小 shape（如 `ResizeBilinear` 16×16→8×8）下 VF `Gather` 存在静态索引构建与低有效载荷固定开销，单看 Gather 本身可能小幅退化（约 +5%），需靠同步精简或小 shape 快路径兜底。
- **关联瓶颈转移**：消除标量重排后，瓶颈通常转移到 **`vector`**（计算占满）或 **`mte2`**（搬运饱和），此时再用双缓冲/细粒度同步压气泡，而非继续调标量。

## 5. 支撑 Case

- 关联实测 Case：
  - [20261126-dav3113-space_to_depth-deinterleave_replace_gather](../../cases/20261126-dav3113-space_to_depth-deinterleave_replace_gather.md)
  - [20261204-dav3113-resize_bilinear-scalar_to_vf_gather](../../cases/20261204-dav3113-resize_bilinear-scalar_to_vf_gather.md)
