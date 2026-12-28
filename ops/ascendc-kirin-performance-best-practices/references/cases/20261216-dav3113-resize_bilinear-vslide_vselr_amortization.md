---
doc_type: case_record
case_id: 20261216-dav3113-resize_bilinear-vslide_vselr_amortization
op: ResizeBilinear
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: horizontal_gather_window
primary_bottleneck: vector
secondary_bottlenecks: [scalar]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：ResizeBilinear — 反例台账：VSLIDE.b16 单指令摊销 ~5.8 EX 事件/条换 1-LD 的 VGATHER 净亏 42%，指令替换前先量摊销

## 1. 场景与瓶颈现象

- **测试规格**：同 [giant_class_sroa_stack_spill](20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill.md)；聚焦水平插值路径的 gather/滑窗指令选型（case 7 水平 4 万+ 块窗口重排）。
- **两次「单指令更优」假设的实测翻车**：
  1. **vslide（V7 改造 4）**：`VSLIDE.b16` 确为 ccec 真单指令（编译器头 `__clang_cce_vector_intrinsics.h:8150`，封装 `AscendC::Reg::SlideImpl<uint16_t>(dst, src0, src1, 1)`，`dav_l311/kernel_reg_compute_vec_cmpsel_impl.h:99`，`kernel_operator.h` 自动包含），编译通过、`byte_equal=true`——**API 存在性与性能收益无关**。用它换掉 `vgather2` 滑窗重排后 case 7 = 654k（V6 461k，**净亏 42%**）。
  2. **vselr（V4 期）**：`Reg::Gather<u8>`（vselr）吞吐实测 `busy/events=1.70`，case 4 水平 EX 从 28.8k 涨到 72k（+43.2k，恰好抵消 Quarter 常量化省下的 43.2k）。

## 2. 优化过程与关键改动

以 vslide 案为例的**摊销对账**（判定范式，可复用）：

1. 滑窗循环本身编译得很干净：编译器软件流水把 gather 段/计算段交错，标量事件反而 −5.5k——**循环结构不是问题**。
2. 每块新增 `8×VSLIDE + 4×VSEL + 1×VCMP + 8×VMOV`，摊销账：
   - `ΔEX events +187,717 ≈ 8 × 5.8 × 4,035 块` ⇒ **VSLIDE 实测摊销 ~5.8 个 RVECEX 事件/条**；
   - `ΔEX busy +203,400 ≈ 6.3 cyc/条 VSLIDE`，且 `RVECEX busy +203k ≈ total_cycles 增量 +192k` ⇒ **EX 管线就是新增关键路径**；
   - 被替换的 `VGATHER` 只占 **LD 管线 1 个事件**，而 LD 本非瓶颈——**用 ~6 µop 的指令换 1 µop 的指令，净亏**。
3. 处置：当轮外科回退改造 4（保留 1/2①/3），case 7 恢复 461,538；vselr 在 V5 期已撤回 2-EX 的 `vgather2(u16)` 一次读 `(p0,p1)` 路径。

```cpp
// 假设（翻车）：单指令滑窗替换内存 gather
AscendC::Reg::SlideImpl<uint16_t>(win, p0, p1, uint16_t(1));  // VSLIDE.b16：真单指令，~5.8 EX 事件/条
AscendC::Reg::Select(win, mask, p0, p1);                      // + VSEL/VCMP/VMOV 配套
// 实测保留：vgather2（1 LD 事件，LD 非瓶颈）
AscendC::Reg::Gather<uint16_t, uint16_t, uint16_t>(dst, p01, idx, mask);
```

## 3. 量化收益与精度验证

> 采集口径：同前；两条反例路径均 byte-exact（功能全对、纯性能否决）。

| 候选指令 | 被换指令 | 摊销实测 | 净账 | 判定 | 精度校验 |
|---|---|---|---|---|---|
| `VSLIDE.b16`（滑窗重排） | `vgather2`（1 LD 事件） | **~5.8 EX 事件/条、6.3 cyc busy**；ΔEX busy +203,400 ≈ Δtotal +192k | case 7 461k→654k（**+42%**） | 回退 | PASS (byte-exact) |
| `vselr`/`Reg::Gather<u8>`（水平重排） | 2-EX `vgather2(u16)` | 吞吐 `busy/events=1.70` | case 4 EX 28.8k→72k（+43.2k，抵消常量化收益） | 撤回 | PASS (byte-exact) |
| `vgather2(u16)` 一次读 `(p0,p1)` | — | 1 LD + 4 EX/行 | case 7 期望 ~343k 档（保持 V6 路径） | **保留基线** | PASS (byte-exact) |

- 结论型知识：**「指令数少」≠「快」**。替换前先量两笔账：① 候选指令的 busy/events 摊销（µop 数）；② 被换指令在哪个管线、该管线是否瓶颈。LD 管线富余时把工作留在 LD 是正解。

## 4. 适用边界与副作用

- **适用范围（方法论）**：任何 gather/select/slide/permute 家族指令选型；判据可 10 分钟内用单 case 剖面（ΔEX events / Δbusy / Δtotal 三笔对账）完成。
- **退化条件与反例边界**：
  - VSLIDE 净亏的前提是「被换指令在非瓶颈管线且只占 1 事件」；若 LD 管线已是瓶颈，滑窗换算反而可能成立——**按管线余量逐 case 判定，不普适**。
  - vselr 低吞吐为 dav3113 实测值，换代际需重测。
- **额外代价**：无（两条反例均已回退）；台账价值在于避免下一算子重复交学费。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
