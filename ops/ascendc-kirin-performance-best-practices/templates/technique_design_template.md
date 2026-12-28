---
doc_type: technique_design
bottleneck: <mte2 | mte3 | fixpipe | vector | cube | scalar | sync | memory-capacity | startup-and-balance>
technique: <short_slug>
applicable_archs: [dav3003, dav3113]   # 仅填实际适用的 davXXXX
verified_archs: []                     # 仅填已实测通过的 davXXXX
verify_level: skeleton                 # skeleton | sim_verified | device_verified | deprecated
toolchain_version: <CANN 版本>
---

# <优化手法名称>

> 适用边界：仅对 `applicable_archs` 有效；实测收益仅覆盖 `verified_archs`，其余代际须重验。

## 1. 目标症状与量化收益

- **针对瓶颈**：明确本手法解决的流水线现象与根因。
- **量化对照**：

| 目标 SoC / Arch | 算子与用例（Shape / Dtype / Layout） | 优化前 (cycles / us) | 优化后 (cycles / us) | 关键流水指标变化 | 验证级别 |
|----------------|------------------------------------|--------------------:|--------------------:|-----------------|---------|
| `<KirinXXXX / DAV_XXXX>` | `<...>` | `<...>` | `<...>` | `<如 MTE2 占比 82% -> 46%>` | `sim_verified` / `device_verified` |

## 2. 原理与实施要点

- **硬件机理**：为何在 Kirin 架构下有效（涉及的 UB/L1/L0/带宽/指令特性）。
- **分支选型条件**（若存在多实现路径，给出判定顺序；单实现调优可简述触发条件）：
  - 条件 A → 走路径 A
  - 条件 B → 走路径 B / 兜底路径
- **关键参数与 Tiling 约束**：按 `PlatformAscendC` 查询值参数化，禁止硬编码。

## 3. 核心代码对照（Before / After）

只保留决定性能的核心搬运、计算或同步片段（每段 3~6 行，完整代码留给 §5 支撑 Case）。若 §2 含多条实现路径，写 1 段共性 `Before` 反模式，并按分支编号分列 `After-A` / `After-B`：

```cpp
// Before（共性反模式）:
```

```cpp
// After-A（对应 §2 条件 A）:
```

## 4. 边界、退化条件与副作用

- **适用范围**：shape、dtype、对齐、核数前提。
- **失效或反劣化条件**：明确什么时候不能用（如 UB 溢导致 tile 过碎、引入更高 scalar/sync 开销）。
- **关联瓶颈转移**：优化本瓶颈后，瓶颈通常会转移到哪一侧（如消掉 `mte2` 后暴露 `vector` 或 `scalar`）。

## 5. 支撑 Case

- 关联实测 Case：`[case_id](../../cases/<file>.md)`
