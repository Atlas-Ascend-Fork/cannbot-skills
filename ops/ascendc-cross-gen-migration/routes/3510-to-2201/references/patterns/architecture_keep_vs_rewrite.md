# 卡片：骨架留弃闸门（Keep-vs-Rewrite）与停滞跃迁（Pivot）

## 触发条件

- **Stage 1→2（动笔前）**：决定沿用 A5 内核骨架微修（`ADAPT_IN_PLACE`），还是仅保留 A5 数学语义与 host 契约、从零构建干净 A2 原生骨架（`REWRITE_A2_NATIVE`）。
- **Stage 5（调优中）**：`diagnose_profile.py` 仍有 P0 结构空泡，且连续 **2 轮改动单轮收益均 `<15%`**（陷入局部微调）。

## 根因

- 复杂 A5 遗留骨架若依赖 A5 零成本通路（`L0C→UB`、`SSBuffer`、`NDDMA`、`SIMT`）或多文件串行包装层，直接打补丁往往耗掉 500+ 步调精度，形成强烈沉没成本锁定——后续多轮只敢做 5% 级小修，永远无法突破 2×–5× 结构天花板。

## Stage 1→2 量化决策矩阵（`scan_a5_only.py` 自动机算 + 写入 GATE-1）

命中以下**任意一条** → 强制输出 `ARCH_STRATEGY=REWRITE_A2_NATIVE`：

1. 移除 A5 独占通路后会在内层循环新增 `≥2` 次 GM 中转，或 `usedCoreNum × perCoreWorkspace > 0.5 × L2`（910B 典型 `>96 MiB`）；
2. 原内核由多个串行子模块/包装类组成，内部将每次 `Mmad` 用 `PipeBarrier<PIPE_M>` 或 `SetFlag+WaitFlag` 紧贴串行化，或跨 5+ 文件耦合 A5 调度状态；
3. 源实现为 RegBase / SIMT（D3 级）或简单搬运复用重型通用模板。

否则可输出 `ARCH_STRATEGY=ADAPT_IN_PLACE`。Stage 2 结束必跑 `scan_a2_perf_antipatterns.py --arch-strategy <ARCH_STRATEGY> --fail-on high`：`REWRITE_A2_NATIVE` 下若 `arch22/` 仍 `#include "../..."` 套壳引用含 `A2-PERF-01..04` 的遗留串行模块，将触发不可豁免的 **`A2-PERF-11` (`high`)** 直接阻断，且高危规则豁免必须附 `probe_evidence`。

## Stage 5 停滞→强制架构跃迁协议（Stagnation-to-Pivot）

1. 调优轮次显式分两档：**Tier-1（结构重构：数据流、多槽流水、L0C 累加、确定性算法、L2 工作区重设）**与 **Tier-2（局部微调：tile 参数、局部展开、局部量化）**。
2. 当存在未清零 P0 空泡且连续 **2 轮**均 `<15%` 收益时：**禁止继续 Tier-2 补丁**，基于当前已冻结的精度基线切出独立 git 分支，针对第一 P0 瓶颈执行一次 `tier="structural_pivot"` 重构，用同一冻结精度脚本验收——成则合并、败则秒退。
