---
name: ascendc-kirin-performance-best-practices
description: >-
  Kirin 端侧 NPU Ascend C 算子性能优化最佳实践库：按性能瓶颈（mte2/mte3/fixpipe/cube/vector/scalar/sync/memory-capacity/startup-and-balance）与芯片代际组织优化经验、参考代码与实测案例，供优化设计与实施阶段查询。
  仅适用于 Kirin 端侧 SoC（Kirin9030/KirinX90 等），不适用于 Atlas 数据中心芯片（910B/950 等，数据中心请使用 ascendc-performance-best-practices）。
  触发：查询 Kirin 算子某类性能瓶颈的优化经验与参考实现、实施优化或沉淀调优案例；
---

# Kirin Ascend C 算子性能优化最佳实践

## 1. 目录结构

本库采用 **「瓶颈主干 + 独立 Case 库」**，按需加载参考文档：

```text
├── SKILL.md                    # 瓶颈导航与 Case 沉淀规则
├── templates/                  # 写作模板（开发者仅用 case_record_template.md）
├── scripts/validate_kb.py      # 结构、frontmatter 与内部链接校验脚本
└── references/
    ├── bottlenecks/            # 【主干】按性能瓶颈分册（跨代手法 + davXXXX/ 代际专属）
    │   ├── INDEX.md            # 瓶颈分册总索引
    │   ├── mte2/               # GM → L1/UB 搬入与读带宽
    │   ├── mte3/               # UB → GM/L1 搬出与写带宽
    │   ├── fixpipe/            # FixPipe 随路后处理与 Cube 结果搬出
    │   ├── vector/             # Vector 计算与执行效率
    │   ├── cube/               # Cube / MTE1 矩阵计算与片上数据流
    │   ├── scalar/             # Scalar 标量编排与下发阻塞
    │   ├── sync/               # 流水线同步与空档气泡
    │   ├── memory-capacity/        # 片上容量（UB/L1/L0）与 Tiling 预算
    │   └── startup-and-balance/# 启动/尾块开销与多核负载均衡
    ├── cases/                  # 【案例库】单算子端到端实测调优记录（平铺索引）
    └── common/                 # 代际隔离规则与性能证据口径
```

- **硬件真源**：芯片参数以 `npu-arch/references/npu-hardware-params.md` 为准；本库四代际差异与隔离规则见 [architecture-scope.md](references/common/architecture-scope.md)。
- **环境边界**：优化与验证只修改算子工程与经验库，不改动 `$ASCEND_HOME_PATH`、`$ASCEND_OPP_PATH` 等系统 CANN SDK 目录，以免污染全局工具链环境。

## 2. 瓶颈分类导航

> **回答约束**：回答瓶颈排查或架构边界问题时，必须显式给出对应文档路径（瓶颈分册如 `references/bottlenecks/cube/guide.md`、跨代边界 `references/common/architecture-scope.md`，并按需引用 `references/cases/README.md`），并明确说明“硬件规格以 `npu-arch/references/npu-hardware-params.md` 为准”。

根据观察到的主要性能瓶颈，直接进入对应分册：

| 瓶颈分类 | 覆盖范围与典型现象 | 常见联动排查 | 入口 |
|---------|------------------|-------------|------|
| **MTE2 搬入** | GM → L1/UB 读流水占满、非对齐小包、跨步/随机读慢、无 L2 重复回读 | `memory-capacity`、`sync` | [mte2/guide.md](references/bottlenecks/INDEX.md#mte2) |
| **MTE3 搬出** | UB → GM/L1 写回/搬出占满、零碎/非对齐写回、多余 workspace 落盘、离散写冲突 | `sync`、`memory-capacity` | [mte3/guide.md](references/bottlenecks/INDEX.md#mte3) |
| **FixPipe 写出** | FixPipe 占比高、Cube 结果写出阻塞、未融合随路量化/Bias/激活导致多余 GM 往返 | `cube`、`sync` | [fixpipe/guide.md](references/bottlenecks/INDEX.md#fixpipe) |
| **Vector 计算** | Vector 算力占满或执行效率低、MemBase 频繁往返 UB、依赖链/Cast/Mask 重 | `scalar`、`sync` | [vector/guide.md](references/bottlenecks/INDEX.md#vector) |
| **Cube 矩阵** | Cube / MTE1 占比高、L1/L0 复用不足、基本块填充浪费 | `mte2`、`fixpipe`、`memory-capacity` | [cube/guide.md](references/bottlenecks/INDEX.md#cube) |
| **Scalar 标量** | 标量发射占满或队列阻塞、循环内地址计算重、指令/VF 下发碎片化 | `memory-capacity`、`startup-and-balance` | [scalar/guide.md](references/bottlenecks/INDEX.md#scalar) |
| **Sync 同步** | 流水线空档大、各单元利用率都偏低、MTE/计算串行、多余 Barrier/Wait | `memory-capacity`、`mte2` | [sync/guide.md](references/bottlenecks/INDEX.md#sync) |
| **片上容量** | UB 或 L1/L0 不够用，被迫切碎 tile、关双缓冲或写临时 GM | `mte2`、`scalar`、`sync` | [memory-capacity/guide.md](references/bottlenecks/INDEX.md#memory-capacity) |
| **启动与均衡** | 小 shape 启动/Prologue 占比高、尾块空转、多核任务切分不均 | `scalar`、`mte2` | [startup-and-balance/guide.md](references/bottlenecks/INDEX.md#startup-and-balance) |

### 导航与代际规则

1. **按代际隔离检索**：代际子目录统一用四位 `davXXXX`（当前为 `dav3003/`、`dav3113/`；详见 [architecture-scope.md](references/common/architecture-scope.md)）。Kirin 全系无 L2、不同代际 L0/向量宽度差异大，直接套用其他代际或云端（910B/950）方案容易越界或退化；查无目标代际实测证据时，如实记录 `architecture_reference_gap`。
2. **区分仿真与真机证据**：引用或沉淀性能收益前先核对 [evidence-and-profiling.md](references/common/evidence-and-profiling.md)，因为端侧真机存在 DDR 竞争与频点波动，`sim_verified` 不能直接当真机结论。
3. **先查上游诱因再治表象**：表面表现为 `mte2` 次数暴增或 `scalar` 占比高时，先排查是否由 `memory-capacity`（小 UB 被迫切碎）或 `sync`（单缓冲串行）引起。
4. **复合瓶颈逐层收敛**：同时存在多个瓶颈时，优先打掉最耗时的主瓶颈，再复测确认新暴露的次生瓶颈。
5. **同步检索实测 Case**：查阅瓶颈 `guide.md` 时同步检索 [cases/README.md](references/cases/README.md)（按主/次瓶颈与代际筛选），尤其是尚未升格手法的分册，优先复用 `sim_verified`/`device_verified` 实测案例。

## 3. 提交实测 Case（开发者权限边界）

- **开发者可执行**：仅在 `references/cases/` 内操作——复制 [case_record_template.md](templates/case_record_template.md) 新增单算子实测 Case（第 5 节升格状态固定填 `未升格`），在 [cases/README.md](references/cases/README.md) 登记一行，最后运行 `python3 scripts/validate_kb.py` 校验。
- **仅维护者可执行**：**开发用户不执行手法升格**，不修改 `references/bottlenecks/`、`references/common/` 与 `templates/`；升格与分册维护由经验库维护者按 [MAINTAINING.md](MAINTAINING.md) 评审后统一执行。

## 4. 与既有 Skill 的边界

- **vs `ascendc-performance-best-practices`**：本 Skill 只覆盖 Kirin 端侧 SoC（DAV_3113/DAV_3003，无 L2、端侧 UB 容量与实测 Case）；Atlas 数据中心（910B/950，arch22/arch35）的算子族优化经验仍归 `ascendc-performance-best-practices`。两者面向不同芯片代际与验证口径，独立维护。
- **vs `ops-profiling`**：本 Skill 面向设计/实施期的 Kirin 端侧瓶颈经验与案例；Ascend NPU 上板 profiling 产物（`op_summary_*.csv` 等）仍归 `ops-profiling`。
