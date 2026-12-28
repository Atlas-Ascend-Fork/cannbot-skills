# M1: pipeline

## 元数据

- id: M1
- applies_when: 每个 case 都适用；通常先做 M1，其他方法依赖它的分诊结果
- requires:
  - `camodel_log`（缺失 `M1-camodel-pipeline.json` 时由 `scripts/camodel_pipeline.py` 生成）
  - 算子源码（kernel / host / tiling / `cases.yaml`，只读）
- produces:
  - `M1-camodel-pipeline.json/csv`（分析中间产物）
  - 独立报告 `M1-pipeline.md`（按 `templates/M1-pipeline-report.md`）
  - 每 case（多核为每核）的 `dominant_pipe` 与汇总瓶颈结论
- depends_on: none
- shared_refs:
  - ../../SKILL.md

## 指标口径

| 指标 | 含义 | 用途 |
|---|---|---|
| `total_cycles` | 优先取仿真器 `done` 尾行总耗时 `done_tick - start_tick`（原指令活跃窗口另记 `instr_span_cycles`；无 `done` 尾行时回退 `last_cycle - first_cycle + 1`；多核时顶层为全核跨度，各核自身跨度在 `cores[<core>]`） | 主指标；若触发 `log_truncated` 须标缺口，勿信残余 pipe 占比 |
| `primary_core` / `cores` | 仅多核输出：顶层 `vector_busy` 与各 pipe 指标只取 `primary_core`（`total_cycles` 最大的核），且顶层 `busy_ratio` 分母是全核跨度，占比被稀释；每核自身的 `total_cycles` 与 pipe 指标在 `cores[<core>]` | 多核瓶颈判定必须逐核读 `cores[<core>]`，顶层 pipe 指标不作判定证据 |
| `log_truncated` | 分层判据：①`id_jump`（第一判据）：最小指令 ID>64，说明前段指令被卷掉；②`coverage`（兜底，ID 回绕归零场景）：`log_coverage_ratio<0.5` 且首条指令晚于 `start_tick` 1000+ cycles；无 `done` 尾行时仅剩 `id_jump`。告警文本用 `[id_jump]/[coverage]` 标注触发层 | 触发后 pipe busy 禁用于瓶颈判定，`dominant_pipe` 标 `unknown` |
| `vector_busy.busy_cycles` / `total_cycles` | `PUSHQ` 指令 `issue→completion` 区间并集（VF 级窗口，含 VF 内等待） | 看 vector 侧忙不忙；`busy_ratio` 分母是 case `total_cycles` |
| `cube.busy_cycles` | CUBE 指令 `issue→completion` 区间并集（wall-clock busy） | 仅当存在 `cube` 时使用 |
| `mte1/mte2/mte3/fixp.busy_cycles` | 指令 `issue→completion` 区间并集（wall-clock busy；popped 缺失时回退 completion stamp） | 看搬运/写回；来源见 `busy_cycles_source` |
| `scalar.busy_cycles` | SCALAR 指令 `issue→completion` 区间并集 | 判断标量侧忙不忙 |
| `dcache` / `icache` | 命中/缺失、miss ratio | 看访问模式；不可用时省略 |

## 步骤

1. **生成 M1 指标（如缺失）**：运行 `scripts/camodel_pipeline.py --log-root <camodel-root> --out <analysis-dir>`，得到 `M1-camodel-pipeline.json/csv`。
2. **读指标**：列出 `total_cycles` 和各 pipe 的 `busy_cycles / busy_ratio`（scalar/mte 各自带 `events` 条数，vector 无 events），确定 `dominant_pipe`；多核（JSON 含 `cores`）时逐核读 `cores[<core>]`，为每核分别确定 `dominant_pipe`。
3. **判定**：对照判据表与源码总结主要瓶颈，不写原因（原因类推测按 `../../SKILL.md` §5 只记入报告推断条目）。
4. **写报告**：按 `templates/M1-pipeline-report.md` 独立输出 `M1-pipeline.md`。

## 判据表

**总规则**：`dominant_pipe` 取 `busy_ratio` 最大的 pipe（`scalar`/`vector`/`cube`/`fixp`/`mte2`/`mte3`）；各 pipe 占比均低时不硬判，落 `mixed`/`unknown`。

| 瓶颈类别 | 主要证据 |
|---|---|
| `startup` / `tail` | 头尾空隙占比高（`first_cycle - start_tick` / `done_tick - last_cycle` 相对 `total_cycles`）、多核 `cores` 跨度偏斜大、小 shape |
| `mixed` / `unknown` | 多个 pipe 都低、证据不足 |

占比均低的机制解释（同步串行、带宽/包效率等）不设瓶颈类别，只写入报告推断条目。

## 脚本（可选）

- `scripts/camodel_pipeline.py`：从 `camodel_log` 生成 `M1-camodel-pipeline.json/csv`（支持 `--log-root` 批量或 `--sim-log` 单 case）；
- 脚本只提供指标，最终瓶颈结论按本文件的判据表与源码判断。

## 证据要求

遵循 `../../SKILL.md` §5。

## 输出报告

按 `templates/M1-pipeline-report.md` 独立输出 `M1-pipeline.md`。

## 跨 case

- 区分所有 case / 所有核共有的瓶颈与特定 shape/dtype/分支或特定核特有的瓶颈，注明影响范围。

## 限制

- CAMODEL tick 不等于真机 cycle，看比例和结构，不迷信绝对值；
- MTE2（GM→UB/L1）与 MTE3（UB→GM）分开定位，不笼统写 memory；
- 没有源码时，只报瓶颈现象，不写原因类推断；
- M1 只做分诊，不替代下游专项方法（如 M2）。
