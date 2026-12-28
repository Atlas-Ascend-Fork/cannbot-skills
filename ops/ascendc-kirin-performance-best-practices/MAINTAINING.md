# 经验库维护者手册（仅维护者使用）

> 本文档面向经验库维护者，不作为日常算子开发的 Skill 入口。开发用户仅按 [SKILL.md](SKILL.md) 提交实测 Case，不自行执行升格或调整分册。

## 1. Case → 瓶颈手法升格流程

当同一优化手法在 **≥2 个算子或独立场景**复现稳定收益，且对应 Case 均已通过精度与实测核验时，由维护者评审并执行升格：

1. **编写手法专题**：复制 [technique_design_template.md](templates/technique_design_template.md)，落盘到：
   - 跨代通用手法：`references/bottlenecks/<bottleneck>/technique-<slug>.md`
   - 代际专属手法：`references/bottlenecks/<bottleneck>/<davXXXX>/technique-<slug>.md`
   - §1 量化表须保留优化前后绝对值（cycles / us，与 [evidence-and-profiling.md](references/common/evidence-and-profiling.md) 一致）。
   - 多实现路径手法须令 §2 分支选型编号（`A`/`B1`/`B2`…）与 §3 核心代码对照一一对应：`Before` 写 1 段共性反模式，`After` 按分支分列精简核心片段（每条 3~6 行，不抄整份源码，完整实现留给 §5 支撑 Case）。
2. **更新瓶颈分册 `guide.md`**：
   - 在顶部验证状态与 §2「已升格优化手法」表中登记新手法链接；
   - 确保 `verified_archs` 严格对应已有实测证据的代际，未实测代际不提前背书。
3. **回填支撑 Case**：全量支撑列表以 `technique-*.md` §5 为唯一真源；各支撑 Case 第 5 节「升格记录」只回填 `已升格至 ../bottlenecks/<bottleneck>/<file>.md`（及自身对应分支简注），不互列其他同源 Case。

### 已有手法的后续同技术 Case 归并规则

新提交的 Case 与已有 `technique-*.md` 同源时，按增量价值分三类处理，避免手法文档膨胀为流水账：

- **有新信息（新代际 / 新变体 / 新退化边界）→ 增量并入**：在已有 `technique-*.md` 的 §1 量化表补一行（附优化前后绝对值）、更新 `verified_archs` / §2 分支条件 / §4 边界；若引入新实现变体，同步在 §3 补一条精简 `After-<分支>` 片段（3~6 行）；在 §5 追加支撑 Case 链接，并将该 Case 第 5 节回填为 `已并入 ../bottlenecks/<bottleneck>/<file>.md`（不回头修改老 Case）。
- **纯同条件复现（同代际、同变体、无新边界）→ 仅挂链接**：只在 `technique-*.md` 的 §5「支撑 Case」追加链接并回填该 Case 第 5 节，不重复扩写正文与代码段。
- **反例或退化场景 → 补入边界**：优先将失效阈值与反劣化条件补进 `technique-*.md` §4，并在 §5 挂接支撑 Case。

## 2. 新增瓶颈分册

仅当现有 9 类分册无法容纳新瓶颈时，由维护者执行：

1. 复制 [bottleneck_guide_template.md](templates/bottleneck_guide_template.md) 新建 `references/bottlenecks/<new_bottleneck>/guide.md`。
2. 同步更新 [SKILL.md](SKILL.md) 目录树与导航表、3 份 `templates/*.md` 枚举值及 `scripts/validate_kb.py` 的 `REQUIRED_BOTTLENECKS`。

## 3. 审核与结构校验

每次升格或合入 Case PR 前执行：

```bash
python3 scripts/validate_kb.py
```

确认 frontmatter、四位 `davXXXX/` 命名、全部内部链接与 `evals/evals.json` 无错误。
