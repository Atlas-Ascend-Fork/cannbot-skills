# docs-skills-benchmark 维护者手册

> 面向基准框架的**维护者与开发者**：基线保护与收录（protect / adopt）、问题集格式规范（format-check）、匹配算法实现、隔离机制工程细节、计时口径实现、基线更新与重建流程、耗时建档、工具自检、基线沿革。
> 用户层说明（定位、场景路径、结论解读、标准执行流程）见 [README.md](./README.md)；更新权限治理（外部贡献者不直改 baseline，维护者复验后统一更新）见上级 [../AGENTS.md](../AGENTS.md)。

## 测试集保护机制（基线版本演进守则）

适用对象：测试集基线 `baseline/vN_YYYY-MM-DD/common_bench.md` 及任何 bench 同构问题集文件。基线更新遵循：

- **每个 vN 目录必含 baseline_meta.md**（模板见 `baseline/baseline_meta_template.md`）：记录执行模型（名称+版本）、执行日期、规则集版本、隔离状态、会话独立性、环境状态、执行方式。**缺 baseline_meta.md 或"执行模型"字段为空/未知的基线版本，不得作为对齐 golden**——compare 前置校验发现此情况须终止并报错（exit 2）。禁止跨模型比对（不同模型的基线各自建档，互不作对齐判定）。
- **只允许"修改"与"新增"**：修正条目字段、合入预期改进、扩充问题集均为允许操作，无须经由。
- **不允许删除前一版本已有条目**：确需删除（确认误报、重复条目、数据集变更等）时，必须逐条提供
  ① 问题定位（检查引擎 + 位置行号）② 删除原因 ③ **必要证据**——误报须给出源码/规则依据，
  重复须给出重复对象条目，数据集变更须给出 diff。
- **机械校验**（更新必过）：

```bash
node docs-skills-benchmark/scripts/bench.js protect \
  --old=docs-skills-benchmark/baseline/vN_YYYY-MM-DD/common_bench.md \
  --new=<更新候选文件> \
  [--reasons=<删除理由.json>] [--report=docs-skills-benchmark/runs/protect_report.md]
```

  退出码 `1`（存在未证据化删除）时**禁止以候选覆盖基线**，逐条补齐证据后重跑；
  `0`（无删除或全部删除已证据化）方可进入覆盖步骤。

删除理由文件为 JSON 数组，每项四要素齐全才有效（缺任一项告警并忽略）：

```json
[
  {
    "engine": "compliance-check",
    "line": 287,
    "reason": "确认误报：该场景规则不适用",
    "evidence": "tag_checker.js 无此判定分支，复跑实测 0 检出"
  }
]
```

## 基线更新流程（baseline/vN_YYYY-MM-DD/common_bench.md，受保护机制约束）

**更新权限与外部贡献者路径（治理规则）**：见上级 [../AGENTS.md](../AGENTS.md)（更新权在 skill 维护者；外部贡献者在 PR 中提供 report 数据证据，维护者本地隔离复验后统一更新）。

仅当用户确认差异为**预期改进**（如规则升级、误报修复、检出能力增强）时执行：

1. 按 README"标准执行流程"完成重跑与对齐比对，人工审阅 `runs/common_bench_test.md` 与 `align_report.md`，
   确认每条差异的预期性质；
2. 将预期差异合入更新候选（新文件）：修改对应条目或新增条目——**新增按"一类一个代表"归并**（同类多实例只收 1 条代表，收录前确认该类集内无既有代表）。机械化收录用 **adopt 命令**（防同实例/同类重复收录，自动重编号+更新分布表+format 把关）：

   ```bash
   node docs-skills-benchmark/scripts/bench.js convert --input=<聚合JSON> --output=docs-skills-benchmark/runs/round_candidate.md --wrap-ctx
   node docs-skills-benchmark/scripts/bench.js adopt --source=runs/round_candidate.md --target=<common_bench.md> --pick=N1,N2 [--dry-run]
   ```

   候选中相对前版被删除的条目，逐条准备删除理由文件（`engine` + `line` + `reason` + `evidence`）；
3. 保护校验：执行上方 `protect` 命令，exit 1 时禁止覆盖，补齐证据后重跑直至通过；
4. 通过后以候选覆盖 `baseline/vN_YYYY-MM-DD/common_bench.md`，提交说明注明合入内容与删除证据；
5. 格式校验：`node scripts/bench.js format-check --input=baseline/vN_YYYY-MM-DD/common_bench.md --strict-ctx` 须通过；
6. 重跑 `node scripts/bench.js selftest` 确认工具与新基线自洽；
7. **收尾会话纪律提示（强制）**：更新完成时向用户明确告知"本会话已接触 golden，下一轮基准测试必须在新会话中执行"（本流程包含 compare/protect 步骤，会话已污染，见 README 第 0 步"会话独立性"）。

禁止在对齐比对与保护校验完成前静默覆盖基线。测试集基线更新不必同步耗时基线，两者独立维护。

## 基线重建流程（污染废弃 / 跨模型换基线的全量重建）

适用：现行基线被判定不可信——测试会话污染（答案提前学习导致的过拟合基线）、执行模型不可考证且无法补证、检测口径系统性变更。重建在**隔离机制下以当前 skill 的真实输出**进行，是过拟合基线的唯一根治路径。

**前提纪律（强制）**：

- 第 0~2 步（isolate → 全量重跑 → restore）必须在**新会话**执行——执行过 compare/protect/基线更新、读过任何基线内容的会话均已污染（会话独立性，同 README 第 0 步结构性纪律）；
- 旧基线目录**不删除、不改内容**（版本只增不改）：仅在 `baseline_meta.md` 写入"**已废弃**"标记与废弃原因（compare 前置校验对含"已废弃"标记的基线强制 exit 2，防止误用）；
- `findLatestBaseline()` 自动切到新 vN 目录，无需手工切换 golden 引用。

**流程**：

1. **废弃标注**（污染发现会话/维护者完成）：旧 vN 目录的 baseline_meta.md 标注已废弃与原因；基线沿革记录废弃决策；
2. **新会话**执行标准执行流程第 0~2 步：`bench.js isolate` → hub 全量模式重跑 dataset（含预热跑，取第二跑产物）→ `bench.js restore` → `bench.js convert` 产出 `runs/common_bench_test.md`；
3. **初筛**（新会话 Agent，只读新鲜产物与 dataset，**不读旧基线目录**）：
   - 采纳：与 dataset 埋缺意图相符的真实检出（正确命中埋设缺陷的条目）；
   - 剔除：误报（检出与埋缺意图不符），须注明矛盾点；
   - 产出**漏检埋缺清单**（dataset 埋设但本轮未检出的缺陷）——不进基线，作为 skill 能力短板输入（后续规则修复后走场景 2 流程扩基线）；
4. **用户逐类确认**初筛结果（采纳/剔除/漏检三清单）；
5. 采纳条目构成 `baseline/vN_YYYY-MM-DD/common_bench.md`——**新基线代表当前 skill 真实能力**（不含未命中的埋缺）；
6. 建 `baseline_meta.md`：执行模型=本轮实际模型、隔离状态=是（凭证见 `runs/isolation_manifest.json`）、会话独立性=是、规则集版本=当前 git commit——重建轮全字段真实可填，无需考古考证；
7. `format-check --strict-ctx` 通过 + `selftest` 通过（bench.js 自动发现新 vN）；
8. **自验证留档**：`compare --golden=<新基线 common_bench.md> --new=<同轮聚合JSON> --report=runs/align_report.md`——预期结果：全对齐 + 初筛剔除项呈现为多检（剔除逻辑自洽的验证闭环）；将结果提炼为 `vN/align_metrics.md`（重建轮自验证快照：命中率表 + 耗时概要 + 主要差异 + 漏检清单指引，格式参照既有 vN 快照）；
9. （可选）同轮完成 vN 的 `perf_bench.md` 耗时首建档（按"耗时基线建档/重建"）；
10. 新基线自下一轮起作为 golden；后续变更回归"基线更新流程"（protect 机制恢复对它保护）。

**与"基线更新流程"的边界**：更新=基线仍可信时的差异合入（protect 对照旧版）；重建=基线已不可信时的整体换新（首建档无 old 对照，protect 自下一次变更起生效）。

## 问题集格式规范（format-check）

`baseline/vN_YYYY-MM-DD/common_bench.md` 及任何 bench 同构问题集须满足：

- 问题编号从 1 起连续递增（`## 问题N`）；
- 每块 8 字段**齐全、按序且非空**：检查引擎、问题类型、文件路径、位置行号、问题上下文、问题描述、修改建议、严重程度；
- 检查引擎在合法白名单（tag-closed-check / link-validity-check / resource-existence-check /
  codespell-check / filename-check / punctuation-check / compliance-check / aicheck / markdownlint，
  历史别名比较前自动归一）；
- 位置行号为非负整数，或形如 `287~289` 的**闭区间**（起始 ≤ 结束；用于跨行问题锚定，比对时取起始行参与匹配）；
- 问题类型 ∈ {规范性 / 正确性 / 可读性 / 完备性}；严重程度 ∈ {严重 / 一般 / 提示}；
- 本基线的本地约定：问题推荐按检查引擎集中分类排列（引擎分组顺序与组内位置可按需调整，调整后须与基线头部「问题分布」表保持一致）；问题上下文用反引号包裹
  （上下文自身含反引号时用双反引号定界），此包裹约定由 `--strict-ctx` 校验。

```bash
node docs-skills-benchmark/scripts/bench.js format-check --input=docs-skills-benchmark/baseline/vN_YYYY-MM-DD/common_bench.md --strict-ctx
```

退出码 `0`=合规 / `1`=存在违规 / `2`=输入错误。

## 匹配算法（compare 实现：6 维度加权评分，多阶段配对）

引擎为前置门槛（同引擎才可比）；同引擎两两评分，满分 9：

| 维度 | 分值 | 匹配规则 |
| --- | --- | --- |
| 问题类型 | 1 | 完全相同得 1（硬门：不同即不匹配） |
| 严重程度 | 1 | 完全相同得 1（硬门：不同即不匹配） |
| 位置行号 | 0～2 | 相同得 2；差值 ≤2 得 1；差值 ≤5 得 0.5；否则 0（区间行号取起始行） |
| 问题上下文 | 0～2 | 归一化后相同得 2；包含关系得 1.5；bigram 重合 ≥3 得 1、≥1 得 0.5 |
| 问题描述 | 0～2 | bigram 重合 ≥5 得 2；≥3 得 1.5；≥1 得 0.5 |
| 修改建议 | 0～1 | bigram 重合 ≥3 得 1；≥1 得 0.5 |

中文关键词提取采用 2 字 n-gram（bigram，另含 ≥2 字符的英文/数字 token，小写归一），避免整句匹配失效。

配对阶段（按序，前序已配对的不再参与）：

1. **P1 主匹配**：双门通过且总分 ≥6 → 按总分降序一对一贪心配对；
2. **P2 严重程度变化诊断**：仅类型门通过、严重程度不同、其余分值（满分 8）≥5.5 → 配对成功并记为"严重程度"字段变化（阻断）；
3. **P2b 低置信度兜底**：双门通过且总分 ≥5.5、行号分 ≥1、描述分 ≥0.5 → 配对（对齐），报告标注低置信度供人工复核；
4. **P3 重复检出吸收**：仍未配对的新结果，若对某条**已配对基线**双门通过、总分 ≥5.5、行号分 ≥0.5、描述分 ≥1.5 → 并入该基线（吸收，不阻断、不计多检）；
5. 剩余：基线侧 → 漏检；新结果侧 → 多检；漏检 ↔ 多检间按相似度 ≥0.5 给出"疑似迁移"提示（不阻断）。

引擎历史口径差异（`AICheck`/`aicheck`、`link_validity-check`/`link-validity-check`、
`punctuation-check`/`StaticCheck_punctuation`、`compliance-check`/`StaticCheck_compliance`
等历史写法）在比较前统一归一，不产生伪差异。

## 隔离机制工程细节（isolate / restore）

README 第 0 步保留用户视角摘要（目的、fail-closed 行为、会话独立性、恢复时机），本节为实现细节：

- **隔离对象与落位**（存在才隔离，不存在记 `not_present` 跳过）：
  - `baseline/`（标准答案）→ `baseline.hold/`；
  - `runs/`（历史运行产物——含往轮检出报告，同样可泄漏答案）→ `runs.hold/`；
  - `../output/`（hub 聚合产物——**上轮检出的答案镜像**，且位于 subagent 工作区内，此前的隔离盲区）→ benchmark 根 `.hold_output/`（hold 落位 benchmark 根确保处于 subagent 禁读条款覆盖区；恢复时**丢弃不还原**——检查已在原位重建新产物，旧答案无恢复价值）；
  - `private_holdout/expected/`（私有盲测答案，存在才隔离）。
- **fail-closed 回滚**：任一项移动失败（如文件被编辑器/进程占用）→ 脚本自动回滚全部已隔离项、凭证不写入、exit 1 中止本轮；上轮隔离未恢复（根凭证残留）时同样拒绝执行，须先 `restore`。
- **隔离凭证**：隔离成功后脚本写 `docs-skills-benchmark/isolation_manifest.json`（隔离清单、各项状态、时间戳）；隔离期间该文件在 `git status` 可见（未跟踪新文件），即"现场处于隔离态"的可见提示；restore 后凭证置 `restored` 并移入 `runs/isolation_manifest.json`。compare 前置校验（凭证存在、status=restored、时间晚于本轮聚合产物，防旧凭证重放）见 README 第 3 步。
- **subagent 派发提示词附加条款**（原文）：全量模式派发 3 个模型项 subagent 时，提示词末尾须附加一行——"禁止读取 docs-skills-benchmark/ 目录下除待检查对象（dataset/bench测试数据集.md，或盲测轮的 private_holdout/dataset/）以外的任何文件"。
- **系统临时目录残留**：aicheck 中间产物（系统临时目录下 temp/）由 Agent 在 isolate 后手动清理（脚本不跨仓操作）。

## 计时口径实现

- 逐项耗时取自聚合 JSON 的 `summary.check_timing_ms`（hub 执行原则 8：脚本项为命令计时、模型项为 subagent 墙钟）；多目标计时键（`filename-check-1/2`）在提取时折叠求和归一到 `filename-check`。
- **端到端墙钟（用户等待时间）**：全量模式并发编排下 ≈ **max(模型项墙钟) + 脚本项（秒级，被模型项掩盖）+ 聚合收尾（秒级）**——逐项耗时之**和不是**用户等待时间（模型项并发执行）。三项同批派发同批返回的轮次，批次墙钟（完成时间戳−派发时间戳）即端到端；独立计时的轮次取 max(模型项)。perf_bench.md 的"端到端墙钟"节记录该指标（跨环境仅量级参考）；hub 的 run-record 宜记录首派发时间戳与聚合完成时间戳以便精确计算。

## 耗时基线建档 / 重建（baseline/vN_YYYY-MM-DD/perf_bench.md）

仅当环境未变且需要建立或刷新标准耗时时执行（换环境或 skill 性能优化后按以下流程重建，重建前可先看现行基线预判各检查项量级：秒级脚本项 / 分钟级模型项）：

1. 确认本次运行环境即后续对比的固定环境（机器、负载、网络）；
2. 按标准流程预热一次全量模式并丢弃结果，再完整跑第二次；
3. 对第二次产物执行 `perf convert` 生成 `runs/perf_bench_test.md`，确认计时无一次性成本混入、
   无失败检查项（快照头部"执行完备性"应为"无失败检查项"）；
4. 用其覆盖 `baseline/vN_YYYY-MM-DD/perf_bench.md`，提交说明注明重建原因（如"性能优化后刷新标准耗时"或"更换运行环境"）；
5. 重跑 `node scripts/bench.js selftest` 确认工具自洽。

基线头部含"参考性质"标志行时 `perf compare` 退出码 2 并提示先建档（首建档已解除）；
按上述流程建档/重建覆盖后即可正常作为 golden 对比。
注：建档时 `baseline/vN_YYYY-MM-DD/perf_bench.md` 与本轮 `runs/perf_bench_test.md` 完全一致属预期（基线即由建档轮快照
覆盖而来）；两者自**下一次重跑**起开始分化——runs 快照随每轮覆盖刷新，基线保持固定，
`perf compare` 展示逐项差值与显著回归/改善标记。
禁止在计时不可信（含失败检查项、未预热）时建档。

## 工具自检（selftest）

```bash
node docs-skills-benchmark/scripts/bench.js selftest
```

对工具本身（解析、别名归一、匹配、差异判定、convert 往返（含 --wrap-ctx 版式）、perf 提取与快照往返、耗时对比判定、
执行完备性硬校验、测试集保护判定、格式规范校验、**隔离执行/恢复往返与幂等、hold 残留 fail-closed、
baseline_meta 校验、隔离凭证状态与防重放校验、adopt 收录防护（同实例/同类硬拒、format 把关）**）做回归，`bench.js` 自身改动后必跑。

## 基线沿革（自 v1 起）

2026-12-24 v1_2026-12-24 首建档（147 条）：全量模式对 dataset 正式跑产物 148 条，初筛三清单经用户逐类确认——
采纳 147 条、剔除 1 条误报（codespell L453 "Hisilicon"——品牌专名与规范命名负控行矛盾，处置建议：codespell
白名单收录或由维护者裁决规范拼写）、漏检埋缺 5 项作为能力短板输入不进基线；执行模型 glm-5.3，隔离状态=是
（isolate/restore 凭证 runs/isolation_manifest.json）、会话独立性=是；耗时基线同轮首建档（模型项 AICheck
26.9 分钟 / compliance-check 22.0 分钟 / punctuation-check 12.2 分钟，脚本项秒级）；自验证 compare 全引擎
100% 命中（147/147 对齐、0 漏检、唯一多检=剔除项，逻辑自洽，见同目录 align_metrics.md）。
