# docs-skills-benchmark 家族基准回归

> 目的：skill 修改后自动验证检出能力与耗时是否回归，**用户只做判断，不做操作**。
> 基线 = **错题集（目标基准）**：与 dataset 埋缺及检测规则对应的**预期检出全集**，**不因当前检出能力增删**——命中与基线的差距即 skill 能力刻画（见各版本目录 align_metrics.md "能力快照/逐引擎能力表"节）。演进纪律：**只能增不能减**（减须证据化误报/数据集变更，protect 强制）；**收录按"问题类型不重复、一类一个代表"归并**；**禁止通过删减基线条目制造命中率提升**。
> 维护者操作细节（protect / adopt / format-check / selftest、匹配算法实现、隔离工程细节、基线更新与重建流程、耗时建档、基线沿革）见 [MAINTAINERS.md](./MAINTAINERS.md)。

## 文件关系与角色（含数据流）

```text
┌─────────────────┐     ┌──────────────────────────┐     ┌─────────────────┐
│   dataset/       │     │       baseline/           │     │    runs/         │
│                  │     │                           │     │  (gitignore)    │
│  bench测试数据集.md │────▶│  vN_YYYY-MM-DD/         │◀────│  align_report.md │
│  *.svg           │     │  ├── common_bench.md     │     │  isolation_      │
│                  │     │  ├── baseline_meta.md    │     │    manifest.json │
│                  │     │  ├── align_metrics.md    │     │  perf_report.md  │
│                  │     │  └── perf_bench.md(可选)  │     │  (实际 vs 预期)  │
│                  │     │  (最新 vN = 活跃基线)    │     │                  │
└─────────────────┘     └──────────────────────────┘     └─────────────────┘
          │                        │                          ▲
          │                        │                          │
          ▼                        ▼                          │
┌─────────────────────────────────────────────────────────────────┐
│                     scripts/bench.js                             │
│  convert: 聚合JSON → bench格式   compare: 新结果 vs 基线        │
│  perf convert: 提取耗时          perf compare: 耗时对比          │
│  isolate/restore: 防答案泄漏隔离（fail-closed + 凭证）           │
│  protect: 基线保护校验           format-check: 格式校验           │
│  adopt: 按一类一代表收录   selftest: 工具自检（自动发现最新 vN）   │
└─────────────────────────────────────────────────────────────────┘
                               ▲
                               │
                     ┌──────────────────┐
                     │    Agent 编排     │
                     │  (自动执行+提示)  │
                     └──────────────────┘
```

| 文件 | 位置与生命周期 | 角色（回答的问题） | 维护与刷新 |
| --- | --- | --- | --- |
| `dataset/bench测试数据集.md` | dataset/，入库 | 固定输入样例 | Agent 纯增量扩样（新增检测规则时追加，不改既有行号） |
| `dataset/*.svg` | dataset/，入库 | 测试夹具（图片命名/编号/资源引用） | 随样例追加 |
| `common_bench.md` | baseline/vN/，入库 | **比对标准（错题集）**——skill 应检出什么 | Agent 更新 + 用户确认（走 protect/adopt，见 MAINTAINERS.md） |
| `baseline_meta.md` | baseline/vN/，入库 | 基线必备元数据（执行模型/隔离状态等，compare 前置校验对象） | 随 common_bench.md 同步 |
| `align_metrics.md` | baseline/vN/，入库 | **版本能力档案**——逐引擎能力表、三维度、短板与改进方向，从历轮 report 提炼 | 版本建立/快照时（刷新时机见下表） |
| `perf_bench.md` | baseline/vN/，入库（可选） | 耗时比对标准（perf compare 的 golden） | 新增/移除脚本后建议刷新（建档流程见 MAINTAINERS.md） |
| `align_report.md` / `perf_report.md` / `isolation_manifest.json` | runs/，每轮覆盖、不提交 | 本轮比对明细 / 本轮耗时明细 / 本轮隔离凭证 | 自动（覆盖式） |
| `private_holdout/` | dataset 入库；expected **gitignore，仅维护者本地** | 私有盲测（防过拟合，见专节） | 维护者人工埋缺 |
| `scripts/bench.js` | scripts/，入库 | 基准工具 | 开发者（改动后 selftest 必跑） |
| hub 级 `output/` | docs-common-review/output/，gitignore | 聚合产物（隔离期间移至 benchmark 根 `.hold_output/`） | 每次全量运行自动 |

> 测试集基线引擎不包括 markdownlint，该能力源于 [markdownlint 项目](https://github.com/DavidAnson/markdownlint/blob/main/README.md)，本项目暂不做变更。

**数据流**：

```text
全量重跑（隔离中）→ 检出产物
        │ compare --golden=common_bench.md   ← 比对双方永远是「新检出 vs 错题集」
        ▼
align_report.md（本轮明细：命中/漏检/多检）
        │ 人工审阅 + 用户确认（预期改进）
        ├── 新稳定检出 → adopt 归并收录 → common_bench.md（错题集扩充）
        └── 版本快照时机 → 从（多轮）report 提炼 → align_metrics.md（档案刷新）
```

**三条易混淆点**：① align_report 不与 align_metrics 互相比较——前者是单轮明细，后者是提炼档案；② skill 优化后命中变高**不需要改任何文件**（report 本身就是提升证据）；③ align_report 是一次性运行产物，永远不"代替"任何基线文件。

**align_metrics 刷新时机**（档案不是被 report 替代，而是从 report **提炼刷新**——文件路径与结构不变，变的是数字与结论）：

| 触发情形 | 要不要刷 | 依据 |
| --- | --- | --- |
| 错题集变了（adopt 收录新代表 / 条目修订） | **必刷** | 基线更新流程第 2 步快照清单强制；错题集变则档案口径过时 |
| 版本快照了（命中版本基线触发表 5 条任一） | **必刷** | 快照四件套含 align_metrics，版本档案须反映该版本能力 |
| 能力显著变化但错题集没变（skill 优化后复跑，稳定命中较档案数字变化显著——如某引擎命中率变化超 ~5%、漏检清单明显缩短） | **应刷**（提炼 ≥2 次一致采样，只改能力数字与短板清单；不动错题集、不建新 vN） | 档案数字与真实能力脱节即失去"看状态"价值 |
| 单轮数字好看/难看，或与档案小幅出入 | **不刷** | 单轮波动不作数（已知噪声源：连续两次差异一致才判行为变化） |

## 用户体验路径

基线更新与收录的执行细节（protect / adopt / format-check）见 [MAINTAINERS.md](./MAINTAINERS.md)，Agent 按该流程执行，用户只在提示点拍板。

### 场景 1：修改了检查规则（最常见）

```text
用户："我改了 XX 检查项的规则"
  │
  ▼ Agent 自动执行
  ├── 全量模式重跑（脚本+LLM）
  ├── compare 对齐比对
  ├── perf 耗时对比
  │
  ▼ Agent 汇报结果
  ├── ✅ 对齐通过 → 结束
  └── ❌ 不对齐 → 逐类列出差异
        │
        ▼ Agent 判断变更幅度
        ├── 小变更（措辞/级别微调）→ 提示"是否更新基线条目？"
        │     └── 用户确认 → Agent 更新 common_bench.md 对应条目
        └── 大变更（新增/移除脚本、口径翻正、检出数>20%）→ 提示"是否更新基线+记录版本？"
              └── 用户确认 → Agent 更新基线 + 快照到 baseline/vN/
```

### 场景 2：新增了检测规则

```text
用户："我新增了 XX 检查规则"
  │
  ▼ Agent 自动执行
  ├── dataset/ 尾部纯增量追加样例（不改既有行号）
  ├── 全量重跑 → compare → 差异为新检出（多检）
  │
  ▼ Agent 提示
  ├── "新增规则检出 N 条，是否采纳入基线？"
  │     └── 用户确认 → Agent 按"一类一个代表"归并收录代表条目 + 更新分布表
  └── "涉及能力变更，是否记录版本基线？"
        └── 用户确认 → Agent 快照 baseline/vN/
```

> ⚠ **会话纪律提示（场景 1/2 收尾时 Agent 必须告知用户）**：本会话已完成基线更新（接触过 golden），下一轮基准测试必须在新会话中执行（见第 0 步"会话独立性"）；涉及能力变更时建议同轮执行私有盲测（见"私有盲测"章节）。

### 场景 3：只想看当前状态（不修改）

```text
用户："跑一下基准看效果"
  │
  ▼ Agent 自动执行
  ├── 全量重跑 → compare → perf compare
  └── 汇报：命中率 X%、漏检 N 条、多检 N 条、耗时对比表
```

## 自动化与人工决策的分界

| 步骤 | 自动/人工 | 说明 |
| --- | --- | --- |
| 全量重跑 | **自动** | Agent 编排，无需用户操作 |
| convert + compare + perf | **自动** | Agent 依次执行 bench.js 命令 |
| 差异分析 | **自动** | Agent 逐类分类差异 |
| 基线条目更新 | **人工确认** | Agent 提示，用户拍板 |
| 版本基线快照 | **人工确认** | 仅大变更时提示 |
| 耗时基线刷新 | **自动建议** | 新增/移除脚本时 Agent 主动提示刷新 perf_bench.md |
| 基线回滚 | **人工操作** | 用户从 git 历史或 baseline/vN/ 恢复 |

## 基线的作用与数值适用边界

基线即头部定义的**错题集（目标基准）**：命中与基线的差距（漏检）= skill 能力短板，是规则修复的输入——**不是基线的噪声，不因检不出来而删除**（2026-12-24 一次"删题降标准"修订已回退留档，见 v1 baseline_meta.md）。

**正确用法**：① 回归判定（改动 → 重跑 → compare 最新 vN，漏检/多检/字段变化是行为变化信号，能力水平看 align_metrics 逐引擎能力表）；② 演进审计（common_bench.md 受 protect 保护，baseline_meta.md 锁定产生条件）；③ 能力短板驱动（缺口清单 → 规则修复 → 复跑验证）。

**数值的有效性边界——以下情形数值不可直接比**：

| 变量 | 影响与规则 |
| --- | --- |
| **模型不同** | **禁止跨模型比对**——LLM 检出行为随模型变化，不同模型各自建档（baseline_meta"执行模型"锁定，compare 前置校验强制） |
| **环境不同**（机器 / 负载 / 时段 / 缓存） | **耗时数值漂移**，不可直接比——换环境须按"耗时基线建档"流程重建，旧数字不迁移 |
| **网络不同**（内网 / 外网 / 外链可达性） | link-validity 结论随网络变化；compliance 术语源在线失败走本地备份降级，可能引入合规项差异 |
| **skill 代码已变更** | 基线代表建档时点的 skill——变更后重跑对比是**预期用法**（差异即能力变化），但基线数字本身不再代表当前能力 |

**漂移来源与实测量级**（2026-12-24 双轮采样：建档轮 + 隔离环境复测轮，同 skill / 同 dataset / 同模型；样本仅两轮，量级参考非置信区间）：

| 检查项类别 | 漂移来源 | 实测量级 |
| --- | --- | --- |
| 脚本项（tag / codespell / filename / resource / markdownlint） | 确定性执行 | **零漂移**（仅 codespell 词典、resource 目标等上游数据变化时有差异） |
| link-validity | 外链可达性随网络 | 0~全量波动 |
| 模型项（punctuation / compliance / aicheck） | LLM 非确定性（规则族触发随机性） | **检出数 ±20%~30%**：实测 punctuation 60→44（-27%，句末句号 LLM 规则族 18 条整族跨轮不稳定）、aicheck 23→28（+22%）、compliance 54→54（最稳定）；**跨轮命中率 87.1%~100%** |
| 模型项墙钟耗时 | LLM 出 token 速度 / API 延迟 / 竞态 | 分钟级：端到端实测 27 分钟（含竞态抬升）→ 19.6 分钟 |
| 端到端用户等待 | ≈ max(模型项) + 秒级收尾 | 量级参考 **20~30 分钟区间** |

**差异解读规则**：① 先按上表分类——脚本项差异 = 真实变化优先排查，模型项差异先查波动源；② **连续两次差异一致才判定 skill 行为变化**，单轮差异按"已知噪声源"解读（LLM 表述波动、subagent 行号漂移与检出数 ±1、耗时抖动）；③ 跨轮不稳定的 LLM 规则族建议同环境复跑验证再定修规则还是标波动敏感；④ 耗时差异提示级不阻断（宽阈值），跨环境不可比；⑤ 网络相关差异需人工复核——link-validity 随内外网变化（无外网可加 `--disable-external`，但结果与含外链结论的基线不可直接对齐），compliance 术语/敏感词参考数据每次运行重新拉取，上游更新可能引入合规项差异。

## 标准执行流程（Agent 自动编排，用户只需决策）

Agent 在 docs-common-review 会话中按以下流程自动编排，用户**不需要手动执行任何命令**：

### 第 0 步：基线隔离（防答案泄漏，必做，脚本化 fail-closed）

检查阶段（第 1 步）前将答案与历史产物移出，使检测引擎（subagent/主会话降级路径）与编排会话在检查期间**在文件系统上无法接触**标准答案：

```bash
node docs-skills-benchmark/scripts/bench.js isolate
```

- **隔离对象**：`baseline/`（标准答案）、`runs/`（历史产物，同样可泄题）、hub 级 `../output/`（上轮检出的答案镜像，恢复时丢弃不还原）、`private_holdout/expected/`——存在才隔离，不存在记 `not_present` 跳过
- **fail-closed**：任一项移动失败 → 脚本自动回滚全部已隔离项、凭证不写、exit 1 中止本轮，**禁止跳过隔离继续执行检查**（关闭占用文件的编辑器后重试）；上轮隔离未恢复时同样拒绝执行，须先 `restore`
- **会话独立性（结构性纪律，非自律声明）**：**第 0~1 步只允许在"本会话未执行过 compare / protect / format-check / 基线更新流程、未读过任何 baseline/ 基线文件与上轮 runs/ 报告"的会话中启动**——这些操作均会读取 golden，构成明确的污染证据，命中任一即本会话已污染，**必须新开会话执行基准**；做过基线更新（场景 1/2）的会话收尾时必须提示用户"下一轮基准须新会话执行"。第 2~5 步读 golden 时检测产物已落盘固定，不受影响，可与第 0~1 步同会话；aicheck 主会话降级路径同理（主会话即检测引擎，须满足同一前置，不满足时换新会话重跑或如实声明污染状态）
- **subagent 派发提示词附加条款**：派发 3 个模型项 subagent 时，提示词末尾附加"禁止读取 docs-skills-benchmark/ 目录下除待检查对象以外的任何文件"
- **恢复时机**：第 1 步检查全部完成（含预热跑）、聚合产物落盘后执行 `node docs-skills-benchmark/scripts/bench.js restore`，随后才执行第 2 步（convert）与第 3 步（compare）
- 隔离/恢复的工程细节（凭证结构、`.hold_output` 落位、临时目录清理）见 [MAINTAINERS.md](./MAINTAINERS.md)

### 第 1 步：全量模式重跑

按 [hub 全量模式](../workflows/full-review.md) 对基准样例执行 9 项检查（含 3 个模型项 subagent）：

- 检查对象：`docs-skills-benchmark/dataset/bench测试数据集.md`（绝对路径）
- 项目根目录：`docs-common-review`（中间产物落系统临时目录的会话工作区，见门禁模式第 1 步；不再产生项目根 `output/` 文件）
- 基准场景不询问 csv/md 导出、不询问模式（固定全量模式），聚合完成后直接清理中间产物
- 最终产物：`docs-common-review/output/docs-common-review-result.json`（hub 安装目录 output/，单槽覆盖）
- **预热（仅当本次目的含耗时对比时）**：首跑含 cspell 词典安装、术语源拉取、外链首访等一次性成本，
  会污染计时——先完整跑一次并**丢弃其结果**，取第二次运行的产物做耗时对比；仅做检出对齐时无需预热。

### 第 2 步：转换为 bench 格式

```bash
node docs-skills-benchmark/scripts/bench.js convert \
  --input=docs-common-review/output/docs-common-review-result.json \
  --output=docs-skills-benchmark/runs/common_bench_test.md
```

产出与基线同构的"问题N" Markdown（引擎名使用基线写法，可直接与 `baseline/vN_YYYY-MM-DD/common_bench.md` diff 肉眼比对）。加 `--wrap-ctx` 时上下文按基线 `--strict-ctx` 版式包裹，**产物可直接作为基线收录（adopt）的原料**（adopt 见 MAINTAINERS.md）。

### 第 3 步：对齐比对（含执行完备性硬校验）

```bash
node docs-skills-benchmark/scripts/bench.js compare \
  --golden=docs-skills-benchmark/baseline/vN_YYYY-MM-DD/common_bench.md \
  --new=docs-common-review/output/docs-common-review-result.json \
  --report=docs-skills-benchmark/runs/align_report.md
```

退出码：`0`=对齐；`1`=不对齐（存在阻断性差异，**或**存在未成功执行的检查项，**或**隔离凭证未通过——本轮结论 INVALID）；`2`=输入错误（含 golden 缺 baseline_meta.md / 执行模型不可考证）。
`--new` 也可指向第 2 步的 `runs/common_bench_test.md`，但**执行完备性硬校验仅在 `--new` 直接传聚合 JSON 时
生效**（失败清单只存在于 JSON 的 `summary.failed_check` 中），标准流程建议按上例传 JSON。
需要更严口径时加 `--strict`；本地调试可加 `--allow-no-isolation` 豁免隔离凭证校验（报告头标注审计痕，结论不可作为回归判定依据）。

**前置校验（进入比对前，脚本强制——第 0 步隔离机制的验证闭环，隔离是否真正执行过由凭证证明而非依赖执行者自觉）**：

- **基线元数据校验**：golden 同目录 `baseline_meta.md` 须存在且"执行模型"非空非"未知"，否则 exit 2 终止（防跨模型比对）；
- **隔离凭证校验**：`runs/isolation_manifest.json` 须存在、status=restored、凭证时间晚于本轮聚合产物（防旧凭证重放）——不满足时报告头标注"**本轮对齐结论 INVALID**"并 exit 1。

**执行完备性硬校验**：`--new` 为聚合 JSON 且 `summary.failed_check` 非空时，`compare` 强制判不对齐
（exit 1），对齐报告首部逐项列出失败检查项与原因——存在失败检查项时漏检数与问题总数不代表全量结论，
须先修复检查项执行后重跑基准，再进行对齐判定。

### 第 4 步：耗时对比（提示级）

```bash
node docs-skills-benchmark/scripts/bench.js perf convert \
  --input=docs-common-review/output/docs-common-review-result.json \
  --output=docs-skills-benchmark/runs/perf_bench_test.md
node docs-skills-benchmark/scripts/bench.js perf compare \
  --golden=docs-skills-benchmark/baseline/vN_YYYY-MM-DD/perf_bench.md \
  --new=docs-skills-benchmark/runs/perf_bench_test.md \
  --report=docs-skills-benchmark/runs/perf_report.md
```

退出码：`0`=已生成耗时对比报告（**提示级，不代表基线对齐结论**）；`2`=输入错误
（如耗时基线尚未建立——首次使用先按 MAINTAINERS.md"耗时基线建档"建立，再进入本步）。
`--new` 也可直接传聚合 JSON 跳过 `perf convert`；快照文件用于留档，建议保留。

### 第 5 步：反馈

- **对齐结论**（compare）：对齐（exit 0）时汇报"基线回归通过"，附各引擎检出数。
- **不对齐**（exit 1）时，**必须**逐类反馈：
  - 执行完备性：失败检查项逐项（名称 + 原因），本次基准不可信；
  - 检出差异：漏检（基线有、新结果无）、多检（新结果有、基线无）、关键字段变化（严重程度/问题类型/行号/文件）、
    文案差异（默认仅提示）、网络相关差异（link 项需人工确认）。
- **耗时对比**（perf）：逐项耗时对比表、显著回归/显著改善标记、本次无计时与基线未收录项——
  **提示级**，不改变基准回归通过判定，禁止仅凭耗时差异判基准不通过。
- 禁止替用户直接判定"对齐/可忽略"。

## 对齐判定口径

| 差异类别 | 判定 | 说明 |
| --- | --- | --- |
| 漏检 / 多检 | ❌ 阻断 | 检出集合变化，skill 行为改变的核心信号 |
| 严重程度、问题类型、行号、文件变化 | ❌ 阻断 | 同条问题的关键属性改变 |
| 执行完备性（failed_check 非空） | ❌ 阻断 | 存在未成功执行的检查项，本次结果不完整、漏检数不可信 |
| 上下文/描述/建议措辞差异 | ⚠️ 默认不阻断 | LLM 表述波动；`--strict` 升级为阻断；脚本类引擎的措辞变化会附提示 |
| 基线外引擎（如 markdownlint） | ℹ️ 不参与判定 | 现行基线未收录该引擎；如需纳入，走"基线更新流程"以新增合入 |
| link-validity-check 差异 | ℹ️ 网络注记 | 外链可访问性随环境变化，反馈时标注"需人工确认" |
| 重复检出吸收 | ℹ️ 不阻断 | 同一缺陷的重复报告并入已配对基线，不计多检（同一缺陷一票制），报告单列"吸收"节供人工复核 |

匹配算法（引擎前置门槛 + 6 维度加权评分 + 多阶段配对 + 历史别名归一）实现细节见 [MAINTAINERS.md](./MAINTAINERS.md)。

## 耗时对比口径（perf，提示级）

| 差异类别 | 判定 | 说明 |
| --- | --- | --- |
| 脚本项显著回归 | ❌ 提示标记 | Δ>+50% **且** Δ>+10s 同时满足才标记（脚本项确定性强，抖动主要来自环境） |
| 模型项显著回归 | ❌ 提示标记 | Δ>+100% **且** Δ>+60s 才标记（模型项为 subagent 墙钟：LLM 出 token 速度 + API 延迟，天然波动大故放宽） |
| 显著改善 | ✅ 提示标记 | 与显著回归对称的阈值 |
| 本次无计时（基线有） | ⚠️ 提示 | 该检查项本次未执行成功或被跳过，结合执行完备性确认 |
| 基线未收录（本次有） | ℹ️ 提示 | 新增计时项；如需纳入，走"耗时基线建档/重建"（见 MAINTAINERS.md） |

三条硬约束：① **提示级不阻断**——耗时差异只呈现在 perf_report.md，不改变 compare 的对齐结论与退出码，仅当同环境连续多次"显著回归"且可复现时才怀疑性能劣化；② **仅同环境可比**——换环境（含换机器、CI 与本地互比）须先重建耗时基线，旧数字不迁移；③ **预热后取第二跑**——首跑一次性成本不计入标准耗时。计时口径与端到端墙钟的实现细节见 [MAINTAINERS.md](./MAINTAINERS.md)。

## 版本基线记录（baseline/ 目录，用户确认制）

**触发条件**（满足任一即提示用户）：

| 变更类型 | 判定标准 |
| --- | --- |
| 新增/移除检查脚本 | 新增 .js 脚本文件或删除既有脚本 |
| 规则口径翻正 | 检查方向反转（如空格口径从"加空格"改为"不加空格"） |
| 新增规则类别 | 新增独立的 rule_name（如"公式格式检查""表图编号连续"） |
| 检出数变化 >20% | 任一引擎检出条数相对上轮变化超过 20% |
| 基线条目批量变更 | 单次新增 ≥5 条或删除 ≥3 条基线条目 |

**不触发**（日常修改无需记录版本基线）：措辞/描述/建议微调、级别微调（提示→一般等）、文档/SKILL.md 补充、单条基线修正。

**流程**：

1. Agent 检测到上述触发条件 → 在基准比对反馈中**提示用户**："本次改动涉及 XX（变更类型），是否记录版本基线到 baseline/？"
2. 用户确认 → 快照 common_bench.md + baseline_meta.md + align_metrics.md（本轮对齐指标提炼留档）+ perf_bench.md（如已建档）到 `baseline/vN_YYYY-MM-DD/`（**版本自包含**：用户直接看最新 vN 目录即可了解当前基线全貌与历史对齐情况）
3. bench.js 自动发现最新 vN 目录（`findLatestBaseline()`，同版本号多目录时取日期更新者），无需维护根目录副本
4. 用户拒绝 → 仅更新最新 vN 内的基线文件，不新建版本目录
5. baseline/ 目录只增不改，需要回滚时从 git 历史或旧 vN 目录拷贝文件到新 vN 目录

**盲测联动（强制提示）**：命中上表触发条件的变更——正是规则对测试集过拟合风险最高的时机——Agent 必须在同一反馈中提示用户"是否同轮执行私有盲测（private_holdout）？"（用户可拒绝但须留痕）。

## 私有盲测（private_holdout/，防规则开发对测试集过拟合）

**问题**：公开埋缺集（dataset/）与基线对规则开发会话可见——"我知道 L55 要检出调用不一致"式的前见会让规则修改无意中对齐测试集预期，命中率虚高但泛化能力未验证。私有盲测集是唯一能暴露此类过拟合的手段（业界参照 GSM1k：同源开发导致的准确率虚高可量化达两位数）。

**结构**：

| 目录 | 内容 | 入库 |
| --- | --- | --- |
| `private_holdout/dataset/` | 盲测样例 + 夹具（**输入本身非答案**，subagent 检查对象） | 入库 |
| `private_holdout/expected/` | 预期检出，bench 同构 8 字段格式（`format-check` 校验） | **gitignore，仅维护者本地** |

- **规模**：12~20 条埋缺覆盖主要引擎与规则族（小而私比大而公有效；盲测答案从未进入任何开发会话上下文是唯一有效条件）
- **触发**：版本基线触发条件命中时同轮执行（见上节"盲测联动"）；日常微调不触发
- **规程**：与主流程同构、零特殊分支——新会话执行 `bench.js isolate`（隔离清单已覆盖 `private_holdout/expected/`）→ 对 `private_holdout/dataset/` 执行 hub 全量模式（subagent 禁读条款同主流程第 0 步）→ `bench.js restore` 后 `compare --golden=private_holdout/expected/<盲测答案>.md`
- **结论独立**：主基线对齐但盲测不对齐 → **过拟合信号**（规则修改对齐了已知测试集但未泛化），须回审视规则修改本身；两者都不对齐 → 真实回归
- **答案维护纪律**：expected/ 与主基线同受 protect 机制精神约束（只增不删、删除须证据化，见 MAINTAINERS.md）；**严禁在盲测执行前的任何会话中读取 expected/ 内容**；盲测样例不定期轮换为长期项；发现盲测集内容已泄漏进开发会话时，该轮盲测作废并须重建
