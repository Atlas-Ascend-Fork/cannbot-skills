---
name: ascendc-docs-review
description: |
  算子资料质检统一入口（hub）：路由与编排 ascendc-docs-review 家族四个子 skill（docs-readme-review / docs-aclnn-api-review / docs-torch-api-review / docs-regop-comment-review）。提供 readme/aclnn/torch-check-mode 单类型离线质检（支持多选，多 skill 并发）与 PR-review-mode（PR 链接 / PR 编号 / commit 号触发，按变更分发对应子 skill，默认覆盖全部受影响资料）；多选与 PR 模式聚合输出统一汇总 JSON。
  当用户提到以下场景时必须使用本技能：算子资料质检模式选择或多选组合（如"同时检测 aclnn 和 torch"）、算子 PR 资料检视（PR 链接 / PR 编号 / commit 号）、多份算子资料联合检查、新增/废弃接口配套索引核对——即使用户没有明确说"模式"或"hub"。仅点名单一资料类型且未要求多选/编排时直达对应子 skill，不经本入口。
version: 1.0.0
metadata:
  author: Huawei Technologies Co., Ltd.
  category: utility-doc
---

# 算子资料质检统一入口（hub）

本 skill 是 ascendc-docs-review 家族的编排入口：自身不定义质检规则，职责限定为 模式路由 → 确定待执行 skill → 依赖检查 → 并发调度 → 结果聚合。各资料类型的规则真源在子 skill 的 references/ 处（知识依赖单向：本 skill 只消费，不复制、不修改它们的规则定义）。

## 质检能力（按资料类型）

| 资料类型 | 子 skill | 规则真源 |
| --- | --- | --- |
| 算子 README（`{op_class}/{op_name}/README.md`） | docs-readme-review/SKILL.md | references/readme-rules-{1,2,3}.md |
| ACLNN API 文档（`aclnnXxx.md` 两段式） | docs-aclnn-api-review/SKILL.md | references/aclnn-rules-{1,2,3,4}.md |
| PyTorch API 文档（`torchapi_xxx.md`） | docs-torch-api-review/SKILL.md | references/torch-rules-{1,2,3}.md |
| 算子原型注释（`op_graph/inc/*.h` doxygen 注释） | docs-regop-comment-review/SKILL.md | references/field-spec.md、writing-example.md |

## 执行逻辑（四步）

第 1~2 步对所有模式生效；第 3~4 步仅适用于 hub 编排路径（多选 / PR-review-mode），单选直达场景在第 2 步分叉后即离开本入口。

### 第 1 步：模式选择（支持多选）

| 模式 | 输入 | 执行方式 | 网络 |
| --- | --- | --- | --- |
| readme-check-mode | 算子 README 文档路径/目录/内容 | 进入 docs-readme-review/ 按其 SKILL.md 执行 | 离线 |
| aclnn-check-mode | `aclnnXxx.md` 路径/目录/内容 | 进入 docs-aclnn-api-review/ | 离线 |
| torch-check-mode | `torchapi_xxx.md` 路径/目录/内容 | 进入 docs-torch-api-review/ | 离线 |
| PR-review-mode | PR 链接 / PR 编号 / PR commit 号 | 本 hub 编排，见"PR-review-mode 执行细则" | 需访问目标仓远端 |

组合与判定规则：

- **单类型模式支持多选**：readme/aclnn/torch-check-mode 可任意组合，例如"同时检测 aclnn 和 torch"；原型注释检查（regop）无独立模式名——单独检查直达 docs-regop-comment-review，多选/PR 模式的待检集合含 `op_graph/inc/*.h` 时自动纳入（见第 2 步）。
- **PR-review-mode 为独立编排模式**：不与单类型模式组合，其检视范围由 PR 变更集推导（默认覆盖全部受影响资料类型，可显式限定子集）。
- 用户未明确模式或输入无法自动判定（给出 PR 链接/编号/commit 号 → PR-review-mode；给出文档路径 → 按路径特征匹配对应单类型模式）时，**必须以可勾选（多选）选项形式询问用户**，可勾选项固定为五类：**README 质检 / ACLNN 文档质检 / PyTorch 文档质检 / 原型注释质检 / PR 审查（PR 链接·PR 编号·commit 号）**——必须包含 PR 审查项，禁止只列文档资料类型而遗漏 PR 模式；禁止猜测或默认选某个模式直接执行；用户明确跳过时按已判定项执行并告知。

### 第 2 步：确定待执行的 skill

- 所选模式映射到子 skill 集合（去重），生成任务清单（todo）向用户展示；每类型需用户提供至少一份待检文档（路径/目录/内容），某类型缺目标时该类型记 `skipped` 并回问，禁止空跑。
- **单选 1 个单类型模式**：直达该子 skill 独立执行（产物按子 skill 自有输出规则，不经 hub 编排——离线零开销场景；regop 直达仅覆盖原型注释检查）。
- **多选（≥2 个单类型模式）**：进入 hub 编排（第 3、4 步 + 聚合）；涉及 `op_graph/inc/*.h` 原型注释的多选场景将 docs-regop-comment-review 一并纳入待执行集合。
- **PR-review-mode**：按"变更资料识别表"推导待执行集合，走第 3、4 步与阶段链。

### 第 3 步：环境依赖最小化检测

**只检待执行 skill 对应的依赖，执行哪个 skill 才检查哪个 skill 的依赖，禁止无差别预检预装**（对齐 docs-common-review 的依赖分级按需原则）：

| 执行单元 | 依赖 | 缺失处理 |
| --- | --- | --- |
| 离线检视（readme/aclnn/torch/regop） | OpenCode LLM 运行环境（恒需）；待检文档文件存在且可读 | 文档缺失 → 该类型记 `skipped`（含原因）并回问；LLM 环境缺失即本入口无法运行，不属于逐项检查范畴 |
| 代码一致性检查（各子 skill 的正确性/一致性类别） | 就近代码文件可定位（`op_host/*_def.cpp`、`torch_extension/*.py`、`aclnn_xxx.h` 等） | 按各子 skill 自身规则处理（跳过并记原因或将原因作为问题报告），不计为环境失败 |
| PR-review-mode 取数 | git + 网络（fetch merge-requests 引用、同步远程 master） | 取数失败 → 终止该模式并明确提示，禁止产出空报告 |

失败隔离：任一依赖缺失只影响对应 skill/模式（记 `skipped` 或 `failed_checks`，含具体原因），其余 skill 照常执行并完成聚合。

### 第 4 步：并发执行

- **并发依据**：多个 skill 的检测对象是**不同文档**，分项输出各自隔离（`output/docs-review/<doc_type>/`）、计时文件每单元独立、无共享中间文件，互不冲突（子 skill 变更时须维持"无共享中间文件"约束）。
- **派发规范**：待执行集合确定且依赖检查通过后，**单条消息同时派发全部 skill**（每 skill 一个 subagent；subagent 提示词必须预置 检查对象、项目根目录、输出目录、检查范围，免交互）；**禁止"等 skill1 检测完成再执行 skill2"的串行编排**。Agent 派发混排在同一条消息内完成。
- **禁止主会话自检（编排路径硬约束）**：多选/PR 编排路径下，分项结果必须由**子 skill 执行路径**产出（subagent 派发，或降级后逐个调用子 skill 按其 SKILL.md 流程执行并落盘标准分项结果文件）；主会话直接读取规则文件代替子 skill 产出分项结果属违规——即使规则文件就放在手边。
- **subagent 非空回执**：每个 subagent 最终回复必须为非空回执（分项结果文件路径 + 检出问题总数；检出 0 条时也须落盘结果文件并写 `[]` 后回执）；空回复视同执行失败，重派一次，仍失败按失败隔离处理，禁止用空结果冒充。
- **顺序例外**：汇总输出（阶段 3）消费各分项结果，须在**全部 subagent 返回后**由 hub 顺序执行；它不参与并发。
- **宿主降级（须显性声明）**：运行环境不支持 subagent/同消息多派发（如宿主无 Task 工具）时，降级为**逐个调用子 skill 顺序执行**（仍按各子 skill SKILL.md 流程产出分项结果，禁止主会话自检）；降级**必须在最终回复中明确告知**（如"当前环境不支持并发派发，已降级为顺序执行，耗时相应增加"），未声明降级而直接由主会话产出分项结果即违规。
- 计时沿用"输出与产物管理"约定：`output/timing/<单元名>.txt` 每单元一个文件，禁止多单元共写。

## PR-review-mode 执行细则

### 触发输入（必须提供其一）

- **PR 链接**：含 pr_number，按链接仓与本地 `origin` remote 核对目标仓一致，不一致时以链接仓为准并提示用户
- **PR 编号**：`PR：<n>` 或"请审查/检查/评审 PR \<n\>"等触发词（自然语言 PR 触发词优先归本 hub 综合检视，显式 `/docs-regop-comment-review` 前缀或明确只要原型注释检查时直达该子 skill），目标仓取用户当前仓库的 origin
- **PR commit 号**（head SHA）：目标仓取用户当前仓库的 origin，直接 `git checkout <commit>` 定位到该提交（checkout 失败时提示该提交可能不在目标仓，禁止凭空推断）；此场景跳过阶段 1 的 merge-requests 引用获取；diff 基线仍取 `remotes/origin/master`

### 阶段链

| 阶段 | 动作 |
| --- | --- |
| 1 变更圈定 | `git fetch origin master` → `git fetch origin refs/merge-requests/<n>/head:pr_<n>` → `git checkout pr_<n>` → 三点 diff 圈定变更文件（具体命令与陷阱见 [docs-regop-comment-review 的"切换到 PR 分支"节](docs-regop-comment-review/SKILL.md)：必须三点 diff、必须用 `remotes/origin/master` 为基线） |
| 2 资料识别分发 | 按下表将变更文件映射到子 skill；分项结果由 hub 在派发指令中显式指定输出到 `output/docs-review/` 工作区（子 skill 以指定目录为准），多个子 skill 按"第 4 步：并发执行"单条消息同时派发 |
| 3 汇总输出 | 执行 `scripts/aggregate.js` 聚合各子 skill 分项结果为统一汇总 JSON（确定性排序，同输入逐字节一致），落 `<产物目录>/pr_<n>-docs-review-result.json`（见"输出与产物管理"） |

### 阶段 1 取数快速失败（有界约束，防无界重试）

阶段 1 的取数命令组遵循**快速失败**，严禁任何形式的无界重试/循环：

- **前置自检（最先执行，任一不满足即判取数失败并直接终止）**：`git rev-parse --show-toplevel` 确认当前目录在 git 仓内；`git remote` 确认存在 `origin` remote。两者任一失败（非 git 仓 / 无 origin）→ 立即终止 PR 审查并输出失败提示，**禁止尝试 `git init`、重新 clone、更换 URL 等任何补救动作**——这些补救在取数失败场景下无意义且徒耗时
- **有界执行**：每条取数命令（fetch/checkout）失败后**不得原样重试**，至多换一条等价命令再试一次；网络类命令连续 2 次失败即判取数失败；阶段 1 命令总数超过 5 条仍未取得变更集即判取数失败
- **失败即终止**：取数失败（非 git 仓、无 origin、fetch 不可达、PR 引用不存在、提交不在目标仓）→ 终止 PR 审查，输出"取数失败"提示（具体原因 + 所需条件：git 仓内运行、origin 可达、PR 引用/commit 存在），禁止产出空报告、禁止进入阶段 2/3、禁止虚构检查结果

### 变更资料识别表

| 变更文件特征 | 资料类型 | 调用 |
| --- | --- | --- |
| `{op_class}/{op_name}/README.md` | 算子 README | docs-readme-review/（hub 派发模式：输入 PR 分支上的该文件） |
| `**/docs/**/aclnn*.md` | ACLNN API 文档（两段式） | docs-aclnn-api-review/ |
| `**/docs/**/torchapi_*.md` | PyTorch API 文档 | docs-torch-api-review/ |
| `op_graph/inc/*.h`（含 `REG_OP` 原型注释） | 算子原型注释 | docs-regop-comment-review/（hub 派发模式：传入 PR 分支上的该文件与 diff 范围，按注释块为单位评审，输出约定见其 SKILL.md「hub 派发模式」节） |
| `docs/zh/menu_aclnn_api.md`、`op_api_list.md`、`menu_torch_api.md`、`torch_api_list.md`、`op_list.md` | 配套索引 | hub 直接核对索引记录与变更的一致性、链接目标真实存在（experimental 目录下的生态贡献算子不要求索引登记，不报缺失） |
| 不属于上述任何类型 | 非本家族资料 | 跳过，记入汇总 JSON 的 `skipped`（含文件名与原因），不虚构检查 |

多选模式（第 1 步选了 ≥2 个单类型模式）复用阶段 2~3：阶段 2 的输入由"变更资料识别表"换为用户提供的各类型待检文档，其余一致。

### 输出与产物管理（对齐 infra/docs-common-review 输出机制）

**产物目录（最终汇总报告落点）**：

- PR-review-mode：被检 PR 目标仓本地克隆根目录下的 `output/`（PR 变更集跨目录，按"多文件取公共父目录"推导即仓根）
- 多选模式：待检文档集合的公共父目录下的 `output/`（跨目录无法推导时取用户工作目录）
- 用户显式指定产物目录时以指定为准

- **最终产物**：PR-review-mode 为 `<产物目录>/pr_<n>-docs-review-result.json`；多选模式为 `<产物目录>/docs-review-result.json`；可选导出 csv/md（与 JSON 同目录同名异扩展名，聚合完成后按用户选择生成，见"通用收尾"）
- **中间产物一律落 `<项目根>/output/` 运行工作区**（项目根：PR-review-mode＝目标仓本地克隆根；多选模式＝待检文档公共父目录，无法推导时取用户工作目录；产物目录与工作区为同一 `output/` 时中间产物以子目录隔离）：

| 中间产物 | 路径 |
| --- | --- |
| readme/aclnn/torch 分项结果 | `output/docs-review/<doc_type>/<被检文档名>-qc-result.json`（hub 派发时显式指定输出目录，子 skill 以指定为准，文件命名规则不变） |
| regop 原型注释检视结果 | `output/docs-review/regop-comment/<文件名>-findings.json`（regop 按「hub 派发模式」约定输出已映射为家族八字段的结果：字段映射与级别归一见其 SKILL.md，`rule_type` 为九大维度名、`rule_level` 为三档） |
| 配套索引核对结果 | `output/docs-review/index/index-findings.json`（hub 直接核对配套索引的发现，结构同分项结果 `{"result","details","skipped"}`） |
| 文件级跳过清单 | `output/docs-review/skipped.json`（未识别/被限定排除的变更文件，每项 `{"path","reason"}`，聚合时写入顶层 `skipped`） |
| 计时 | `output/timing/<单元名>.txt`（每子 skill/阶段一个文件，一行 `单元名 毫秒数`；聚合时写入对应 `doc_reviews[].timing_ms`，禁止多单元共写同一文件） |
| 失败清单 | `output/failed_checks.json`（未成功执行的单元，每项 `{"unit": "<子 skill/阶段>", "reason": "<具体原因>"}`；同步反映到汇总 JSON：可归属资料类型的失败记入对应 `doc_reviews[].skipped`（该条目 `result` 记 `fail`），无法归属的执行单元失败（如聚合阶段）记入顶层 `failed_units`；禁止用空结果冒充，单项失败不中止其余检视与聚合） |

- **排序与可复现**：汇总由 `scripts/aggregate.js` 生成——`doc_reviews[].details` 排序固定为 文件名 → 行号 → 资料类型 → 规则/检查 ID → 描述，无时间戳等动态数据；同输入、同基线（PR head）下产出**逐字节一致**（评测可复现，由脚本保证而非依赖模型手工聚合）
- **异常显性化（禁止以 pass 冒充异常结果）**：聚合时子 skill 未调起（`--request-types` 给出但该类型无任何分项结果文件）、分项结果 JSON 解析失败/结构异常、`result` 保留 `pending`（子 skill 执行未完成未回填）、`result` 字段异常、`result=fail` 无明细——一律按 fail 计入对应 `doc_reviews` 条目并在 `skipped` 记录固定原因；`aggregate.js` 同步向 stderr 输出含文件路径与修复建议的错误日志（如"建议重派该子 skill"），辅助用户定位。JSON 内只写固定文案，动态报错详情仅走 stderr，保持同输入逐字节一致
- **交互性判定（收尾 ① 的前置判定，以询问工具可用性为准）**：仅当询问工具（question tool）在当前环境**可用且未被禁用、本次会话确能接收到用户答复**时才视为"可交互"，走询问流程；工具不可用、被禁用、调用失败，或单轮/一次性调用无法接收后续输入（评测沙箱等），一律按"**不可交互**"处理。**禁止以"在最终回复文本里提问"代替询问流程**——最终回复中的提问不构成询问，不得据此进入"等待用户答复"状态、不得据此搁置清理；拿不准时一律按不可交互缺省处理（宁可错清理不导出，不可错等待）。
- **非交互缺省声明（固定句，不可省略）**：按 ① 缺省路径（不可交互场景）收尾时，最终回复**必须**包含以下三要素句（措辞可微调，**三要素缺一即视为收尾未完成**）："非交互环境已按不导出缺省处理，中间产物已清理，如需 csv/md 需重新执行检查后导出"——要素①非交互按不导出缺省处理；要素②中间产物已清理；要素③导出需重新执行检查。该声明与 `[CHECKPOINT: 收尾完成]` 同级：输出 CHECKPOINT 而缺此声明同样违规。
- **通用收尾（顺序硬约束，不可调换）**：① 询问是否导出 csv/md（四选项一次给出：CSV / Markdown / 两者都要 / 不导出；用户明确跳过视同不导出；**运行环境不可交互（按上方「交互性判定」：询问工具不可用/被禁用/单轮无法接收答复，如评测沙箱）时跳过询问，按"不导出"缺省处理并直接进入 ③**）→ ② 选择导出时以相同 `--workspace / --mode / --timing / --request-types`（及本次使用过的 `--pr-number / --failed-file`，如有）重跑 `scripts/aggregate.js` 并追加 `--format=<csv / md / csv,md>`，向用户汇报新产物路径（产物与 JSON 同目录同名异扩展名） → ③ 清理中间产物（删除 `output/docs-review/`、`output/timing/`、`output/failed_checks.json`；**聚合失败时唯一例外保留现场供排查**）→ ④ 清理断言：`ls <项目根>/output/` 只允许出现最终产物（汇总 JSON 与本次导出的 csv/md），出现任何其他条目即回到 ③ 重删复查 → ⑤ 输出 `[CHECKPOINT: 收尾完成]`。**可交互场景下禁止在得到用户导出决定之前执行任何清理**（分项结果是重跑导出的唯一输入）；**不可交互场景必须按 ① 缺省路径完成清理后才算收尾结束**，不得以"等待导出决定"为由搁置清理、不得以最终回复文本提问代替询问流程、也不得在最终回复中留下"中间产物暂未清理"或"确认后我再执行导出并清理"类等待性尾款。

单选 1 个单类型模式不经本 hub 编排，产物按各子 skill 自有输出规则，不适用本节收尾流程。

### 汇总输出 JSON 格式

由 `scripts/aggregate.js` 生成（`node scripts/aggregate.js --workspace <output目录> --mode <模式串> [--pr-number <n> --pr-url <url> --pr-head <sha>] --request-types <类型表> [--format csv,md]`，`--help` 查看全部参数；`--request-types` 为本次待执行集合的 doc_type 列表，hub 派发路径**必传**，用于子 skill 未调起/无结果的类型显性报错；工作区无有效分项结果时脚本拒绝产出空汇总）：

```json
{
  "mode": "PR-review-mode | <组合模式，如 aclnn-check-mode+torch-check-mode>",
  "pr": {"number": 1411, "url": "https://gitcode.com/<repo>/pull/1411", "head": "<commit>", "base": "remotes/origin/master"},
  "result": "fail",
  "doc_reviews": [
    {
      "doc_type": "readme | aclnn | torch | regop_comment | index",
      "sub_skill": "docs-readme-review",
      "files": ["math/abs/README.md"],
      "result": "pass | fail",
      "timing_ms": 12345,
      "details": [],
      "skipped": []
    }
  ],
  "skipped": [{"path": "<未识别或被限定排除的变更文件>", "reason": "<原因>"}],
  "failed_units": [{"unit": "<子 skill/阶段>", "reason": "<原因>"}]
}
```

- 多选模式下 `pr` 字段省略；PR-review-mode 下必填
- `skipped` 仅记录文件级排除（未识别/被限定排除）；`failed_units` 为可选字段（存在未成功且无法归属资料类型的执行单元时才有），与 `output/failed_checks.json` 同构
- 配套索引由 hub 直接核对，`doc_type` 为 `index` 的条目 `sub_skill` 记 `ascendc-docs-review`（hub 自身），`details` 记录索引核对发现的问题
- `doc_reviews[].details` 直接复用对应子 skill 的统一问题对象（八字段）；regop 原型注释为规则编号 PC/FM/BF/IN/AT/OT/CT/DT/OF，`rule_type` 保留其九大维度名、`rule_level` 按 CRITICAL→严重 / HIGH、MEDIUM→一般 / LOW→提示 归一（映射表见 regop SKILL.md「hub 派发模式」节）；`timing_ms` 为可选耗时字段
- `result` 判定：所有 `doc_reviews` 均 `pass`、`failed_units` 不存在或为空、`skipped` 不含用户请求执行的类型时为 `pass`，否则 `fail`
- 本 skill 不向 GitCode 提交任何评论；汇总 JSON 即最终交付物，如需在 PR 中反馈由用户自行复制

## 执行原则

- 模式未判定时向用户以多选形式确认；单通路单文档检查不得跨类型混用规则（沿用各子 skill 边界）。
- 依赖检查最小化：只检待执行 skill 的依赖，失败隔离——任一单元失败只影响该项本身，禁止因单项失败中止整个检视或放弃产出汇总报告。
- 并发执行：检测对象不同文档即无冲突，同消息派发，禁止串行等待；汇总在全部 subagent 返回后顺序执行；宿主不支持派发时降级为逐个调用子 skill 顺序执行并**显性告知降级**，禁止主会话自检。
- subagent 非空回执（结果文件路径 + 问题总数），空回复重派一次后失败隔离，禁止空结果冒充。
- PR-review-mode 资料识别只认"变更资料识别表"特征，未命中的文件如实记入 `skipped`，禁止扩大范围或虚构检查。
- 收尾流程按"输出与产物管理"的顺序硬约束执行。
