---
name: docs-readme-review
description: |
  算子 README 文档质检工具，用于检查算子介绍文档（{op_class}/{op_name}/README.md）的质量，基于预设规则检测文档中的问题。
  当用户提到以下场景时触发：
  - 检查/质检/审核/验证算子 README 文档质量
  - 检查/质检/审核文档是否符合算子 README 文档规范（算子README文档模板）
  - 算子 README 文档规范性、完备性、可读性检查
  - 检查 README 产品支持情况表格（√/×）、产品差异化描述、参数说明表格
  - 检查 README 参数说明与就近算子目录下 op_host/{op_name}_def.cpp 代码一致性
  - 审查/检查算子 README.md、算子目录文档
version: 1.0.0
metadata:
  author: Huawei Technologies Co., Ltd.
  category: utility-doc
---
# 算子 README 文档质检 Skill

本 skill 用于对算子 README 文档（`{op_class}/{op_name}/README.md`）进行质量检查，基于预设规则检测文档中的规范性、完备性、可读性问题。

- **规则来源**：ops-transformer 仓 [算子README文档模板](https://gitcode.com/cann/ops-transformer/wiki/%E7%AE%97%E5%AD%90README%E6%96%87%E6%A1%A3%E6%A8%A1%E6%9D%BF)「文档质量标准」（规范性 13 条、完备性 7 条、可读性 5 条，共 25 条），已固化为 `references/readme-rules-{1,2,3}.md`（完备性含新增的"新增/废弃算子配套索引记录缺失"规则）。
- **结构参考**：[文档结构参考](./references/readme-doc-structure.md)、[代码结构参考](./references/readme-code-structure.md)、[产品名称列表](./references/aclProductList.md)。

## 重要原则（必须严格遵守，防止幻觉）

### 1. 仅使用给定规则

- **只能**使用 `references/readme-rules-{1,2,3}.md` 中明确定义的规则
- **严禁**创造新规则、修改规则名称或规则级别
- 规则名称必须与规则文件中的完全一致（如"产品名规范"）

### 2. 代码即真相（仅限"参数规格一致性"规则）

- 当前规则集仅可读性类别的**"参数规格一致性"**规则需要读取就近算子目录下 `op_host/{op_name}_def.cpp`（定位方法见[代码结构参考](./references/readme-code-structure.md)），其余规则均为文档内检查
- 执行"参数规格一致性"检查时，**必须**先读取代码文件再进行判断；**禁止**仅根据文档内容推测代码行为；就近找不到代码文件或参数定义时，按规则要求将原因作为问题报告，**不得**推测参数一致性
- 除"参数规格一致性"外，**禁止**以"文档与代码不一致"为由报告规则文件中未定义的问题
- **禁止**混用 torch/aclnn 规则检查 README（详见陷阱表；README 允许麒麟产品、GE图模式调用、约束说明写"无"，不使用 npu/id 标签）

### 3. 每项检查后追加写入 JSON 文件

- **每项检查完成后**：立即将结果写入 JSON 文件
- **质检期间**：禁止输出任何解释性文字、总结、表格
- **最终输出时**：保证输出到文件，无需输出到控制台
- 输出格式**只能**是标准 JSON
- **被家族 hub 派发时（subagent 执行）**：上述静默要求仅约束检查过程中的解释性输出，**不得抑制回执**——最终回复必须为非空回执（分项结果文件路径 + 检出问题总数，检出 0 条时也须落盘结果文件并写 `[]` 后回执）；独立使用时维持"无需输出到控制台"不变

### 4. 输出前验证最终质检结果

- **只报告**真实存在问题的检查项
- 无问题的检查项**严禁报告**

### 5. 多子项规则独立报告原则

- 当质检规则包含多个子项（如"参数规格一致性"包含参数集合/顺序/定位多项比对）时，**每个子项的问题必须独立报告**
- **禁止**将同一规则的多个问题合并为一个问题项
- 每个问题位置需要独立的 line_number 和 snippet
- 示例：如果"产品名规范"在文档中有3处产品名称错误，应报告独立的问题项，每个指向不同的 line_number

## 输入

1. **`-doc` 待检查的文档**：用户输入需要检查质量的算子 README 文档（.md 格式，即 `{op_class}/{op_name}/README.md`）
2. **`-type` 质检类别**：指定需要执行的质检类别
   - `1` 规范性检查
   - `2` 完备性检查
   - `3` 可读性检查
   - `all` 全部检查（默认，即 1,2,3）
   - 多类别用逗号分隔，如 `-type 1,3`

### 示例

```bash
# 全部检查
/docs-readme-review -doc "examples/add_example/README.md" -type all
或
/docs-readme-review -doc "examples/add_example/README.md"

# 仅规范性
/docs-readme-review -doc "examples/add_example/README.md" -type 1

# 规范性 + 可读性
/docs-readme-review -doc "examples/add_example/README.md" -type 1,3
```

### 输入异常处理

1. **`-doc` 文件不存在或不可读**：打印 `[CHECKPOINT: 质检终止]` 并提示用户确认文档路径（如"待检文档不存在：{路径}"），不生成任何输出文件，不写入 `skipped`，流程终止。
2. **`-type` 解析规则**：
   - 合法值：`1`、`2`、`3`，允许多值逗号分隔，容忍逗号后空格（`1, 3` 视同 `1,3`）。
   - 混入非法值（如 `4`、粘连数字、无法识别的词）：忽略非法值，仅执行其中的合法类别，并在报告"质检类别"处注明被忽略的值；本 skill 无正确性检查类别，`4` 同样按非法值忽略。
   - 解析后有效类别为空（如仅传入 `4`）：按默认 `all`（即 1,2,3）执行，并在报告中注明回退原因。

## 输出

输出两个文件（同目录，位于本 skill 目录下 `evals/results/`；目录不存在则先创建）：

1. **质检结果 JSON 文件**（机器可读）
   - 默认输出目录：本 skill 目录下 `evals/results/`
   - 文件命名规则：`{被检查文档名}-qc-result.json`（算子 README 固定名为 README.md，输出文件用算子目录名区分，如 `add_example-qc-result.json`）
2. **质检报告 MD 文件**（人读报告）
   - 同目录输出：`{算子目录名}-qc-report.md`
   - 内容：质检概要、问题分布、按类别分组的问题明细（含行号定位链接与修改建议）、配套文件同步提示

**输出目录定位**：skill 目录为 SKILL.md 所在目录（`references/` 的同级目录），执行时以本 skill 文件的绝对路径为基准解析 `evals/results/`；若运行环境无法定位 skill 目录，降级输出到被检文档所在目录的 `qc-results/` 子目录；被家族 hub [ascendc-docs-review](../SKILL.md) 派发并显式指定输出目录时，以指定目录为准（优先级最高），文件命名规则不变，并在报告"质检概要"处注明实际输出位置。

> 运行产物默认不入库：建议为 `evals/` 配置 `.gitignore` 忽略 `results/` 产物（可参照 [docs-aclnn-api-review/evals/.gitignore](../docs-aclnn-api-review/evals/.gitignore)）。

### 示例

- 待检查的文档 -doc：`/Users/cann/examples/add_example/README.md`
- 输出质检结果JSON文件到：`<skill目录>/evals/results/add_example-qc-result.json`
- 输出质检报告MD文件到：`<skill目录>/evals/results/add_example-qc-report.md`

## 执行流程

### 核心原则：按需读取，逐任务执行

**严禁提前批量读取所有文件。** 每个任务在执行时才读取该任务所需的文件，执行完毕后立即写入结果，再进入下一个任务。

### 第 1 步：初始化

1. 打印进度：`[CHECKPOINT: 开始质检]`
2. 读取[文档结构参考](./references/readme-doc-structure.md)了解基本结构（章节大纲、产品支持情况表格、5 列参数表、调用说明 3 列表格等）
3. 读取用户提供的待检查文档文件（文件不存在或不可读时，按"输入异常处理"终止，不生成输出文件）
4. 在输出目录创建初始 JSON 结果文件：
   - 初始内容：`{"result": "pending", "details": [], "skipped": []}`

### 第 2 步：解析类别并创建动态任务列表

打印进度：`[CHECKPOINT: 前置条件处理完成]`
根据 `-type` 参数解析需要执行的质检类别（解析与异常处理规则见"输入异常处理"）：

| 类型参数       | 对应任务     |  说明                | 是否需要代码 |
| ------------- | ---------- |--------------------- | ---------- |
| `1` 或包含 `1` | 规范性检查   | 检查文档格式、命名规范等 | 否         |
| `2` 或包含 `2` | 完备性检查   | 检查文档内容是否完整    | 否         |
| `3` 或包含 `3` | 可读性检查   | 检查文档表达是否清晰易懂，含参数规格与代码一致性核对 | 部分（"参数规格一致性"需读代码） |
| `all`或未提供  | 全部三项检查  | 全部三项检查          | 部分（同类别 3） |

**创建动态任务（Todo）列表**：

根据解析结果创建对应的任务项，展示任务列表和进展。

检查项规则级别说明

| 级别 | 说明                             |
| ---- | -------------------------------- |
| 严重 | 必须修复，否则会导致用户使用错误 |
| 一般 | 建议修复，影响文档质量和用户体验 |
| 提示 | 可选修复，属于优化建议           |

### 第 3 步：逐任务执行

**严格按动态任务列表顺序依次执行，每个任务完整执行完毕（含读取文件、检查、写入结果）后，才进入下一个任务。禁止跨任务并行读取文件。**

#### 如果包含类别 1（规范性检查）

- Task #1 规范性检查
  a. 打印进度：`[CHECKPOINT: 开始规范性检查]`
  b. **此时读取**规则文件 `references/readme-rules-1.md`，以及规则中引用的参考资料（如 [产品名称列表](./references/aclProductList.md)、[文档结构参考](./references/readme-doc-structure.md) 相关节，仅在规则需要时读取）
  c. 基于已读取的文档和规则，执行全面规范性检查
  d. 将检查结果写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  e. 打印进度：`[CHECKPOINT: 完成规范性检查]`
- 要求：仅检查文档格式和命名规范，不需要读代码

##### 如果包含类别 2（完备性检查）

- Task #2 完备性检查
  a. 打印进度：`[CHECKPOINT: 开始完备性检查]`
  b. **此时读取**规则文件 `references/readme-rules-2.md`，以及规则中引用的参考文件（仅在规则需要时读取）
  c. 基于已读取的文档和规则，执行全面完备性检查
  d. 将检查结果写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  e. 打印进度：`[CHECKPOINT: 完成完备性检查]`
- 要求：仅检查文档内容完备性，不需要读代码

##### 如果包含类别 3（可读性检查）

- Task #3 可读性检查
  a. 打印进度：`[CHECKPOINT: 开始可读性检查]`
  b. **此时读取**规则文件 `references/readme-rules-3.md`，以及规则中引用的参考文件（仅在规则需要时读取）
  c. 执行"参数规格一致性"检查时：**此时读取**[代码结构参考](./references/readme-code-structure.md)，按规则定位代码（待检 README 所在目录即算子目录，读取其下 `op_host/{op_name}_def.cpp`；算子名由一级标题大驼峰对应目录小写形式确定），并读取其中的参数定义；找不到代码文件或参数定义时，按规则要求将具体原因（含已检索路径）作为问题报告，不得推测
  d. 基于已读取的文档、规则和代码，执行全面可读性检查
  e. 将检查结果写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  f. 打印进度：`[CHECKPOINT: 完成可读性检查]`
- 要求：除"参数规格一致性"需读取就近算子目录下 `op_host/{op_name}_def.cpp` 外，其余检查基于文档内容

### 第 4 步：输出最终质检结果

1. 先根据 `details` 和 `skipped` 更新 JSON 文件中的 `result`：仅当两个数组都为空时为 `pass`，否则为 `fail`，最终结果不得保留 `pending`
2. 基于最终 JSON 结果生成质检报告 MD 文件（格式见"质检报告 MD 格式"），与 JSON 文件同目录；报告末尾必须附配套文件同步提示（见报告格式第 4 节）
3. 打印进度：`[CHECKPOINT: 质检结束]`

## JSON 文件操作说明

- **准备阶段**：创建空 JSON 文件 `{"result": "pending", "details": [], "skipped": []}`
- **每项检查后**：以读-改-写方式合并新发现的问题（读取当前文件内容，合并后重新写入，与第 3 步各任务的写入要求一致）
  - 同一规则的多个子项问题需分别追加，每个问题作为独立的问题项
- **检查被跳过时**：立即将类别编号（1–3）及具体原因写入 `skipped`；仅记录 `-type` 请求执行但未完成的类别，未请求的类别不记录。跳过信息不写入 `details`。
- **全部检查结束后**：将 `result` 从 `pending` 更新为最终状态：仅当 `details` 和 `skipped` 都为空时为 `pass`，否则为 `fail`；写入文件后打印进度：`[CHECKPOINT: 质检结束]`

### 质检结果统一 JSON 格式

**有问题时输出（单问题）：**

```json
{
  "result": "fail",
  "details":[
    {
      "rule_name": "产品名规范",
      "rule_type": "规范性",
      "file_name": "examples/add_example/README.md",
      "line_number": 10,
      "snippet": "| <term>Ascend 950PR&950DT系列产品</term> | 支持 |",
      "description": "是否支持列取值非法，须为√或×",
      "suggestion": "| <term>Ascend 950PR&950DT系列产品</term> | √ |",
      "rule_level": "严重"
    }
  ],
  "skipped": []
}
```

**请求的检查全部完成且无问题时输出：**

```json
{
  "result": "pass",
  "details":[],
  "skipped": []
}
```

**检查被跳过且未发现文档问题时输出：**

```json
{
  "result": "fail",
  "details": [],
  "skipped": [
    {"category": 3, "reason": "具体跳过原因"}
  ]
}
```

#### 输出字段说明

| 字段名              | 类型   | 描述                                                     | 要求                     |
| ------------------- | ------ | -------------------------------------------------------- | ------------------------ |
| result              | string | 质检结果：pass（请求的检查全部完成且无问题）/ fail（发现问题或有请求的检查未完成）                   | 必须                     |
| skipped             | array  | 跳过的类别及原因，无跳过时为 [] | 必须 |
| skipped.category    | number | 请求执行但未完成的类别编号（1–3） | 必须 |
| skipped.reason      | string | 该类别未完成的具体原因 | 必须 |
| details             | array  | 问题对象数组，无问题时为空数组 []                        | 必须                     |
| details.rule_name   | string | 规则名称                                                 | 必须与规则文件中完全一致 |
| details.rule_type   | string | 规则类别：规范性、完备性、可读性（由规则所属文件决定：readme-rules-1→规范性、readme-rules-2→完备性、readme-rules-3→可读性；不使用带"检查"后缀的章节名） | 必须与规则所属文件一致     |
| details.file_name   | string | 带被测文档路径文件名，从根目录开始，例如：examples/add_example/README.md | 必须准确                 |
| details.line_number | number | 问题所在文档的行号                                       | 必须准确                 |
| details.snippet     | string | 问题在文档中的具体片段                                   | 直接引用文档内容         |
| details.description | string | 问题的具体描述                                           | 清晰说明问题             |
| details.suggestion  | string | 问题的具体修改建议                                       | 直接给出正确形式         |
| details.rule_level  | string | 规则严重等级：提示、一般、严重                           | 必须与规则文件中一致     |

### 质检报告 MD 格式

基于最终 JSON 结果生成 `{算子目录名}-qc-report.md`，结构如下：

```markdown
# {算子目录名} README 质检报告

- 质检时间：{时间}
- 检查引擎：DomainCheck_README
- 质检类别：{实际执行的类别，如 all / 1,3}
- 质检结论：{pass / fail}（共 {N} 个问题，{M} 个类别跳过）

## 1. 问题分布

| 类别 \ 级别 | 严重 | 一般 | 提示 | 小计 |
| --- | ---: | ---: | ---: | ---: |
| 规范性 | x | x | x | x |
| 完备性 | x | x | x | x |
| 可读性 | x | x | x | x |
| **合计** | **x** | **x** | **x** | **N** |

- 跳过类别：{category: reason 列表；无跳过时写"无"}

## 2. 问题明细

### 规范性（x 项）

| 序号 | 规则名称 | 行号 | 问题片段 | 问题描述 | 修改建议 | 级别 | 定位 |
| --- | --- | ---: | --- | --- | --- | :-: | --- |
| 1 | xxx | 10 | xxx | xxx | xxx | 严重 | [L10](vscode://file/{文档绝对路径}:10) |

（完备性、可读性各一个小节，格式相同；问题按行号升序排列；无问题的类别写"无"）

## 3. 级别说明

- 严重：必须修复，否则会导致用户使用错误
- 一般：建议修复，影响文档质量和用户体验
- 提示：可选修复，属于优化建议

## 4. 配套文件同步提示

新增/废弃算子/算子功能变更等场景，需同步刷新本仓 `docs/zh/op_list.md`，补充算子分类、算子名、算子功能简介、源码实现情况。
```

## Bench 验证（评测体系待建设）

当前 skill 尚未建立 `evals/` 评测数据集（缺陷注入样例集）与 golden 数据，暂无法执行量化 bench 验证。任何对**本 skill 能力**的修改（`references/readme-rules-{1,2,3}.md` 规则文件、`references/readme-doc-structure.md`、`references/readme-code-structure.md` 结构参考、本 `SKILL.md` 执行流程）完成后，必须提示用户评测体系待建设，并建议参照 [docs-aclnn-api-review 的 Bench 验证流程](../docs-aclnn-api-review/SKILL.md) 补建：

- 数据集：`evals/dataset/` 缺陷注入样例（可基于真实算子 README 注入规则违规项构造）
- golden 数据：`evals/readme_bench.md` 已知问题清单
- 核心指标：命中率（查全）、精准率（查准）、执行耗时；命中判定 = 问题类型 + 行号 + 上下文匹配

## 常见幻觉陷阱（避免！）

| 陷阱                 | 错误做法                                       | 正确做法                                             |
| -------------------- | ---------------------------------------------- | ---------------------------------------------------- |
| 未读规则即判定       | 凭记忆或常识检查文档                           | 执行对应任务时读取 `references/readme-rules-{1,2,3}.md` 后再判定 |
| 规则名称错误         | 使用"产品名规范检查"                           | 使用规则文件中的"产品名规范"                         |
| 创造规则             | 添加"正确性检查"等规则文件中不存在的类别       | 仅使用规则文件中明确定义的规则；代码核对仅限"参数规格一致性"规则，禁止以代码一致性为由报告其他问题 |
| 混用 torch/aclnn 规则 | 按 aclnn/torch 规则检查 README（npu/id 标签、确定性/Batch一致性话术、无序列表产品支持、约束说明禁"无"、禁麒麟/Kirin/GE图、6/8 列参数表等） | 严格使用 README 规则：产品支持用 √/× 表格（仅 term 标记）、约束说明无约束写"无"、参数表 5 列（含数据格式列、数据类型大写）、允许麒麟产品名与 GE图模式调用方式、不检查确定性/Batch一致性 |
| 输出多余内容         | 输出总结、表格、解释                           | 仅输出 JSON 结果文件与质检报告 MD 文件，不在对话中输出总结、表格、解释 |
| 合并多子项问题       | 将同一规则的多处问题合并为一个问题项        | 每个问题位置独立报告，使用独立的行号     |
| 遗漏其他位置的错误   | 只报告第一处错误，忽略同一规则的后续错误       | 全面检查文档，同一规则的所有问题都要独立报告         |
| 凭记忆推测代码       | 未读 op_host/{op}_def.cpp 就判定参数不一致    | 必须先读取 def.cpp；找不到时报告原因，不得推测      |

## 注意事项

1. 本 skill 关注算子 README 文档内容的质量检查，仅"参数规格一致性"规则需读取就近算子目录下 `op_host/{op_name}_def.cpp`，其余检查均不读取算子代码
2. 规则来源为算子README文档模板「文档质量标准」（三类 24 条规则），文档结构以[算子README文档模板](https://gitcode.com/cann/ops-transformer/wiki/%E7%AE%97%E5%AD%90README%E6%96%87%E6%A1%A3%E6%A8%A1%E6%9D%BF)为准，结构比对依据见[文档结构参考](./references/readme-doc-structure.md)
3. `references/readme-code-structure.md` 为 ops 仓代码结构参考（描述算子目录、`op_host/` 布局与 README 的对应关系），供可读性类别"参数规格一致性"规则定位代码使用；该规则虽涉及代码核对，按规则来源归属可读性类别，其 rule_type 填"可读性"
4. 输出报告要具体到文档的行号，便于用户定位和修改
5. **仅使用给定规则文件的范围进行检查，严禁增删改规则条目**
6. 每次质检完成后，报告末尾必须附配套文件同步提示（`docs/zh/op_list.md`）
7. 与 torch/aclnn API 文档质检的关键差异：README 约束说明可选且无约束写"无"（非错误）；确定性/Batch一致性不需要在 README 阐述；产品支持情况为 √/× 表格且允许麒麟产品；无 npu/id 注释标签要求

## 变更记录

- **1.0.0**：初始版本。规则来源 ops-transformer 仓算子README文档模板「文档质量标准」（规范性 13 条、完备性 6 条、可读性 5 条，共 24 条）；结构参考 `references/readme-doc-structure.md`、代码定位参考 `references/readme-code-structure.md`（`op_host/{op_name}_def.cpp` 参数规格取证）、产品名称列表 `references/aclProductList.md`（含麒麟产品）；与 aclnn/torch skill 的主要差异：产品支持情况为 √/× 表格（仅 term 标记、允许麒麟）、参数表 5 列（数据类型大写）、约束说明可选且可写"无"、不检查确定性/Batch一致性、调用说明 3 列表格（aclnn/GE图/PyTorch）、配套文件为 `docs/zh/op_list.md`。
