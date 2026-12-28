---
name: docs-torch-api-review
description: |
  torch 算子 API 说明文档质检工具，用于检查 torch_extension 扩展接口文档（torchapi_<算子接口名>.md）的质量，基于预设规则检测文档中的问题。
  当用户提到以下场景时触发：
  - 检查/质检/审核/验证 torch 算子 API 文档质量
  - 检查/质检/审核文档是否符合 torch API 文档规范（PyTorch API 文档模板）
  - torch API 文档规范性、完备性、可读性检查
  - 检查 torch 文档产品标签（npu/id 配对）、芯片差异化描述、确定性/Batch一致性说明
  - 检查 torch 文档函数原型与就近算子目录下 torch_extension/<算子名>.py 代码一致性
  - 审查/检查 torchapi_xxx.md 文档、torch_extension 扩展接口文档
version: 1.1.0
metadata:
  author: Huawei Technologies Co., Ltd.
  category: utility-doc
---
# torch 算子 API 说明文档质检 Skill

本 skill 用于对 torch_extension 扩展接口文档（`torchapi_<算子接口名>.md`）进行质量检查，基于预设规则检测文档中的规范性、完备性、可读性问题。

- **规则来源**：`torch-api.xlsx` 与 ops-transformer 仓 [PyTorch API 文档模板](https://gitcode.com/cann/ops-transformer/wiki/PyTorch%20API%E6%96%87%E6%A1%A3%E6%A8%A1%E6%9D%BF)「文档质量标准」（规范性 16 条、完备性 10 条、可读性 7 条，共 33 条），已固化为 `references/torch-rules-{1,2,3}.md`（含新增的"函数原型一致性""代码段规范""约束说明为无""操作指导性""新增/废弃 API 配套索引记录缺失"规则）。
- **结构参考**：[文档结构参考](./references/torch-doc-structure.md)、[产品名称列表](./references/aclProductList.md)。

## 重要原则（必须严格遵守，防止幻觉）

### 1. 仅使用给定规则

- **只能**使用 `references/torch-rules-{1,2,3}.md` 中明确定义的规则
- **严禁**创造新规则、修改规则名称或规则级别
- 规则名称必须与规则文件中的完全一致（如"产品名规范"）

### 2. 代码即真相（仅限"函数原型一致性"规则）

- 当前规则集仅可读性类别的**"函数原型一致性"**规则需要读取就近算子目录下 `torch_extension/<算子名>.py`（定位方法见[代码结构参考](./references/torch-code-structure.md)），其余规则均为文档内检查
- 执行"函数原型一致性"检查时，**必须**先读取代码文件再进行判断；**禁止**仅根据文档内容推测代码行为；就近找不到代码文件或函数定义时，按规则要求将原因作为问题报告，**不得**推测参数一致性
- 除"函数原型一致性"外，**禁止**以"文档与代码不一致"为由报告规则文件中未定义的问题
- **禁止**混用 aclnn 规则检查 torch 文档（如 8 列参数表、`aclnnStatus` 返回值、`aclrtSetSysParamOpt` 话术等均不适用于 torch 文档）

### 3. 每项检查后追加写入 JSON 文件

- **每项检查完成后**：立即将结果追加写入 JSON 文件
- **质检期间**：禁止输出任何解释性文字、总结、表格
- **最终输出时**：保证输出到文件，无需输出到控制台
- 输出格式**只能**是标准 JSON
- **被家族 hub 派发时（subagent 执行）**：上述静默要求仅约束检查过程中的解释性输出，**不得抑制回执**——最终回复必须为非空回执（分项结果文件路径 + 检出问题总数，检出 0 条时也须落盘结果文件并写 `[]` 后回执）；独立使用时维持"无需输出到控制台"不变

### 4. 输出前验证最终质检结果

- **只报告**真实存在问题的检查项
- 无问题的检查项**严禁报告**

### 5. 多子项规则独立报告原则

- 当质检规则包含多个子项（如"API 函数原型规范"包含 4 项检查）时，**每个子项的问题必须独立报告**
- **禁止**将同一规则的多个问题合并为一个问题项
- 每个问题位置需要独立的 line_number 和 snippet
- 示例：如果"产品名规范"在文档中有3处产品名称错误，应报告独立的问题项，每个指向不同的 line_number

## 输入

1. **`-doc` 待检查的文档**：用户输入需要检查质量的 torch API 文档文件（.md 格式，通常为 `torchapi_<算子接口名>.md`）
2. **`-type` 质检类别**：指定需要执行的质检类别
   - `1` 规范性检查
   - `2` 完备性检查
   - `3` 可读性检查
   - `all` 全部检查（默认，即 1,2,3）
   - 多类别用逗号分隔，如 `-type 1,3`

### 示例

```bash
# 全部检查
/docs-torch-api-review -doc "docs/torchapi_add.md" -type all
或
/docs-torch-api-review -doc "docs/torchapi_add.md"

# 仅规范性
/docs-torch-api-review -doc "docs/torchapi_add.md" -type 1

# 规范性 + 可读性
/docs-torch-api-review -doc "docs/torchapi_add.md" -type 1,3
```

### 输入异常处理

1. **`-doc` 文件不存在或不可读**：打印 `[CHECKPOINT: 质检终止]` 并提示用户确认文档路径（如"待检文档不存在：{路径}"），不生成任何输出文件，不写入 `skipped`，流程终止。
2. **`-type` 解析规则**：
   - 合法值：`1`、`2`、`3`，允许多值逗号分隔，容忍逗号后空格（`1, 3` 视同 `1,3`）。
   - 混入非法值（如 `4`、粘连数字、无法识别的词）：忽略非法值，仅执行其中的合法类别，并在报告"质检类别"处注明被忽略的值；本 skill 无正确性检查类别，`4` 同样按非法值忽略。
   - 解析后有效类别为空（如仅传入 `4`）：按默认 `all`（即 1,2,3）执行，并在报告中注明回退原因。

### 索引核对模式（被检对象为配套索引文件）

配套索引记录一致性核对由 `references/torch-rules-2.md`"配套索引文件记录不一致"规则承载（仅 zh 版，`*_en.md` 英文版暂不纳入，中英文一致性由其他手段保证，先保证 zh 一致），三种场景执行：

- **本地检查模式（被检对象为 Torch API 文档）**：由近及远搜索待检 md 附近目录（只找 zh 目录，如各级 `docs/zh/`）的 `menu_torch_api.md`、`torch_api_list.md`；均未找到则不检查（不报告、不记 skipped）；找到任一即核对——待检文档**是否包含**且有**跳转 link**（跳转文字为该 API 名、link 指向该文档）；`torch_api_list.md` 另核对**“确定性说明”列**（仅覆盖列头产品）：`-` 与文档 `## 产品支持情况` 支持度一致、非 `-` 与 `## 确定性计算`/`## 确定性/Batch一致性` 章节确定性说法语义类似；**产品支持度变更同步**——支持→×/不支持须同步改 `-`、新增支持产品须增对应确定性说明（变更信息以 git diff / PR 变更为准，无法获取时记待确认）
- **PR 检查模式（整仓可得，如家族 hub PR-review-mode 派发）**：读取仓根 `docs/zh/menu_torch_api.md`、`docs/zh/torch_api_list.md`，检查规则与本地检查一样
- **索引核对模式（被检对象为索引文件本身，按文件名识别，家族 hub 派发）**：仅执行上述规则，对本次变更涉及的条目核对（无变更信息时对全文件条目核对）；**跳过全部文档结构类检查**（章节、参数表、函数原型等文档规则不适用于索引文件），`-type` 参数忽略；英文版（`*_en.md`）被传入时跳过检查，在结果 `skipped` 中记录原因（"英文版索引暂不纳入检查"），不虚构问题
- 同一次检查同时包含文档与索引文件时（如家族 hub 派发）：文档按标准流程、索引文件按索引核对模式检查，结果合并落盘同一结果文件，`details[].file_name` 区分；输出目录、命名与 JSON 格式约定不变

## 输出

输出两个文件（同目录；默认位于**本 skill 目录**下 `output/`，目录不存在则先创建。被显式指定输出目录时——家族 hub 派发等场景——以指定目录为准，文件命名规则不变）：

1. **质检结果 JSON 文件**（机器可读）
   - 默认输出目录：本 skill 目录下 `output/`
   - 文件命名规则：`torch-api-review-result.json`（固定名；多文档输入时合并为一个结果文件，`details[].file_name` 区分）
2. **质检报告 MD 文件**（人读报告）
   - 同目录输出：`torch-api-review-result.md`（与结果 JSON 同名）
   - 内容：质检概要、问题分布、按类别分组的问题明细（含行号定位链接与修改建议）、配套文件同步提示

**输出目录定位与重置**：skill 目录为 SKILL.md 所在目录（`references/` 的同级目录），执行时以本 skill 文件的绝对路径为基准解析 `output/`；若运行环境无法定位 skill 目录，降级输出到被检文档所在目录的 `output/` 子目录。**每次运行开始时将结果文件重置为初始内容**（`{"result": "pending", "details": [], "skipped": []}`），覆盖历史产物，禁止与上一轮结果合并。与家族统一：四个子 skill 与 hub 的产物路径与命名遵循同一约定（见家族入口 [ascendc-docs-review](../SKILL.md) 的"输出与产物管理"）。

### 示例

- 待检查的文档 -doc：`/Users/torch/docs/torchapi_add.md`
- 输出质检结果JSON文件到：`<skill目录>/output/torch-api-review-result.json`
- 输出质检报告MD文件到：`<skill目录>/output/torch-api-review-result.md`

## 执行流程

### 核心原则：按需读取，逐任务执行

**严禁提前批量读取所有文件。** 每个任务在执行时才读取该任务所需的文件，执行完毕后立即写入结果，再进入下一个任务。

### 第 1 步：初始化

1. 打印进度：`[CHECKPOINT: 开始质检]`
2. 读取[文档结构参考](./references/torch-doc-structure.md)了解基本结构（章节大纲、6 列参数表、产品标签、固定话术等）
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
| `3` 或包含 `3` | 可读性检查   | 检查文档表达是否清晰易懂，含函数原型与代码一致性核对 | 部分（"函数原型一致性"需读代码） |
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
   b. **此时读取**规则文件 `references/torch-rules-1.md`，以及规则中引用的参考资料（如 [产品名称列表](./references/aclProductList.md)、[文档结构参考](./references/torch-doc-structure.md) 相关节，仅在规则需要时读取）。其中"API 参数描述用语不规范"规则按其执行方式先运行 `scripts/scan_usage_terms.js`（或等价关键词检索，大小写不区分）收集候选行，再做语义判定。
  c. 基于已读取的文档和规则，执行全面规范性检查
  d. 将检查结果追加写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  e. 打印进度：`[CHECKPOINT: 完成规范性检查]`
- 要求：仅检查文档格式和命名规范，不需要读代码

##### 如果包含类别 2（完备性检查）

- Task #2 完备性检查
  a. 打印进度：`[CHECKPOINT: 开始完备性检查]`
  b. **此时读取**规则文件 `references/torch-rules-2.md`，以及规则中引用的参考文件（仅在规则需要时读取）
  c. 基于已读取的文档和规则，执行全面完备性检查
  d. 将检查结果追加写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  e. 打印进度：`[CHECKPOINT: 完成完备性检查]`
- 要求：仅检查文档内容完备性，不需要读代码

##### 如果包含类别 3（可读性检查）

- Task #3 可读性检查
  a. 打印进度：`[CHECKPOINT: 开始可读性检查]`
  b. **此时读取**规则文件 `references/torch-rules-3.md`，以及规则中引用的参考文件（仅在规则需要时读取；规则中的外部链接如《TorchNPU自定义API》文档无需抓取）
  c. 执行"函数原型一致性"检查时：**此时读取**[代码结构参考](./references/torch-code-structure.md)，按规则定位代码（主路径：`torchapi_<算子名>.md` 所在 `docs/` 的父目录下 `torch_extension/<算子名>.py`；未找到时按备用路径从文档所在目录逐级向上检索 `torch_extension/` 下的 `<算子名>.py`），并读取其中的函数定义；主/备路径均找不到代码文件或函数定义时，按规则要求将具体原因（含已检索路径）作为问题报告，不得推测
  d. 基于已读取的文档、规则和代码，执行全面可读性检查
  e. 将检查结果追加写入 JSON 文件：读取当前文件内容，合并新发现的问题后重新写入
  f. 打印进度：`[CHECKPOINT: 完成可读性检查]`
- 要求：除"函数原型一致性"需读取就近算子目录下 `torch_extension/<算子名>.py` 外，其余检查基于文档内容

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
      "file_name": "docs/torchapi_add.md",
      "line_number": 10,
      "snippet": "- Ascend 950PR&950DT系列产品：支持",
      "description": "产品名称缺少 term 标记",
      "suggestion": "- <term>Ascend 950PR&950DT系列产品</term>：支持",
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
| details.rule_type   | string | 规则类别：规范性、完备性、可读性（由规则所属文件决定：torch-rules-1→规范性、torch-rules-2→完备性、torch-rules-3→可读性；不使用带"检查"后缀的章节名） | 必须与规则所属文件一致     |
| details.file_name   | string | 带被测文档路径文件名，从根目录开始，例如：docs/torchapi_add.md | 必须准确                 |
| details.line_number | number | 问题所在文档的行号                                       | 必须准确                 |
| details.snippet     | string | 问题在文档中的具体片段                                   | 直接引用文档内容         |
| details.description | string | 问题的具体描述                                           | 清晰说明问题             |
| details.suggestion  | string | 问题的具体修改建议                                       | 直接给出正确形式         |
| details.rule_level  | string | 规则严重等级：提示、一般、严重                           | 必须与规则文件中一致     |

### 质检报告 MD 格式

基于最终 JSON 结果生成 `torch-api-review-result.md`，结构如下：

```markdown
# {被检查文档名} 质检报告

- 质检时间：{时间}
- 检查引擎：DomainCheck_torch_API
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

新增/废弃/变更 torch API 时，需同步刷新仓内如下文件（以 zh 目录为例）：

- docs/zh/menu_torch_api.md（torch_exten 索引大纲文件，总入口）
- docs/zh/torch_api_list.md（torch_exten 接口简介和列表）
- {算子分类}/{算子目录}/README.md（调用说明章节中的"PyTorch API调用方式"）
```

## Bench 验证（评测体系待建设）

当前 skill 尚未建立 `evals/` 评测数据集（缺陷注入样例集）与 golden 数据，暂无法执行量化 bench 验证。任何对**本 skill 能力**的修改（`references/torch-rules-{1,2,3}.md` 规则文件、`references/torch-doc-structure.md` 结构参考、本 `SKILL.md` 执行流程）完成后，必须提示用户评测体系待建设，并建议参照 [docs-aclnn-api-review 的 Bench 验证流程](../docs-aclnn-api-review/SKILL.md) 补建：

- 数据集：`evals/dataset/` 缺陷注入样例（可基于真实 `torchapi_<算子名>.md` 注入规则违规项构造）
- golden 数据：`evals/torch_bench.md` 已知问题清单
- 核心指标：命中率（查全）、精准率（查准）、执行耗时；命中判定 = 问题类型 + 行号 + 上下文匹配

## 常见幻觉陷阱（避免！）

| 陷阱                 | 错误做法                                       | 正确做法                                             |
| -------------------- | ---------------------------------------------- | ---------------------------------------------------- |
| 未读规则即判定       | 凭记忆或常识检查文档                           | 执行对应任务时读取 `references/torch-rules-{1,2,3}.md` 后再判定 |
| 规则名称错误         | 使用"产品名规范检查"                           | 使用规则文件中的"产品名规范"                         |
| 创造规则             | 添加"正确性检查"等规则文件中不存在的类别       | 仅使用规则文件中明确定义的规则；代码核对仅限"函数原型一致性"规则，禁止以代码一致性为由报告其他问题 |
| 混用 aclnn 规则      | 按 aclnn 规则检查 torch 文档（8 列参数表、aclnnStatus 返回值、aclrtSetSysParamOpt 话术、错误码表等） | 严格使用 torch 规则（6 列参数表：参数名/参数类型/可选必选/描述/数据类型/维度；话术开关为 torch.use_deterministic_algorithms、torch_npu.npu.set_deterministic_level） |
| 输出多余内容         | 输出总结、表格、解释                           | 仅输出 JSON 结果文件与质检报告 MD 文件，不在对话中输出总结、表格、解释 |
| 合并多子项问题       | 将同一规则的多处问题合并为一个问题项        | 每个问题位置独立报告，使用独立的行号     |
| 遗漏其他位置的错误   | 只报告第一处错误，忽略同一规则的后续错误       | 全面检查文档，同一规则的所有问题都要独立报告         |
| 用语字眼漏检/误报     | 只凭阅读印象检查用语，漏掉大小写变体（kirin/ACL_DTYPE/acltensor）；或将 TorchAir 图模式合法概念、`nullable` 等子串误命中报为违规 | 先运行 `scripts/scan_usage_terms.js`（或等价关键词检索，大小写不区分）全量收集候选，再语义判定：Null/nullptr/指针→Python 规范违规报；麒麟/Kirin/GE图/算子原型/acl_dtype/aclTensor→非 torch 层报；子串误命中与 TorchAir 图模式→不报 |

## 注意事项

1. 本 skill 关注 torch API 文档内容的质量检查，仅"函数原型一致性"规则需读取就近算子目录下 `torch_extension/<算子名>.py`，其余检查均不读取算子代码
2. 规则来源为 `torch-api.xlsx` 与模板「文档质量标准」（三类 32 条规则，含新增"函数原型一致性""代码段规范""约束说明为无""操作指导性"），文档结构以 [PyTorch API 文档模板](https://gitcode.com/cann/ops-transformer/wiki/PyTorch%20API%E6%96%87%E6%A1%A3%E6%A8%A1%E6%9D%BF)为准，结构比对依据见[文档结构参考](./references/torch-doc-structure.md)
3. `references/torch-code-structure.md` 为 ops-nn 仓代码结构参考（描述算子目录、`torch_extension/` 布局与 torchapi 文档的对应关系），供可读性类别"函数原型一致性"规则定位代码使用；该规则虽涉及代码核对，按规则来源归属可读性类别，其 rule_type 填"可读性"；集中布局仓（如 ops-transformer）按规则中的备用路径向上检索
4. 输出报告要具体到文档的行号，便于用户定位和修改
5. **仅使用给定规则文件的范围进行检查，严禁增删改规则条目**
6. 每次质检完成后，报告末尾必须附配套文件同步提示（`docs/zh/menu_torch_api.md`、`docs/zh/torch_api_list.md`、`{算子分类}/{算子目录}/README.md`）

## 变更记录

- **1.0.0**：初始版本。规则来源 `torch-api.xlsx`（规范性 15 条、完备性 8 条、可读性 5 条，共 28 条）及 ops-transformer 仓 PyTorch API 文档模板，补齐模板「文档质量标准」缺口后规则总数 32 条（新增：可读性"函数原型一致性"（严重）——函数原型章节各接口代码段的参数名、参数顺序、默认值须与就近算子目录下 `torch_extension/<算子名>.py` 函数定义一致，找不到代码时报告问题并说明原因，为当前唯一需读代码的规则，启用 `references/torch-code-structure.md` 作为代码定位参考；规范性"代码段规范"（一般）——全文代码段须标注语言类型，代码段内语法须与语言类型匹配；完备性"约束说明为无"（严重）——约束说明章节不允许为"无"等占位表述；可读性"操作指导性"（提示）——新用户按文档操作无断点、demo 满足主流场景）。结构参考 `references/torch-doc-structure.md`、产品名称列表 `references/aclProductList.md`；与 aclnn skill 的主要差异：无正确性检查类别（唯一涉代码的规则归可读性类别）、参数表 6 列、确定性/Batch一致性开关为 torch 侧接口、报告附配套文件同步提示。执行健壮性：输入异常处理（`-doc` 不存在时终止不产物；`-type` 非法值忽略策略与空类别回退 `all`）；输出目录定位方法与降级策略（skill 目录无法定位时输出到被检文档旁 `qc-results/`）；"函数原型一致性"算子名提取优先级（文件名优先、一级标题兜底、冲突时以文件名为准并注明）、双仓布局定位（ops-nn 主路径 + `torch_extension/` 向上检索备用路径）与常量默认值解析边界（限算子/包目录内，不跨仓不联网）；`rule_type` 取值与规则文件的映射显式化（rules-1/2/3 → 规范性/完备性/可读性）；JSON 写入术语统一为读-改-写合并。
- **1.1.0**：产物路径与命名对齐家族统一约定：默认输出目录由本 skill 目录下 `evals/results/` 改为本 skill 目录下 `output/`；结果 JSON 与报告 MD 统一固定名 `torch-api-review-result.json` / `torch-api-review-result.md`（多文档输入合并为一个结果文件，每次运行开始重置结果文件）；无法定位 skill 目录时的降级目录由 `qc-results/` 改为被检文档旁 `output/`。新增**配套索引一致性核对**（配套索引核对由 hub 下沉，仅 zh 版、`_en` 英文版暂不纳入）：本地检查文档时由近及远搜索就近 `menu_torch_api.md`/`torch_api_list.md`（只找 zh 目录，未找到不检查），核对待检文档是否包含且有跳转 link（文字为 API 名、指向该文档）；`torch_api_list.md` 确定性说明列逐列核对（仅覆盖列头产品）——`-` 与文档产品支持情况一致、非 `-` 与确定性章节说法语义类似；PR 模式读仓根 `docs/zh/` 同口径；被检对象为索引文件本身时进入索引核对模式，跳过文档结构类检查；experimental 算子已登记进公共清单时反向报告（社区贡献试验算子无需刷新公共清单）；「API 参数描述用语不规范」规则重构为"机械收集+语义判定"两级检查：新增 `scripts/scan_usage_terms.js` 候选扫描脚本（麒麟/Kirin/GE图/算子原型/acl_dtype/aclTensor 全量命中，大小写不区分，Null/nullptr/指针 一并收集），命中后语义判定（Null/nullptr/指针→Python 规范违规；麒麟/Kirin/GE图/算子原型/acl_dtype/aclTensor→非 torch 层用语；nullable 子串误命中与 TorchAir 图模式不报）。配套索引一致性核对新增**产品支持度变更同步**检查：md 产品支持情况中产品由支持改为×/不支持 → list 该产品确定性说明须同步改 `-`（仍为确定性说法即报）；新增产品且支持 → list 须增对应确定性说明（无列或为 `-` 即报，提示增加公共信息）。
