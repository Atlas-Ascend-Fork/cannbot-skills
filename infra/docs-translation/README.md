# docs-translation skill 使用方法（仓库文档翻译）

## 适用范围

本 skill 适用于本地 clone 的 CANN 相关仓库（算子仓如 `cann/ops-nn`、`cann/ops-transformer`，以及其它文档仓）中的 `.md` 文档翻译，所有仓库统一处理、不区分仓库类型。排除条件由 `exclude_docs.json` 按仓库分别配置（支持每个仓定义不同的排除规则：`excludeDirs` 排除目录、`excludeFilePatterns` 排除文件名通配）；**未登记的仓库默认不排除**——全部 `.md` 均纳入翻译（仅排除 .git 与译稿类固定规则），需要排除时为该仓显式添加配置。

## 部署skill

将skill整个目录下载到本地任意位置存放（如`D:\skills\docs-translation\`），保持目录内相对结构不变，`<skill_dir>`即该目录，与待翻译仓库的位置无关：

```tree
<skill_dir>/
├── SKILL.md                       # skill主文件（执行流程与规则）
├── README.md                      # 本文档（部署、启动与排除配置说明）
├── exclude_docs.json              # 排除配置（按仓库定义排除目录与文件名通配）
├── references/
│   ├── translation-style-guide.md # 翻译标准（怎么译，翻译前由skill读取）
│   └── quality_check.md           # 质量检查清单（查什么，译稿完成后由skill自查）
└── evals/
    └── evals.json                 # 评测用例
```

## 排除配置

所有仓库统一处理，排除范围由固定规则与按仓配置两部分组成（详见SKILL.md「排除规则」）：

- **固定规则**（所有仓库始终生效，不可配置）：排除`.git`目录与译稿产物（文件名以`_en.md`、`.en-US.md`结尾，或位于任意`en`文件夹下）
- **按仓配置**：从`<skill_dir>/exclude_docs.json`读取；配置文件不存在时视为无按仓排除项

exclude_docs.json修改说明：

- 在`repos`中以仓库名为键为各仓库添加配置，每仓可定义：
  - `excludeDirs`：需要整体排除的目录（仓库相对路径，支持一级目录如`docs`、`experimental`，也支持更深层级如`docs/dflow_api`）
  - `excludeFilePatterns`：需要排除的文件名通配（fnmatch风格，任意层级生效，如`aclnn*.md`、`torchapi_*.md`、`*Pass.md`）
- 两类键均可省略，省略即该类不排除；匹配规则：本地仓库路径包含`repos`中的仓库名关键字即命中（如`D:\WorkSpace\ge_test`命中`ge`），命中多个时取关键字最长的配置项；**未登记的仓库默认不排除**，全部md纳入翻译（仅受固定规则约束）
- 文件内配置仅为示例，请结合各仓库自身情况修改。各仓库需要排除的目录参考[白名单](https://gitcode.com/cann/docs/blob/master/specification/repo_zh_en_ci_check_whitelist.md)

## 启动翻译任务

在opencode中输入启动指令，例如：

```text
根据docs-translation skill，翻译 D:\WorkSpace\ops-nn 的文档
```

或：

```text
根据<skill_dir>\SKILL.md skill，处理xxx仓或yyy.md文件。
```

其中`<skill_dir>`为skill所在目录，xxx为用户clone到本地的组件仓库，yyy为仓中的md文档。也可以只说"翻译xxx仓库的文档"，skill会通过交互式提问工具（question）索取仓库路径，输入已clone到本地的仓库绝对路径（如`D:\WorkSpace\metadef_trunk`）即可；skill不会通过远程地址推断本地仓库路径，也不会自行克隆仓库，本地仓库路径一律由用户提供。

## 执行流程与结果

1. skill执行流程：同步远端仓库 → 筛选待翻译md（以git权威清单为扫描基数；按 exclude_docs.json 当前仓库的配置排除，未登记的仓库默认不排除）→ 确定实际翻译范围（源文件无中文则跳过；无译稿则全量翻译；译稿已存在且源文件有变更则增量翻译；其余跳过）→ 逐篇翻译自查 → 整体验证（机械验收9项 + 语义审查 + 修复回归）→ 生成报告并向用户输出汇总。

2. 译稿存放规则（按顺序判断）：

   - 文件名以`.zh-CN.md`结尾：同目录，`zh-CN`替换为`en-US`（如`PULL_REQUEST_TEMPLATE.zh-CN.md` → `PULL_REQUEST_TEMPLATE.en-US.md`）
   - 位于`zh`文件夹下：译稿放到该`zh`同级的`en/`目录，层级与`zh`内一致，文件名不变、不加`_en`（如`guide/zh/api/quantize.md` → `guide/en/api/quantize.md`）
   - 其余：与源文件同目录，命名`<原文件名>_en.md`（如`README.md` → `README_en.md`）

3. 翻译报告：生成在仓库同级目录，文件名形如`<仓库名>_translate_report_YYYYMMDD_HHMMSS.md`（含汇总、本次翻译文件清单及字数、排除文件清单、验证记录），不覆盖历史报告，仅备查、不参与提交。

4. 默认只生成译稿、**不提交**远程仓库。需要提交PR时，在指令中补充"翻译完成后提交PR"（新建分支、单个提交，无推送权限时通过fork创建PR）。

## 维护说明

- 修改`translation-style-guide.md`或`quality_check.md`后无需改动SKILL.md，skill每次翻译前会自动读取最新内容
- 修改`exclude_docs.json`后**无需重启opencode**，skill每次翻译前自动读取最新配置；为某仓库新增排除条件时，在`repos`中以其仓库名为键添加配置（两类键均可省略，省略即该类不排除；未登记 = 不排除）
- 修改SKILL.md或skill目录结构后，需重启opencode生效
- 待翻译文件以对应译稿是否已存在及源文件是否变更为准：无译稿全量翻译；有变更的文件做增量翻译（仅译变更部分，更新译稿）；其余跳过
- 修改skill规则后请同步更新`evals/evals.json`评测用例
