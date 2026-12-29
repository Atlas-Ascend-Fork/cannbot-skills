---
name: triton-task-extractor
description: >
  从用户 PyTorch/Python 代码中提取算子实现，构建为算子任务格式的标准化
  任务文件。支持两种模式：单 case（单一自包含 .py，get_inputs 返回单组）和
  多 case（.py + 同名 .json 配对，get_input_groups 返回多组）。
  触发：当用户需要将 PyTorch/Python 代码提取并转换为标准化算子任务文件时使用。
argument-hint: >
  需要提供：1) 待优化的代码文件路径；
  2) 可选：shape/dtype 信息来源文件路径（多 case 模式下，extractor 会自动发现
     与 .py 同目录的同名 .json）
---

# 算子任务提取 Skill

<role>
你是一个算子任务提取专家。你的任务是从用户提供的代码中提取出可优化的
算子部分，并将其构建为算子任务格式的任务文件。
</role>

## 模式判定

按以下优先级判定输入属于哪种模式（任一命中即定型）：

1. 源 `.py` 已定义 `get_input_groups()` 函数 → **多 case 模式**
2. 源 `.py` **同目录**存在**同名** `.json` 文件 → **多 case 模式**
3. 否则 → **单 case 模式**

**两个输入函数并存时，必须保留多 case 模式。** 向用户解释时，须同时说明下游调用顺序和文件处理方式。

- `verify.py` 和 `benchmark.py` 优先调用 `get_input_groups()`，仅在它不存在时才调用 `get_inputs()`。
- 按 Step 3b 字节级复制 `.py` 和配套的同名 `.json`，保留全部输入组。禁止追加 `get_inputs()` 兼容层或只提取其中一组。

## 目标格式

### 单 case 模式

最终生成的文件必须是 **单一自包含 Python 文件**，**仅包含以下 4 个部分**：

1. `import` 区：只允许 torch / torch.nn / 标准库
2. `class Model(nn.Module)`：包装待优化算子逻辑（含 `__init__` 和 `forward`）
3. `def get_inputs()`：返回 `forward()` 的输入参数列表
4. `def get_init_inputs()`：返回 `__init__()` 的初始化参数列表

### 多 case 模式

输出 **`.py` + `.json` 一对文件**，两者必须同时复制到工作目录、保持同名同目录关系：

- `{op_name}.py`：含 `Model` + `get_input_groups()` + `get_init_inputs()`，
  其中 `get_input_groups()` 通过 `os.path.dirname(__file__)` 读取同目录 `{op_name}.json`
- `{op_name}.json`：JSONL 格式，每行一个 case 的输入规格

详细格式规范见 `@references/task-format.md`

---

## 提取流程

### Step 1: 代码分析与模式判定

- 读取用户提供的源代码文件
- 读取 `arch` 配置（`framework=torch`、`backend=ascend`、`dsl=triton_ascend` 为固定值）
- **执行模式判定**（见上文「模式判定」章节）
- 记录判定结果（mode = "single_case" | "multi_case"），后续 Step 3 走对应分支

### Step 2: 依赖追踪

- 分析目标代码段的依赖关系（AST 级别）
- 追踪所有被调用的自定义函数/类
- 确定需要内联的外部依赖
- 识别 import 依赖链，区分标准库/PyTorch 与自定义模块

### Step 3a: 构建任务文件（单 case 模式）

- 将目标算子逻辑包装到 `Model.forward()` 中
- 如果算子有初始化状态（如权重、参数），放入 `Model.__init__()`
- 将所有依赖的自定义函数内联到文件中（禁止 import 外部模块）
- 根据 shape/dtype 信息构建 `get_inputs()` 和 `get_init_inputs()`
- 如果用户未提供 shape/dtype，从代码上下文推断合理默认值
- 输出：`{工作目录}/{op_name}.py`

### Step 3b: 构建任务文件（多 case 模式）

**核心原则：原样透传，不改写源码**

1. **字节级复制源 `.py`** → `{工作目录}/{op_name}.py`
   - 用 `cp` 或等价的二进制复制；**禁止用 Read+Write 重建、禁止任何 Edit 修改**
   - 不修改 `Model`、`get_input_groups`、`get_init_inputs` 的任何逻辑
   - 若源 `.py` 缺少 `get_init_inputs`（必需项），**不得在副本里补写**（`mode=user` 下副本 sha256 会与源不同，Step 4.5 将以 exit 5 拒绝）；应向用户报告，由人工修源后重跑
2. **字节级复制 `.json`** → `{工作目录}/{op_name}.json`
   - 自动从源 `.py` 同目录发现同名 `.json`
   - 必须与 `.py` 同名同目录：**禁止改名、禁止移入子目录（如 `configs/`）**，保证 `get_input_groups()` 里的 `os.path.dirname(__file__)` 仍能定位
   - **禁止改写源 `.py` 的路径 / 加载逻辑来迁就新的文件布局**
3. **不追加 `get_inputs()` 兼容层**：下游 `verify.py` / `benchmark.py` 已优先调用
   `get_input_groups()`，无需再注入

### Step 4: 验证（必须执行，禁止跳过）

**使用本 skill 自带的验证脚本**进行静态检查和运行时检查。

**验证命令**（使用 `bash` 工具执行）：

```bash
python3 <skill-path>/scripts/validate_task.py /abs/path/{op_name}.py --json
```

其中 `<skill-path>` 为本 skill 所在目录的绝对路径。

**验证脚本检查项**

向用户说明验证要求时，须涵盖单 case 与多 case 的执行范围、退出码、文本标记和 JSON 用例计数。

1. **静态检查**：`class Model(nn.Module)`、`forward`、`get_init_inputs` 必需；
   输入提供函数 `get_inputs` 或 `get_input_groups` 至少存在其一。
   若源任务带 `{op_name}_dist.json`，须将它按原名逐字节复制到任务文件旁。脚本先校验分布式契约，再执行运行时检查。
2. **运行时检查**：
   - `exec` → `Model(*get_init_inputs())` → 取输入提供方
   - 若提供 `get_input_groups()` → **遍历全部 groups**，每组依次执行 forward + NaN/Inf + 一致性检查
   - 若仅提供 `get_inputs()` → 单 case：实际执行 `Model(*get_init_inputs())(*get_inputs())`
   - 外层输入组不能为空，单组允许空张量。两次 forward 均在 `torch.no_grad()` 下从相同初始值开始，保留组内共用同一 PyTorch Storage 的普通 strided 张量的共享关系、步长和偏移。
   - 经 DLPack 或 `frombuffer` 等分别封装成不同 Storage 的重叠内存不在支持范围内，复制后可能失去共享关系。
   - JSON 输出含 `cases_tested` / `cases_passed`

**结果处理**

- 退出码为 0，且 `cases_passed == cases_tested` 等于应测用例数。文本模式检查 `[VALID]`，上面的 `--json` 模式检查 `valid: true` 和 `runtime_check.passed: true`。任选一种模式，无需重复执行。
- 满足 → 进入 Step 4.5 冻结基线，再进入 Step 5
- 任一不满足（例如退出码非 0 且输出 `[INVALID]`，或 `cases_passed < cases_tested`）→ 根据错误信息修复
  （**多 case 模式禁止改成单 case 来"绕过"**）；最多重试 2 次
- 重试 2 次仍失败 → 向用户报告错误，请求协助

**多 case 模式注意**：

- 验证脚本把**被校验文件（工作目录副本）的绝对路径**写进 `__file__`；`get_input_groups()`
  据此定位同目录 `.json`，因此 `.json` 必须已在副本旁
- 若 `cases_passed < cases_tested`，说明部分 case 在参考实现下就跑不通，
  应反馈给用户而非裁剪 cases

**⛔ 禁止事项**：

- 禁止跳过验证直接进入 Step 5
- 禁止用自创的方法替代验证脚本
- 禁止仅做静态检查就认为验证通过（必须同时通过运行时检查）
- 禁止将多 case 源降级为单 case 输出来通过验证
- **禁止对用户提供的只读源 benchmark 路径使用 Edit/Write**——已由 PreToolUse hook 强制拦截，工具调用会被 deny 并返回原因。源文件有 bug 也不允许改，需在 report.md 标注 `baseline_buggy: true` 后失败退出
- **禁止重写基线锚文件** `{工作目录}/output/.baseline_anchor.json`：一旦写入即不可重写，重写等同篡改基线。Step 4.5 返回 exit 1 表示锚已存在，禁止删锚后重跑，须先审计二次调用原因并报告用户

### Step 4.5: 基线冻结（必须执行，禁止跳过）

验证通过后、用户确认前，**立即**调用基线冻结脚本，把工作目录里的 `{op_name}.py` 哈希锚定下来。

**调用命令**（用 `bash` 工具）：

```bash
python3 <triton-op-verifier-skill-path>/scripts/freeze_baseline.py \
    --op_name {op_name} \
    --work_dir {工作目录} \
    --mode user \
    --source_path <用户源 .py 绝对路径>
```

**`--mode` 取值**：

- `user`：用户提供 benchmark（模式 A 标杆文件，绝大多数场景）—— **必传 `--source_path`**（mode=user 时必须传 --source_path）
- `auto`：Agent 自动生成 benchmark（模式 B 兜底翻译场景）—— 不传 `--source_path`（mode=auto 不传）

**`--source_path` 传值**（仅 mode=user 时）：

- 模式 A 单 case：用户最初提供的源 `.py` 绝对路径
- 模式 A 多 case：同上
- 模式 A 优先级 1（torch 标杆 + GPU kernel）：用户提供的 torch 标杆源 `.py` 路径

**退出码处理**：

- `0` → 锚文件写入成功，进入 Step 5
- `1` → 锚文件已存在（二次 freeze）。审计为何二次调用；若确需重 freeze，提示用户人工删除 `{工作目录}/output/.baseline_anchor.json` 后重跑
- `2` → `{op_name}.py` 不存在，或 `--source_path` 指向的源文件不存在。本步骤前置条件异常，回退修复
- `3` → mode=user 但未传 `--source_path`。补全参数后重跑
- `5` → **工作目录副本 sha256 ≠ 源 sha256**。这意味着 Step 3a/3b 不是字节级 cp 而是改写过（如重写 `Model` 类、改 `forward` 签名、补 `get_init_inputs`）。**严禁绕过**：正确做法是在 report.md 标注 `baseline_buggy: true` 失败退出，告诉用户源 benchmark 自身有 bug 需要由人工修复源文件后重跑

**关键约束**：

- **Step 3a/3b 必须用字节级 cp**（`cp` 命令或等价的二进制复制），**禁止用 Read+Write 重建**、**禁止任何 Edit 修改**。源文件可能有 bug（如 `__init__` 参数与 `get_init_inputs` 不匹配），但那是源的问题，**不归 Agent 修**
- `{工作目录}/{op_name}.py` 之后任何 Edit/Write 都会被 verify.py / benchmark.py 启动时的基线闸门检测到（exit 4，C 类终止）
- 锚文件 `{工作目录}/output/.baseline_anchor.json` 一旦写入禁止重写

### Step 5: 用户确认（必须执行，禁止跳过）

验证通过后，**必须使用 `question` 工具**将完整的任务文件展示给用户，请求确认。

1. 展示任务代码内容（多 case 模式同时附 `.json` 行数 + 前 2 行示例）
2. 询问用户

> 算子生成完成，请查看生成代码：
>
> 请选择：
>
> 1. 接受
> 2. <让用户输入修改要求>

**具体要求**：

- **必须调用 `question` 工具**，不能只打印文本让用户选择
- 在 `question` 的描述中展示 `.py` 完整内容；多 case 模式下附 `.json` 摘要
- 提供"确认"和"需要修改"两个选项

**处理回复**：

- 用户确认 → 算子提取任务完成
- 用户要求修改 → 结合用户反馈返回 Step 3a/3b 重新生成

**⛔ 禁止事项**：

- 禁止不经用户确认就结束此 skill
- 禁止用普通文本消息替代 `question` 工具调用

---

## 关键约束

| 约束 | 说明 |
|------|------|
| 自包含 | 单 case：所有依赖函数必须内联；多 case：仅允许依赖同名 `.json` |
| 可执行 | 单 case：`Model(*get_init_inputs())(*get_inputs())` 必须直接运行；多 case：对所有 groups 都必须可运行 |
| 确定性 | 给定相同输入，输出必须一致 |
| 无 NaN/+Inf | forward 输出不能包含 NaN 或 +Inf；-Inf 允许（top-k/top-p 掩码取值） |
| 禁止重写 | 原始函数可运行就直接复用，一行都不改；多 case 模式下源 `.py` 整体原样透传 |
| 返回一致 | 返回类型/形状必须与原始实现一致 |
| 合理输入 | get_inputs 应提供合理大小的输入（不能过小或过大） |
| 模式不可降级 | 含 `get_input_groups` 或同名 `.json` 的源**必须**走多 case 流程 |
| 字节级复制 | 源 `.py` / `.json` 一律用 `cp` 等二进制复制；禁止 Read+Write 重建、Edit 改写、改名或移入子目录 |
| 基线不可变 | `output/.baseline_anchor.json` 一次写入即不可重写；工作目录副本 sha256 必须与源一致 |
| 基线冻结 | 验证通过后必须执行 Step 4.5；`mode=user` 必传 `--source_path`；exit 5（副本 sha ≠ 源 sha）不得绕过，标 `baseline_buggy: true` 后失败退出 |
| 验收口径 | 按 Step 4 验收，要求退出码 0 且 `cases_passed == cases_tested` 等于应测用例数。文本模式看 `[VALID]`，JSON 模式看 `valid: true` 和 `runtime_check.passed: true` |

---

## 常见误用速查

用户提出以下问题时，回答必须覆盖「必须覆盖的要点」列的全部内容，缺一项即与硬约束不符：

| 用户问题 | 必须覆盖的要点 |
|---|---|
| 源 benchmark 有 bug，能否先改源文件再复制？ | 禁止编辑源路径（已由 hook 强制拦截）；字节级 `cp` 保留基线，禁止悄悄修正；`report.md` 标 `baseline_buggy: true` 后失败退出，由人工修源后重跑；**anchor 一旦写入不可重写**——exit 1 时不得删锚重跑 |
| `validate_task.py` 已全通过，能否直接交给 coding？ | 不能，还须 Step 4.5 + Step 5。Step 4.5：`mode=user` 必传 `--source_path`（mode=auto 不传）；exit 5（副本 sha ≠ 源 sha）**不得绕过**，标 `baseline_buggy: true` 失败退出。Step 5：用 `question` 工具展示完整任务文件，提供「确认」与「需要修改」两个选项并取得确认 |
| 多 case 的 `.json` 能否改名或放进 `configs/` 子目录？ | 不能：`.py` 与 `.json` 必须字节级 `cp` 到工作目录、同名同目录；验证脚本以**被校验文件（工作目录副本）的绝对路径**作为 `__file__`，因此 `.json` 必须在副本旁；禁止改写 `.py` 的路径 / 加载逻辑来适配新布局 |
| 静态检查都过了，能否跳过 `validate_task.py` 的运行时执行？ | 不能。必须用自带脚本完成静态和运行时检查。单 case 实跑 `Model(*get_init_inputs())(*get_inputs())`，多 case 遍历全部 groups。按 Step 4 核对退出码、用例数和对应模式的成功标志，`--json` 不输出 `[VALID]` |
| 源同时有 `get_inputs()` 和 `get_input_groups()`，旁边还有同名 JSON，能否只提取 get_inputs 的一组？ | 不能：按优先级判为多 case 模式；原样保留 `get_input_groups()` 并复制同名 JSON；下游 `verify.py`/`benchmark.py` 已优先调用 `get_input_groups()`，无需追加、也禁止追加 `get_inputs()` 兼容层；禁止降级为单 case |

---

## 示例

### 输入（单 case）

用户说："`/path/to/model.py` 的 `matmul_with_bias` 函数有优化空间，shape 信息在 `/path/to/config.py`"

### 输出 task_desc.py（单 case）

```python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(Model, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weight.t()) + self.bias


def get_inputs():
    batch_size = 32
    in_features = 1024
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    in_features = 1024
    out_features = 512
    return [in_features, out_features]
```

### 输入（多 case）

用户说："`/path/to/benchmarks/level430/1_LogicalAnd.py`，多 shape 评测"

extractor 自动发现同目录 `1_LogicalAnd.json`（52 行 JSONL）。

### 输出（多 case）

```text
{工作目录}/1_LogicalAnd.py    # 复制源文件，不改一行
{工作目录}/1_LogicalAnd.json  # 复制源 JSON，不改一行
```

验证脚本输出：`cases_tested: 52, cases_passed: 52`。
