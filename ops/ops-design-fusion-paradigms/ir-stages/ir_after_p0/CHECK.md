# ir_after_p0 阶段校验清单

> 本文档定义 ir_after_p0 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_p0.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_p0.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_p0.py`（校验全部样例），`python3 check_ir_after_p0.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_p0.py <ir_after_p0.py 产物路径>`（校验任意产物文件）。
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名而验证文件带算子前缀，回退为同目录唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- p0 是对 tiling 的**增量式修改**，dag / preprocess / tiling 的校验默认已成功，本阶段**不重复**。
- `check_ir_after_p0.py` 只做 **p0 相关**的算子无关校验（UB buffer 具名规范、P0 值声明），
  不内置任何算子的计算流规则。
- 算子的p0特定校验（计算流结果、原生JSON与IR对应、P0机器复算、声明DB和初始化、分支等）
  由**算子验证文件**承担，`check_ir_after_p0.py` 通过 C02「可运行性」运行验证文件予以覆盖。
- 新增算子时只需按约定写好样例脚本，**无需修改 `check_ir_after_p0.py`**。

## 样例文件结构约定

`check_ir_after_p0.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_p0.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----` /
   `# ---- UB buffer 申请 ----` / `# ---- 计算流 ----`
   - 函数按 `@host` / `@kernel` 标注所属侧（`xxx_dag` 除外）
   - UB buffer 申请段封装为 `init_buffer(...)`，buffer 用 **`ub_` 前缀**命名、`np.empty` 申请
   - 计算流段封装为 `simulate_kernel(...)`，写三段流水（CopyIn → 计算 → CopyOut）
2. **算子验证文件** `xxx_ir_after_p0_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_p0.py`，则验证文件为 `<op>_ir_after_p0_check.py`，由公共校验器按上方 fallback 定位）：`from xxx_ir_after_p0 import *` 引入 IR，
   `make_inputs(...)` + `check()`，`check()` 内打印 `P0 = <值>`（P0 为 代码UB实体同时需求峰值；非退化须为正整数，退化须为 0）

仓内计数样例以 `ir_after_p0.sha256` 记录 P0 的 IR 和计数输入的校验值。在 `ir-stages/` 下执行 `sha256sum -c ir_after_p0.sha256` 可独立复核。样例验证只读取已核定的清单，来源变更后须重新核对语义。

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_p0_check.py`）。必须覆盖：

- 三段流水结果与 DAG golden 一致。含全核循环时核对每核分配；
- 计算流与 tiling 循环约定一致；
- Agent直接编制计数器原生JSON，算子check调用physical_p.py复算P0、峰值步骤及during∪pinned集合，核当前IR/JSON/脚本/结果版本；不能只打印作者常数；
- 已声明DB成员在真实保留范围内完整计入，同一成员不重复计，未初始化读取仍须拒绝；输入与IR语义及范围由独立审核对照原文核实；
- 累加器清零、主尾块分流正确。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**中的断言；公共校验器是**结构检查器**（普通断言，不做 gate_lib 注册），通过 C02 运行算子验证文件间接覆盖算子特定校验。
> 工作流场景的算子验证文件从 `GATE_LIB_DIR` 导入 `gate_lib`；运行公共校验器时须设置该环境变量（C02 子进程继承）。公共校验器运行 C02 时只核算子验证文件可运行，公共命令用 `check_support.py run --log … -- <公共校验命令>` 保存日志和退出码。算子验证文件通过 `check_support.py run --log … --results … -- <算子验证命令>` 单独运行并发布正式闸门结果。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门，防「哑闸门」（只 confirm 作者手供表、恒过）：

- **`must_catch`**：每个注册闸门至少一个有效的代表性反例，自测时实际执行；合法对照按当前实现和误报风险选择代表性 **`must_not_catch`**。不按每个字段、布尔条件或等价写法逐一配齐；实际关键漏检或误报修复保留针对性回归。
- **`inputs=`**：逐条声明本闸门读哪些部件，把「断言太弱」与「变异未触及」分开。
- **`require_coverage(决策清单, authority=...)`**：对账本 stage 固定决策，每条决策须有 ≥1 闸门
  `covers=` 覆盖，防缺闸门。
- **结构/存活闸门须真读 artifact**（`kind="structural"/"liveness"` + `artifact_parts`），禁 confirm 手供表。
- **「已机检」取自 `G.manifest()`/`G.claim(...)`**，禁手写。

## 退化用例（DEGENERATE）

- IR 可在模块级显式声明 `DEGENERATE = True`，表示该 kernel 的全部可达分支均无 UB buffer 且 P₀=0。存在使用 UB 的分支时，全 kernel 按实际峰值核验。
- 公共校验器 C03/C04 在该声明**与事实一致**时标为 **N/A**（不计 PASS/FAIL，汇总单列“不适用”）；声明与事实不一致（仍有 buffer 申请或 `P0 != 0`）判 **FAIL**，防止用标记掩盖真实缺项。
- 算子验证文件须覆盖退化不变式（无 UB 申请）并打印 `P0 = 0` 以配合 C04。

## 通用校验点

### C01 语法解析（静态）

- 检查内容：脚本能被 `ast` 正常解析
- 判据：无 `SyntaxError`
- 失败定位：语法错误

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部断言通过；每个目标执行一次，结果与C04共享
- 判据：退出码 0
- 失败定位：运行时异常、内部断言失败

### C03 UB buffer 具名规范（静态）

- 检查内容：`init_buffer` 中申请的 buffer 均以 `ub_` 前缀命名，且用 `np.empty` 申请（禁止 `np.zeros`）
- 判据：UB buffer 全部 `ub_` 前缀
- 失败定位：buffer 未用 `ub_` 前缀、未用 `np.empty` 申请

### C04 P0 值声明（动态）

- 检查内容：从C02同次执行的stdout核 `P0 = <正整数>`（代码UB实体同时需求峰值），且 P0 为正；进程失败时不按P声明放行
- 判据：非退化时 P0 为正整数；经验证的退化 kernel 声明 P0 为 0，按“退化用例”记为 N/A。
- 失败定位：缺少 P0 声明或声明值不符合相应条件。

### C05 越界检查（静态）

- 检查内容：是否超出本阶段的职责范围：检查 IR 文件中有无下列后续阶段的代码。 函数 `vf_*`、同步调用（`mutex_lock` 等）、常量前缀 `PIPE_`
- 判据：ast 收集 IR 文件的代码信号（函数定义名 / 类名 / 调用名 / 大写常量 / `np` 调用），命中黑名单即 FAIL
- 失败定位：出现后续阶段内容（越界关键词）

### C06 IR 纯净性（静态）

- 检查内容：IR 不得包含测试脚手架或检查插桩——函数 `run_ir` / `make_inputs` / `check` / `p1_budget_check`、类继承 `np.ndarray`（如 `class X(np.ndarray)`）、`if __name__ == "__main__"` 入口
- 判据：AST 扫描无上述信号
- 失败定位：测试脚手架/检查插桩混入 IR（应在算子验证文件中，见「实现扩展」）

> **实现扩展（允许/禁止）**：允许 `DEGENERATE = True`（退化声明）；禁止测试脚手架（`run_ir`/`make_inputs`/`check`/`__main__`/`p1_budget_check`）与检查插桩（`np.ndarray` 子类等）。退化声明按 C03、C04 核验。

### C07 搬运 Cast 分离（静态）

- 检查内容：搬入/搬出语句是否承载 `.astype()`（RULE.md §4.1/§5.1）——
  搬入（目标 `ub_*`、右值引用 `gm_*`）、搬出（目标 `gm_*`、右值引用 `ub_*`）均不得含 `.astype(`
- 判据：AST 遍历赋值/增强赋值；目标为下标且命中上述方向、右值出现 `astype` 调用即 FAIL。
  独立 Cast 语句（目标 `ub_*`、右值只引用 `ub_*`）为合法正例
- 失败定位：报出行号与目标 buffer；整改方式＝按 §4.1 拆成「同 dtype 搬运 + 独立 Cast」
- 反例（须 FAIL）：`ub_x1[...] = gm_x1[...].astype(np.float32)`、
  `np.broadcast_to(gm_p[...].astype(np.float32), ...)` 赋给 `ub_*`、`gm_y[...] = ub_y[...].astype(in_dtype)`
- 正例（须 PASS）：`ub_x[...] = gm_x[...]` + `ub_x32[...] = ub_x[...].astype(np.float32)`（样例
  `samples/add_cast_ir_after_p0.py`）
- 自测：`python3 check_ir_after_p0.py --selftest`（内置反例须 FAIL、正例须 PASS）

### C08 搬运对齐（静态筛查与运行期核验）

- **优先级**：当前范式对具体buffer布局、对齐、padding及适用范围有明确规定时，优先按其原文和适用条件核验。公共C08只作通用MTE筛查，不能替代范式检查；通用假设与具体规定不同或来源冲突时，先核依据和实际使用，不能直接据此改布局。
- **范围**：从直接GM↔UB赋值、`np.copyto`及可解析视图别名定位参与搬运的UB对象。纯计算中间量不统一套用MTE行距，但仍须满足其范式、指令、存储及预算约束。未知helper或别名不等于不参与搬运。
- **静态判据**：对已识别搬运buffer，字面shape和dtype足以确定时核通用32B行距／分配字节；已知不符报出对象和数值。视图改变布局时不从原数组声明推定搬运行距。符号shape、dtype或实际搬运无法解析时，输出待运行期核验，不因名称含align/pad、`td.*`或静态PASS声称真实对齐。
- **运行期必检项**：算子验证按当前范式／API实际规定，先核搬运对象及真实源／目标视图、偏移和stride，再核对应行距、分配字节及padding预算。通用32B约束仅在其适用范围断言；纯计算量按自己的具体规定核，不给每个`init_buffer`返回值统一加MTE断言。
- **完成条件**：实际适用规则、符号量、视图／helper及范式规定均有当前验证依据，公共静态结果不能单独证明完成；缺证先补核验，确认错误再修复。
- 反例：实际搬运buffer声明`(2, 1)`、`float32`，在通用布局下已知行距4B；纯计算中间量同shape不因此自动判失败。正例为实际搬运buffer`(2, 8)`、`float32`。别名、符号布局及范式专用条件由对应验证补齐。
- 自测：`python3 check_ir_after_p0.py --selftest`；回归覆盖搬运范围、GM／UB视图、符号待核及纯计算中间量，不以通用自测代替当前算子和范式验证。

## 算子验证文件模板

```python
from xxx_ir_after_p0 import *

# ---- 输入构造 / 校验 ----
def make_inputs(...): ...
def check():
    ...   # golden 对比 + P0 值核算
    print("P0 =", P0)

if __name__ == "__main__":
    check()
```

---

> 说明：计算流与tiling循环约定的一致性、UB身份和声明DB范围、原生JSON语义及P0复算等
> 因依赖具体算子的切分与 buffer 语义，**不属于公共校验**，由样例脚本校验段按算子各自断言。
