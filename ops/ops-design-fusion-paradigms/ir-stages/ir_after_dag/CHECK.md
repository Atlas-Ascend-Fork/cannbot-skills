# ir_after_dag 阶段校验清单

> 本文档定义 ir_after_dag 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_dag.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_dag.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_dag.py`（校验全部样例），`python3 check_ir_after_dag.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_dag.py <ir_after_dag.py 产物路径>`（校验任意产物文件）
> 已运行正式算子验证时，用 `python3 check_ir_after_dag.py <IR绝对路径> --operator-run-log <运行回执绝对路径>`
> 核验并复用该次结果，不再执行算子验证文件。该选项仅适用于单个 IR，需设置 `GATE_LIB_DIR`。
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名（如 `ir_after_dag.py`）而算子验证文件
> 带算子前缀（如 `<op>_ir_after_dag_check.py`），回退为同目录唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- `check_ir_after_dag.py` 只做**算子无关**的结构与一致性校验，不内置任何算子的 golden / 不变式 /
  输入构造。
- 算子的语义正确性（golden 对比、不变式、多 shape / 多 dtype 覆盖、病态输入）由
  **算子验证文件**承担，`check_ir_after_dag.py` 通过 C06「算子特定校验可运行性」运行验证文件予以覆盖。
- 公共校验器核可确定的结构和运行事实；广播轴、数学输入域、特殊值及数值预期由算子验证和独立审核核实。
- 新增算子时只需按约定写好 IR + 验证文件，**无需修改 `check_ir_after_dag.py`**。

## 样例文件结构约定

`check_ir_after_dag.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_dag.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----`
   - DAG 段封装为一个函数 `xxx_dag`（算子名 + `_dag` 后缀），函数体为单一赋值链（每行一个 `name = expr`），按算子数学契约返回一个或多个输出
   - 常量集中在顶部且命名全大写
   - 广播恢复维度统一用 `[..., None]`（不用二维特例 `[:, None]`）
2. **算子验证文件** `xxx_ir_after_dag_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_dag.py`，则验证文件为 `<op>_ir_after_dag_check.py`，由公共校验器按上文 fallback 定位）：`import xxx_ir_after_dag as ir` 后用
   `globals().update({k: v for k, v in vars(ir).items() if not k.startswith('__')})` 引入 IR 的常量与 DAG 函数，
   `make_inputs()` 可无参调用，返回的输入张量元组按 `xxx_dag` 参数顺序排列，`check()` 由 `__main__` 入口调用

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_dag_check.py`）。从权威数学契约独立确定期望，在满足数学输入前提的用例上检查下列适用项：

| 校验项 | 说明 |
|---|---|
| golden 对比 | 独立参考与 DAG 结果符合契约容差；不直接调用被检 IR 或复用其计算 helper 作为期望 |
| shape / dtype 断言 | 每个输出的形状及 dtype 符合契约 |
| 数值断言 | 契约声明数值范围或边界要求时，核对应预期 |
| 独立语义不变式 | 有适用且能补充验证的性质时采用，如 softmax 行和；不要求每个算子另造不变式 |
| dtype / shape / 参数覆盖 | 按实际数学差异选代表输入；支持不同计算或广播形态时覆盖对应差异，不机械排列所有组合 |
| 退化及特殊值 | 按契约核计算域内的空输入、全零、极值及适用的 NaN/Inf 传播，不统一要求输出有限 |

> DAG 封装为函数，以实际输入覆盖适用行为。新增用例须能区分尚未验证的数学条件；固定数量或重复样本不作为通过依据。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**（`xxx_ir_after_dag_check.py`）中的断言；
> 公共校验器 `check_ir_after_dag.py` 是**结构检查器**（普通断言，不做 gate_lib 注册），
> C06执行算子验证或核验其正式运行回执，C07只核数学入口可执行性，不重复运行算子验证。
> 工作流场景的算子验证文件从 `GATE_LIB_DIR` 导入 `gate_lib`；运行公共校验器时须设置
> 该环境变量（C06 子进程继承）。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门。结构和存活闸门须从被检产物取证，不能只比对作者手填的表。

- **`must_catch`**：每个注册闸门至少一个有效的代表性反例，运行时核变异后的目标判据确实失败；
  本步规范指定的专用反例和已确认漏检的回归反例仍须保留。合法替代写法按适用性配 **`must_not_catch`**，防误报。
- **`inputs=`**：逐条声明本闸门读哪些部件，把「断言太弱」与「变异未触及」分开。
- **`require_coverage(决策清单, authority=...)`**：对账本 stage 固定决策，每条决策须有 ≥1 闸门
  `covers=` 覆盖，防缺闸门。
- **结构/存活闸门须真读 artifact**（`kind="structural"/"liveness"` + `artifact_parts`），不能只比对作者手填的表。
- **「已机检」取自 `G.manifest()`/`G.claim(...)`**，禁手写。

## 通用校验点

### C01 语法解析（静态）

- 检查内容：脚本能被 `ast` 正常解析
- 判据：无 `SyntaxError`
- 失败定位：语法错误

### C02 死节点（静态）

- 检查内容：除输出外，每个中间量至少被后续消费一次
- 输出集合从实际 `return` 表达式取得，包含全部返回输出，不将最后一条赋值默认当作唯一输出
- 判据：无死节点
- 失败定位：定义了但从未使用的中间量（冗余节点）

### C03 拓扑序（静态）

- 检查内容：每条赋值右值依赖的中间量都在更早定义
- 判据：无更晚引用
- 失败定位：依赖顺序写反

### C04 常量声明（静态）

- 检查内容：常量集中顶部且命名全大写
- 判据：常量段内无不规范命名
- 失败定位：常量散落、命名不规范

### C05 广播写法通用性（静态）

- 检查内容：代码域不使用二维特例索引 `[:, None]` / `[:, np.newaxis]`，统一 `[..., None]`；`sum` / `mean` 的 `keepdims=True` 结果不被后续计算消费，作为最终输出允许
- 判据：无上述违规写法，注释和字符串不参与；只查写法，不声称证明广播轴及完整性
- 失败定位：二维特例索引，或用保留维度的归约结果隐式对齐下游计算

### C06 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部 golden / shape / 数值断言通过
- 判据：直接运行时退出码 0；提供 `--operator-run-log` 时，用正式 `check_support.verify_run` 核同次发布及当前输入版本，核实际执行的验证文件、IR绑定，以及每个闸门通过且计入验收
- 失败定位：运行时异常、内部断言失败
- 复用回执须来自 `check_support.py run --log <绝对路径> --results <绝对路径> -- python3 <验证文件绝对路径>`；绑定缺失、陈旧、属于其他 IR/验证文件或闸门未通过均失败，不退回静默跳过

### C07 数学入口可执行性（动态）

- 检查内容：从当前 IR 加载数学入口，用算子验证文件的默认 `make_inputs()` 调用并取得输出；支持多个输出及空张量
- 判据：输入以 tuple/list 对应入口参数，调用成功并返回输出
- 失败定位：缺少入口或输入构造、参数不匹配、运行异常、未返回输出
- 输出值、shape/dtype、NaN/Inf及确定性按算子契约在验证文件中检查；公共检查不统一施加有限性或bitwise要求，不将此入口检查当作语义验证

### C08 越界检查（静态）

- 检查内容：IR 文件是否出现后续阶段内容，判断黑名单 —— 后续阶段的函数定义（`preprocess`/`compute_tiling`/`init_buffer`/`process`/`simulate_kernel`）、类 `TilingData`、函数 `vf_*`、同步调用（`mutex_lock` 等）、常量前缀 `PIPE_`、`np.empty`/`np.zeros` buffer 申请
- 判据：ast 收集 IR 文件的代码信号（函数定义名 / 类名 / 调用名 / 大写常量 / `np` 调用），命中黑名单即 FAIL
- 失败定位：出现后续阶段内容（越界关键词）

### C09 每条计算赋值一个数学原语（静态）

- 检查内容：遍历 DAG 段计算赋值的完整表达式，核其中数学原语数量；形状元信息表达的允许形式按 `RULE.md` §3.1，不独立成节点。纯返回打包不计。
- 形状操作及归约的形状、轴参数中，由整数常量和形状查询构成的整数运算不计为数学原语。查询对象中的数据计算仍计数。其他调用中的 `axis=` 按普通参数检查。
- 判据：一条计算赋值不包含多个数学原语，元信息变换与数学原语同行表达；形状和广播语义由算子验证及独立审核核实
- 失败定位：一条计算赋值包含多个数学原语（如 `y = a + b + c`、`np.sqrt(var + EPS)`），或元信息变换独立成节点

### C10 无原地改写（静态）

- 检查内容：DAG 段每条赋值产出**新命名中间量**——无 `AugAssign`（`+=` 等），赋值目标为单一 `ast.Name`（不得为 Tuple/Subscript/Attribute），且同一名字不得重复赋值
- 判据：无原地运算、无重定义、无非 Name 目标
- 失败定位：原地改写或复用变量名（破坏 SSA 形态）

## 算子验证文件模板

```python
import numpy as np
import xxx_ir_after_dag as ir
globals().update({k: v for k, v in vars(ir).items() if not k.startswith('__')})

# ---- 输入构造（满足数学输入前提）----
def make_inputs(shape=(4, 8)):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(np.float32)
    gamma = rng.standard_normal(shape[-1]).astype(np.float32)
    return x, gamma

# ---- 校验（算子特定逻辑）----
def check():
    x, gamma = make_inputs()
    y = xxx_dag(x, gamma)
    # 1) golden 对比
    # 2) 每个输出的 shape / dtype
    # 3) 适用的数值边界或独立语义不变式
    # 4) 有数学差异的 dtype / shape / 参数
    # 5) 计算域内的退化及特殊值数值行为

if __name__ == "__main__":
    check()
```
