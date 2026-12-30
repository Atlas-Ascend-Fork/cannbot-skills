# ir_after_tiling 阶段校验清单

> 本文档定义 ir_after_tiling 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_tiling.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_tiling.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_tiling.py`（校验全部样例），`python3 check_ir_after_tiling.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_tiling.py <ir_after_tiling.py 产物路径>`（校验任意产物文件）
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名（如 `ir_after_tiling.py`）而算子验证文件
> 带算子前缀（如 `<op>_ir_after_tiling_check.py`），回退为同目录唯一匹配 `*_<stem>_check.py` 的文件，其中 `<stem>` 为 IR 文件名去掉 `.py` 的部分（多匹配视为缺项）。

## 职责边界

- tiling 是对 preprocess 的**增量式修改**，dag 与 preprocess 的校验默认已成功，本阶段**不重复**。
- `check_ir_after_tiling.py` 只做 **tiling 相关**的算子无关校验（TilingData 结构、切分参数一致性），
  不内置任何算子的切分规则。
- 算子的 tiling 特定校验（切分轴选择、预算约束等，按切分契约及目标硬件约束确定）由**算子验证文件**承担，`check_ir_after_tiling.py` 通过 C02「可运行性」运行验证文件予以覆盖。
- 新增算子时只需按约定写好样例脚本，**无需修改 `check_ir_after_tiling.py`**。

## 样例文件结构约定

`check_ir_after_tiling.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_tiling.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----`
   - DAG 段封装为 `xxx_dag`；预处理段封装为 `preprocess`，返回序列（**首四**为 `pattern`/`merged_shape`/`stride`/`dtype`，可含扩展项）
   - 切分段定义 `TilingData`（`dataclass`）与 `compute_tiling`，命中的合法样例将预处理完整返回序列传给 `compute_tiling`，取得 `TilingData`
   - `TilingData` 的成员按算子实际命名；若采用通用命名，通常含 `block_dim`（核数）、
     `ub_inner` / `ub_outer`（UB 切分因子）、`base` / `rem`（多核切分均衡），不强制
2. **算子验证文件** `xxx_ir_after_tiling_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_tiling.py`，则验证文件为 `xxx_ir_after_tiling_check.py`，由公共校验器按上文回退规则定位）：`from xxx_ir_after_tiling import *` 引入 IR，
   `make_inputs(...)` 返回与 `preprocess(...)` **平铺签名**对齐的实参元组（含显式 attrs），需要显式测试绑定时，检查文件的 `make_tiling_kwargs(inputs, pre)` 返回关键字参数字典（如 platform、consts 或另需的原始输入 dtype）。公共重放用 `compute_tiling(*pre, **kwargs)`；省略该夹具时沿用 `compute_tiling(*pre)`；`check()` 由 `__main__` 入口调用

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_tiling_check.py`）。必须覆盖切分参数正确性：

- 若采用大小核均衡，多核切分均衡不变式 `rem*(base+1) + (block_dim−rem)*base == len`；
- 若使用 `ub_inner` / `ub_outer` 命名，`ub_outer == ceil(len/ub_inner)`；
- `ub_inner ≤ budget`（UB 预算约束，使用该命名时）；
- 循环边界与切分参数一致性。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**（`xxx_ir_after_tiling_check.py`）中的断言；
> 公共校验器 `check_ir_after_tiling.py` 是**结构检查器**（普通断言，不做 gate_lib 注册），
> 通过 C02 运行算子验证文件来间接覆盖算子特定校验。
> 工作流场景的算子验证文件从 `GATE_LIB_DIR` 导入 `gate_lib`；运行公共校验器时须设置该环境变量（C02 子进程继承）。
> 公共校验命令用 `check_support.py run --log … -- <公共校验命令>` 保存输出和退出码。算子 GateSet 单独运行，使用 `run --log … --results … -- <算子验证命令>` 发布其回执；C02 的内嵌运行只验证可运行性。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门，防「哑闸门」（只 confirm 作者手供表、恒过）：

- **`must_catch`**：每个闸门注册时须提供有效反例，自测时实际执行并核实目标断言失败。对范式明确允许的写法按适用要求配 **`must_not_catch`**，防止误报。
- **`inputs=`**：逐条声明本闸门读哪些部件，把「断言太弱」与「变异未触及」分开。
- **`require_coverage(决策清单, authority=...)`**：对账本 stage 固定决策，每条决策须有 ≥1 闸门
  `covers=` 覆盖，防缺闸门。
- **结构/存活闸门须真读 artifact**（`kind="structural"/"liveness"` + `artifact_parts`），禁 confirm 手供表。
- **「已机检」取自 `G.manifest()`/`G.claim(...)`**，禁手写。

## 通用校验点

### C01 语法与上游承接（静态）

- 脚本须能被 `ast` 解析。校验工作区的 `docs/design/{K}/ir_after_tiling.py` 时，同时读取 `docs/design/ir_after_preprocess.py`，核其顶层函数、类和具名赋值的语法树；忽略行号和排版。
- 上游文件缺失、定义被修改或在下文被同名定义覆盖时，检查失败并定位受影响的定义。

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部 tiling 断言通过
- 判据：退出码 0
- 失败定位：运行时异常、内部断言失败

### C03 TilingData 结构（动态）

- 检查内容：`compute_tiling` 可调用，返回 `dataclass` 实例；字段命名按算子实际，若含
  `block_dim`、`ub_inner`、`ub_outer`、`base`、`rem` 等计数字段，其值应为非负整数。
  `block_split_axis` 和 `ub_split_axis`（含后缀）按合轴后的维数 `rank` 检查，允许整数索引 `-rank <= axis < rank`。
- 判据：返回 dataclass，通用字段存在时类型合法
- 失败定位：`compute_tiling` 返回结构不符、字段类型错误

### C04 多核切分均衡（动态）

- 检查内容：校验切分字段及轴长的整数取值与守恒式。
  - 若含 `base` 或 `rem`，须成组声明 `block_dim` / `base` / `rem`。取 `length = merged_shape[block_split_axis]`（`block_split_axis` 缺省为 `0`）。
    - `length > 0`：`base > 0`、`0 <= rem < block_dim`，且 `rem * (base + 1) + (block_dim - rem) * base == length`。
    - `length == 0`：`block_dim in (0, 1)` 且 `base == rem == 0`。
  - 否则，若使用 `block_split_a` / `block_split_r`，且 `pattern` 中 A/R 各出现一次，校验 `block_dim == block_split_a * block_split_r`，并将上述分核检查分别用于 `block_split_a` / `base_a` / `rem_a` 和 `block_split_r` / `base_r` / `rem_r`。
- 判据：通用字段成组声明，通过对应的商余数及守恒校验。其他任务坐标标 N/A，由 C02 的算子验证核对分区。
- 失败定位：`block_split_axis`、`base` / `rem` 或 A/R 分核字段计算错误。

### C05 UB 片数（动态）

- 检查内容：若声明 `ub_split_axis` 或带后缀的切分轴字段，同后缀的 `ub_inner` / `ub_outer` 须成组声明。校验 `length >= 0`、`ub_inner > 0` 且 `ub_outer == ceil(length / ub_inner)`，默认取 `length = merged_shape[ub_split_axis]`。
  - `_a` / `_r` 对应的 A/R 轴在 `pattern` 中唯一时，后缀须与 `ub_split_axis_a` / `ub_split_axis_r` 指向的轴一致。若该轴有配套 `base_a` / `rem_a` 或 `base_r` / `rem_r`，分别取 `length = base_a + int(rem_a > 0)` 或 `length = base_r + int(rem_r > 0)`。
- 判据：`ub_split_axis` 是范围内的整数，`length`、`ub_inner` 和 `ub_outer` 为整数且符合片数计算式。非通用字段标 N/A，由 C02 的算子验证核对片数。
- 失败定位：`ub_split_axis`、`ub_inner` 或 `ub_outer` 计算错误。
- 说明：C05 只校验片数关系，不证明实际 UB 字节满足容量。实际预算（DB、二维 tile、partial/sharedTmp、input/compute/output dtype）由算子验证按 `RULE.md` §4.2 核算，不能用 C05 PASS 代替。

C05 核片数关系。算子验证文件另按实际分配核对 DB、二维 tile、临时量、预留及输入／计算／输出位宽对应的 UB 字节数。

### C06 越界检查（静态）

- 检查内容：IR 文件是否出现后续阶段内容，判断黑名单 —— 后续阶段的函数定义（`init_buffer`/`process`/`simulate_kernel`）、函数 `vf_*`、同步调用（`mutex_lock` 等）、常量前缀 `PIPE_`、`np.empty`/`np.zeros` buffer 申请
- 判据：ast 收集 IR 文件的代码信号（函数定义名 / 类名 / 调用名 / 大写常量 / `np` 调用），命中黑名单即 FAIL
- 失败定位：出现后续阶段内容（越界关键词）

## 算子验证文件模板

```python
from xxx_ir_after_tiling import *

# ---- 输入构造 ----
def make_inputs(...):
    ...

# ---- 校验（tiling 算子特定逻辑）----
def check():
    ...
    td = compute_tiling(...)
    assert td.rem * (td.base + 1) + (td.block_dim - td.rem) * td.base == ...   # 大小核均衡不变式
    assert td.ub_outer == ceil(len / td.ub_inner)             # 片数
    ...

if __name__ == "__main__":
    check()
```

---

> 说明：切分轴的选择、UB 预算约束、workspace 具体 shape 等因依赖具体算子的切分规则，
> **不属于公共校验**，由算子验证文件按本算子的切分契约断言。
