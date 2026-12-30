# ir_after_preprocess 阶段校验清单

> 本文档定义 ir_after_preprocess 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_preprocess.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_preprocess.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_preprocess.py`（校验全部样例），`python3 check_ir_after_preprocess.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_preprocess.py <ir_after_preprocess.py 产物路径>`（校验任意产物文件）
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名（如 `ir_after_preprocess.py`）而算子验证文件
> 带算子前缀（如 `<op>_ir_after_preprocess_check.py`），回退为同目录唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- preprocess 是对 dag 的**增量式修改**，本阶段承接已通过的 [DAG 校验](../ir_after_dag/CHECK.md)。DAG 阶段已按算子契约核验各输出的数值预期，预处理阶段不重复执行。
- `check_ir_after_preprocess.py` 只做**预处理特有**的算子无关校验（预处理产物结构、pattern 合法性、stride 一致性），
  不内置任何算子的预处理实现规则。
- 算子的预处理特定校验（元素数守恒、shape 推导正确、dtype 推导正确等，由本算子接口与预处理契约确定）
  由**算子验证文件**承担，`check_ir_after_preprocess.py` 通过 C02「可运行性」运行验证文件予以覆盖。
- 新增算子时只需按约定写好样例脚本，**无需修改 `check_ir_after_preprocess.py`**。

## 样例文件结构约定

`check_ir_after_preprocess.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_preprocess.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----`
   - DAG 段封装为一个函数 `xxx_dag`（算子名 + `_dag` 后缀），函数体为单一赋值链，返回输出 `y`
   - 预处理段封装为 `preprocess` 函数，返回序列（**首四**为 `pattern` / `merged_shape` / `stride` / `dtype`；可按实际需要追加扩展项，⛔ 不强制恰好 4 项）
2. **算子验证文件** `xxx_ir_after_preprocess_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_preprocess.py`，则验证文件为 `<op>_ir_after_preprocess_check.py`，由公共校验器按上文 fallback 定位）：`from xxx_ir_after_preprocess import *` 引入 IR，
   `make_inputs(...)` 返回与 `preprocess(...)` 签名对齐的输入元组（工作流场景可为 `(inputs, outputs, attrs)`），`check()` 由 `__main__` 入口调用

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_preprocess_check.py`）。必须覆盖：

| 校验项 | 说明 |
|---|---|
| 元素数守恒 | `prod(merged_shape) == prod(raw_shape)`（去一/合轴类算子；广播类另定） |
| shape 推导正确 | 输出 shape / 合并 shape 与独立参考一致 |
| dtype 推导正确 | 按 `RULE.md` §4.4 核对 `dtype`。若返回 compute dtype，按 DAG 的 `astype` 节点与逐步类型提升确定（如 fp16 输入经 `astype(np.float32)` 升精度后以 fp32 计算）。算子另有约定时按字段语义核对。 |

> 工作流场景下，算子验证文件可读取同目录的算子特定输入（如 `framework.md` 中的 Host 契约，
> 用于原始输入、预处理结果及分支行为的契约校验）；公共校验器只负责运行该文件，不读取这些输入。
>
> 注意：预处理校验只针对「归一化与推导的正确性」，不做计算结果对比（计算属 dag 阶段，默认已校验）。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**（`xxx_ir_after_preprocess_check.py`）中的断言；
> 公共校验器 `check_ir_after_preprocess.py` 是**结构检查器**（普通断言，不做 gate_lib 注册），
> 通过 C02 运行算子验证文件来间接覆盖算子特定校验。
> 工作流场景的算子验证文件从 `GATE_LIB_DIR` 导入 `gate_lib`；运行公共校验器时须设置
> 该环境变量（C02 子进程继承）。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门，防「哑闸门」（只 confirm 作者手供表、恒过）：

- **`must_catch`**：每个闸门注册时须提供有效反例，自测时实际执行并核实目标断言失败。对范式明确允许的写法按适用要求配 **`must_not_catch`**，防止误报。
- **`inputs=`**：逐条声明本闸门读哪些部件，把「断言太弱」与「变异未触及」分开。
- **`require_coverage(决策清单, authority=...)`**：对账本 stage 固定决策，每条决策须有 ≥1 闸门
  `covers=` 覆盖，防缺闸门。
- **结构/存活闸门须真读 artifact**（`kind="structural"/"liveness"` + `artifact_parts`），禁 confirm 手供表。
- **「已机检」取自 `G.manifest()`/`G.claim(...)`**，禁手写。

## 通用校验点

### C01 语法解析（静态）

- 检查内容：脚本能被 `ast` 正常解析
- 判据：无 `SyntaxError`
- 失败定位：语法错误

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部预处理断言通过
- 判据：退出码 0
- 失败定位：运行时异常、内部断言失败

### C03 预处理产物结构（动态）

- 检查内容：`preprocess` 可调用，返回至少 4 项的序列；**首四**为 `pattern`（str）、`merged_shape`（整数序列）、
  `stride`（整数序列）、`dtype`（`np.dtype` 或受支持的 spec 规范名字符串，第四项语义见本阶段 `RULE.md` §4.4）；其后可含算子扩展项（不强制恰好 4 项）
- 判据：序列长度 ≥ 4 且首四类型合法
- 失败定位：`preprocess` 返回值不是序列 / 少于 4 项 / 首四类型不符约定

### C04 pattern 合法性（动态）

- 检查内容：`len(pattern) == len(merged_shape)`，且 `pattern` 每个字符都在合法集
  （`A` / `R` / `B` 等）内
- 判据：长度一致且字符合法
- 失败定位：pattern 与 shape 维度不一致、非法字符

### C05 stride 一致性（动态）

- 检查内容：`stride` 是 `merged_shape` 的行优先累积乘积，即 `stride[i] == prod(merged_shape[i+1:])`，
  末位为 1
- 判据：逐位一致
- 失败定位：stride 计算错误
- 说明：存在 `axis 重排` 或非行优先布局时，`stride` 表示实际布局在当前轴序下的步长。算子验证文件提供 `expected_stride(*inputs)`，用同一批原始输入独立复算步长。公共 C05 校验 `tuple(stride) == tuple(expected_stride(*inputs))`，且参考步长长度与 `len(merged_shape)` 一致。

### C06 越界检查（静态）

- 检查内容：IR 文件是否出现后续阶段内容，判断黑名单 —— 后续阶段的函数定义（`compute_tiling`/`init_buffer`/`process`/`simulate_kernel`）、类 `TilingData`、函数 `vf_*`、同步调用（`mutex_lock` 等）、常量前缀 `PIPE_`、`np.empty`/`np.zeros` buffer 申请
- 判据：ast 收集 IR 文件的代码信号（函数定义名 / 类名 / 调用名 / 大写常量 / `np` 调用），命中黑名单即 FAIL
- 失败定位：出现后续阶段内容（越界关键词）

## 算子验证文件模板

```python
from xxx_ir_after_preprocess import *

# ---- 输入构造 ----
def make_inputs(...):
    ...

# ---- 校验（算子特定逻辑）----
def check():
    ...
    assert prod(merged_shape) == prod(raw_shape)   # 元素数守恒
    assert len(pattern) == len(merged_shape)        # pattern 长度
    ...

if __name__ == "__main__":
    check()
```

---

> 说明：预处理里的「元素数守恒」「shape 推导正确」「dtype 推导正确」因依赖具体算子的预处理
> 规则（如广播类不满足全局元素数守恒），**不属于公共校验**，由算子验证文件按本算子预处理契约断言。
