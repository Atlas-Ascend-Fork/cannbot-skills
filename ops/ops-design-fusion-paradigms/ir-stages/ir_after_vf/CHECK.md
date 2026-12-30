# ir_after_vf 阶段校验清单

> 本文档定义 ir_after_vf 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_vf.py` 统一执行：对 `samples/` 下
> 每个算子（IR 文件 + 算子验证文件成对）逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，
> 1 表示存在失败（失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_vf.py`（校验全部样例），`python3 check_ir_after_vf.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_vf.py <ir_after_vf.py IR 产物路径>`（校验任意 IR 产物）。
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名而验证文件带算子前缀，回退为同目录唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- vf 是对 p0 的**增量式修改**，dag / preprocess / tiling / p0 的校验默认已成功，本阶段**不重复**。
- `check_ir_after_vf.py` 只做 **vf 相关**的算子无关校验（VF 链 `vf_` 命名规范、P1 值声明），
  不内置任何算子的 VF 链规则。
- 算子的 vf 特定校验（VF 融合后结果与 golden 一致、`P1 ≤ P0 + tol`、链内中间值留寄存器、
  dtype 路径分别表达、未引入同步等）由**算子验证文件**承担，`check_ir_after_vf.py` 通过 C02「可运行性」
  运行验证文件予以覆盖。
- 新增算子时只需按约定写好 IR + 验证文件，**无需修改 `check_ir_after_vf.py`**。

## 样例文件结构约定

IR 与验证拆分，每个算子成对产生两个文件，`check_ir_after_vf.py` 依赖以下约定：

1. **IR 文件** `xxx_ir_after_vf.py`：纯 IR，用注释分界组织，**不含** `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----` /
   `# ---- UB buffer 申请 ----` / `# ---- VF 链 ----` / `# ---- 计算流 ----`
   - 保持 `@host` / `@kernel` 标注（`xxx_dag` 除外），新增 `vf_` 函数用 `@kernel`
   - UB buffer 申请段封装为 `init_buffer(...)`，buffer 用 **`ub_` 前缀**命名、`np.empty` 申请
   - VF 链段封装为 **`vf_` 前缀**函数，链内中间值留寄存器，所有 UB 输入及必要的链外写回均保留
   - 计算流段封装为 `simulate_kernel(...)`，调用 VF 链替换平铺计算
2. **算子验证文件** `xxx_ir_after_vf_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_vf.py`，则验证文件为 `<op>_ir_after_vf_check.py`，由公共校验器按上方 fallback 定位）：`from xxx_ir_after_vf import *` 引入 IR，
   承载 `make_inputs` + `check()` + `__main__`，运行即触发算子特定校验；`check()` 内打印
   `P1 = <值>`（P1 为 VF 融合后 代码UB实体同时需求峰值；非退化须为正整数，退化须为 0）

仓内计数样例以 `ir_after_vf.sha256` 记录 VF 的 IR 和计数输入，以及冻结的 P0 IR、计数输入和结果的校验值。在 `ir-stages/` 下执行 `sha256sum -c ir_after_vf.sha256` 可独立复核。样例验证只读取已核定的清单，来源变更后须重新核对语义。

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_vf_check.py`）。必须覆盖：

- VF 融合后计算流结果与 P0 / DAG golden 一致。同一输入下核对 P0 与 VF 的切分基线字段；
- 原生JSON与当前IR的程序序、全部VF输入/Store、声明DB成员和范围对应；算子check直接调用physical_p复算P1、峰值及during∪pinned集合，不能只打印作者常数。
- P1≤P0+tol，使用冻结步5的P0及基线绑定、当前P1机器结果和有来源的tol；完整回退时恢复全部无VF计算并核P1=P0。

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

- IR 可在模块级显式声明 `DEGENERATE = True`，表示全部可达分支均无 UB 实体、无 VF 链且 P1=0；有 UB 而无可融链时保留空链声明，仍实际复算 P1=P0。
- 公共校验器 C03/C04 在该声明**与事实一致**时标为 **N/A**（不计 PASS/FAIL，汇总单列“不适用”）；声明与事实不一致（仍有 `vf_` 函数或 `P1 != 0`）判 **FAIL**，防止用标记掩盖真实缺项。
- 算子验证文件须覆盖退化不变式（无 VF 链）并打印 `P1 = 0` 以配合 C04。

## 通用校验点

### C01 语法解析（静态）

- 检查内容：脚本能被 `ast` 正常解析
- 判据：无 `SyntaxError`
- 失败定位：语法错误

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部断言通过；每个目标执行一次，结果与C04共享
- 判据：退出码 0
- 失败定位：验证文件缺失、运行时异常、内部断言失败

### C03 vf_ 命名规范（静态）

- 检查内容：`# ---- VF 链 ----` 段内定义的函数均以 `vf_` 前缀命名
- 判据：实际VF链函数均用vf_前缀；没有融合时允许唯一模块级字面量VF_CHAINS=[]且无vf_函数，保留完整无VF计算流及正的P1。该情形不等于无UB的DEGENERATE。
- 失败定位：VF链函数命名不符，或空VF声明、函数与完整无VF计算流不一致

### C04 P1 值声明（动态）

- 检查内容：从C02同次执行的stdout核 `P1 = <正整数>`（VF 融合后 代码UB实体同时需求峰值），且 P1 为正；进程失败时不按P声明放行
- 判据：非退化时 P1 为正整数；经验证的退化 kernel 声明 P1 为 0，按“退化用例”记为 N/A。
- 失败定位：缺少 P1 声明或声明值不符合相应条件。

### C05 越界检查（静态）

- 检查内容：IR 文件是否出现后续阶段内容，判断黑名单 —— 同步调用（`mutex_lock`/`mutex_unlock`/`sync_all` 等）、常量前缀 `PIPE_`
- 判据：ast 收集 IR 文件的代码信号（函数定义名 / 类名 / 调用名 / 大写常量 / `np` 调用），命中黑名单即 FAIL
- 失败定位：出现后续阶段内容（越界关键词）

### C06 IR 纯净性（静态）

- 检查内容：IR 不得包含测试脚手架或检查插桩——函数 `run_ir` / `make_inputs` / `check` / `p1_budget_check`、类继承 `np.ndarray`（如 `class X(np.ndarray)`）、`if __name__ == "__main__"` 入口
- 判据：AST 扫描无上述信号
- 失败定位：测试脚手架/检查插桩混入 IR（应在算子验证文件中，见「实现扩展」）

> **实现扩展（允许/禁止）**：允许VF_CHAINS及实际UB/DB声明，仅当该 kernel 全部可达分支均无 UB 实体、无 VF 链且 P1 为 0 时，允许声明 `DEGENERATE=True`；物理分配和同步使用物理IR的实际接口。禁止测试脚手架（run_ir/make_inputs/check/__main__/p1_budget_check）与检查插桩。必要实现扩展按当前契约申报，不能用元数据替代真实读写。

## 算子验证文件模板

```python
from xxx_ir_after_vf import *

def make_inputs(...): ...

def check():
    ...
    print("P1 =", P1)

if __name__ == "__main__":
    check()
```

---

> 说明：`P1 ≤ P0 + tol` 不等式校验（`tol` 由任务与决策侧给定）、链内中间值留寄存器、dtype 路径
> 分别表达、VF 融合后结果与 golden 一致等，因依赖具体算子的 VF 链与 `tol` 取值，
> **不属于公共校验**，由样例脚本校验段按算子各自断言。
