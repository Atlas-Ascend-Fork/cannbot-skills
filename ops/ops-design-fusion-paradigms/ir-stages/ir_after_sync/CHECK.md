# ir_after_sync 阶段校验清单

> 本文档定义 ir_after_sync 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_sync.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_sync.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_sync.py`（校验全部样例），`python3 check_ir_after_sync.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_sync.py <ir_after_sync.py 产物路径>`（校验任意产物文件）。
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名而验证文件带算子前缀，回退为同目录唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- 同步检查以已验证的物理 IR 为基线。Fusion 使用⑦的 `ir_after_buffer.py` 和 `buffer_plan.md`。
- `check_ir_after_sync.py` 只做 **sync 相关**的算子无关校验（同步辅助函数命名规范、mutex Lock/Unlock 成对），
  不内置任何算子的同步点规则。
- 算子的 sync 特定校验（同步点与任务与决策侧一致、Lock/Unlock 成对且 pipe/id 一致、结果与 golden 一致、
  未改变 UB Buffer 布局与 P1 值等）由**算子验证文件**承担，`check_ir_after_sync.py` 通过 C02「可运行性」
  运行验证文件予以覆盖。
- 新增算子时只需按约定写好样例脚本，**无需修改 `check_ir_after_sync.py`**。

## 样例文件结构约定

`check_ir_after_sync.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_sync.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----` /
   `# ---- UB buffer 申请 ----` / `# ---- VF 链 ----` / `# ---- 计算流 ----`
   - 保持 `@host` / `@kernel` 标注（`xxx_dag` 除外）；同步设施由 `sync_facilities()` 取得、模块级插入，不加装饰器
   - 固定设施：`alloc_mutex_id(buf_slot)` / `release_mutex_id(mutex_id)` / `mutex_lock(pipe, mutex_id)` /
     `mutex_unlock(pipe, mutex_id)`；pipe 直接传 `"MTE2"` / `"V"` / `"S"` / `"MTE3"`
   - 固定阶段入口 `ir_after_sync(...)` 的计算流内（简化样例使用 `simulate_kernel`）用 `mutex_lock` / `mutex_unlock` 段包裹三段流水（+ 标量段），
     每个同步点上方用持有法则注释标注依赖（RAW / WAR + 方向 + 受保护 buffer）
   - MutexID 按物理槽名经 `alloc_mutex_id("槽名")` 申请、`MUTEX_IDS["槽名"]` 取 id、
     `release_mutex_id(MUTEX_IDS["槽名"])` 释放
2. **算子验证文件** `xxx_ir_after_sync_check.py`（`xxx` = 算子前缀；工作流 IR 若用短名 `ir_after_sync.py`，则验证文件为 `<op>_ir_after_sync_check.py`，由公共校验器按上方 fallback 定位）：`from xxx_ir_after_sync import *` 引入 IR，
   `make_inputs(...)` + `check()`，`check()` 内打印 `P1 = <值>`（继承 vf，sync 不改变 P1）

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_sync_check.py`）。必须覆盖：

- 同步点与决策侧给出一致；
- Lock / Unlock 成对、跨核 Set / Wait 对称；
- 计算结果与 golden 一致。
- 对照上游已冻结的物理 IR 和 P1 记录，核 UB 布局及 P1 保持不变。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**中的断言；公共校验器是**结构检查器**（普通断言，不做 gate_lib 注册），通过 C02 运行算子验证文件间接覆盖算子特定校验。
> 工作流场景的算子验证文件从 `GATE_LIB_DIR` 导入 `gate_lib`；运行公共校验器时须设置该环境变量（C02 子进程继承）。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门，防「哑闸门」（只 confirm 作者手供表、恒过）：

- **`must_catch`**：每条断言至少一个必须被它抓到的反例（注册即真跑），防漏报；范式明许写法配
  **`must_not_catch`**，防误报。
- **`inputs=`**：逐条声明本闸门读哪些部件，把「断言太弱」与「变异未触及」分开。
- **`require_coverage(决策清单, authority=...)`**：对账本 stage 固定决策，每条决策须有 ≥1 闸门
  `covers=` 覆盖，防缺闸门。
- **结构/存活闸门须真读 artifact**（`kind="structural"/"liveness"` + `artifact_parts`），禁 confirm 手供表。
- **「已机检」取自 `G.manifest()`/`G.claim(...)`**，禁手写。

各 block 分别绑定和归还本核物理槽，同核合法别名共用槽绑定。用错绑、漏锁或提前归还等反例验证对应判据。FROZEN 和数值比较读取同一实际物理前驱。

## 退化用例（DEGENERATE）

- 整条泳道经⑦确认无 UB 且无同步时，直接承接唯一的模块级字面量声明 `UB_BUFFERS=[]`。无槽表的既有 IR 仍支持显式声明 `DEGENERATE = True`。
- 公共校验器 C03/C04 在该声明**与事实一致**时标为 **N/A**（不计 PASS/FAIL，汇总单列“不适用”）；声明与事实不一致（仍有同步设施或 mutex 调用）按正常检查判 PASS/FAIL，防止用标记掩盖真实缺项。
- 算子验证文件须覆盖退化不变式（无同步、无特殊同步），确认 IR 未引入同步。

## 通用校验点

### C01 语法解析（静态）

- 检查内容：脚本能被 `ast` 正常解析
- 判据：无 `SyntaxError`
- 失败定位：语法错误

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部断言通过；执行 `ir_after_sync(...)`（简化样例为 `simulate_kernel(...)`）时 `threading.Lock` 运行时检测
  （重复获取 / 未申请即锁 / 未解锁即释放 / 流水不匹配）不抛异常
- 判据：退出码 0
- 失败定位：运行时异常、内部断言失败、锁状态错误

### C03 同步辅助函数命名规范（静态）

- 检查内容：脚本中定义了核心同步函数 `mutex_lock` 与 `mutex_unlock`（固定设施由 `sync_facilities()` 模块级插入）
- 判据：`mutex_lock`、`mutex_unlock` 均存在（`alloc_mutex_id` / `release_mutex_id` 为推荐，缺失仅提示）
- 失败定位：未定义 `mutex_lock` / `mutex_unlock`

### C04 mutex Lock/Unlock 成对（静态）

- 检查内容：模块与各函数分别按语句顺序检查 `mutex_lock` / `mutex_unlock`。按参数名或位置核对 pipe 和完整的 mutex_id 表达式。
- 判据：按后进先出顺序配对。继续执行的分支汇合时锁栈一致。循环体结束、`break` 或 `continue` 时恢复本轮入口的锁栈。`return`、函数或模块结束时栈空。提前退出时计入实际执行的 `finally`。
- 失败定位：提前退出时漏解锁、pipe 或 id 不匹配、未按后进先出顺序解锁

### C05 同步阶段的标注范围（静态）

- 对照同目录的⑦物理 IR，已有 API/Buffer 标注可以沿用，新增独立标注判失败。按 Python 注释识别标记，字符串内容不参与扫描。
- 原始语句、注释位置和同步增量的完整核对按 FROZEN 执行。

### C06 IR 纯净性（静态）

- 检查内容：IR 不得包含测试脚手架或检查插桩——函数 `run_ir` / `make_inputs` / `check` / `p1_budget_check`、类继承 `np.ndarray`（如 `class X(np.ndarray)`）、`if __name__ == "__main__"` 入口
- 判据：AST 扫描无上述信号
- 失败定位：测试脚手架/检查插桩混入 IR（应在算子验证文件中，见「实现扩展」）

> **实现扩展（允许/禁止）**：允许继承⑦实际的分配入口及 `UB_BUFFERS` / `VF_CHAINS`、`DEGENERATE = True`；禁止测试脚手架（`run_ir`/`make_inputs`/`check`/`p1_budget_check`）与检查插桩（`np.ndarray` 子类等）。分配入口与元数据按当前⑦产物核实。

## 算子验证文件模板

```python
from xxx_ir_after_sync import *

def make_inputs(...): ...

def check():
    ...

if __name__ == "__main__":
    check()
```

---

> 说明：同步点与任务与决策侧分析结果的**一致性**、结果与 golden 一致、`P1` 值保持等，
> 因依赖具体算子的同步点与数值，**不属于公共校验**，由样例脚本校验段按算子各自断言。
