# ir_after_tag 阶段校验清单

> 本文档定义 ir_after_tag 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点由 `check_ir_after_tag.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_tag.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败
> （失败时按「校验点 + 样例 + 具体原因」定位）。
>
> 运行方式：`python3 check_ir_after_tag.py`（校验全部样例），`python3 check_ir_after_tag.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_tag.py <ir_after_tag.py 产物路径> --sync <对应 ir_after_sync.py 路径>`（校验外部产物）。

## 职责边界

- tag 是对 sync 的**注释级增量**，dag / preprocess / tiling / p0 / vf / sync 的校验默认已成功，本阶段**不重复**。
- `check_ir_after_tag.py` 只做 **tag 相关**的算子无关校验（tag 保真、tag 注释规范），不内置任何算子的 tag 内容。
- 算子的 tag 特定校验（API / Buffer 覆盖是否齐全、约束是否有真实出处、适用条件是否外推）依赖上游决策与
  范式知识，**不属于公共校验**，由算子验证文件与审核按「算子特定逻辑校验项」逐条核。

## 样例文件结构约定

`check_ir_after_tag.py` 依赖以下结构约定，样例文件必须遵循：

1. **IR 文件** `xxx_ir_after_tag.py`：纯 IR，用注释分界组织，不含 `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----` /
   `# ---- UB buffer 申请 ----` / `# ---- VF 链 ----` / `# ---- 同步 ----` / `# ---- 计算流 ----`
   - 在 sync 基础上仅新增 tag 注释（`# [API:...]` / `# [Buffer:...]`），不改变任何执行逻辑
   - 按 C03 核对与对应 `ir_after_sync.py` 的保真关系
2. **算子验证文件** `xxx_ir_after_tag_check.py`：与 IR 文件成对，`make_inputs(...)` + `check()`，`check()` 由 `__main__` 入口调用

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_tag_check.py`）。必须覆盖：

| 校验项 | 说明 |
|---|---|
| golden 对比 | Tag 沿用 `ir_after_sync(...)`（简化样例为 `simulate_kernel(...)`），结果与 DAG golden 一致（仅新增标注，且对应的 Sync 已通过 golden） |
| shape 断言 | 最终结果形状正确 |

> tag 只加注释、不改执行逻辑，故「未改 IR 实质」已由通用校验点 C03「tag 保真」机检覆盖，算子验证文件
> 的 golden 对比是冗余兜底。

## 反例驱动校验（gate_lib）

通用校验点与算子特定校验项一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）
注册闸门，防「哑闸门」（只 confirm 作者手供表、恒过）：

- **`must_catch`**：每条断言至少一个必须被它抓到的反例（注册即真跑），防漏报；范式明许写法配
  **`must_not_catch`**，防误报。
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

- 检查内容：算子验证文件可直接运行，内部断言通过
- 判据：退出码 0
- 失败定位：运行时异常、内部断言失败

### C03 tag 保真（静态）

- 检查内容：按 `check_ir_substance` 规则忽略 `#` 注释、空行和代码行尾空白，保留字符串内容与代码缩进。
- 判据：Tag 与对应的 `ir_after_sync.py` 规范化后逐字一致，且两侧为不同文件。
- 失败定位：tag 阶段改动执行逻辑、docstring 或非注释内容

公共样例按标准目录配对，外部产物按命令指定的 Sync 前驱对照。依据上游确认的操作和物理槽检查标注覆盖。

### C04 tag 注释规范（静态）

- 检查内容：`# [API:...]` 含名称与层级（至少两个 `,` 分隔段），`# [Buffer:...]` 含存储类型、residency、范式角色
  （`UB`/`Workspace` + `RESIDENT`/`STREAMING` + 角色名）；tag 只出现在行尾或行前注释，不另设映射表；
  **同一行只允许一个 `[API:...]`**（RULE.md §3.1：一条 IR 语句 = 一个 API）
- 判据：tag 语法合法、不缺失字段；逐行统计 `[API:`，同一行出现 ≥2 个即 FAIL
- 失败定位：tag 格式错误、字段缺失、tag 落到非注释位置；同一语句多 tag（须回退 `ir_after_p0` §4.1 拆句）
- 自测：`python3 check_ir_after_tag.py --selftest`（内置「同语句双 API tag」反例须 FAIL）

### C05 越界检查（静态）

- 检查内容：IR 文件是否出现后续阶段内容（tag 已是设计阶段最终产物，无后续阶段；本点预留）
- 判据：ast 收集 IR 文件的代码信号，命中黑名单即 FAIL
- 失败定位：出现越界内容

## 算子验证文件模板

```python
import numpy as np
import xxx_ir_after_tag as ir
globals().update({k: v for k, v in vars(ir).items() if not k.startswith('__')})

# ---- 输入构造 ----
def make_inputs(shape=(4, 8), dtype=np.float32):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(dtype)
    gamma = rng.standard_normal(shape[-1]).astype(dtype)
    beta = rng.standard_normal(shape[-1]).astype(dtype)
    return x, gamma, beta

# ---- 校验（算子特定逻辑）----
def check():
    x, gamma, beta = make_inputs()
    gm_y = ir_after_sync(x, gamma, beta, compute_tiling(*preprocess(x, gamma, beta)))
    golden = xxx_dag(x, gamma, beta)
    assert np.allclose(gm_y, golden, rtol=1e-2, atol=1e-4)

if __name__ == "__main__":
    check()
```

## 自检清单

写完 `ir_after_tag.py` 后逐条核对：

- [ ] 保留 sync 的全部内容不变，tag 以注释方式增量追加。
- [ ] 关键计算 API 已加 `# [API:...]`，含名称 / 层级 / 参数；约束多的用行前独立注释。
- [ ] 具名 buffer 声明已加 `# [Buffer:...]`，存储类型 + residency + 范式角色齐全。
- [ ] tag 只加注释，未改函数名 / docstring / 同步状态 / 控制流 / 执行逻辑。
- [ ] 按 C03 核对与对应 `ir_after_sync.py` 的保真关系。
