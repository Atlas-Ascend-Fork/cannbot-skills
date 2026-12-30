# ir_after_tag 阶段规则：tag 标注构建

> 本文件定义独立工具 **ir_after_tag** 的标注规则：如何在
> `ir_after_sync.py` 基础上**增量式**加 tag 注释标注，产出 numpy 脚本 `ir_after_tag.py`
> （纯 IR，IR 与验证分离，运行校验由算子验证文件承担）。
> tag = 在同步后的计算流上，为关键计算 API 与具名 Buffer 加**行内 tag 注释**（`[API:...]` / `[Buffer:...]`），
> 作为 codegen 阶段的翻译依据。**tag 只加注释，不改任何执行逻辑**。
> 本阶段是设计阶段最终产物，可直接交给 codegen 翻译成 Ascend C。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在 `ir_after_sync.py` 基础上**增量式**加 tag 注释（保留 DAG、preprocess、compute_tiling、init_buffer、VF 链、同步、`ir_after_sync` 全部不变）。
- 为**关键计算 API**加 `# [API:<名>, <层级>, <参数>=<值>, ...]` 行尾 / 行前注释。
- 为**具名 Buffer 声明**加 `# [Buffer:<存储类型>,<residency>,<范式角色>]` 行尾注释。
- **只加注释**：不改函数名、docstring、同步状态、控制流或任何执行逻辑。

### 1.2 职责边界

- tag 标注的**内容来源**（哪些 API、约束 / 易错点、Buffer 角色）来自上游决策与范式知识；
  本阶段只负责把这些结论**忠实标注**为行内注释，不自造 tag 内容。

### 1.3 与上下游的关系

- **上游**：`ir_after_sync`（同步后的可执行 IR、物理槽位表）。
- **下游**：codegen（把带 tag 的 IR 翻译成 Ascend C）。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_sync.py` | 上游同步 IR（含 Mutex 锁段与特殊同步的可执行 IR） |
| 物理槽位表 | Buffer 的存储类型 / residency / 范式角色（来自上游决策） |
| 范式知识 | API 名映射、约束 / 易错点 |

### 2.2 输出：`ir_after_tag.py`

- = sync 的 DAG + preprocess + compute_tiling + init_buffer + VF 链 + 同步 + 计算流 + **tag 注释**（增量式）。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. 两类 tag 的语法与位置

### 3.1 API tag

- 语法：`# [API:<API名>, <层级>, <参数>=<值>, ...]`
- 位置：关键操作行的**行尾**（简单 API）或**行前独立注释**（约束多时，另起 `# ⚠️ ...` 说明易错点）。
- 内容：计算 API 名与层级取上游计算流；同步 API（Mutex / 屏障）取同步决策及公共硬件底座。
- **一条 IR 语句只允许一个 API tag**：若某条语句拆得出两个 API（典型如 `DataCopy` + `Cast`、
  `DataCopy` + `NDDMA 广播`），说明上游把两条 API 写进了同一条 numpy 语句；**不得**在同行并排
  打两个 tag 蒙混，必须回退到 `ir_after_p0` §4.1 把该语句拆成两条独立语句后再各自打 tag。
  反例（禁止）：`ub_x1[...] = gm_x1[...].astype(np.float32)  # [API:DataCopyPad,...] [API:Cast,...]`。

### 3.2 Buffer tag

- 语法：`# [Buffer:<存储类型>,<residency>,<范式角色>]`
- 位置：buffer 声明行**行尾**。
- 存储类型：`UB` / `Workspace`。
- 两个正交维度都要给：
  - `residency`：`RESIDENT`（跨迭代存活、禁止复用）/ `STREAMING`（单次迭代产消，正常复用）。
  - `范式角色`：物理槽位表里的范式称呼（如 `preInBuf` / `tmpBuf` / `cacheBuf` / `outBuf`）。

---

## 4. 同步机制原样继承

- 完整保留 `import threading`、`MUTEX_IDS`、`sync_state`、`sync_trace`、四个 Mutex 封装函数及所有操作、屏障调用，
  形态见 `ir_after_sync` 的 `RULE.md` 与 `CHECK.md`。
- 保留函数名、在每个 block 内申请和归还及操作锁定顺序。
- tag 阶段**只加注释**，不改函数名、docstring、任何同步状态或执行逻辑。

---

## 5. 脚本结构模板

```python
"""<算子名> Tag IR（ir_after_tag）"""

import numpy as np
from dataclasses import dataclass
import threading

# ---- 常量 ----
...
# ---- DAG / 预处理 / 切分 / UB buffer 申请 / VF 链 / 同步（来自前面阶段，保持不变）----
def xxx_dag(...): ...
def preprocess(...): ...
@dataclass
class TilingData: ...
def compute_tiling(...): ...
def init_buffer(...): ...   # 各 buffer 声明行加 # [Buffer:UB,STREAMING,preInBuf] 等
def vf_xxx(...): ...

# ---- 计算流（更新：关键操作行加 API tag）----
def ir_after_sync(...):  # 沿用被标注的 Sync 入口
    ...
    ub_x[...] = gm_x[...]   # [API:DataCopy, 基础]
    ...
```

---

## 6. 自检清单

写完 `ir_after_tag.py` 后逐条核对：

- [ ] 保留 sync 的全部内容不变，tag 以注释方式增量追加。
- [ ] 关键计算 API 已加 `# [API:...]`，含名称 / 层级 / 参数；约束多的用行前独立注释。
- [ ] 具名 buffer 声明已加 `# [Buffer:...]`，存储类型 + residency + 范式角色齐全。
- [ ] tag 只加注释，未改函数名 / docstring / 同步状态 / 控制流 / 执行逻辑。
- [ ] 按 [CHECK.md](CHECK.md) 的 C03 核对与对应 `ir_after_sync.py` 的保真关系。
