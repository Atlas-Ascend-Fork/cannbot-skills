# ir_after_sync 阶段规则：同步语义构建

> 本文件定义融合算子设计工作流**步骤 9（ir_after_sync）** 的构建规则：在已完成物理分配的上游 IR 上添加同步，产出 numpy 脚本 `ir_after_sync.py`（纯 IR，IR 与验证分离，运行校验由算子验证文件承担）。
>
> 同步的**依赖分析**（按物理槽位分析 RAW / WAR 依赖、推导最终同步点与保护范围）由**任务与决策侧**
> 完成；IR 阶段只负责把给定同步点**忠实表达**为 A5 mutex 的 `Mutex::Lock` / `Mutex::Unlock` 段
> （A5 `AllocMutexID` / `ReleaseMutexID` 对应 IR 设施 `alloc_mutex_id` / `release_mutex_id`，覆盖核内多流水）
> 与**跨核同步**（`SyncAll` / `CrossCoreSetFlag` / `CrossCoreWaitFlag`），并用持有法则注释标注同步保护什么依赖。
> 本阶段只加同步表达，**不改变 UB Buffer 布局与 P1 值**（buffer / 计算流不变）。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 在冻结的物理 IR 上添加同步（保留 DAG、preprocess、compute_tiling、init_buffer、VF 链、P0/P1 计算流）。
- 将任务与决策侧给出的 **同步点与保护范围** 忠实表达为 **A5 mutex Lock / Unlock 段**。
- 用**持有法则注释**标注每个同步点保护的依赖（哪个 buffer 的 RAW / WAR、方向），即「同步的语义表达」。
- 引入 **MutexID 管理**（A5 `AllocMutexID` / `ReleaseMutexID` 对应 IR 设施 `alloc_mutex_id` / `release_mutex_id`，以物理槽名为键）。
- 表达**跨核同步**（`SyncAll` 多核归约两阶段、`CrossCoreSetFlag` / `CrossCoreWaitFlag` 核间依赖）。
- 校验同步表达自洽：`Lock` / `Unlock` 严格成对、pipe 与 id 一致、不嵌套；跨核 Set / Wait 对称。
- 保持 `@host` / `@kernel` 标注：`preprocess` / `compute_tiling` 为 `@host`，`init_buffer` / `ir_after_sync` /
  `vf_xxx` 为 `@kernel`；`xxx_dag` 不标侧别。同步设施由固定接口 `sync_facilities()` 取得并模块级插入，
  **不加** `@host` / `@kernel` 装饰器。

### 1.2 职责边界：本阶段只「表达」，不「分析 / 判断」

同步涉及的依赖分析与判断均在**任务与决策侧**完成，IR 阶段不做、也不重复做：

| 任务与决策侧负责（IR 不重复） | IR 阶段负责 |
|---|---|
| 按物理槽位分析 RAW / WAR 依赖（持有法则 trace） | 把给定同步点忠实表达为 Lock / Unlock 段 |
| 推导最终同步点、保护范围、MutexID 分配策略 | 用持有法则注释标注同步保护什么依赖 |
| 判定哪些依赖需跨流水同步、哪些同流水免同步 | 忠实表达 MutexID 申请 / 释放与段划分 |
| 判定跨核依赖（SyncAll 两阶段、CrossCore 方向与对称性） | 忠实表达 `SyncAll` / `CrossCoreSetFlag` / `CrossCoreWaitFlag` |

### 1.3 与上下游的关系

- **Fusion 的上游**：⑦的 `ir_after_buffer.py` 提供冻结的物理 IR，`buffer_plan.md` 提供物理槽表。
- **Fusion 的下游**：⑩以同步 IR 为基线映射 AscendC API 并生成设备代码。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| 冻结的物理 IR 与槽表 | 按实际读写定位物理槽、别名和 DB 槽，沿用最终切分、VF 链和 P1 值 |
| 任务与决策侧分析输出 | ① 按物理槽位分析 RAW / WAR 依赖；② 最终同步点与保护范围 |
| A5 mutex 同步 API 描述 | `AscendC::Mutex::Lock` / `Unlock`、`AllocMutexID` / `ReleaseMutexID` 及其参数与约束 |
| 跨核同步 API 描述 | `SyncAll`、`CrossCoreSetFlag` / `CrossCoreWaitFlag` 及其参数与约束 |

### 2.2 输出：`ir_after_sync.py`

- 保留上游 DAG、预处理、最终切分、物理分配和计算流，仅添加同步。
- 纯 numpy 实现（纯 IR，不含验证）；运行校验由算子验证文件（`xxx_ir_after_sync_check.py`）与公共校验脚本承担，详见 `CHECK.md`。

---

## 3. 同步语义表达

### 3.1 同步的本质：跨流水线数据依赖

- Vector 核内 MTE2（搬入）/ V（计算）/ MTE3（搬出）异步并行，共享 UB。**同步 = 为跨流水线的
  RAW / WAR 数据依赖插入显式等待点**：
  - **RAW（正向）**：生产者写 → 消费者读。如 MTE2 写完 `ub_x` → V 读 `ub_x`；V 写完 `ub_y` → MTE3 读 `ub_y`。
  - **WAR（反向，跨迭代）**：消费者在读 → 生产者要覆盖。如本轮 V / MTE3 读完 `ub_x` → 下轮 MTE2 覆盖 `ub_x`。
  - 同流水线内硬件保证串行（如 V→V 连续计算、VF 链内），**无需同步**；不同 buffer 互不干扰、无需同步。

### 3.2 同步点来源：直接采用任务与决策侧的结果

- 「哪些 buffer 在何处产生跨流水 RAW / WAR、需要在哪里插同步、保护范围多大」**都在任务与决策侧完成**
  （持有法则 trace）。IR 阶段不重复分析，只把给定同步点忠实表达出来。

### 3.3 同步语义标注（表达「保护什么」）

- 每个同步点上方用**持有法则注释**标注其语义：依赖类型（RAW / WAR）、方向（源流水 → 目标流水）、受保护 buffer。

  ```python
  # 依赖：RAW  MTE2→V   保护：ub_x（MTE2 写完 ub_x 后 V 才能读）
  ```

- 持有法则三态（执行前 / 执行中 / 执行后持有）的完整 trace 属决策侧；IR 在同步点只保留**结论性标注**，
  说明该同步点保护什么依赖，作为「同步的语义表达」的落点。

---

## 4. 核内 A5 Mutex 同步实现

### 4.1 A5 mutex API 与参数

> 来源：Ascend 950 代际 Mutex 机制（`basic_api/kernel_common.h`），见 ascendc-kernel-rules.md KERNEL-9。

| API | 语义 |
|---|---|
| `AscendC::AllocMutexID()` | 申请 MutexID（TPipe-TQue 范式必须；静态 Tensor 范式可自行管理 0-27） |
| `AscendC::ReleaseMutexID(id)` | 释放 MutexID |
| `AscendC::Mutex::Lock<PIPE>(id)` | 当前流水进入临界区：等待同一 id 在**前序流水**上的 `Unlock` |
| `AscendC::Mutex::Unlock<PIPE>(id)` | 当前流水离开临界区：向同一 id 在**后续流水**上的 `Lock` 释放 |

**同一 MutexID 串起一段数据流**：`Lock<PIPE_MTE2>`（搬入段）→ `Unlock<PIPE_MTE2>` 释放后，
`Lock<PIPE_V>` 才可进入（等待搬入完成）→ `Unlock<PIPE_V>` 释放后，`Lock<PIPE_MTE3>` 才可进入（等待计算完成）。

Vector 核 PIPE 枚举：

| PIPE | 流水 | IR 中的对应 |
|---|---|---|
| `PIPE_MTE2` | GM→UB 搬入 | CopyIn（`ub_x ← gm_x`） |
| `PIPE_V` | 矢量计算 | VF 链 / 平铺计算 |
| `PIPE_MTE3` | UB→GM 搬出 | CopyOut（`gm_y ← ub_y`） |
| `PIPE_S` | 标量 | 标量派生态（如 `rstd`） |

### 4.2 Mutex Lock / Unlock 段表达

- 调用固定接口取得同步设施，在模块文档字符串和 `__future__` 导入之后插入一次。保留原有导入的内容和顺序，设施函数不加 `@host` / `@kernel` 装饰器。
  - 整段插入时，将返回文本原样连续插入模块级位置。
  - 分开插入时，将 `import threading` 放入文件头的标准库导入区，其余定义紧接导入区原样连续插入。

  从 Fusion 插件的 `agents/design-sync-planner/scripts/` 导入同步设施：

  ```python
  from sync_frozen import sync_facilities

  facilities = sync_facilities()   # 需要特殊同步时传 special_pipes=... / sync_all=True
  ```

  返回文本即固定设施（`MUTEX_IDS` / `sync_state` / `sync_trace` / `alloc_mutex_id(buf_slot)` /
  `mutex_lock(pipe, mutex_id)` / `mutex_unlock(pipe, mutex_id)` / `release_mutex_id(mutex_id)`），
  接口与插入规则见插件的 `agents/design-sync-planner/references/sync_frozen_spec.md`。
- MutexID 以**⑦ 的物理槽名**为键：`alloc_mutex_id("槽名")` 申请；操作前后用 `MUTEX_IDS["槽名"]` 取 id；
  本核结束时 `release_mutex_id(MUTEX_IDS["槽名"])` 归还。同一槽名在每个 block 内只申请一次。
- 使用 CPU 顺序入口保护时，固定设施由 `sync_facilities(guard_entry=True)` 提供，入口加 `@sync_scope`，FROZEN 用同一参数核对。保护函数拒绝同一入口重入，异常退出时清理本次模拟的 Mutex 状态。正常路径仍逐槽归还。
  已有分支或条件表达式选槽时，按上述分支选槽规则绑定实际物理槽名。
- 计算流里，把三段流水用对应 PIPE 的 Lock / Unlock 段包裹（pipe 传 `"MTE2"` / `"V"` / `"MTE3"` / `"S"`）：

  ```python
  alloc_mutex_id("ub_work")                    # 单槽位示例；多槽位按 buffer_plan.md 的物理槽逐槽申请
  for ...:
      # CopyIn 段（MTE2）
      mutex_lock("MTE2", MUTEX_IDS["ub_work"])
      ub_x[...] = gm_x[...]
      mutex_unlock("MTE2", MUTEX_IDS["ub_work"])
      # Compute 段（V）
      mutex_lock("V", MUTEX_IDS["ub_work"])
      vf_xxx(...)          # VF 链 / 平铺计算
      mutex_unlock("V", MUTEX_IDS["ub_work"])
      # CopyOut 段（MTE3）
      mutex_lock("MTE3", MUTEX_IDS["ub_work"])
      gm_y[...] = ub_y[...]
      mutex_unlock("MTE3", MUTEX_IDS["ub_work"])
  release_mutex_id(MUTEX_IDS["ub_work"])
  ```

  上例为单个 block 的单槽位简化；正式产物按 `buffer_plan.md` 的物理槽逐槽分配与归还；未提供物理槽表时报缺项。

### 4.3 MutexID 管理

- **静态 Tensor 范式**（本 IR：`np.empty` 具名 buffer，不用 TPipe）：MutexID 由固定接口按物理槽名分配；
  底层 A5 MutexID 取值 0-27（28-31 系统预留），IR 不直接管理数值 id。
- 忠实表达 A5 方法时，用 `alloc_mutex_id("槽名")` / `release_mutex_id(MUTEX_IDS["槽名"])` 显式申请与释放。
- 自行管理时**不得**与 TPipe / TBufPool / TQue / TQueBind 的 InitBuffer / AllocTensor / FreeTensor / EnQue / DeQue 混用
  （MutexID 冲突导致未定义行为）——本 IR 用静态 buffer，天然不混用。

### 4.4 同步约束（写出即遵守）

1. `Lock` / `Unlock` 必须**严格成对**，且 `pipe` 与 `mutex_id` 完全一致，`Unlock` 必须在 `Lock` 之后。
2. 相同 id 的 `Lock` / `Unlock` **不得嵌套**（无论 pipe 是否相同）。
3. **单流水内排序不用 mutex**：同 id+pipe 的两对连续 Lock/Unlock 不能实现单流水内指令间同步——单流水内同步用
   `PipeBarrier<PIPE>`（本阶段如需表达单流水内排序，可平铺书写并注释，不落入 mutex 段）。
4. 反向 WAR 同步（跨迭代）首轮跳过 Wait 语义、末轮跳过 Notify 语义，按决策侧给出的保护范围表达。
5. **PIPE 方向须与数据流匹配**：`Lock<PIPE_X>` 的 X 必须等于该段实际执行的流水（搬入段 `PIPE_MTE2`、
   计算段 `PIPE_V`、标量段 `PIPE_S`、搬出段 `PIPE_MTE3`）。方向写反（如搬入段误用 `PIPE_V`）同步失效。
6. **提前 return / break 不得跳过 `Unlock`**：同一 `mutex_id` 的 `Lock` 之后，所有控制流路径（含提前 return /
   break / continue）都必须在离开前 `Unlock`，否则后续流水段死等。
7. **按实际访问的物理槽取 MutexID**：单槽位可用同一 MutexID 保护三段流水。双缓冲或多槽位时，按该次读写选中的槽名从 `MUTEX_IDS` 取对应的 ID。

---

## 5. 跨核同步

核内 mutex 覆盖 MTE2 / V / S / MTE3 单核多流水；**跨核**依赖用下列机制表达（依赖分析在决策侧，IR 只忠实表达）。

### 5.1 `SyncAll` 全核栅栏（多核归约两阶段）

- 多核归约类算子跨核汇总 partial 时，用 **workspace GM + `SyncAll` 两阶段**（不使用原子累加）：
  - 阶段 1：各核写 `gm_workspace`；
  - `SyncAll()` 全核栅栏，保证 workspace 写完；
  - 阶段 2：仅 block 0 读 `gm_workspace` 汇总。
- 约束（映射自 SYNC-12）：所有启动核都必须到达 `SyncAll`，分支不对称会死等；单核（`block_dim == 1`）应去除 `SyncAll`。
- numpy 表达：由 `sync_facilities(sync_all=True)` 提供固定 `SyncAll()`，IR 中直接调用：

  ```python
  gm_workspace[block_idx, :] = ub_sum          # 阶段 1 写 workspace
  SyncAll()                                     # 全核同步
  if block_idx == 0:                            # 阶段 2 仅 block 0 汇总
      ...
  ```

### 5.2 `CrossCoreSetFlag` / `CrossCoreWaitFlag`（核间依赖）

- Cube↔Vec 跨核数据依赖（如 Matmul 的 Cube 结果供 Vector 后处理）用 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 表达。
- 约束（映射自 SYNC-03 / SYNC-04）：每个 `CrossCoreWaitFlag` 有且仅有一个对称 `CrossCoreSetFlag`；所有能到达
  `Wait` 的路径（含提前 return）都必须触发 `Set`；单核 / 合并核场景残留的 CrossCore 同步应删除。
- numpy 表达：`CrossCoreSetFlag` / `CrossCoreWaitFlag` 由固定接口提供；接口未提供时不得在 IR 中自行新增
  辅助函数（FROZEN 会拒绝新增函数），按缺项报告决策侧。

### 5.3 多核通信语义顺序

- 多核通信中「写 GM 数据区」与「写 GM 状态 / 标志区」之间需 `PipeBarrier<PIPE_ALL>`（即使写不同 GM 地址），
  保证对端核看到状态信号时数据已可见（sync-mechanisms §11）。

---

## 6. 脚本结构模板

```python
"""<算子名> Sync IR（ir_after_sync）"""

import threading
from dataclasses import dataclass

import numpy as np

# ---- 同步（本阶段新增：固定设施，模块级插入，不加装饰器）----
# 将 sync_facilities() 返回的 import threading 放入上方导入区，其余定义原样连续插入此处（完整定义见 §4.2）：
#   MUTEX_IDS / sync_state / sync_trace / alloc_mutex_id(buf_slot) /
#   mutex_lock(pipe, mutex_id) / mutex_unlock(pipe, mutex_id) / release_mutex_id(mutex_id)
# 需要特殊同步时传 sync_all=True / special_pipes=...，使用返回文本中的 SyncAll / PipeBarrier。

# ---- 侧别标注（来自 p0，保持不变；@host / @kernel 为纯可读性装饰器）----
def host(fn):
    return fn

def kernel(fn):
    return fn

# ---- 常量 ----
...
# ---- DAG / 预处理 / 切分 / UB buffer 申请 / VF 链（来自前面阶段，保持不变）----
def xxx_dag(...): ...       # DAG 数学参考，不标侧别
@host
def preprocess(...): ...
@dataclass
class TilingData: ...
@host
def compute_tiling(...): ...
@kernel
def init_buffer(...): ...
@kernel
def vf_xxx(...): ...

# ---- 计算流（更新：插入 A5 mutex Lock/Unlock 段）----
@kernel
def ir_after_sync(...):
    ...
    for block_idx in range(td.block_dim):
        alloc_mutex_id("ub_work")            # 单槽位示例；多槽位按 ⑦ 物理槽逐槽申请
        for ...:
            mutex_lock("MTE2", MUTEX_IDS["ub_work"])      # CopyIn 段
            ...
            mutex_unlock("MTE2", MUTEX_IDS["ub_work"])

            mutex_lock("V", MUTEX_IDS["ub_work"])         # Compute 段
            vf_xxx(...)
            mutex_unlock("V", MUTEX_IDS["ub_work"])

            mutex_lock("MTE3", MUTEX_IDS["ub_work"])      # CopyOut 段
            ...
            mutex_unlock("MTE3", MUTEX_IDS["ub_work"])
        release_mutex_id(MUTEX_IDS["ub_work"])
```

## 7. 自检清单

写完 `ir_after_sync.py` 后逐条核对：

- [ ] 保留物理 IR 中的 DAG / preprocess / compute_tiling / init_buffer / VF 链 / 计算流，同步以增量方式追加。
- [ ] 保持 `@host` / `@kernel` 标注（`xxx_dag` 除外）；同步设施由 `sync_facilities()` 取得、模块级插入，不加装饰器。
- [ ] 只忠实表达任务与决策侧给出的同步点，未自行分析 RAW / WAR 或增减同步点。
- [ ] 每个同步点有持有法则注释标注（依赖类型 RAW / WAR + 方向 + 受保护 buffer）。
- [ ] 同步按 A5 mutex 展开：`mutex_lock` / `mutex_unlock` 严格成对，pipe 与 mutex_id 一致；`threading.Lock` 运行时检测（重复获取 / 未解锁释放 / 流水不匹配）不抛异常。
- [ ] MutexID 按物理槽名通过 `alloc_mutex_id("槽名")` / `release_mutex_id(MUTEX_IDS["槽名"])` 申请释放，同槽名只申请一次。
- [ ] 同一 id 的 Lock / Unlock 不嵌套；一次操作涉及多个物理槽时按槽序加锁、逆序解锁；单流水内排序未误用 mutex。
- [ ] 未改变 UB Buffer 布局与 P1 值（sync 只加同步表达，不改 buffer）。
- [ ] 跨核同步按决策侧结果表达：`SyncAll` 分支对称、单核已去除；`CrossCoreSetFlag` / `CrossCoreWaitFlag` 对称成对。
