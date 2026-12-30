# ir_after_buffer 阶段规则：物理访问 IR 与 coarse PhasePlan

> 本文件定义融合算子设计工作流**步骤 7（ir_after_buffer）** 的构建规则：在
> `ir_after_vf.py` 基础上**增量式**确定物理 UB 槽、视图、DB/复用和最终切分，产出可执行物理访问
> IR `ir_after_buffer.py`（纯 IR，IR 与验证分离）。
>
> 本阶段同时表达 **coarse PhasePlan**：`all_core_barrier` 阶段边界、每核 `domain/partition`、
> GM `publish/consume`。**不实现 mutex / 事件 / 原子 / lock / tag 等细粒度同步**（由⑨及对应语言实现承接）。
> 这是 DSL 路径（经⑧泛化后进入⑬）唯一的同步/多核合同来源。

---

## 1. 阶段定位与职责边界

### 1.1 本阶段做什么

- 以冻结的 `ir_after_vf.py`、`vf_list.md`、`survival_p1.md` 为基线，确定：
  - 实际物理 UB 槽、视图、DB 份数和跨阶段复用；
  - 最终切分实现（`tiling_final.py`）与 TilingData 字段；
  - 物理访问 IR（`ir_after_buffer.py`）：每个 CopyIn、VF 输出、独立计算、CopyOut 连接到实际槽。
- 当 `block_dim > 1` 或存在跨 `kernel_group` 的 `handoff` 时，生成 `PHASE_PLAN`：
  - `phases`：name / role / domain / partition / publish / consume / sync_after；
  - 同次启动中按跨核依赖设置 `sync_after=ALL_CORE_BARRIER`；
  - 每核工作划分（C1 的 `epi_row_begin/epi_rows_per_core`；C2 的 `core_in_row/tile stride`）；
  - GM handoff（C1 `src_map`；C2 `byte_cache/tile_hist/tile_excl/tile_control/perm`）。
- 保持数学操作、VF 链、语义循环、分支、初始化、读写顺序和输出契约不变；只改变物理分配、视图、
  目的写回、DB 选择、最终切分绑定和 **coarse phase 结构**。
- `epi_core_num==1` 或 `block_dim==1` 时按 §5.1 核对 `PHASE_PLAN` 和单核退化条件。

### 1.2 职责边界

| 任务与决策侧负责 | 本阶段负责 |
|---|---|
| 物理 UB 规划、DB/复用决策、最终切分算法 | 忠实表达为物理槽/视图/DB/复用和最终切分代码 |
| PhasePlan 的阶段、domain、partition、publish/consume、sync_after | 忠实表达为 `PHASE_PLAN` 和顺序模拟中的 phase 边界 |
| 每核 tile/行归属（C1 `epi_row_begin`；C2 `core_in_row`） | 按给定归属写每核循环，不重新选择分核算法 |
| 细粒度同步（mutex/事件/原子/lock）与 tag | **不做**；由⑨及对应语言实现承接。本阶段只允许 coarse `SyncAll`/阶段 barrier 标记 |
| 全局 scatter 的算法选择（VBS/VMS/SortOut 或 lookback/atomic） | 按给定选择写 S 阶段合同；不自行发明 |

### 1.3 与上下游的关系

- **上游**：`ir_after_vf`——提供 VF 融合后计算流、UB 值关系与 P1。
- **下游**：
  - AscendC 路径：`ir_after_sync`——消费物理访问 IR 做细粒度同步。
  - DSL 路径：`design-ir-merger`/`design-ir2dsl-coder`——直接消费物理访问 IR。

---

## 2. 输入与输出

### 2.1 输入

| 输入 | 说明 |
|---|---|
| `ir_after_vf.py` | VF 融合后完整计算流、UB 值关系、P1 |
| `vf_list.md`、`survival_p1.md` | VF 链、物理存活与 buffer 布局 |
| `tiling_split.md` / `ir_after_tiling.py` | 切分算法与符号因子（当前④产物） |
| `template_spec.md`、`framework.md` | 固定计算流、分支矩阵、平台/共享常量 |
| 范式 buffer/kernel/tiling 文档 | 固定份数、DB、复用、workspace、多核/barrier 约束 |
| 任务与决策侧输出 | 物理规划、最终 tiling、PhasePlan/每核 partition/GM handoff 决策 |

### 2.2 输出

| 产物 | 内容 |
|---|---|
| `ir_after_buffer.py` | 物理访问 IR；含顺序模拟；`block_dim > 1` 或存在跨 `kernel_group` 的 `handoff` 时按 §5.1 生成 `PHASE_PLAN` |
| `check_ir_after_buffer.py` | 本阶段检查器（物理 IR、最终切分、PhasePlan） |
| `buffer_plan.md` / `tiling_final.{md,py}` | 物理槽/DB/复用、最终切分与 TilingData |
| `ir_test_inputs.py` / `ir_test_cases.json` | 测试输入与具名用例 |
| `trace/intermediate/{K}/buffer.md` | 推导、容量、PhasePlan 依据、check 结论、自审 |

---

## 3. 物理槽、视图、DB 与复用

- 按 [UB buffer规范](ir-ub-buffer-spec.md) 声明 `UB_BUFFERS`，保留 `name/role/stages/residency/resident_scope/db/shape/dtype/slots/capacity_bytes/alignment`；容量覆盖该组全部挂载值，范式要求域内统一上界时照此分配；整个 kernel 无 UB 时写 `UB_BUFFERS=[]`。
- 每核作用域内每个物理槽只分配一次；DB 槽独立命名并实际轮换；跨阶段复用须在旧值最后消费后开始。
- 视图/偏移/类型重解释共享原存储；写回直接落规划槽；不能用复制冒充共槽。
- 每个 CopyIn、VF Store、独立计算、CopyOut 都连接到实际槽；不能只留物理表而不改真实读写，也不能用空 buffer 轨迹替代真实计算。
- 数值体不得 import/调用上游 `ir_after_vf` 或工作区模块替代本级计算；不得用独立复制冒充共槽。
- 数值入口为 `ir_after_buffer`，接口/输出契约沿用 `ir_after_vf`。

---

## 4. 最终切分绑定

- 按 Fusion 插件的 `agents/design-buffer-planner/references/tiling-final-rule.md` 合并最终切分实现，绑定实现常量和 TilingData 字段。
- 容量常量变化导致的切分轴/因子/核数/尾块/workspace 结果由同一既定算法计算；不得写死测试用例结果。
- 物理容量、逐槽合计、workspace 与最终 tiling 三方对账；装不下时沿用失败行为，不提交成功路由。
- 平台相关值（核数/UB/cache line/workspace）按实际环境/`GetPlatformInfo` 获取，不写死。

---

## 5. coarse PhasePlan 与全核同步

### 5.1 何时生成

`block_dim` 取所有阶段执行域的最大核数，即 `max(|phase.domain|)`。当 `block_dim > 1` 或存在跨 `kernel_group` 的 `handoff` 时生成 `PHASE_PLAN`。同次启动按跨核依赖设置屏障。`block_dim==1` 且仅一次启动、生产与消费同核、无 GM 交接时，省略 `PHASE_PLAN`。

### 5.2 PhasePlan 结构

```python
PHASE_PLAN = [
    {
        "name": "sort",              # phase 名
        "role": "producer",          # producer / prefix / consumer / mixed
        "domain": "td.used_core_num",  # 参与本阶段的 block 数；int 或 TilingData/runtime 表达式
        "partition": "outer_rows",   # 工作项到参与 block 的完备、互斥划分
        "publish": ["src_map"],      # 本阶段写到 GM 的数据
        "consume": [],               # 本阶段读取的、前序 phase 发布的数据
        "sync_after": "ALL_CORE_BARRIER",  # NONE / ALL_CORE_BARRIER
        "exec_domain": "PHASE",      # PHASE（默认）/ ISOLATED_KERNEL（独立 launch，不得含 barrier）
        "kernel_group": "A",         # 同一 launch 的 phase 组；ISOLATED_KERNEL 必须单独成组
        "handoff": [],               # 跨 kernel_group 交接的 GM 张量（进入 KERNEL_PLAN/workspace）
    },
    {
        "name": "epilogue",
        "role": "consumer",
        "kernel_group": "A",
        "domain": "td.epi_core_num",
        "partition": "act_rows",
        "publish": [],
        "consume": ["src_map"],
        "sync_after": "NONE",
    },
]
BLOCK_DIM = "max(td.used_core_num, td.epi_core_num)"  # 或 int；字面量时须 == max(domain)
```

> `domain` 允许 int 或 TilingData/runtime 表达式字符串；全部为字面量时 `BLOCK_DIM == max(domain)`，
> 含符号 domain 时 `BLOCK_DIM` 必须是非空表达式。实际运行期核数由 TilingData 决定，PhasePlan 只做结构声明。

### 5.2.1 exec_domain 与 kernel 边界（最小契约）

`exec_domain` 把“同一 kernel 内的 phase”与“必须独立 launch 的 op”分开，是 DSL 两 kernel 退化的
机器可读入口（C07b `EXEC_DOMAIN_CONFLICT`、C07 `EXEC_DOMAIN_HANDOFF_MISSING`）：

- `PHASE`（默认）：与同 `kernel_group` 的其他 phase 共享 barrier，`sync_after` 按 §5.1。
- `ISOLATED_KERNEL`：该 phase（或其中的 SIMT/GM scatter/原子协议 op）必须独立 launch；其所在
  `kernel_group` **不得含 `sync_after=ALL_CORE_BARRIER`**。典型：`[API:Scatter→GM]` 的 SIMT 散写、
  `vscatter→GM` 的替代实现、跨核原子协议。
- 同一执行组代表一次启动，组内阶段在 `PHASE_PLAN` 中连续。跨组依赖按组的出现顺序表达。
- 跨 `kernel_group` 的张量必须列入 `handoff`。独立启动的发布和消费分别在各自阶段声明。在 `KERNEL_PLAN` 声明 writer/reader、字节数与
  launch 顺序；tiling 按 `handoff` 预留 `decomposition_workspace`。
- 存在 `ISOLATED_KERNEL` 时，`KERNEL_PLAN` 列出每个 `kernel_group` 的 args 与 launch 顺序。`block_dim==1` 的退化条件见 §5.1。
- 若工具链已修复 SIMT×barrier 共存（`dsl_lint.py` 规则表版本注记），可保留单 kernel；否则按 R24-2 阶梯优先
  `mem_copy` 散射，再退两 kernel。

C2（tile owner）：

```python
PHASE_PLAN = [
    {"name": "clear",    "role": "producer", "domain": "td.cores_per_row", "partition": "owned_tiles", "publish": [],                      "consume": [],                      "sync_after": "ALL_CORE_BARRIER"},
    {"name": "H",        "role": "producer", "domain": "td.cores_per_row", "partition": "owned_tiles", "publish": ["hist","excl","byte"],  "consume": [],                      "sync_after": "ALL_CORE_BARRIER"},
    {"name": "P",        "role": "producer", "domain": "td.cores_per_row", "partition": "owned_tiles", "publish": ["control"],             "consume": ["hist"],                "sync_after": "ALL_CORE_BARRIER"},
    {"name": "S",        "role": "consumer", "domain": "td.cores_per_row", "partition": "owned_tiles", "publish": ["perm"],                "consume": ["hist","excl","byte","control"],
     "merge": "VBS_VMS_SortOut", "sync_after": "ALL_CORE_BARRIER"},
    {"name": "epilogue", "role": "consumer", "domain": "td.cores_per_row", "partition": "owned_tiles", "publish": [],                      "consume": ["perm"],                "sync_after": "NONE"},
]
BLOCK_DIM = "td.cores_per_row"   # 或 int；字面量时须 == max(domain)
```

### 5.3 每核工作划分

- C1（one-core sort + fused epilogue）：
  - 排序/投影：`if block_idx < used_core_num`（本 scene `used_core_num=1`）；
  - `src_map` 发布到 GM（`publish_bytes>0`）；
  - barrier 后：`epi_row_begin = block_idx * epi_rows_per_core`，
    `epi_row_end = min(epi_row_begin + epi_rows_per_core, act)`；
  - 空核/尾核仍到达 barrier。`epi_core_num==1` 时按 §5.1 核对退化条件。
- C2（radix-more-core）：
  - `core_in_row = block_idx % cores_per_row`，`row_slot = block_idx // cores_per_row`；
  - `tile_id = core_in_row + n*cores_per_row`；每个 tile 恰有一个 H/L/P/S owner；
  - C/H/P/S/epilogue 都按该 stride 分配；尾 tile 按 owner 计算；
  - `block_dim = cores_per_row`；rowSlot 按 `rows_parallel` 扩展。

### 5.4 GM handoff

- publish/consume 必须使用 GM/workspace，不是 producer 核的 UB 副本。
- C1：`src_map`（`P×int32`，32B 对齐）；
- C2：`byte_cache`、`tile_hist`、`tile_excl`、`tile_control`、`perm`；按 `TilingData` offset 寻址。
- 同次启动内的跨核交接，publish 后、consume 前必须有 `ALL_CORE_BARRIER`；发布侧可见性按后端规则（MTE3 写 + barrier；标量 S 写 + dcci + barrier）。跨启动交接通过 `handoff` 声明，并按 `KERNEL_PLAN` 核实际启动顺序、workspace 和可见性。
- `S` 阶段必须明确全局 scatter 协议：
  - `VBS_VMS_SortOut`：局部排序 + 多核归并（粗同步，无 mutex）；
  - `LOOKBACK_ATOMIC`：decoupled lookback + `ContributeBins`/`SetAtomicAdd`（细同步，属⑨或⑭ 的显式承接）。
  - **不得只写一个 barrier 就默认单核 `gm_bins` 游标可并行**。

### 5.5 允许/禁止

- **允许**：`ALL_CORE_BARRIER`/`SyncAll` 阶段标记、phase 边界、每核 partition、GM publish/consume、顺序模拟。
- **禁止**：mutex、事件、原子、lock、`SetAtomic`、`CrossCoreSetFlag`/`WaitFlag` 细节、tag 标注（由⑨及对应语言实现承接）。
- `sync_after` 必须是静态 phase 边界；不得放在数据相关分支里；所有启动 block（含空核/尾核）同次数到达。
- `block_dim = max(|domain|)`，不是 `used_core_num`；`used_core_num` 只表示 producer 域核数。
- 静态 multi-phase prefix/scatter（Plan A）：允许 `role=prefix` 的 1/few 核 phase，phase 间 barrier；local rank/global base/scatter 必须在 ir_after_buffer 中按 per-block/phase 编码。数据相关 lookback/spin 不属于本静态 PhasePlan，另走协议。

---

## 6. 验证与交付

- 运行 `check_ir_after_buffer.py`：语法、物理槽/视图/DB/复用、最终切分、PhasePlan/partition/GM handoff、
  无反例漏检。
- 用 `ir_after_vf` 同一输入的 golden 核完整输出；核物理变换后结果一致。
- 当 `block_dim > 1` 或存在跨 `kernel_group` 的 `handoff` 时，核对 `PHASE_PLAN`。单核跨组交接同样适用。
- 核对 `block_dim = max(|phase.domain|)`、各阶段的 partition 和同次启动各核的屏障顺序。publish/consume 和屏障按 §5.4 核对。
- 零 UB kernel 写 `UB_BUFFERS=[]`。符合 §5.1 的单核退化条件时，PhasePlan 的屏障和发布检查标 N/A。
- 核无反例：整 kernel `if block_idx==0`、缺 barrier、缺 publish、`block_dim>1` 但 `domain` 全为 1。
- 交付 `ir_after_buffer.py`、`check_ir_after_buffer.py`、测试文件、`buffer_plan.md`、`tiling_final`、handoff、trace。
- 与 `ir_after_vf`、⑨及设备实现的边界：本阶段只做 coarse PhasePlan；细粒度同步/tag 不在本级。

---

## 7. 样例与检查器

- `samples/producer_epilogue_ir_after_buffer.py` + `_check.py`：C1 型（单核 sort → barrier → 多核 epilogue）。
- `samples/tile_owner_ir_after_buffer.py` + `_check.py`：C2 型（`core_in_row` tile owner → H/P/S barrier → epilogue）。
- `samples/zero_ub_ir_after_buffer.py` + `_check.py`：零 UB（`UB_BUFFERS=[]`、单核、无 PhasePlan）退化路径。
- `check_ir_after_buffer.py`：对 `samples/` 或任意 IR 路径执行公共结构检查；退出码 0 表示全部通过。
- 样例只做结构/数值演示；实际算子按本阶段完整契约实现和验收。
