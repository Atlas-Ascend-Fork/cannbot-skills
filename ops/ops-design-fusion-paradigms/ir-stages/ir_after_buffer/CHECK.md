# ir_after_buffer 阶段校验清单

> 本文档定义 ir_after_buffer 阶段产物校验所需的全部规则，含两类：**算子特定逻辑校验项**（写在算子验证文件）
> 与**通用校验点**（与算子具体语义无关）。通用校验点 C01–C07、C07b 由 `check_ir_after_buffer.py` 统一执行：对 `samples/` 下
> 每个 `xxx_ir_after_buffer.py` 逐点校验，输出 PASS / FAIL 与失败详情，退出码 0 表示全部通过，1 表示存在失败；
> C08（最终切分/容量）与 C09（空核/尾核）由算子验证文件实际运行核验。
>
> 运行方式：`python3 check_ir_after_buffer.py`（校验全部样例），`python3 check_ir_after_buffer.py <算子名>`（只校验指定算子），
> 或 `python3 check_ir_after_buffer.py <ir_after_buffer.py 产物路径>`（校验任意产物文件）。
>
> 算子验证文件定位：优先 `<IR 文件名去 .py>_check.py`；若 IR 使用短名，回退为同目录 `check_<stem>.py`，再回退为唯一匹配 `*_<stem>_check.py`（多匹配视为缺项）。

## 职责边界

- buffer 是对 vf 的**增量式物理实现 + coarse PhasePlan**，dag / preprocess / tiling / p0 / vf 的校验默认已成功，本阶段**不重复**。
- `check_ir_after_buffer.py` 只做 **buffer/PhasePlan 相关**的算子无关校验：物理槽声明、PhasePlan 结构、
  每核 partition、GM handoff、禁止细粒度同步。
- 算子的 buffer 特定校验（物理槽/视图/DB/复用、最终切分、输出与 `ir_after_vf` golden 一致、PhasePlan 的
  实际 phase/partition 与决策侧一致）由**算子验证文件**承担，`check_ir_after_buffer.py` 通过 C02「可运行性」
  运行验证文件予以覆盖。
- 新增算子时只需按约定写好 IR + 验证文件，**无需修改 `check_ir_after_buffer.py`**。

## 样例文件结构约定

IR 与验证拆分，每个算子成对产生两个文件：

1. **IR 文件** `xxx_ir_after_buffer.py`：纯 IR，用注释分界组织，**不含** `make_inputs` / `check` / `__main__`：
   `# ---- 常量 ----` / `# ---- DAG ----` / `# ---- 预处理 ----` / `# ---- 切分 ----` /
   `# ---- UB buffer 申请 ----` / `# ---- VF 链 ----` / `# ---- PhasePlan ----` / `# ---- 计算流 ----`
   - 保持 `@host` / `@kernel` 标注（`xxx_dag` 除外）
   - `UB_BUFFERS`：物理槽组声明（`name/role/stages/residency/resident_scope/db/shape/dtype/slots/capacity_bytes/alignment`）；零 UB 写 `UB_BUFFERS=[]`
   - `DEGENERATE = True`：退化 kernel 可声明；无 UB/无 PhasePlan 时与 `UB_BUFFERS=[]`/`BLOCK_DIM=1` 一致
   - `PHASE_PLAN`：coarse phase 列表；每个 phase 至少含 `name/role/domain/partition/publish/consume/sync_after`
   - `BLOCK_DIM = max(domain)`
   - 每核 partition：C1 型含 `epi_row_begin`/`epi_rows_per_core`；C2 型含 `core_in_row`/`cores_per_row`/tile stride
   - `sync_after` 仅 `NONE` / `ALL_CORE_BARRIER`；允许 `SyncAll`/`ALL_CORE_BARRIER` 标记
   - **禁止** `Mutex`/`mutex_lock`/`mutex_unlock`/`AllocMutexID`/`SetAtomic`/`CrossCoreSetFlag`/`CrossCoreWaitFlag`/tag（由⑨及对应语言实现承接）
2. **算子验证文件** `xxx_ir_after_buffer_check.py`：`from xxx_ir_after_buffer import *` 引入 IR，
   `make_inputs(...)` + `check()`，`check()` 内打印 `BLOCK_DIM = <值>`、`P_phys = <值>`；
   必须验证输出与 `ir_after_vf` golden 一致，并核 PhasePlan/每核 partition/GM handoff 的不变量。

## 算子特定逻辑校验项（写在算子验证文件）

随算子验证文件一起编写，**运行算子验证文件即校验**（`python3 xxx_ir_after_buffer_check.py`）。必须覆盖：

- 物理槽/视图/DB/复用与 `buffer_plan` 一致；最终切分输出与 `ir_after_vf` golden 一致；
- `PHASE_PLAN` 的 phase/domain/partition/sync_after 与决策侧一致；
- `BLOCK_DIM == max(domain)`；`block_dim>1` 时每 phase 有可复算 partition；
- publish/consume 逐项配对，组内按依赖检查屏障，跨组按 `handoff` 和启动顺序核对；
- 不引入 mutex/事件/原子/lock/tag；
- 空核/尾核仍到达 barrier。

## 反例驱动校验（gate_lib）

> **适用范围**：`gate_lib` 纪律约束**算子验证文件**中的断言；公共校验器是**结构检查器**（普通断言，不做 gate_lib 注册），通过 C02 运行算子验证文件间接覆盖算子特定校验。

算子验证文件中的断言一律经 `gate_lib`（`common/gate_lib.py`，接口见 `common/gate_lib_spec.md`）注册闸门：

- **`must_catch`**：每条断言至少一个必须被它抓到的反例（注册即真跑），防漏报；
- **`must_not_catch`**：范式明许写法防误报；
- **`inputs=`**：逐条声明本闸门读哪些部件；
- **`require_coverage(决策清单, authority=...)`**：对账本阶段固定决策；
- **结构/存活闸门须真读 artifact**，禁 confirm 手供表。

## 退化用例

- `BLOCK_DIM == 1` 或 `DEGENERATE = True`，且仅一次启动、生产和消费同核、无 GM 交接时，PhasePlan 的 barrier/publish 检查标 N/A。仍须核物理槽/视图/最终切分/输出。存在跨启动交接时按 C07/C07b 核对。
- 声明 `DEGENERATE=True` 时，仅在无阶段计划时可省略 `BLOCK_DIM`。存在非空 `PHASE_PLAN` 时，C04 和 C06 均须先核对启动核数与各阶段执行域。缺少核数或退化声明与多核计划冲突时判 FAIL。

## 校验点（C01–C07、C07b 公共 checker；C08–C09 算子验证文件）

### C01 语法解析（静态）

- 检查内容：IR 文件（存在时含算子验证文件）能被 `ast` 正常解析
- 判据：无 `SyntaxError`

### C02 算子特定校验可运行性（动态）

- 检查内容：算子验证文件可直接运行，内部断言通过
- 判据：退出码 0
- 失败定位：验证文件缺失、运行时异常、内部断言失败

### C03 物理槽声明（静态）

- 检查内容：`UB_BUFFERS` 存在且为列表；`UB_BUFFERS=[]` 表示零 UB；非空时每项含 `name/role/stages/residency/resident_scope/db/shape/dtype/slots/capacity_bytes/alignment`，`name` 唯一、`slots` 唯一且长度等于 `db`、`capacity_bytes` 非空
- 判据：声明与实际槽一一对应（算子验证文件核实际分配）

### C04 PhasePlan 结构（静态）

- 检查内容：`block_dim > 1` 或存在跨 `kernel_group` 的 `handoff` 时必须核对 `PHASE_PLAN`，包括单核跨组交接。退化条件见 [RULE.md](RULE.md) §5.1。
  `PHASE_PLAN` 为非空列表；每个 phase 含 `name/role/domain/partition/publish/consume/sync_after`；
  `sync_after ∈ {NONE, ALL_CORE_BARRIER}`；`domain` 允许 int 或 TilingData/runtime 表达式字符串；
  `BLOCK_DIM` 字面量须为非负整数。全部为字面量时 `BLOCK_DIM == max(domain)`，含符号 domain 时 `BLOCK_DIM` 为非空表达式；
  屏障和 GM 交接按 C07 核对。
- 判据：结构完整、字面量时 `block_dim=max`、无“block_dim>1 但全 domain=1”的矛盾

### C05 禁止细粒度同步（静态）

- 检查内容：IR 不含 `Mutex`/`mutex_lock`/`mutex_unlock`/`AllocMutexID`/`ReleaseMutexID`/`SetAtomic`/
  `CrossCoreSetFlag`/`CrossCoreWaitFlag`/`tag` 等细粒度同步/tag 标记
- 判据：0 命中（`SyncAll`/`ALL_CORE_BARRIER`/`barrier` 允许）

### C06 每核工作划分（静态）

- 从实际入口检查核号是否参与工作索引、切片或分区迭代，沿本地被调用函数核对实参。仅核 0 的计算不能证明多核分区。
- 本项验证结构依据。算子检查须在实际运行中逐核核对工作项归属、覆盖和互斥，含空核及尾核；复制全量工作或遗漏工作项的反例须失败。

### C07 GM handoff（静态）

- 检查内容：逐项核对 `publish` / `consume`。同一 `kernel_group` 内，除 `BLOCK_DIM == 1`（字面量）外，发布和消费之间须有 `sync_after == "ALL_CORE_BARRIER"`。跨 `kernel_group` 的 `handoff` 值须对应实际声明的依赖。
- 判据：每个发布项有匹配消费，声明列表内无重复项，组内按上述条件检查屏障，跨组交接声明与依赖对应。实际 GM 读写由算子验证核对，目标可见性由后端验收。

### C07b exec_domain / kernel_group（静态）

- `PHASE_PLAN` 每个 phase 的 `exec_domain` 只允许 `PHASE`（默认）或 `ISOLATED_KERNEL`；
- `exec_domain` 缺省为 `PHASE`，`kernel_group` 缺省为 `K0`。同一 `kernel_group` 的阶段须连续。`exec_domain == "ISOLATED_KERNEL"` 的阶段单独成组，且 `sync_after != "ALL_CORE_BARRIER"`；
  违规时拆 `kernel_group`（ISOLATED_KERNEL 单独 launch）或改 `mem_copy` 散射（R24-2 阶梯）；
- `ISOLATED_KERNEL` 的 `consume/publish` 张量必须列入 `handoff` 并进 `KERNEL_PLAN`/workspace
  （C07 `EXEC_DOMAIN_HANDOFF_MISSING`）。实际启动顺序及 workspace 绑定由下游核对。
- 执行：`check_ir_after_buffer.py` 的 C07b（静态）。

### C08 最终切分与容量（静态/动态）

- 检查内容：`tiling_final.py`/`buffer_plan.md` 存在；`P_phys`/`totalPhysicalUbBytes` 与实际槽一致；
  `block_dim`/`cores_per_row`/`epi_core_num` 与 PhasePlan 一致
- 判据：由算子验证文件实际运行核验

### C09 空核/尾核（动态）

- 检查内容：`block_idx >= active_domain` 的空核不访问 GM，但仍到达 barrier；
  尾核 partition 可复算
- 判据：算子验证文件覆盖空核/尾核并打印 `BLOCK_DIM`
