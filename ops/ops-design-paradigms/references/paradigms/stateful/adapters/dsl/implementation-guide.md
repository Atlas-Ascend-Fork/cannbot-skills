# Stateful 范式 CANNBotDSL 实现指引

> **层级**：CANNBotDSL 语言适配层叶子文档。语言中立的 in-place 约束见 [../../generic/inplace-constraints.md](../../generic/inplace-constraints.md)；谓词真值见 [capability-mapping.md](capability-mapping.md)。
>
> **版本锚**：CANNBotDSL **0.8.0**（Ascend 950PR/950DT，arch35）。API 实体按 0.8 口径；其他版本须重新核对。
>
> 本指引只把 Stateful 的 in-place 约束落到 DSL 的公开入口 / Host launcher / Kernel 三层。计算逻辑、切分与 Buffer 主计划仍由主范式承载，本文不重新定义。

## 0 速查

1. **同存储**：in-place 输出就是输入张量本身（或同 storage 零拷贝视图），不分配、不复制
2. **单参优先**：同一操作数的读与写走同一个 kernel `Tensor` 形参；外部 ABI 必须双参时，按区域化"全读 → 计算 → 写回"保底
3. **搬运不重叠**：`mem_copy` 单次调用的 src/dst 不得重叠；片上原位更新只走寄存器/累加器域
4. **同核同区域**：每个 in-place 区域的读与写由同一核完成；跨核归属不一致时用 `global_sync_all(flag_ids=...)` 或重映射

## 1 Host/wrapper：in-place 绑定与校验

### 1.1 判定与校验

1. **判定依据是存储关系**：在公开入口按 spec 的输入/输出地址关系判定 in-place，不按算子名或 category 猜测
2. **同一性证据**：输出与输入必须满足 `data_ptr()`、storage offset、dtype、shape/layout 与设备一致；不能只比较数值或张量名
3. **操作数独立性**：不同 in-place 操作数之间不得重叠；若共享同一 storage，必须是互不重叠的视图，并逐操作数建立读写归属；无法证明不重叠时拒绝并上报输入缺口
4. **连续性**：主范式或 SIMT 路径要求连续时，in-place 张量必须原生满足；不得用 `.contiguous()` 生成副本来"修正"连续性（会切断 in-place 关系）。不能支持时明确报错，不静默复制

### 1.2 输出绑定

1. **不分配输出**：in-place 输出不新建张量、不做写回拷贝；wrapper 返回输入张量本身或同 storage 的零拷贝视图
2. **单参优先**：kernel 对该操作数只接收一个 `Tensor` 形参，读与写都落到该形参
3. **双参保底**：外部 ABI 固定为独立输入/输出形参时，把同一 storage 绑定给两个形参，并在设计中登记别名对；此时必须按 §2 的双参数规则组织 kernel
4. **workspace 隔离**：主范式需要的 workspace 用普通 GM `Tensor` 分配，且与所有 in-place 操作数不重叠；不得把 in-place 张量当 workspace 复用

### 1.3 视图与 pack

1. Host 用 `view` 或 `permute` 创建共享存储的视图，使用 `reshape` 时核对存储关系。DSL 设备侧可用 `cb.from_tensor(t, layout=...)` 绑定同一存储，视图不执行数据重排、数值转换或填充。
2. pack 仅在零拷贝且首地址满足对齐条件时启用；in-place 张量不能为对齐做拷贝，不满足时降档至 W=1（W 为字节打包倍数）或关闭 pack
3. 形状/步长非连续但主范式可表达时，保留真实 stride/offset；不能表达时拒绝，不隐式物化

### 1.4 空输入与设备计算边界

1. 空输入在 Host 早退并原样返回 in-place 张量，不分配、不 launch
2. Host 仅限元数据读取、输出/workspace 分配、零拷贝视图、切分参数计算与 launch；禁止在入口或可达辅助函数中用 `torch` 小算子补全设备计算

## 2 Kernel 数据流与别名可见性

DSL 编译器按 Tensor 访问推导同步。**不同形参共享同一 GM 存储时，别名不自动进入依赖分析**——这是 Stateful 在 DSL 上最需要主动设计的点。

| 程序形态 | 别名可见性 | 必须满足的结构 |
|------|------|------|
| 单参数：读/写同一 `Tensor` | 可见（RAW/WAR 落在同一 Tensor） | 每个区域"CopyIn → Compute → CopyOut"；写后不在同一 kernel 内回读旧值 |
| 双参数：输入/输出形参共享 storage | 不可见 | 区域化"该区域全部输入 CopyIn → Compute → CopyOut"；区域互不重叠；同核读写；不跨区域回读旧值 |
| 双参数 + 跨阶段回读 | 不可见 | 收敛为单参数并显式排序，或使用可验证的显式同步；否则报告缺口 |
| 纯搬运/assign 写同值 | 依赖可能不足 | Host 早退；其他纯搬运用显式结构保证顺序，不依赖编译器推断 |

**执行纪律**：

1. **单参数优先**：同一 in-place 操作数只作为一个 kernel 形参传入，编译器可看到该 Tensor 的读写依赖。参考实现形态见 ScatterUpdate DSL wrapper：inplace `var` 只传一次、kernel 原址写、wrapper 返回同一张量
2. **区域化保底**：双参数时，先定义与主范式输出映射一致的区域（tile/核内块），再保证每个区域内"所有输入读完 → 计算 → 写回"；区域之间不得重叠，也不得在写后从另一形参回读旧值
3. **不得在 kernel 内探测别名**：不通过 GM 地址比较或地址算术判断 in-place；地址可能来自运行期视图，编译器也无法用它建立依赖
4. **后置再读**：若算法确实需要在写回后再次读取原值，必须在写前保留片上副本，或把两次访问收敛到同一形参并显式排序；无法满足时按输入缺口上报，不臆造跨阶段别名语义
5. **多操作数**：一个算子有多个 in-place 操作数时，逐个建立读写区域归属；不同操作数之间也不得因地址重叠产生隐式依赖

## 3 Buffer/RingBuffer 规划

1. **Buffer**：阶段内可反复读写的临时量用 `Buffer(MemLoc.UB, dtype, make_layout(...))`；0.8 的 Buffer shape 必须是编译期静态，动态尺寸通过 capacity/有效区视图表达
2. **RingBuffer**：只有真实的生产/消费跨阶段交接才用 `RingBuffer`，以 `next_write()` / `next_read()` 独立推进读写游标；深度按在飞任务数、资源预算与复用时序核定，不固定取 1/2/3
3. **搬运非重叠**：`mem_copy` 的单次 src/dst 必须物理独立；复用同一 Buffer 时，必须保证上一次消费已完成，依赖由编译器从 Buffer 访问推导。不得依赖 src/dst 重叠的 `mem_copy` 语义（未文档化，待验证）
4. **片上原位更新**：寄存器/累加器域可以 `load → compute → store` 回同一地址（arch35 FA 的 O 原地累加实践）；但 `mem_copy` 不承担这种重叠搬运。通用层"AscendC 单次二元操作需 3 块独立 buffer"不是 DSL 的硬件禁令，Buffer 数量仍按主范式计划
5. **Stateful 不新增 Buffer**：in-place 是 GM 层关系，不新增 Stateful 专属 Buffer、RingBuffer 或容量字段；若为满足先读后写而降低流水并行，属于主范式的深度选择，不写成 Stateful 字段
6. **CopyIn 源保护**：CopyIn 写入的 Buffer 在 Compute 消费完成前不得被下一 tile 的 CopyIn 覆盖；跨 tile 流水用 RingBuffer 槽位或编译器可见的 Buffer 复用表达

## 4 多核切分与区域归属

1. **Tiling 不变**：Host 复用主范式的片上切分与多核切分参数；不新增 Stateful 结构键或 kernel 特化维度（DSL 无 TilingData/TilingKey）
2. **区域归属不变量**：对每个 in-place 操作数，核 `c` 读取的区域必须等于核 `c` 写回的区域。逐元素/broadcast 类主范式通常天然满足；归约、广播输出映射等主范式必须显式核对
3. **归属不一致时**：优先调整切分使读写同核；无法调整时，在读阶段与写阶段之间使用 `global_sync_all(flag_ids=...)`（0.8 默认占 flag id 0/1/2），或报告缺口。不得假设编译器会跨核推导 GM 别名
4. **多 tile**：每个 tile 的区域独立；同一 tile 内先读后写；不同 tile 之间不得重叠，也不得跨 tile 回读旧值
5. **尾块与空核**：尾块只写有效区域，不越界覆盖相邻 tile 或其他核的区域；空核/超发核要有守卫，不产生额外的写回
6. **平台参数运行时获取**：核数、核索引、UB 容量分别从 `get_block_num()` / `get_block_idx()` / `get_mem_size("ub")` 获取，禁止写死

## 5 CopyOut 顺序与同步

1. **核心不变量**：对每个 in-place 区域，该区域的全部 CopyIn 必须完成后才能 CopyOut；对该区域旧值的全部读取必须发生在首次写回之前
2. **单参数**：依赖落在同一 Tensor 上，按 §2 的区域化程序结构即可让编译器推导 RAW/WAR；不额外插入全流水屏障
3. **双参数**：依赖不可见，必须靠区域化结构保证；不得以"两个形参名字不同"推断无别名，也不得以"调用顺序看起来正确"替代结构约束
4. **跨核**：只有跨核写回顺序需要显式建立时才用 `global_sync_all(flag_ids=...)`；同核内优先让编译器按 Buffer/Tensor 访问推导
5. **`next_write()` / `next_read()` 不是同步**：它们只推进槽位游标，不等待、不搬运；不得当 barrier 使用
6. **禁止照搬 AscendC 同步原语**：DSL 不使用 `SetFlag` / `WaitFlag` / `Mutex` 等 AscendC 写法；若当前 DSL 版本无法表达所需的 GM 别名顺序，报告缺口并在产出中声明验证义务
7. **纯搬运路径**：若 in-place 更新没有实际计算，Host 早退；确需搬运时用区域化结构或显式同步，确保 CopyOut 不会被提前调度

## 6 验证义务

### 6.1 同存储与零拷贝

1. 断言返回对象与输入是同一存储：`data_ptr()`、storage offset、shape、dtype 与输入一致；无新输出分配
2. 覆盖非连续/带 offset 的视图输入：能支持时 bit-exact；不支持时必须在入口拒绝，不得静默 `.contiguous()`
3. 覆盖空输入：原样返回、不 launch、不分配

### 6.2 数值与顺序

1. 以 out-of-place 参考实现为 Golden（输入先 clone），对 in-place 结果做 bitwise 比对
2. 用例矩阵至少覆盖：单 tile / 多 tile、单核 / 多核、尾块、多 in-place 操作数、不同 dtype、pack 开/关
3. **别名不可见穿刺**：在双参数保底路径上构造"写 tile 0 会污染 tile 1 尚未读取的数据"的图案；若结果错误，说明顺序未建立，必须回到单参数或区域化结构
4. 重复运行同用例，检查结果 bitwise 稳定；多核写回不得出现跨核竞争

### 6.3 假设与缺口

1. 引用 `mem_copy` 重叠、UB Buffer 别名、GM 别名显式屏障等待验证项时，产出中必须声明假设并给出验证义务
2. 场景 B（跨 launch 持久化）不纳入本验证计划；遇到时按 [../../patterns.md](../../patterns.md) 的缺口声明上报
3. 验证记录注明 DSL 版本、目标平台、实际核数、tile 尺寸与触发路径；未触发的能力不得按已验证声明

每个 DSL 实现决策按如下格式回答：

```
适用前提（含待验证假设标注）→ 最小代码位置/伪代码 → 生命周期或同步不变量 → 对应 Unit 测试
```
