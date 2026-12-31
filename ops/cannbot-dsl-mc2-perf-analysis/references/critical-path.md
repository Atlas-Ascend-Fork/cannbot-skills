# 从局部气泡到完成时间

所有时间均为微秒。输入只包含基线。每个区间左闭右开。图中时间相对本次共同起点，保留设备原始记录以备复核。不要用跨 Rank 的主机下发时间代替设备时钟校准。

## 消费端

`observations.json` 包含 identity 和 observations。identity 的 case_id、input、program、capture 为非空标识，iteration 从 0 计数。每条观测重复 identity，附 rank、clock、lane、instance、group、audit、valid、gap_us、waits_us、issue_us。例如一次命中用 `gap_us=[2,10], waits_us=[[1,4],[3,6]], issue_us=8` 表示。合并等待后，气泡内等待 4，其他发射前空闲 2，发射后空闲 2。

- lane 包含核和流水。instance 唯一标识调用内的动态操作，包含循环代次。group 使用基线工作量或角色分类，避免事后按快慢挑样。
- 从通道审计中选取同一 attempt 的可用轨道，核对二进制、调用及时间域。audit 引用可复核的检查结果。缺失和不可信记录设 valid=false。局部采样不足以复原全卡。不同采集的补齐仅支持独立统计。
- 先依据动态标记识别等待。PC 映射、循环读回或硬件等待指令只能提供候选。issue_us 需有发射证据，缺失时保留未拆分气泡。已发射后才出现的空闲要查前序指令、资源冲突和搬运依赖。

- `waits_us=[]` 表示确认没有等待，`gap_us=[t,t]` 表示零气泡，都纳入统计。缺失或为 null 的 `waits_us`、`issue_us` 记录在样本的 missing 中。已知等待与空档的交集仍可报告，但缺少发射时刻时不拆分发射前后时间。每个指标分别报告 valid_count、missing_count 和有效值中位数，没有有效值则为 null。

## 完成图

节点起点、持续时间、等待边界、收益及成本以十进制微秒计算。用同一时间原点，保留采集精度。真实重叠或未解释的间隔仍需复核。

`activities.json` 的可运行示例见[测试中的 fixture](../tests/test_critical_path.py)。顶层使用同样的 identity，另加共同 clock。ranks 表示参与卡数，span_us 是完整完成时间。complete、coverage_evidence 说明所有可能改变结果的分支均已覆盖。多卡还需 alignment_evidence。如果输入是局部图，只能设 complete=false。

- activities 每项包含唯一 id、rank、串行 lane、kind、start_us、duration_us、source、valid 和 after。kind 取 compute、transfer、control 或有独立测量的 latency。相邻串行任务自动连边。并行引擎不能合为一条串行 lane。等待是依赖造成的阻塞，不能重复计为工作。禁止用虚构工作填满无法解释的空档。
- after 每项含前驱 id、kind 与 source。同卡直接依赖用 data。跨核发布和归还用 publish 或 reuse，在前驱 signals 中登记相同 token。token 用全局命名的 resource、event 和非负整数 generation 区分槽位、方向及轮次。wait_us 可附消费者等待起止。若生产者早已完成，检查其他必要前驱。异步操作以真实完成或可见时刻建边。
- candidates 每项用 id、mechanism、falsifier、bound_evidence 指向单变量方案及证据。savings_us 用活动 id 映射到节省的上下界。cost_us 仅填额外暴露在完成路径的净成本区间，涵盖新同步、额外搬运和计算，不重复扣除已经建模的工作。成本未知时省略。模型只适用依赖拓扑不变、持续时间边界有依据的情形。
- 在各活动同时取保守值和乐观值时重算完成时间。critical_path 是一条基线路径，limiting_path 是乐观方案的制约路径。slack_us 表示每项工作推迟多少才会延后完成。零余量可以同时出现在多个核组或多个 Rank。同长分支可接替，不能仅将单条路径上的节省相加。net_us 允许为负。输出仅对这一调用成立，迁移到 Benchmark 需独立校准、检查输入和频率、计入扰动与跨次变异。

## 基线反证

针对“所有行首查即就绪”和“指定发送核总是最晚结束”两种可被单个反例推翻的假设，输入同一调用的三份记录。只在一对一发布消费、固定代次、相同分核策略下使用。广播需要先区分消费者及实际的发布实例。其他拓扑不要套用。

- identity 同上。complete、coverage_evidence 和每行的 identity、valid 分别来自覆盖检查、原始采集和有效性核验。任何一项未通过时不得外推。suspected_lane 为事先指定的发送核标识。
- producers 从实测路由和生产者任务分配还原，附 rank、lane、destination、resource、generation。consumers 通过独立的消费打点获取 rank、group、resource、generation、polls。标识使用非空字符串，polls 是正整数。resource 含目的端、槽位等完整身份。generation 区分槽位复用。两侧逐一匹配，缺边、重边及目的端错误不得静默丢弃。
- lanes 为每个发送核的 rank、lane、clock、finish，只在本卡一致时钟内比较同一里程碑，保留并列最晚者。需明确记录的是发射结束、设备完成还是对端可见。
- first_check 统计首次检查成功的个数，all_first_check 按消费端分组，组内每个成员各自在首次检查成功才计数。检查时刻可能不同，不能由此推断组首时刻全部就绪。counterexamples 只否定全称命题，不能证明其他方案会更快。
