# 事件契约 v1

一个输入对应同一采集、调用与时钟类型。Rank 各自有时间原点。时间为微秒，输出 identity 校验完整内容。[最小事件文件](../assets/events.json) 使用合成数据。a 和 b 分别演示从确认时间推断的区间和由配对标记得到的区间。

- 每个 task 表示一个核组上一个业务调度单元的一次执行。id 在整次采集中唯一。lane 取 AIC、AIV0、AIV1、AIV-UB、AIV-URMA。相同 name、unit、证据类型按时间切片聚合，局部编号不证明跨核依赖。source 指回相应版本的源码位置或原始记录。expected 为目标采集核组数，note 说明覆盖和限制。
- measured 需有成对事件，reason 写明测到的是调度、占用还是传输。inferred 需有可证实的起点和结束上界。unknown 仅显示已知事件，end 留空。通信和 AIV 分开记录。仅有发起不能假定传输时长，未采到活动不能判定空闲。
- edges 的 kind 为 data、sync、resource、buffer。reason 必填，可附 source、wait_event 和 hypothesis。只有具备实际等待事件才记录 wait。可用 io 为 produce 或 consume 加同一个 link 生成数据依赖，link 需包含完整数据身份及代次。跨 Rank 证据在 source 中说明。
- audit 仅接受 bad 为空、含 binary 和 rows 的阶段审计。核验时间单位和覆盖后使用。Tile 是局部顺序标签。角色阶段区间包含可能的等待，不能推出独立通信生命周期。

## 分核视图

计算事件可提供 role_group 字符串。每个 Rank、资源、物理核组在一次调用内只能对应一个稳定的标签。多个阶段职责不同时用组合标签，并通过 source 和 reason 说明依据。不同资源可以有不同边界。显式标签优先。通信保持独立轨道。

内置插桩数据中，EP8 按各 AIV 是否记录 Token 输出融合划分（mega_moe_kernel.py 的 physical 分支）。V4 按 schedule/forward.py 的 AIV1 worker 0 跨卡同步职责及 schedule/waves.py 的 finish_writer 记录划分。未见事件不能证明没有工作。分核视图的计算色深按行内记录核数归一化，通信保持全核口径。复制上下文中的 role_groups 描述与所选事件相交的展示行，具体证据以 tasks 和原始报告为准。框选始终覆盖当前视图所有资源。

### 专家调度范围

EP8 原始采集目录中，同次调用的 dense/rankN.json 经核验后可用于恢复范围。保留原始起点 position 为 [本地专家号, 专家内行偏移]。按 Rank、核组、资源、阶段分别用相邻起点和末尾计数恢复连续区间。expert_rows 每项为 [专家号, 起始行, 结束行)，行号从 0 开始，右端不含。调度覆盖多个完整专家时显示“专家0–2”，两端均含。范围为推断（range_evidence），时间证据单独标记。不能由此推导单核实际处理行数。缺少可信计数、调度不完整或 V4 只有起点时只标起点。旧版 JSON 可直接渲染起点，要恢复结束位置请从同次原始采集目录重新生成报告。
