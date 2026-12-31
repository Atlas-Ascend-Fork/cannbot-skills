# 单次调用的专项诊断

在 Skill 目录执行。仅使用可信的本地输入。诊断工具不启动设备、不更改优化状态。

```sh
python3 scripts/diagnosis.py CALL_DIR
python3 scripts/diagnosis.py STAGE_DIR --stages '路由专家 GMM2' 'Combine'
python3 scripts/diagnosis.py CALL_DIR --evidence evidence.json --program BUILD_ID
python3 -B -S -m unittest discover -s tests -p test_diagnosis.py
```

第一条返回报告 fingerprint、依赖数和通信端点。第二条仅对 v1 已测量的本卡调度阶段按名称先求并集再求交集。缺阶段的 Rank 不给数值。第三条加载与本次调用绑定的分析依据。完整可执行的输入生成和输出断言见[三卡合成演练](../tests/test_diagnosis.py)，包括扇出及汇合。真实诊断前逐项检查原始来源，文件摘要不证明信息真实。

## 补充证据

- fingerprint 必须匹配第一条命令。identity 含 capture、call、case_id、input、program 和非负整数 iteration，call 使用字符串。ranks 为预期卡数。工作流用当前父版的实际程序身份传 --program，不能拿旧版报告的 program 自证一致。
- labels 以实例 id 为键，值包含 kind、串行资源 lane、可追溯的 source。kind 可选 compute、transfer、control、latency、wait。只标注有实证的活动。transfer 必须覆盖可核验的传输起止。不能把设备标记、轮询、提交、观察、阶段外框直接标为传输。
- 原生 hardware 实例使用 us，或使用有 origins 的 rank-local ticks，并提供 cycles_per_us 和 frequency_evidence。也可由 label.correlation 选择一个同次采集、唯一归属、以 us 记录的硬件事件，仅用于 compute、control 或 wait。单个指令不代表整个阶段。不同轨迹和不同时间域禁止混用。父子区间不重复计数。
- gaps 可选。每项用同一消费者资源的 previous、next 实例确定空隙，waits 列出该资源上的已核定等待实例。group 是负载分组，audit 是核验依据。仅在发射已实测时提供 issue_us。wait_sources 仅列出已有非候选前驱，不能由时间交集认定根因。
- polls 可选。按通信边 id 提供 count、group 和 audit，另给 suspected_lane。必须有独立的接收端轮询观测，不能从提交时间推测次数。缺少参与者、发布代次或覆盖证明时停止全称推断。
- 完成图要按通信边 id 在 publication_evidence 中引用数据已可见的完成证据。仅有提交、依赖匹配或单条指令无法证明可见。另需 complete、coverage_evidence、span_us、common_clock，以及每卡以字符串 Rank 为键的 offsets_us。对齐时间为本地时间加偏移。多卡必须提供 alignment_evidence，证明整个窗口内标定有效。存在漂移或边界误差无法定序时省略对齐，保留单卡观察。excluded 只允许为重复外框等不计入工作量的实例逐项说明原因。存在未解依赖时不作全局推演。
- candidates 及成本约定见[关键路径模型](critical-path.md)。省略时只算当前路径。模型只允许拓扑不变的耗时假设。依赖结构改变应重新采集。

## 结果

分别读取 schedule_only、overlap、waits、publications 和 model。missing 给出缺口。身份矛盾、非法绑定或不可能的因果边会被拒绝，修正证据后再分析。仅缺少全局覆盖或对时时保留本地结果。诊断报告应写明事实、假设、范围、潜在成本、反例和下一观测。完整调用的性能收益必须由未插桩实测验证。

通信 Benchmark 由外部提供。比较前检查硬件、拓扑、协议、方向、数据量、并发和统计窗口。只用可比结果提出验证假设，不能代替真实算子计时。
