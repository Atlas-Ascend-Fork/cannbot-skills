# 三级流水取证

## 先写观测方案

先回答性能问题，再选最少观测点。能用已有证据回答时不用重新插桩。写下假设、反例、原始文件哈希、调用身份、参考输出、观测边界、动态键、容量、写入者、预期计数和扰动测量办法。保留协议推断与实际执行的区别。

例如 4 个 Rank 分片归约，M=513、N=320、K=2048，Tile 为 256×256×128，每个 epoch 覆盖 256 行。假设先计算本地分片就可以隐藏远端传输。Agent 可先选以下边界，不改同步协议。

| 问题 | 观测点与反例 |
|---|---|
| 每个块做什么 | 记录领取和写回、Rank、Block、物理核、epoch、M/N 坐标。每卡 6 个输出块，末块有效面积 1×64。无输出的核也可能执行同步 |
| K 如何展开 | 记录累加器初始化、来源轮次、两层循环和 matmul 标量边界。每个块 16 个 K。若按本地优先轮转，Rank 3 首段的全局 K 编号是 12–15，执行序号是 0–3 |
| 消费为何变慢 | 成对记录发送提交和接收观察，键含调用、代次、来源、目的地和负载。按 3 个 epoch 计算，定向非自身消息应有 36 对。不要把 doorbell 当成到达 |
| 等待是否隐藏 | 区分标量下发、引擎等待和实际执行。发射等待的时钟结束可能比同 Rank 接收观察更早。要判断引擎空洞，继续采集 Pipe，不能拿标量差值估计阻塞 |

动态任务还要加唯一领取票号。按任务实际嵌套设计槽位，把一轮写入上界和同槽唯一写入者证明放进脚本。按调用清空缓冲，复用通信窗口前遵循算子自身同步协议。设置哨兵，检查缺失、越界、错误来源、同槽冲突和跨调用混入。生成脚本时一并修改 Host 签名、编译规格、缓冲持有和解码器。图捕获期间避免 Host 同步与读回。遇到运行时自身的调试同步冲突，先用原版复现，分开报告适配后的结果。

## 按问题选择采集入口

| 问题 | 入口和交付 |
|---|---|
| 算子快了多少 | `ops-profiling` 的常规基准，按[采集与验收规范](measurement.md)报告稳态耗时和探针扰动 |
| 单卡需要 Pipe 或指令轨 | `ops-profiling` 的 `msopprof-visualization`，先确认本机支持的指标 |
| 单机多卡需要核内活动、下发偏差或回放故障分析 | `ops-profiling` 的 `distributed-profiling`，查其 SKILL.md 和 references/trust.md。交付各轮审计结果与原始目录 |
| 哪个 DSL 分片触发了这些活动 | 回到本 Skill，按下文核对调用和动态实例 |

给采集方列明待证假设、目标调用与内核、构建产物、输入、通信组、设备分配顺序、核型、所需轨道和精度判据。已有数据先复核。新采先查原生能力，按需分别采集 PipeTimeline 和 InstrTimeline。原版缺少能力时再由采集方选择适配方案。单机共享屏障不适用于跨机。

当前子技能的新采流程使用 kernel replay。不能恢复外部通信状态时，保留原生对照与失败现场，停止关联。不要逐卡独立回放通信算子，也不要自行切换回放模式。历史 application replay 按其原协议复核，不能标成当前子技能已审计。核对版本、架构、模式和本轮通信组。v3 探针按运行时 Rank 数分配进度，不按卡数选择构建，旧适配包按上游要求重建。

## 先判断证据可用范围

1. **执行正确性。** 逐 Rank 核对分配、程序、输入、精度、目标唯一命中和回放恢复。任一卡错核、精度失败、缺失或报告丢数，拒绝用该轮作完整证据。不要只看退出码。
2. **采样覆盖。** 对照预先约定的核型、轨道和事件，指令还要确认助记符、PC 和基址。保留原审计索引、原始分块和日志。`raw_checked=false` 或字段缺失时，原始分块完整性未知。即使为 true，也要分别核实结束标记与驱动丢数上报。不能从事件数外推全核覆盖。
3. **时序可信度。** `quantitative_use=unverified` 或缺少独立对照时，只作结构分析。原版缺少 Host 回调，`submit_skew_us=null` 表示未知。回放同步不校准跨卡时钟，不能用回放耗时计算加速比。将上述结论连同审计依据随报告交付，导入工具不会继承这些结论。

## 从审计结果建立导入清单

保留各轮原始 `index.json`。它记录采集方的审计结果，不能直接传给 `samples`。由 Agent 在独立目录新建 `flow-manifest.json`，不要改写原始证据。

| 导入字段 | 依据与检查 |
|---|---|
| kernel、blocks、ranks | 对照 profile.op_name、profile.block_dim、profile.cards 和每卡 op_basic_info.txt。审计索引的 ranks 是数组，导入清单的 ranks 是正整数 |
| runs[].kind、directory | PipeTimeline 对应 Pipe，InstrTimeline 对应 Instr。按 ranks 中各 trace 相对路径定位直接包含 deviceN 的目录，标准布局通常是该轮的 pipe/OPPROF_*。填写相对于清单的实际目录，不能填写通配符 |
| devices、traces | 按逻辑 rank 从 0 连续排列，核对设备分配记录。例如 Rank 0、1 分别用设备 5、2，就保留 [5, 2]。逐个读取对应 trace.json 原始字节计算 SHA256，不能按设备号排序或把路径当摘要 |
| binary、image | 从构建收据核实每轮主机产物 binary。另对每卡唯一的 aicore_binary.o 计算 SHA256，全部一致才可共用 image。禁止用主机摘要代替设备镜像摘要 |
| capture、call、unit | 从原始运行记录取得各轮唯一 capture 和真实调用编号 call，核实 X 事件的 ts、dur 单位确为微秒。不能由显示单位猜测，也不能把采集轮次当成调用编号 |

每个正时长 X 事件还需 pid、tid 和 name。指令还需 pc_start_addr.txt 与 args.pc_addr。审计通过并不保证导出包含这些字段。缺失时说明缺口，回查原始材料或补采，禁止补造事件名、镜像或 PC。

**区分三种关联范围。** 同一调用还要验证程序、采集身份、核与通道映射及事件顺序。独立回放即使镜像和调用编号相同，也只能在各自时间轴上作结构对照。若图回放第 209 轮与 eager 调用 0 不匹配，或实例缺少 meta.image，则分别查看报告，不能强行融合。证据不足时保留计算流并列明未知项。

下例为格式示意。devices 和 traces 均按逻辑 Rank 排列，traces 是原始 trace.json 的 SHA256。每轮 capture 全局唯一，使用实际调用 ID。仅适用于 X 事件时间单位经核实为微秒的导出，不能用显示单位推断。

~~~json
{
  "kernel": "demo", "blocks": 4, "ranks": 2, "unit": "us",
  "image": "DEVICE_OBJECT_SHA256", "call": "0",
  "runs": [
    {"kind":"Pipe","directory":"pipe","capture":"run-p","binary":"build-id","devices":[3,1],"traces":["P3","P1"]},
    {"kind":"Instr","directory":"instr","capture":"run-i","binary":"build-id","devices":[3,1],"traces":["I3","I1"]}
  ]
}
~~~

~~~sh
python3 scripts/compute_flow.py samples flow-manifest.json --out samples.json
python3 scripts/compute_flow.py fuse STAGES.json --instances CALL_DIR --hardware samples.json --out review.html
python3 scripts/flow.py STAGES.json --context selection.json --instances CALL_DIR --hardware samples.json
~~~

samples 检查文件一致性，不验证精度、日志、分块或同步过程。保留原始记录，不能用导出事件个数推断采样完整。针对同一镜像、同一调用编号的回放，rank_samples 只索引选区所在 Rank 的轨道，不能将其事件计数算作所选 Tile 的指令数。

## 从同 Rank 缩小到实例

1. 从选区读取 instances，核对节点、parent、k、来源和循环。先用同 Rank 的独立 Pipe 轨检查是否观测到相应资源活动。名称中的 core 编号只是采样通道，不能当成 Block 或物理核。未采中计算核时不推断计算缺失。
2. 指令轨按各自 PC 基址求偏移，结合已验证的设备镜像、编译行表或反汇编、动态分支、实际下发顺序和采样队列建立候选路径。相同 PC 的多次执行不能合并。不要按时间比例裁剪，不要根据事件数量强行配对。
3. 仅在模板有独立依据时按[指令关联](runtime.md)调用 correlate。检查端点唯一性与状态，保留 ambiguous、cross 和 unmapped。独立回放上的唯一归属仍只适用于相应路径模型。缺少通道映射或顺序依据时停在 Rank 层，报告缺口，按需补采可识别的同步标记。
