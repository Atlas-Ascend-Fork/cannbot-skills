# 分布式 DSL 通算重叠

先冻结版本、动态轴、Rank、路由、核数和计时协议。记录每条结论的源码位置、实测范围、反证条件。正式速度来自独立 Benchmark。带插桩的结果只用于定位。

## 从源码推导

1. 从 host 入口追踪 workspace、对端地址、核角色和工作分片。列出每个阶段的生产者、消费者、缓冲区槽位、发布与等待条件、代次、是否访问对端。
2. 分开画首波填充、稳态、尾波排空。对每条可能重叠的边核对数据就绪、同一流水串行、槽位复用与跨核等待。只在无必需依赖时标注“可能并行”。
3. 对照逐卡有效工作量与慢卡轮次。先提出一个能被否证的瓶颈假设。如果源码和现有证据无法区分，再缩小到一对阶段测量。不能跨未对齐的设备时钟直接相减。

以 MegaMoE 为例，首波核对分发结果发布和首片计算启动，稳态核对下波预取是否真与本波计算并行，尾波核对量化、GMM2 和 Combine 的最后一次依赖。只有一波时排除下一波预取假设。

## 量化证据

在本技能目录执行。每份输入只含同一次调用、同一张卡和同一时钟域。

```sh
python3 scripts/overlap.py pipe trace.json.gz --pipes CUBE MTE2
python3 scripts/overlap.py stages intervals.json
```

pipe 接收 Chrome trace 数组或 traceEvents 对象，只统计有时长的 X 事件。按流水跨观测核取时间并集，再求交集。报告 observed_pids 与预期核覆盖。MTE2 也搬运本地数据，无法据此判定通信重叠率。缺卡、缺核、缺阶段和超时都需标注。

stages 仅接收已通过对端地址、阶段边界和完成信号归因的区间。最小示例如下，单位为微秒，数值仅示意。

```json
{"case_id":"example","rank":0,"iteration":1,"clock_id":"device0","source":"completion trace",
 "intervals":[{"kind":"compute","start_us":0,"duration_us":6},
              {"kind":"communication","start_us":4,"duration_us":4},
              {"kind":"wait","start_us":6,"duration_us":2}]}
```

同类区间先求并集。通信重叠率为计算与通信交集时长除以通信并集时长。未被计算覆盖的通信时间不等于可消除耗时。等待可能与其他核执行并行，禁止直接相加。最终报告区分源码推断、实测和未知项，给出单变量候选与回退条件，回到独立精度和同卡性能验证。

## 等待与收益界

1. 先按采集、调用、Rank、时钟、核、事件代次核对观察对象。用 `python3 scripts/wait_evidence.py observations.json` 分解发射前等待、其他发射前空闲、发射后空闲。按负载和阶段分组，保留无气泡实例和剔除清单。
2. 对同一完成边界构造活动及发布、消费和复用关系，用 `python3 scripts/critical_path.py activities.json` 重算候选前后的最长路径。看另一条路径何时接替。局部重合量不能直接输入为可节省时间。
3. 按[输入和证据要求](critical-path.md)报告缺口、假设和反证。缺少对端发布、可信时钟、并行分支或成本时，先补能区分假设的观测。工具不判定正式收益。

验证批量就绪和发送尾段时，用 `python3 scripts/probe_evidence.py probe.json` 区分单条首查成功与整组逐条首查成功，并逐卡检查指定发送核是否最后结束。见[基线反证](critical-path.md#基线反证)。
