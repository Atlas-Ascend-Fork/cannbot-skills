# Draft 必填：基于 Profiler 的组件瓶颈分析

这是用户要求的本仓约束，不是上游 KDA 的原文，也不规定整个 draft 的版式。
在选择并实施性能优化改动前，必须依据
*Squeezing Operator Performance Potential for the Ascend Architecture*
§3.2、§4.1–4.3 的方法，读取实际 profiler 输出并判断当前情况。
任务的 `docs/draft.md` 必须有专门章节记录这项分析，标题可等价表达。

## 该章节必须说明什么

- **对象和来源**：基线/父版本源码及实际 binary 身份、case/shape/dtype、芯片与
  工具版本、选定 kernel/stream/核心范围、原始 profiler 文件及提取方法。
  必要的 prepare、转换、finalize 等 kernel 不能从完整调用中消失。
- **读到了什么**：总时间、组件工作量、组件活动时间及其指标含义、对应精度/路径的
  峰值或带宽来源。引用实际字段和数值；缺失项明确列出。计时 CSV 只有 kernel
  总耗时，不能凭它补造组件利用率、活动占比或效率。
- **属于哪种情况**：按下述分支给出证据支持的分类、涉及组件和不确定性。
  不同 case/路径或 kernel 可以有不同分类，不强行给整个算子一个标签。
  Keep raw profiler observations, model-based classification and candidate causes distinct.
  Repeated/unnecessary work requires semantic and task-mapping evidence; it is not a
  directly observed profiler phenomenon or an additional Roofline category.
- **因此改什么**：把优化假设对应到该分类，写明拟验证的机制、否定条件和测量方法。
  复用已有 profile 时注明它属于哪个父版本、为什么仍能支持当前假设；不能冒充候选新采集。
  Use [diagnosis-to-action](bottleneck-actions.md) to name the actual operation or dependency
  being changed, its resource cost and the expected instruction/counter/gap movement.
  After feedback, record whether that prediction occurred, alongside correctness and
  complete-call latency. Separate candidate acceptance from mechanism confirmation.

不强制表格或 JSON。长报告、原始数据和流水图保留在 `profile/` / `runs/`，
draft 写出实际分析并链接证据，不能只写“已运行 profiler”或贴图不作判断。

## 先做模型判断，再分解原因

沿用 [组件模型与指标](metrics.md#组件-roofline) 中的计算与作用域约束：
按实际执行资源归组，混合精度/搬运的理想时间在同资源内求和；
结合当前芯片可信峰值求组件利用率，再用活动时间占比与执行效率作分解。
串行的不同 kernel 分别分析，不能跨 kernel 做一个 max 掩盖调用成本。

| 判断 | 分析依据 | 下一步要验证的方向 |
| --- | --- | --- |
| **Component Bound：组件已达可核验上限附近** | 对应组件利用率接近当前平台可信上限，且工作量、计数、作用域相符 | 先核对是否存在冗余工作，再考虑减少必要计算/搬运或提高复用；不因 pipe 忙就宣布全局最优 |
| **Insufficient Parallelism：并行性不足** | 组件利用不足，相关组件活动占比也低；进一步结合流水间隙、顺序或等待证据 | 查发射顺序、供给、buffer 生命周期/空间依赖、同步与重叠；核心任务不足另用任务数/核心分布证实 |
| **Inefficient Component：组件执行低效** | 利用不足，但某组件长时间活动且有效效率低；区分 Inefficient Compute / Inefficient MTE | 查指令参数、mask/repeat、实际标量工作、搬运粒度、布局与路径；不要默认归因于某一项 |
| **证据不足或混合情况** | 关键计数/峰值/指标语义缺失，或不同路径表现不一 | 写明缺口及补采/隔离实验，不强行归入前三类 |

分类方法来自论文；表中的工程排查方向结合本仓的工具边界，不是自动根因证明。
论文中的硬件连接关系、剪枝组合和阈值不能直接移植到 A2/A3 或其他芯片。
采用的高/低判据必须说明当前平台来源，不能填一组统一的70%/90%门槛。

## 不允许混淆的证据

- `queue_nonempty` 或指令驻留可能含等待；不能直接当纯服务时间。
  在不能核实服务时间语义时，效率解释保留限制，见 [metrics](metrics.md)。
- Scalar 高占比须区分等待/背压和真实标量计算；单个 ratio 不足以判定 compute-bound。
- 流水图用于检查重叠、间隙和依赖；缺少因果边时不能断言唯一根因。
- 原始计时、官方基线差距、组件 Roofline 分析分别记录。评分低或某 kernel 最慢
  只表示需要分析，不能直接推出 memory-bound / compute-bound。

## 执行边界

没有有效 profiler 输出时，本章标为“证据不足”，下一步应是补采或定位采集阻塞，
不能用“待分析”占位后继续无依据的性能改写。若尚无正确可运行基线，可先完成
正确性 bring-up/故障诊断，以获得可分析的运行；这不算已完成瓶颈分类。

同一方向的小步实验可以引用仍适用的父版本证据，不必每轮重采完整 profile。
改动引入新路径、结果反常或原分类不再适用时，补采并更新本章，再决定下一方向。
历史任务缺失本章时只能据已有证据事后补记，不能伪造当时的采集或判断。
该要求不增加 supervisor 审批，也不扩大设备/采集授权，不热改正在运行的固定 release。

## 方法来源

- [作者公开论文 PDF](https://grace-liu.github.io/static/papers/25-ASPLOS-ascend.pdf)，
  §3.2 Figure5、§4.1–4.3、§5；[DOI](https://doi.org/10.1145/3676641.3716243)。

此处是独立摘要与执行要求，不转载论文图表或正文。
