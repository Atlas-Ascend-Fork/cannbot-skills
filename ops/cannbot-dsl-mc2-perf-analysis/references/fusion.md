# 关联约定

使用同一次采集的阶段报告与实例目录。阶段报告记录各 Rank 的 origins、cycles_per_us 和任务的 physical_core。实例 meta 提供相同 origins、stage_identity 和 unit 为 rank-local ticks。每行 stage 指向业务任务 ID，block 对应核组，engine 对应 lane，core 为物理核。同一 Rank 和 launch 内按 tile 和本次领取的 ticket 组合各节点，子行必须继承父实例的 ticket。静态调度可省略票号，跨 Rank 依赖另按消息协议匹配，子行用 parent 和 k 标识归约。标记为标量区间，不能推断连续忙碌。

多卡采样按[三级流水取证](profiling.md)复核。独立回放须与实例报告的 image 和 call 匹配才能作为附件，仍然保留独立的 capture 和时间轴。

定制采集器时先核实原始程序摘要、调用、Rank 到设备的映射、导出完整性和时间单位。可选的本地 JSON 附件包含 samples 数组。每项填 kind（Pipe 或 Instr）、capture、call、binary、image、rank、channel、source 和 events。image 必须与 meta.image 一致，逐卡核验设备程序 SHA256。binary 记录主机程序摘要，同轮必须与 meta.binary 一致。独立回放即便设备程序相同也不继承原轮时钟或动态实例。source 记录原始文件摘要或可核查来源。每个事件依次为轨道名、开始微秒、持续微秒、名称和 PC 文本或 null。仅传入已核验的采样，展示层只检查输入一致性，无法独立验证硬件来源。

硬件页显示同 Rank 的独立采样。采样通道号不能当作物理核号。滚轮缩放，双击复位。切换 K 保留独立时间域，不按相对时长裁剪采样。精确指令归属需要单独核实程序映像、路径与动态顺序，并检查 correlate 的输出。不要按 PC 相同或时间邻近填入归属。对外分享前检查嵌入的源码、路径和设备数据。

融合页的选区还带有 fusion 摘要，覆盖已验证的实例报告和可选硬件输入。不能借用相同阶段报告下另一份实例数据。纯业务选区缺少该摘要，只能回查阶段。换用新版本页面后重新框选。

融合页展示标记及采样关联。数值诊断按[诊断输入](diagnosis.md)核对硬件活动、时钟与实际传输语义。融合页上的阶段框不能直接作为硬件忙碌区间。
