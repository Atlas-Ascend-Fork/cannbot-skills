# 从 shape 或公式选择估时口径

| 问题 | 入口 | 如何解读 |
|---|---|---|
| 所有合法实现共同受什么约束 | [理论下界](../lower-bound/theory.md) | 仅计语义可证明的必需工作，给出 `lower_bound_cycles`、`lower_bound_us`、驻留边界、`unpriced` 和未解析输出 |
| 已指定分核、Cube 或事件图 | [候选条件估时](../lower-bound/candidate-timing.md) | 默认按独立方向计 HBM，先读 `scope`，再给对应约束；单一候选保留 `formula_lower_bound_cycles` 作稠密公式对照 |
| 给定排程和 VF，估计最终提交 | 候选脚本的 `--detailed` | 报告 `finite.status`、提交时间及已计入的拖尾，注明共享服务口径 |
| 已有可运行模型 | [完整 case](../perf-eval.md) | 在同一输入、硬件和调度下计算 `total_cycles`，单列数值验证、预测或实测状态 |

不带实现条件时首选理论下界。候选中的稠密访问假设不自动成为任意等价实现的必需工作量。不能证明全量读取时只计已证部分。给出计算或搬运假设、时钟和未计价项，双侧梯形另列参考。估算和仿真结果都不能替代实测。

## 对同一输入分别计算两种下界

[复制示例](../../assets/examples/lower-bound/copy.yaml)从冷 HBM 读取 512 个 FP32 再独立写回。为指定事件图额外限定一个 AIV 以及整块到齐后才写回。两个脚本可以使用同一份输入。

```bash
E="$OPMODEL_SKILL_DIR/assets/examples/lower-bound"
S="$OPMODEL_SKILL_DIR/scripts"
python -IB "$S/lower_bound/estimate.py" "$E/copy.yaml"
python -IB "$S/candidate_timing/estimate.py" --bound-only "$E/copy.yaml"
python -IB "$S/candidate_timing/estimate.py" --assume-cube "$E/matmul.yaml"
```

复述算例时保留配置名和频率。同一组字节数在不同 SKU 上可得到不同周期，
单列吞吐率无法定位使用的配置。下面是这次计算的完整报告示例。

**`ascend_950PR` → `ascend_950PR_9589`，1.65 GHz，冷 HBM 到独立写回 HBM。**
`shared_services.HBM` 的整机读写速率各约 969.70 B/周期。两个方向允许重叠，VEC 未计时。

**语义下界为 3 周期**。复制须读、写各 2048 B。对两个方向分别按整机速率计价，
取最大值再向上取整。若公式允许常量折叠，先移除原候选的 `finite` 约束并重算。
例如有限实数语义下的 `Y = X - X` 可直接生成零。仍要独立写回 2048 B，
未证明必需的全量读 X 不计价。即使仍得 3 周期，也要分别报告必要写回、未计入的
读取和具体实现可能发生的运算。允许 NaN 或无穷时需重新判断等价性。

**事件图下界为 149 周期，约 0.0903 µs**。指定 AIV 在整块读完后才能开始搬出，
两段端口服务合计 `128 + 20.48` 周期，向上取整得到 149。

**双侧梯形参考为 157 周期**。在同一瓶颈实例上，首端按最早可供数的块、尾端按可独立提交的块确定窗口。`window_cycles` 包含固定等待，也可以给 `service_cycles` 列出可重叠服务，取其中最长时间与固定等待的最大值。首读可用 `read_pattern` 选择稠密（`dense`，1.10）或稀疏（`sparse`，1.35）的参考系数，仅对扣除固定等待后的时长生效；未指定时为 1。示例的两端损失分别为 `1 + (35 − 1)/2 = 18` 和 `2 + (20 − 2)/2 = 11` 周期，加上 128 周期满速工作量。短任务两端相遇时按三角形积分。`trapezoid.reference_cycles` 和 `reference_us` 取曲线估算与已有下界的较大值，单独列为参考。顶层 `trapezoid.resource` 可选 `HBM/read`、`HBM/write` 或已确认的 `M`；在事件图中还可像上例一样绑定已计价的物理实例。

## 用详细模式评估逐行归约排程

[逐行归约](../../assets/examples/lower-bound/row-reduce.yaml)按每行 65 个 FP32 求和后转 BF16。以下示例限定硬件、RV 时钟和候选预算，按分片生成 VF 指令流。

```bash
python -IB "$OPMODEL_SKILL_DIR/scripts/candidate_timing/estimate.py" --detailed \
  "$OPMODEL_SKILL_DIR/assets/examples/lower-bound/row-reduce.yaml"
```

详细模式把必读的 2340 B 和必写的 18 B 计入同一 HBM 服务，资源下界为 `ceil((2340 + 18) / 969.70) = 3` 周期。该候选的 `finite.status` 为 `conditional_schedule`，`finite.commit_cycles` 约 **255.04 周期**。各行独立写回，跨分片规约额外拖尾为零。在此模式下，`finite.graph_lower_bound_cycles` 是所选依赖图的下界，`pipeline_drain_cycles` 与 `tail_cycles` 描述已计入最终提交的排空与规约拖尾。遇到 `partial` 时报告已覆盖工作与缺口。比较候选时统一数值语义、驻留边界、带宽假设与时钟。完整模型的 `total_cycles` 见[报告格式](output-format.md)。
