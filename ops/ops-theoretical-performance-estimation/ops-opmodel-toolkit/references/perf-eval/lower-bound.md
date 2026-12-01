# 从 shape 与公式估算理论下界

给定分核前的 shape、计算与存储精度、输入输出驻留位置和目标硬件，首行报告 `lower_bound_us`（µs）、`lower_bound_cycles` 和 `scope`，注明 VEC 是否计时。公式未给出时，默认模式可以先算已声明的独立输出提交下界。有公式时保留归约轴、舍入位置和可证明的必读输入。评估具体实现的完整耗时见[固定方案评估](../perf-eval.md)。

## 默认模式的分组 Roofline 与必经首尾

`estimate.py` 默认执行 `--bound-only`。多个分核候选分别报告，首行保留共同的公式下界；只选定一个分核或事件图时，顶层给该候选的条件下界，`formula_lower_bound_cycles` 保留公式下界。

- 按合法分块均分并保留尾块。每条流水先在同一物理实例累计工作，再取最重实例。Cube 组取 MTE2_AIC、MTE1、M、FIX 的最大值；Vector 组取 MTE2_AIV、MTE3 的最大值。首轮保留 VEC 的就绪依赖，计算周期暂未计价。确认标准稠密收缩走 Cube 时可加 `--assume-cube`。
- 跨组汇总全卡同向 HBM 字节，读、写各除以本向带宽。假设读写可并行时，稳态取 Cube、Vector、全卡读、全卡写四者的最大值。同一 DMA 的本地端口与 HBM 可重叠；必经的中间写出和重读分别计量。费率默认来自目标硬件 YAML；也可在 case 顶层以 `platform_ini` 指定同一 SKU 的平台表，将 `[SoCInfo] memory_bandwidth`（十进制 GB/s）除以模型时钟 GHz 得每向 B/周期，实际来源见 `hbm.source`。
- 用 `finite.events` 描述首批最早可消费的块及其必经服务，`finite.commits` 覆盖全部输出。需要细分首尾时用 `finite.edges.first/last` 指定事件集合，只把同一实例上仍露出的等待计入下界。`steady_cycles`、`head_cycles`、`tail_cycles` 相加后统一向上取整。输出覆盖不足时保留独立下界并列出缺口。

## 从 HBM 读入并写回的示例

将 `OPMODEL_ROOT` 设为与本次 wheel 配套的 OpModel 源码目录，在安装了该 wheel 的 Python 环境中执行。以下命令从源码目录定位估算脚本，由已安装的包提供模型接口和硬件配置。下例按独立输出分配计费，选定一个 AIV，整块就绪后才允许写回。双侧梯形的窗口取示例假设值。

```bash
mkdir -p work
estimate="$OPMODEL_ROOT/.claude/skills/opmodel-lower-bound/scripts/estimate.py"
python -IB "$estimate" --bound-only - > work/copy_bound.json <<'YAML'
hardware: ascend_950PR
inputs:  {X: {shape: [512], dtype: fp32, location: HBM}}
outputs: {Y: {shape: [512], dtype: fp32, location: HBM}}
formula: Y = X
finite:
  events:
    - {id: load, route: [GM, UB], bytes: 2048, hbm_bytes: 2048}
    - {id: store, after: [load], route: [UB, GM], bytes: 2048, hbm_bytes: 2048}
  commits: {Y: [store]}
  trapezoid:
    resource: MTE2_AIV/g0:AIV:0
    head: {fixed_cycles: 1, window_cycles: 35}
    tail: {fixed_cycles: 2, window_cycles: 20}
YAML
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("work/copy_bound.json").read_text())
print(r["scope"], r["lower_bound_us"], r["lower_bound_cycles"], r["formula_lower_bound_cycles"])
print(r["hbm"], r["finite"]["groups"]["hbm"], r["finite"]["trapezoid"]["reference_cycles"])
PY
```

**事件图下界约 0.0903 µs（149 周期）**，硬件为 `ascend_950PR`，边界为冷读 HBM 到独立输出写回 HBM，VEC 未计时。公式只要求读、写各 2048 B，本次解析到 `ascend_950PR_9589`，报告中的 `hbm.read_B_per_cycle`、`hbm.write_B_per_cycle` 均约为 969.70 B/周期，向上取整得到 **3 周期**。在选定事件图中，读入和搬出有整块依赖，端口服务合计 `128 + 20.48` 周期，向上取整得到 149。

**双侧梯形参考为 157 周期**。在同一瓶颈实例上，首端按最早可供数的块、尾端按可独立提交的块确定窗口。`window_cycles` 包含固定等待，也可以给 `service_cycles` 列出可重叠服务，取其中最长时间与固定等待的最大值。首读可用 `read_pattern` 选择稠密（`dense`，1.10）或稀疏（`sparse`，1.35）的参考系数，仅对扣除固定等待后的时长生效；未指定时为 1。示例的两端损失分别为 `1 + (35 − 1)/2 = 18` 和 `2 + (20 − 2)/2 = 11` 周期，加上 128 周期满速工作量。短任务两端相遇时按三角形积分。`trapezoid.reference_cycles` 和 `reference_us` 取曲线估算与已有下界的较大值，单独列为参考。顶层 `trapezoid.resource` 可选 `HBM/read`、`HBM/write` 或已确认的 `M`；在事件图中还可像上例一样绑定已计价的物理实例。

## 用详细模式评估逐行归约排程

需要复核读写共享服务的 Roofline、绑定 VF 或估算一个可执行候选的提交时间时，显式使用 `--detailed`。下例每行 65 个 FP32，行内求和后转 BF16 并写回 HBM。该 `finite` 排程按实际分片生成 VF 指令流以估算提交时间。绑定已有原生实现时，可以复用与调用匹配的编译制品或采用[逐调用成本公式](../framework/vf-costs.md)。各行独立，最后一个元素也参与计算。

```bash
mkdir -p work
estimate="$OPMODEL_ROOT/.claude/skills/opmodel-lower-bound/scripts/estimate.py"
python -IB "$estimate" --detailed - > work/row_reduce.json <<'YAML'
hardware: ascend_950PR
inputs:  {X: {shape: [9, 65], dtype: fp32, location: HBM}}
outputs: {Y: {shape: [9], dtype: bf16, location: HBM}}
formula: 'Y = cast(sum(X, axis=-1), "bf16")'
finite:
  rv_clock_ghz: 1.65
  search: {max_candidates: 4}
YAML
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("work/row_reduce.json").read_text())
f = r["finite"]
print(r["lower_bound_cycles"], f["lower_bound_cycles"], f["status"], f["commit_cycles"], f["tail_cycles"])
PY
```

详细模式把必读的 2340 B 和必写的 18 B 计入同一 HBM 服务，资源下界为 `ceil((2340 + 18) / 969.70) = 3` 周期。该候选的 `finite.status` 为 `conditional_schedule`，`finite.commit_cycles` 约 **255.04 周期**。各行独立写回，跨分片规约额外拖尾为零。在此模式下，`finite.graph_lower_bound_cycles` 是所选依赖图的下界，`pipeline_drain_cycles` 与 `tail_cycles` 描述已计入最终提交的排空与规约拖尾。遇到 `partial` 时报告已覆盖工作与缺口。比较候选时统一数值语义、驻留边界、带宽假设与时钟。完整模型的 `total_cycles` 见[报告格式](output-format.md)。
