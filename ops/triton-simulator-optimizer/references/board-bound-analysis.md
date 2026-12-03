# 上板数据解读：总表展示与附带问题

上板数据用于 C0 的 kernel 耗时排序、主报告总表展示和附带问题记录。
**上板 pipe 占比仅供参考，不构成瓶颈归因或优化建议的独立依据。**
归因的 `bound_pipe` 只引用 `trace_analysis.json` 的 ratio 板块；报告规则以
[report-templates.md](report-templates.md) 为准。

数据由 C1 直接执行 `msprof op` 上板采集，命令参考 `triton-simulator-optimizer` 的
`references/msprof-simulator.md` board 节。`--aic-metrics` 至少覆盖
`PipeUtilization,ResourceConflictRatio,L2Cache`。A3 搬运冗余只使用同指纹 TTIR 与语义
必需量，流程见 [sketch-redundancy-flow.md](sketch-redundancy-flow.md)。

| CSV | 用途 |
|---|---|
| `OpBasicInfo.csv` | Task Duration、Block Dim → kernel 耗时占比排序 |
| `PipeUtilization.csv` | pipe 占比展示、核间耗时统计 |
| `ResourceConflictRatio.csv` | 冲突比率 → Bank Conflict / 资源竞争 |
| `L2Cache.csv` | L2 命中率 → 访存局部性问题 |

> 字段名中 `ai*` 表示 `aic`（Cube Core）或 `aiv`（Vector Core），取决于算子类型。
> 字段完整定义（8 类 msprof CSV）查 `ops-profiling/references/`，本文件只列判定用字段。
> **A5 平台（Ascend910_95 / Ascend950，Reg-based）**：本判定表的阈值逻辑沿用，但部分字段
> （活跃带宽、Mix Block Dim）在 A5 上可能缺失或为 N/A，且 CV 融合算子命中 L0C→UB 直通时
> FIXP 占比下降属正常收益。**以本机 `msprof op` 实际输出列为准**：缺列标 N/A，不得按缺失推断为 0，也不得据缺失列下 bound 结论。

## 判定用字段速查

| CSV | 字段 | 含义 |
|---|---|---|
| OpBasicInfo | `Task Duration(us)` | Task 总耗时（含调度+执行+响应），用于 kernel 排序 |
| PipeUtilization | `ai*_time(us)` | 各核耗时 → 核间差异 |
| PipeUtilization | `aiv_vec_ratio` | Vector 计算 pipe 时间占比 |
| PipeUtilization | `aic_cube_ratio` | Cube 计算（Matmul）pipe 时间占比 |
| PipeUtilization | `ai*_mte1_ratio` / `ai*_mte2_ratio` / `ai*_mte3_ratio` | 片上/L0 搬入/GM 搬出 pipe 时间占比 |
| PipeUtilization | `ai*_scalar_ratio` | 标量 pipe 时间占比 |
| ResourceConflictRatio | `aiv_vec_total_cflt_ratio` 及各子项 | 见 Bank Conflict 行 |
| L2Cache | `ai*_total_hit_rate(%)` | L2 命中率 |

## 解析与对象选择

```bash
python3 <skill_dir>/scripts/profiling.py collect board <board_dir> --json board.json
python3 <skill_dir>/scripts/profiling.py collect side-issues --board-json board.json --json side_issues.json
```

标为 invalid 的 kernel 不参与分析对象选择及附带问题判定。
`profiling.py collect target` 按 `task_duration_us` 降序选 top-1（仅同代码指纹的 exhausted 顺延），
不按某个 pipe 的占比选 kernel。

## pipe 占比展示规则

| 上板信号 | 主报告处理 | 后续证据 |
|---|---|---|
| 任一 pipe 占比 >80% | 总表可标 bound，明确标注「仅供参考」 | 实际 `bound_pipe` 仍取仿真 ratio；禁止直接据此立优化项 |
| 所有 pipe 占比均 ≤80% | 不标上板 bound；不据此判断有无空泡或是否耗尽 | 委托 triton-simulator-optimizer 获取完整 trace（本轮完整产物可复用），消费 ratio / busy / overlap / bubble_gap |
| SCALAR 占比 >30% | 触发 A5 标量降级分析；>80% 才按展示规则标 bound | `profiling.py ir locate` + 同指纹 IR，根因并入子报告 A 或 B |
| 上板与仿真占比不一致 | 保留两路数据及口径说明 | `bound_pipe` 以仿真 ratio 为准，核对 workload、窗口与代码指纹 |
| 仿真采集失败 | 保留失败块，`bound_pipe` 待确认 | 不得由上板占比替代仿真判定 |

仿真 ratio 的 `bound_pipe` 是非 AUX、非 SCALAR 的最高占比候选，
**不使用上板展示的 80% 阈值**。`scalar_dominant` 只由仿真 ratio 单独记录；
上板 CSV 不生成或套用该字段，上板 SCALAR 仅按 >30% 触发 A5、>80% 作展示标记。

## 附带问题（展示信号，非独立归因）

默认阈值由 `profiling.py collect side-issues` 持有，命中项全部进入主报告 §3。
可用 `--thresholds` 覆盖 `imbalance`、`bank`、`l2`，报告引用 JSON 中实际阈值。

| 问题 | 当前脚本默认判据 | 后续核对方向（经 A2/A3/A4 取证后才形成建议） |
|---|---|---|
| 核间负载不均衡 | Cube 或 Vector 侧 time 的 max/mean >1.5 | 核间 tiling、主尾块分配、核数配置 |
| 核间离群 | z-score+sigmoid >0.6 点名离群核（occupancy.cpp 官方口径，见下节） | 点名核的逐核任务量/L2 命中/指令数复查 |
| Bank 冲突 | `aiv_vec_total_cflt_ratio` >0.10（原始比率）；记录 bankgroup/bank/resc/mte 明细 | UB 地址布局、stride、padding 占用 |
| L2 命中率低 | 任一侧 `ai*_total_hit_rate(%)` 的 mean <80% | 结合 shape 与复用方式核对流式/复用访存，禁止跨 shape 外推 |
| 活跃核不足 | 对应侧活跃核数 < Block Dim | grid、分核逻辑与尾核证据 |
| 降频 | 当前解析链未提供完整额定频率对照，脚本尚不判定 | 标明待补充频率证据，不能把「无命中」解释为已排除降频 |

## Roofline 原始建议（仅展示信号）

判定逻辑逐行移植 msopprof 仓 `data_visualize/roofline.cpp` 的 `GenerateAdvice()`
（与 MindStudio Insight 的 advice 输出同源）。为避免与本文的「上板展示 bound」混淆，
脚本字段和报告必须将其称为 `raw_roofline_advice`，不得写成已确认的 bound 或根因：

```
L1（屋顶级）: usageRatio = 实际性能点 / 屋顶 > 0.8 → memory / compute bound
    实际点 = (fops/dataVolume, fops/duration)；屋顶 = min(theoryTfops, 强度×带宽)
    强度 horizontalPoint > theoryTfops/bandwidth → compute bound，否则 memory bound
L2（pipe 级，L1 未达 0.8 时）: 全 pipe 活跃占比最大值（PipeUtilization，% 口径）
    maxRatio < 80% → 原始建议 "latency bound: pipeline caused"
    maxRatio pipe 名含 MTE → 原始建议 "latency bound: memory caused"；否则为 compute caused
```

- 当前输入只使用 OpBasicInfo.csv（duration）与 PipeUtilization.csv（pipe 占比，
  per-core 按官方 max 聚合）。
- 当前流程不采集或跨采集拼接 L1 所需的 dataVolume，因此 **L1 固定为
  `data_unavailable`，只执行 L2 pipe 分支并显式标注原因**；`--chip-spec` 不会改变这一点。
- `raw_roofline_advice="latency bound: pipeline caused"` 不等于本流程标上板 bound，
  也不证明存在空泡。所有 pipe ≤80% 时仍遵守上表：不标上板 bound，下一步消费完整仿真
  ratio / busy / overlap / bubble_gap。原始 Roofline 建议只作为待验证线索，禁止单独驱动建议。

## 核间离群 z-score+sigmoid 口径（`profiling.py collect side-issues`，2026-11 吸收官方算法）

逐行移植 msopprof 仓 `data_visualize/occupancy.cpp`：逐核指标先做
z-score 标准化（(x−mean)/std），再过 sigmoid 归一到 (0,1)，
**score > 0.6 判离群核**（官方 `ReportThresholds` 全指标统一 0.6）；
命中率类指标取反（`sigmoid(z)` → `sigmoid(−z)`，低命中才是问题）。
官方判定四类指标：cycles / 吞吐量 / Cache 命中率 / SIMT 指令数——
本脚本消费 profiling.py collect board 产出的逐核 time 与逐核 L2 命中率两类
（吞吐量与 SIMT 指令数的逐核数组未解析，标未覆盖）。
与既有 max/mean >1.5 负载不均衡**互补**：max/mean 看比值，z-score 看统计离群
并点名具体核（输出形态：`3.vector1=90.0us(s=0.849)`）。

退出码 `3` 表示附带问题命中，`0` 表示已检查字段无命中；缺失/N/A 字段不能
视为通过或解释为零。无命中也按模板保留「无命中 + 关键数据」行，注明未覆盖字段。

## 收敛与停止

上板占比与「80% 理论性能」均不是本流程的收敛条件：

- 空泡维度：仿真 busy ≥95% + C 掩盖达成 + V 掩盖达成 + 无★阻塞点，
  四项同时成立；`busy.overall_converged` 或 `--gate` 成功只覆盖 busy 闸。
- 峰值维度：逐 pipe 忙时实测速率与理论速率对拍，缺口 ≤10% 判达峰；
  量与速率来自 `peak_gap.json`，不以全 kernel 耗时代替活跃窗口速率。
- 登记 `exhausted`：双流水收敛 + 峰值缺口 ≤10% + 冗余清单无可实现去除项；
  任一证据不足均不能登记为耗尽。
