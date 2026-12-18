# 阶段 5：性能验证（含 3002 风险回归）

**前置条件**：GATE-4 已输出通过终态——`PRECISION=N/N_PASS`，或含已接受 CONDITIONAL 豁免的 `PRECISION=N/M_PASS CONDITIONAL`。

本阶段使用 profiler 采集迁移后算子在 310B（Ascend310B1~B4 / dav-m300）上的性能数据，生成性能评估报告。如果用户提供了 A2/A3 基线数据，则做跨平台对比。

**★ 本阶段 MUST 包含 3002 风险回归用例**（见阶段 1 的 3002 风险回归 shape 清单），验证预算重排与登记项规避路径是否引入开销。

**执行位置**：采集与分析全部在 **TARGET_HOST（310B 设备）**执行；证据回传 `${OP_DIR}/evidence/`（记录远程绝对路径）。

## LOADED 检查点

| 序号 | MUST READ 文件 | LOADED Token |
|------|---------------|-------------|
| 1 | `references/m300-port-guide.md` | `[LOADED] m300-port-guide` |

**★ 若阶段 1 扫描发现算子命中 3002 风险项，MUST 加载 `m300-port-guide` 并设计回归用例。**

## Step 5.0：性能优化参考（按需）

如需性能优化技巧或同类算子调优案例，按 `../../search-rules.md` 路由查 `$DEVKIT_PATH/docs/zh/guide/operator_practice/`（引用时核对版本与架构声明）；平台口径以本包实证为准。读取后输出：`[LOADED] $DEVKIT_PATH/<相对路径>`。

## Step 5.1：准备性能测试用例

**复用阶段 4 精度测试的用例设计**（shape + dtype + 边界值）。

### 用例筛选规则

从 `analysis_<op_name>.md` 和阶段 4 的测试用例中，按下表选取 **7-11 个代表性 shape**：

| 类别 | 数量 | 选取标准 |
|------|------|---------|
| 小规模 | 1-2 个 | launch 开销主导的典型 shape |
| 中规模 | 2-3 个 | 典型生产场景 shape |
| 大规模 | 1-2 个 | 带宽/算力主导的 shape |
| 边界 | 1 个 | 极端 shape 或 dtype |
| **★ 3002 风险回归** | **2-3 个** | **按阶段 1 的 3002 风险回归 shape 清单设计** |

每种选取的 shape 遍历主要 dtype（按 T1 实证矩阵），**用例总数 ≥10 个**（= shape 数 × 实测支持 dtype 数，不设上限；shape 不足 7 个时以风险回归/边界类别补足）。

### ★ 3002 风险回归 shape 选取

根据阶段 1 的风险扫描结果选取回归 shape：

| 风险路径 | 高风险 shape | 说明 |
|---------|------------|------|
| UB/L0C 预算重排（tile 减半/分段） | 原 tile 越界的临界 shape、分段边界 shape | 重排引入的额外回写/尾块开销 |
| 同步路径改写（禁用原同步走标准路径） | 触发原同步点的 shape/dtype 组合 | 标准路径的同步开销 |
| dtype 处置（降级/widen） | 原精度档临界 shape | 精度-性能权衡档 |
| 核欠载 | 总 tile 数 < CORE_NUM 的 shape | 欠载即性能地板（CORE_NUM 按 stage 0 实测值） |

未命中任何风险路径时，报告明确标注"未命中 3002 风险路径，无需回归"。

### 生成性能测试脚本

基于阶段 4 的精度测试脚本改造，核心区别：

| 维度 | 精度测试（stage_4） | 性能测试（stage_5） |
|------|-------------------|-------------------|
| 用例数 | >= 30 | >=10（7-11 代表 shape × 实测支持 dtype） |
| 运行次数 | 1 次 | warmup + active（多次） |
| 采集方式 | 无 profiler | profiler 采集 |
| 对比 | CPU 参考实现 | 仅 NPU 端，可选 A2/A3 基线 |

## Step 5.2：采集配置与执行

### ★ 唯一确定采集脚本（MUST）

**所有算子的性能对比 MUST 走 `ops-profiling` skill 的 `msprof_profile_run.sh`**（cannbot-skills `ops/ops-profiling/scripts/`），禁止各算子自造采集脚本：

```bash
# 在 TARGET_HOST 上执行
bash <ops-profiling>/scripts/msprof_profile_run.sh --quick --output-dir=${OP_DIR} --warm-up=5 --device=${NPU_VISIBLE_DEVICE}
# 产物：performance.json / performance.log / perf_report.md
```

- **口径**：msprof kernel 级 Task_Duration；产物三件套落 `${OP_DIR}`（回传 evidence/）
- **用例来源**：`<op>_perf_cases.jsonl`（标准命名优先）→ 任意 .jsonl → .json → model.py `get_input_groups()`

### ★ 310B 采集口径纪律（U5/T5，默认 --quick）

- **默认一律 `--quick`**：深度采集组（aic-metrics 的 `L2Cache` 等 7 组）在 310B 的 msprof 合法性**未实证**（T5）——不照搬其他平台的"合法组清单"结论，也不预设合法
- 深度组需求出现时（瓶颈画像需要）：先在 TARGET_HOST 试采一个 case 实证组合法性（T5 关闭），失败组如实记录"310B 不支持"，禁止伪造数据
- 瓶颈画像补充路径：torch_npu.profiler 逐 case 采集 kernel_details/流水比（辅助分析，不入加速比表）；其 `l2_cache=True` 等参数在 310B 的可采集性同样以实测为准，采不到的指标标 N/A 并说明

### 采集配置（瓶颈分析补充路径的固定取值）

```python
import torch
import torch_npu

# 在 TARGET_HOST 上执行；l2_cache 等参数的 310B 可采集性以实测为准（T5）
experimental_config = torch_npu.profiler._ExperimentalConfig(
    export_type=torch_npu.profiler.ExportType.Text,
    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    l2_cache=True,
    msprof_tx=False,
    op_attr=False,
    data_simplification=False,
    record_op_args=False,
    gc_detect_threshold=None
)
```

| 参数 | 值 | 说明 |
|------|-----|------|
| `profiler_level` | `Level1` | 采集 CANN 层 + NPU 硬件层数据（必须） |
| `aic_metrics` | `PipeUtilization` | 流水线利用率 |
| `l2_cache` | `True` | L2 命中率（310B 采集不到时标 N/A，见口径纪律） |
| `export_type` | `Text` | 输出 CSV + JSON |

**Schedule（固定）**：`wait=0 / warmup=5 / active=5 / repeat=1`——**固定 warmup=5, active=5，不可修改**。

### 路径基准

**MUST 使用阶段 0 记录的 `${OP_DIR}` 作为绝对路径基准**（分置时为 TARGET_HOST 上的工程目录）：

```python
import os
OP_DIR = "${OP_DIR}"                                # TARGET_HOST 上的算子工程根目录
PROFILER_ROOT = os.path.join(OP_DIR, "perf", "op_name")
```

### 采集流程

```python
for case_idx, case in enumerate(perf_cases):
    inputs = build_inputs(case, device)
    case_dir = os.path.join(PROFILER_ROOT, f"case_{case_idx:03d}")
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=5, active=5, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(case_dir),
        record_shapes=False, profile_memory=False,
        with_stack=False, with_modules=False,
        experimental_config=experimental_config
    ) as prof:
        for step in range(10):  # warmup(5) + active(5)
            output = torch.ops.npu.op_name(*inputs)
            prof.step()
    torch.npu.synchronize()
    print(f"[INFO] case {case_idx} done -> {case_dir}", flush=True)
```

**关键**：每个 case 独立 `with profile` 上下文，生成独立 `*_ascend_pt` 目录；**MUST 用自定义算子/真实迁移 kernel**（不用 torch 内置 op）。

### 输出目录结构与 CSV 查找

```
${OP_DIR}/perf/<op_name>/
├── case_000/
│   └── *_ascend_pt/ASCEND_PROFILER_OUTPUT/   # op_statistic / kernel_details / operator_details ...
├── case_001/ ...
```

```bash
CASE_DIR="${PROFILER_ROOT}/case_000"
find ${CASE_DIR}/*_ascend_pt -name "op_statistic.csv"
find ${CASE_DIR}/*_ascend_pt -name "kernel_details.csv"
find ${CASE_DIR}/*_ascend_pt -name "*pipe_utilization*.csv"
find ${CASE_DIR}/*_ascend_pt -name "*l2_cache*.csv"   # 采集不到（T5）时如实标 N/A
```

## Step 5.3：解析性能数据

### CSV 解析优先级

| 优先级 | CSV 文件 | 关键指标 | 用途 |
|--------|---------|---------|------|
| 1 | `op_statistic.csv` | Total Time(us)、调用次数 | 目标算子耗时（**须先按名归因，禁止全表求和**） |
| 2 | `kernel_details.csv` | Kernel 执行时间、Block Dim | Kernel 级耗时与核数取证 |
| 3 | `pipe_utilization.csv` | VEC/MTE/Scalar ratio | 瓶颈类型判定 |
| 4 | `l2_cache.csv` | total_hit_rate | Cache 命中率（310B 可采集性按 T5 实测） |
| 5 | `operator_details.csv` | 各算子耗时明细 | 子算子拆解 |

### 核心指标提取

| 指标 | 来源 | 说明 |
|------|------|------|
| 耗时(us) | `op_statistic.csv` 目标算子行 | Total Time / active(5)；**禁止全表求和**；多 kernel 流水线算子用整轮求和口径（"算子"=整条流水线） |
| Block Dim | `kernel_details.csv` | 运行核数（对照 CORE_NUM 实测值判核数打满） |
| 主导流水 | `pipe_utilization.csv` | VEC/MTE2/MTE3/Scalar 占比（字段名以实测 CSV 为准，采集不到标 N/A，禁止伪造） |

## Step 5.4：生成性能评估报告

MUST 生成 `perf_report_<op_name>.md` 并在对话中展示：

```markdown
# 性能评估报告：<op_name> (310B Ascend310B?)

## 采集配置
- 平台: Ascend310B? / dav-m300（SoC 报告名 + CANN 8.5.1）
- 迁移层级: L1/L2/L3
- 采集工具: ops-profiling msprof --quick（+ torch_npu.profiler 补充路径）
- Schedule: warmup=5, active=5；执行位置: TARGET_HOST

## 性能数据
| Case | Shape | DType | 耗时(us) | Block Dim | 主导流水 |
|------|-------|-------|---------|-----------|---------|

## 瓶颈分析（最大 shape 用例）
| 指标 | 值 | 说明 |
|------|-----|------|

## ★ 3002 风险回归分析
| 风险路径 | 高风险 Case | 耗时(us) | 对照 Case | 对照耗时(us) | 开销倍数 | 结论 |
|---------|------------|---------|----------|------------|---------|------|

## 跨平台对比（如用户提供 A2/A3 基线）
| Case | Shape | DType | 310B 耗时(us) | A2/A3 基线(us) | 比值 |
|------|-------|-------|-------------|---------------|------|

## 结论
- ...（3 条以上，含 ★ 3002 风险回归结论）
```

### A2/A3 基线对比

**基线可选，缺省不阻塞**：未提供则跳过对比表，仅展示 310B 数据，不因缺基线阻塞 GATE-5。如需对比要求用户提供同 shape+dtype、含 Kernel 耗时的 CSV/Markdown 数据。

## Step 5.5：在对话中展示结果

**MANDATORY**——禁止只输出文件路径：

1. **性能数据表**：所有 case 的 Shape、DType、Kernel 耗时、Block Dim、主导流水（无法归因的 case 标 `N/A（无法归因）` 及原因）
2. **瓶颈分析表**：最大 shape 用例的流水线占比、Cache 命中率等
3. **★ 3002 风险回归分析表**：高风险 Case vs 对照 Case 的开销倍数
4. **跨平台对比表**（如用户提供基线）
5. **3 条以上结论**（含 ★ 3002 风险回归结论）

## Step 5.6：产物存档与阶段交接（MANDATORY）

GATE-5 输出前 MUST 完成：

1. **产物存档**：stage 5 基线快照存 `perf/<op>/snapshots/<YYYYMMDD_HHMM>/`（含 perf_report、perf_cases、profiler 关键 CSV、精度报告副本）——后续 stage 6 每轮优化与此基线对比，**禁止覆盖基线**；远程产物回传 `${OP_DIR}/evidence/`
2. **向用户报告实测性能**（对话中展示，禁止只给路径）：性能数据表、几何平均耗时、瓶颈 Top3 与优化项预估
3. **宣告下一步**（二选一，明确说出）：
   - 「迁移到此为止」（owner 无优化指令）——流程结束
   - 「**进入 stage 6 循环优化**」（owner 有优化指令/目标值）——进入 `stage_6_optimize.md`

## Gate 输出条件

**★ Evidence-based Gate**——`[GATE-5] PERF=COLLECTED` 仅当以下 **10 项证据**全部存在时才允许输出。缺少任一项时 MUST 输出 `[GATE-5] PERF=NOT_COLLECTED BLOCKED`。

| 序号 | 必要证据 | 验证方法 |
|------|---------|---------|
| 1 | profiler 执行记录 | 对话中有采集代码/脚本在 TARGET_HOST 执行的输出 |
| 2 | profiler 输出目录 | 任一采集路径的产物在案：Step 5.2 唯一脚本的三件套（`performance.json` / `performance.log` / `perf_report.md`，位于其 `--output-dir`）；或补充路径 `find ${OP_DIR}/perf/<op_name>/case_*/*_ascend_pt/` 返回非空（远程时附远程绝对路径） |
| 3 | CSV/耗时数据 | 唯一脚本路径：`performance.json` 含逐 case Task_Duration（原始 CSV 已由脚本解析，未保留时以 `performance.log` 逐 case 表为证）；补充路径：至少存在 `op_statistic.csv` 和 `kernel_details.csv`（310B 可产出性按 T10 冒烟结论；采不到的指标如实标 N/A） |
| 4 | 性能汇总报告 | `perf_report_<op_name>.md` 存在于 `${OP_DIR}/perf/<op_name>/` 下（补充路径），或唯一脚本的 `perf_report.md`（其 `--output-dir` 下）——任一形态即可 |
| 5 | 代表 shape ≥7 个且用例总数 ≥10 | 报告中列出各 case 的 Shape + DType |
| 6 | 3002 风险回归 case | 阶段 1 命中风险路径：报告含高风险 shape case；未命中：报告明确标注"未命中，无需回归" |
| 7 | 性能数据表 | 报告含 Shape/DType/Kernel 耗时/Block Dim/主导流水 |
| 8 | 瓶颈分析表 | 报告含最大 shape 的流水比（+Cache 命中率如可采集；字段名以实测 CSV 为准，禁止伪造） |
| 9 | 3002 风险回归分析 | 报告含风险路径开销分析（如命中）或标注"未命中" |
| 10 | 3 条以上结论 | 报告含结论部分 |

**时序回填（profiler 冒烟 PENDING 闭环）**：stage_0 登记 `PROFILER_SMOKE=PENDING` 的，本阶段首次以真实迁移 kernel 采集后 MUST 回填 `.env_info.md`（`PROFILER_SMOKE=CLOSED@stage5` + 实际产出 CSV 清单）；**PENDING 未关闭 = 证据不全，不得输出 `PERF=COLLECTED`**。

**禁止行为**：
- 禁止仅依据 Todo completed / Agent 自我声明 / "阶段已完成"输出 `PERF=COLLECTED`
- 禁止在没有 profiler 采集的情况下输出 `PERF=COLLECTED`
- 禁止用精度测试数据替代性能测试数据
- 禁止跳过固定采集配置（Level1 + warmup=5 + active=5）
- 禁止把 310B 未实证合法的深度采集组数据当作已采集证据（T5 未关闭时只认 --quick 口径产物）

**产物要求（route.md 约束 8）**：本阶段必须落盘性能报告 `perf/<op>/perf_report_<op>.md` 与 profiler 原始数据（`perf/<op>/` 下 case 目录），远程证据回传 `${OP_DIR}/evidence/`。

**注意**：GATE-5 的 token 是 `PERF=COLLECTED` 而非 `PERF=PASS/FAIL`。本阶段只做性能评估和数据采集，不做达标判定；`PERF=COLLECTED` 验证的是"性能数据是否真实采集并完成分析"。性能优化见阶段 6（须 owner 指令）。
