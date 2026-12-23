# AICPU算子性能劣化 Profiling数据解读

> 本文件为 aicpu-ops-debug skill 的性能劣化场景提供profiling数据解读方法。
> 先验分析框架请参考 [knowledge/km_operator_performance.md](knowledge/km_operator_performance.md)。

## 1. Profiling数据文件说明

### 1.1 AICPU相关的关键文件

| 文件 | 路径模式 | AICPU用途 |
|------|---------|----------|
| aicpu.csv | `mindstudio_profiler_output/aicpu_*.csv` | **AICPU专用**，含Compute_time/Memcpy_time/Task_time/Dispatch_time/Total_time |
| op_summary.csv | `mindstudio_profiler_output/op_summary_*.csv` | 算子详情，Task Type字段区分AI_CPU/AI_CORE等 |
| op_statistic.csv | `mindstudio_profiler_output/op_statistic_*.csv` | 算子类型汇总，Core Type字段区分 |
| task_time.csv | `mindstudio_profiler_output/task_time_*.csv` | 任务时间线，kernel_type=KERNEL_AICPU标识 |
| prof_rule.json | `mindstudio_profiler_output/prof_rule_*.json` | 性能规则分析（含"reduce AI CPU operators"提示） |
| info.json | `device_0/info.json.0` 或 `host/info.json` | 设备信息（芯片型号、AICPU核数、aicpu_occupy_bitmap） |

### 1.2 aicpu.csv字段详解

```
Device_id,Timestamp(us),Node,Compute_time(us),Memcpy_time(us),Task_time(us),Dispatch_time(us),Total_time(us),Stream ID,Task ID
```

| 字段 | 含义 | 诊断用途 |
|------|------|---------|
| `Node` | 算子名称 | 定位目标算子 |
| `Compute_time(us)` | 算子纯计算耗时 | **核心指标**，反映算法效率 |
| `Memcpy_time(us)` | 内存拷贝耗时 | 反映数据搬运开销，占比过高则需关注内存策略 |
| `Task_time(us)` | 任务总耗时 | ≈ Compute + Memcpy |
| `Dispatch_time(us)` | 调度分发耗时 | 反映调度开销，占比过高则需关注调度策略 |
| `Total_time(us)` | 端到端总耗时 | 含等待和调度，首次调用含冷启动开销 |

**注意**：首次调用的Total_time通常远高于后续调用（含冷启动、so加载、调度初始化等），这是正常现象，不应作为劣化判断依据。

### 1.3 区分AICPU与AICore/AIV的关键字段

op_summary.csv的Task Type枚举：

| Task Type | 含义 | Block Dim | aicore_time | 备注 |
|-----------|------|-----------|-------------|------|
| `AI_CPU` | AICPU算子 | **0** | 无此字段 | **本文档关注** |
| `AI_CORE` | AICore算子 | >0 | 有 | Cube计算引擎 |
| `AI_VECTOR_CORE` | AIV算子 | >0 | 有 | Vector计算引擎 |
| `MIX_AIC` | 混合(含AICore) | >0 | 有 | AICore主导 |
| `MIX_AIV` | 混合(含AIV) | >0 | 有 | AIV主导 |

op_statistic.csv的Core Type枚举同上。

task_time.csv的kernel_type：
- `KERNEL_AICPU` → AICPU任务
- `AI_CORE` → AICore任务
- `AI_VECTOR_CORE` → AIV任务

### 1.4 设备信息获取

从 `device_0/info.json.0` 获取AICPU核数和bitmap：
```bash
# 查看AICPU核数和占用情况
python3 -c "import json; d=json.load(open('${profiling_path}/device_0/info.json.0')); print('aicpu_num:', d.get('aicpu_num')); print('aicpu_occupy_bitmap:', d.get('aicpu_occupy_bitmap'))"
```

`aicpu_occupy_bitmap` 解读：bit位表示AICPU核占用，如 `252`(二进制11111100) 表示6核中前4核可用于算子并行。

## 2. AICPU性能劣化定界流程

### Step 1：定位劣化算子

```bash
# 按Ratio(%)降序查看耗时占比最高的算子
head -10 ${profiling_path}/mindstudio_profiler_output/op_statistic_*.csv
```

### Step 2：确认算子执行引擎为AICPU

```bash
# 确认Task Type
grep "${target_op}" ${profiling_path}/mindstudio_profiler_output/op_summary_*.csv | head -3

# 确认aicpu.csv存在
ls ${profiling_path}/mindstudio_profiler_output/aicpu_*.csv 2>/dev/null
```

判定：`Task Type = "AI_CPU"` → 确认为AICPU算子

### Step 3：提取量化数据

```bash
# 提取aicpu.csv中目标算子的逐次调用数据
grep "${target_op}" ${profiling_path}/mindstudio_profiler_output/aicpu_*.csv
```

### Step 4：对比分析

有基线时：
```bash
# 提取基线和待测的Compute_time列
awk -F',' 'NR>1 && $3=="${target_op}" {print $4}' baseline_aicpu.csv > baseline_compute.txt
awk -F',' 'NR>1 && $3=="${target_op}" {print $4}' compare_aicpu.csv > compare_compute.txt
```

## 3. 典型AICPU性能劣化模式

### 3.1 硬件平台差异导致（参见km_operator_performance.md案例一）

- **特征**：同一算子在不同平台执行时间不同
- **诊断**：info.json对比AICPU核数 + 单核性能基准
- **典型规律**：fp64场景劣化显著，bf16/fp32可能反而更快
- **结论方向**：硬件差异，非软件问题

### 3.2 版本变更导致（参见km_operator_performance.md案例二）

- **特征**：同一平台不同版本间算子耗时变化
- **诊断**：profiling对比→代码diff→并行阈值/策略变更
- **典型规律**：特定shape/dtype场景劣化
- **结论方向**：软件缺陷，需修复

### 3.3 调度开销过大

- **特征**：Dispatch_time占比异常高
- **诊断**：检查AICPU核数配置(aicpu_occupy_bitmap)、调度策略
- **结论方向**：调度配置或环境问题

### 3.4 Memcpy瓶颈

- **特征**：Memcpy_time占比异常高（>50%）
- **诊断**：检查Input/Output Shapes大小、内存对齐
- **结论方向**：数据搬运瓶颈或内存分配策略问题

### 3.5 Compute瓶颈

- **特征**：Compute_time占比异常高（>70%）
- **诊断**：分析算子算法复杂度、并行策略（是否触发多核并行）
- **结论方向**：算子实现效率问题或并行阈值配置不当

## 4. 输出示例（性能劣化场景）

> 示例中的版本号、耗时和代码位置均为占位符，实际输出时填入当前问题 profiling 数据和代码仓中的真实值，不要引用其他问题的内部实测数据。

```json
{
  "skill_name": "aicpu-ops-debug",
  "matched": true,
  "confidence": "高",
  "root_cause_component": "AICPU",
  "analysis": "AICPU算子TopK性能劣化，基线版本→对比版本间并行阈值调整导致小数据量场景退化为串行",
  "evidence": [
    "op_summary.csv: TopK Task Type=AI_CPU，对比版本Task Duration较基线版本明显增加，劣化倍数见degradation_metrics.degradation_ratio",
    "aicpu.csv: 对比版本Compute_time较基线版本明显上升，Memcpy_time基本持平，排除搬运瓶颈",
    "代码定位: <算子源码文件>:<行号> 并行阈值由<原阈值>调整为<新阈值>，当前shape数据量未触发并行"
  ],
  "degradation_metrics": {
    "operator": "TopK",
    "baseline_version": "<基线版本号>",
    "compare_version": "<对比版本号>",
    "degradation_ratio": "<对比版本耗时/基线版本耗时>",
    "compute_time_baseline_us": "<基线版本Compute_time>",
    "compute_time_compare_us": "<对比版本Compute_time>",
    "memcpy_time_baseline_us": "<基线版本Memcpy_time>",
    "memcpy_time_compare_us": "<对比版本Memcpy_time>"
  },
  "recommendations": [
    "降低TopK算子并行阈值，或针对小数据量场景增加独立优化路径"
  ]
}
```
