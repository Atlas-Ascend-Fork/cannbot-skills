# msprof op 采集与分析

> 标准上板采集流程：依赖 `$ASCEND_HOME/tools/msopprof/bin/msopprof`，产出 8 份独立 CSV + 逐核 `PipeUtilization.csv`，可走完 **构建 → 采集 → 归档 → 判定 → 优化 → 回归** 闭环。

---

## 前提

- 环境中存在 `$ASCEND_HOME/tools/msopprof/bin/msopprof`
- 推荐用法包含 `--warm-up` 以规避 DVFS

---

## Step 1：构建算子

**直调算子**：

```bash
cd ops/{operator_name} && mkdir -p build && cd build && cmake .. && make -j
```

**aclnn 算子**：

```bash
bash build.sh --pkg --soc=ascend910b --ops={operator_name} --vendor_name=custom -j16
./build_out/*.run --install-path=$CANN
bash build.sh --run_example {operator_name} eager cust --vendor_name=custom
```

---

## Step 2：采集

```bash
# 基本用法
msprof op ./demo

# 推荐用法（含预热 + 指定输出）
msprof op --warm-up=10 --output=./msprof_output ./demo

# 最多采集 5 个匹配的 Kernel launch
msprof op --warm-up=10 --launch-count=5 --output=./msprof_output ./demo
```

### 关键参数

| 参数 | 说明 | 何时使用 |
|------|------|---------|
| `--warm-up=N` | 预热 N 次后再采集 | **始终建议**，避免 DVFS（动态调频）影响首次运行 |
| `--launch-count=N` | 最多采集 N 个匹配的 Kernel launch | 目标调用有多个 Kernel 或 runner 会重复启动时 |
| `--output=<dir>` | 指定输出目录 | 避免结果散落 |
| 无需 `--soc-version` | 上板自动检测硬件 | — |

**输出**：在指定目录或当前目录下生成 `OPPROF_{timestamp}_XXX/` 文件夹。

### 可执行程序中有多个 Kernel 时

例如，在 `./demo` 中最多采集 3 次名称以 `Add` 开头的 Kernel 调用。将 `Add` 换成程序运行时的目标 Kernel 名前缀。

```bash
msprof op --warm-up=10 --kernel-name='Add' --launch-count=3 --output=./msprof_add ./demo
```

如果要排除初始化阶段的调用，可加 `--launch-skip-before-match=N`。工具先跳过程序启动的前 N 次 Kernel 调用（所有名称都计数），再按名称匹配，最多采集 `--launch-count` 指定的次数。需要观察前序算子对 L2 的影响或整体重放一组算子时，见[上板重放模式](advanced-metrics.md#上板重放模式)。

---

## Step 3：归档 + 统计摘要

归档前，在本次输出的 `OPPROF_*/` 中核对两项：

1. **采到了哪次调用。** 查看各结果目录的 `OpBasicInfo*.csv`，按 `Op Name` 核对完整算子名和实际命中次数。同名结果可结合 `Device Id`、`Pid` 和结果路径区分。基础 CSV 缺失时可查同目录的 `visualize_data.bin` 区段 5。[算子任务摘要](summary.md#查算子任务摘要)
2. **指标有没有有效记录。** 按本次命令的采集项检查产物。例如，采 `PipeUtilization` 时核对逐核 CSV 中的流水指标，采 `Roofline` 时核对 `visualize_data.bin` 区段 13 中的实测点。[专项指标与读取位置](summary.md#查专项指标)

```bash
# 找到最新 OPPROF 目录
OPPROF_DIR=$(ls -td <output_dir>/OPPROF_* | head -1)

# 归档 CSV + 生成摘要（自动创建 docs/perf/round_NNN/）
# {repo_root} 指 cannbot-skills 仓库根目录
python3 {repo_root}../scripts/perf_summary.py $OPPROF_DIR ops/{operator_name}
```

脚本会：

1. 在 `ops/{operator_name}/docs/perf/round_NNN/` 创建归档目录（轮次自动递增）
2. 复制全部 8 个 CSV 原始文件到归档目录
3. 生成 `summary.txt`（各指标 min/avg/max，**不做达标判定**）

---

## Step 4：性能标准判定

对照下表与各流水占比，判定算子性能是否达标。**性能达标**指：主导流水与算子类型匹配（见 4.3）、表 4.2 中严重项未集中触发，且核间负载、带宽等未同时恶化。

### 4.1 总体判定流程

```text
读取 OpBasicInfo.csv → Task Duration、Block Dim
    ↓
读取 PipeUtilization.csv → 各流水占比最高的单元（主导流水）
    ↓
对照 4.2 阈值与 4.3 算子类型预期
    ↓
综合结论
    ├── 指标整体健康、主导合理 → 达标或已接近硬件极限
    ├── 多项警告或主导与类型不符 → 有优化空间 → Step 5
    └── 多项严重项 → 严重瓶颈，须优化 → Step 5
```

### 4.2 各指标达标标准

| 指标 | 达标条件 | 警告条件 | 严重问题 |
|------|---------|---------|---------|
| **核间负载均衡** | 各核 `ai*_time(us)` 差异 <10% | 差异 10-30% | 差异 >30% |
| **Block Dim** | 等于可用核数（910B: 20~40 核） | 远小于可用核数 | Block Dim = 1 |
| **VEC ratio** | 与算子类型匹配（见 4.3） | VEC ratio >80% | VEC ratio >90% 且无优化空间 |
| **MTE2 ratio** | <30%（计算型算子） | 30-50% | >50%（搬运成为瓶颈） |
| **fixpipe_ratio** | <5% | 5-15% | >15%（地址未对齐） |
| **icache_miss_rate** | <5% | 5-15% | >15%（代码量过大） |
| **bank conflict 总占比** | `aiv_vec_total_cflt_ratio` <5% | 5-15% | >15% |
| **L2 Cache 总命中率** | >80% | 50-80% | <50% |
| **头开销** | <总耗时的 10% | 10-30% | >30% |
| **DoubleBuffer 效果** | MTE2/VEC 重叠 >30% | 重叠 10-30% | 重叠 <5% |
| **带宽利用率** | `bw_usage_rate` >60% | 30-60% | <30% |

### 4.3 不同算子类型的预期 ratio 分布

| 算子类型 | 主导流水 | 预期 ratio | 异常信号 |
|---------|---------|-----------|---------|
| **Elementwise**（Add/Mul/Relu） | VEC | vec_ratio 50-80% | MTE2 ratio > VEC ratio |
| **Reduction**（ReduceSum/Max） | VEC | vec_ratio 40-70% | scalar_ratio >20% |
| **Activation**（Softmax/Gelu） | VEC | vec_ratio 60-85% | 大量 cast 指令 |
| **MatMul** | CUBE | cube_ratio 40-70% | vec_ratio > cube_ratio |
| **纯搬运**（Transpose/Concat） | MTE2/MTE3 | mte2+mte3 合计 >50% | VEC ratio >30% |

---

## Step 5：瓶颈定位与优化

1. **先读 `summary.txt`** — 全局概览
2. **查字段含义和单位。** 按指标组、实际 CSV 表头和采集平台，用 [lookup_metric.py](../scripts/lookup_metric.py) 从 [指标目录](../assets/metric-catalog.json) 查询字段含义、单位、公式和依赖。诊断阈值参考 [§4.2](#42-各指标达标标准) 和 [CSV 指标参考](../../../ops/ops-profiling/references/csv_fields_reference.md)。
3. **发现异常时展开原始 CSV。** 用 [inspect_csv.py](../scripts/inspect_csv.py) 核对该字段的实测值、行号和缺失情况。
4. **再按下表与 [`optimization_quickref.md`](../../../ops/ops-profiling/references/optimization_quickref.md)** — 确认瓶颈并查找优化方法

例如，查询 Cube 活跃占比 `aic_cube_ratio` 时，按实际机型选择 A2、A3 或 A5。机型未知时先核对采集记录，再运行对应平台的查询命令。[设备信息](hardware-info.md) · [查字段定义与 A5 示例](offline-metric-lookup.md#查字段定义)

确认瓶颈类型后，以 `optimization_quickref.md` 中的具体方法为准。

**快速查找**：

| 瓶颈类型 | 判定条件 | 首选优化 |
|---------|---------|---------|
| **VEC Bound** | `aiv_vec_ratio` 最高 | UB 融合、减少 Cast、融合指令 |
| **MTE2 Bound** | `ai*_mte2_ratio` 最高 | 增大搬运粒度 ≥16KB、512B 对齐、L2 CacheMode |
| **CUBE Bound** | `aic_cube_ratio` 最高 | L0C 累加、L1 数据复用 |
| **SCALAR Bound** | `ai*_scalar_ratio` >30% | 缩小 TilingData、减少核数 |
| **核间不均衡** | 各核耗时差异 >10% | 调整 Tiling 切分策略 |
| **Bank Conflict** | `vec_bank_cflt_ratio` >5% | 调整 UB 地址、添加 padding |
| **头开销大** | 头开销占比 >30% | 减少核数、缩小 TilingData、TPipe 外置 |
| **DoubleBuffer 未生效** | MTE2/VEC 无重叠 | 检查 InitBuffer 是否设置 bufNum=2 |
| **流水线气泡** | 多单元均 30-50%，无主导 | 增加 workspace 份数、异步迭代 |

---

## Step 6：验证优化效果

用 [msopprof 对比流程](performance-comparison.md) 对基线和候选按相同用例采集，或提供两版已有的独立采集样本。对比脚本生成逐用例耗时、加速比和原始记录路径。需要定位变化原因时，继续用两轮归档里的 `summary.txt` 与专项 CSV 对照。

**对比要点**：

1. Task Duration 是否下降
2. 瓶颈单元的 ratio 是否改善
3. 核间均衡是否改善（aiv_time min/max 差距）
4. 是否引入新的瓶颈

---

## 数据目录结构

### 临时输出（采集后、归档前）

```text
OPPROF_{timestamp}_XXX/
├── dump/                       # 原始性能数据（无需关注）
├── OpBasicInfo.csv             # 算子基本信息（名称、核数、总耗时、频率）
├── PipeUtilization.csv         # 各流水线单元耗时和占比（最重要）
├── ArithmeticUtilization.csv   # Cube/Vector 指令 cycle 占比和计算量
├── Memory.csv                  # 内存读写带宽和数据搬运量
├── MemoryL0.csv                # L0A/L0B/L0C 读写带宽
├── MemoryUB.csv                # UB 读写带宽（Vector/Scalar）
├── L2Cache.csv                 # L2 Cache 命中率
├── ResourceConflictRatio.csv   # Bank conflict 和资源冲突占比
└── visualize_data.bin          # MindStudio Insight 可视化文件
```

### 持久归档

```text
ops/{算子名}/docs/perf/
├── round_001/
│   ├── OpBasicInfo.csv
│   ├── PipeUtilization.csv
│   ├── Memory.csv
│   ├── ResourceConflictRatio.csv
│   ├── L2Cache.csv
│   ├── ArithmeticUtilization.csv
│   ├── MemoryUB.csv
│   ├── MemoryL0.csv
│   └── summary.txt            # 统计摘要（min/avg/max，不含判定）
├── round_002/
└── ...
```

按实际表头及采集平台查询字段含义和单位。 [离线字段查询](offline-metric-lookup.md#查字段定义)

---

## 上板 vs 仿真选择

| 维度 | 上板 (msprof op) | 仿真 (msprof op simulator) |
|------|-----------------|---------------------------|
| 需要 NPU | 是 | 否 |
| 时序精度 | 真实硬件时序 | 周期级模型估算 |
| 输出 | 8 个 CSV 文件 | CSV + trace.json |
| 指令级流水图 | 需加参数或单独仿真 | 默认输出 |
| **资源冲突数据** | **有**（ResourceConflictRatio.csv） | 无 |
| **L2 Cache** | **真实命中率** | 估算 |
| DVFS 影响 | 有（需 warm-up） | 无 |
| 适合阶段 | 性能验收、生产调优 | 早期开发、指令级调试 |

**建议**：开发阶段用仿真快速迭代，验收阶段用上板确认真实性能。

---

## 注意事项

1. **预热与正式对比。** 为减小首次运行时 DVFS 对耗时的影响，上面的常规诊断示例使用 `--warm-up=10`。执行正式对比时，基线和候选都使用同一计划的 `warm_up`，脚本默认预热 5 次。[对比采集协议](performance-comparison.md#执行采集或复用已有数据)
2. **频率检查**：读取 `OpBasicInfo.csv` 的 `Current Freq` 和 `Rated Freq`，若 Current < Rated，说明芯片未满频运行
3. **MTE2/MTE3 带宽共享**：同时读写 GM 时总带宽共享，评估搬运段负载时宜按 MTE2、MTE3 合并字节量与平台带宽对照
4. **小数据量场景**：数据量很小时头开销占比会很高，这不一定是算子问题，而是数据量不足
5. **多核同地址访问**：多核同时读同一 512B 地址范围会被串行化，导致 MTE2 耗时异常

---

## 相关资源

| 文件 | 内容 |
|------|------|
| [`lookup_metric.py`](../scripts/lookup_metric.py) · [指标目录](../assets/metric-catalog.json) | 离线查询上板指标的含义、单位、公式和依赖 |
| [`csv_fields_reference.md`](../../../ops/ops-profiling/references/csv_fields_reference.md) | 常见字段与诊断阈值 |
| [`optimization_quickref.md`](../../../ops/ops-profiling/references/optimization_quickref.md) | 各瓶颈类型的具体优化方法和案例 |
| `tools/tool-msopprof/scripts/perf_summary.py` | 统计摘要生成 + CSV 归档（Step 3 调用） |
