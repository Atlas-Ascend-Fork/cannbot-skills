---
name: aicpu-ops-debug
description: 定位 AICPU 算子执行相关问题。触发场景包括：AICPU 算子加载失败、算子执行超时、CUST_KERNEL 执行异常、自定义算子运行错误、性能劣化和精度问题。
tags: [aicpu, operator, kernel, custom-operator, aicpu-kernel, performance, profiling, precision]
---

# Debug OPS AICPU 算子问题定位技能

> 本技能用于AICPU算子执行问题专项定位。采用三层信息架构：概览层→详细层→参考层

## 输入参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `source_path` | 否 | CANN 代码仓根路径，由调用方传入 |

source_path 由调用方从问题原始信息MD中提取后传入。若未传入，先向调用方确认 CANN 代码仓根路径；无法获取时按阶段3的代码仓不可用处理降级。

## 参考资源

本技能采用渐进式披露架构，详细内容请参考以下文件：

### 基础参考

| 资源类型 | 文件路径 | 说明 |
|----------|----------|------|
| **约束规则** | [references/constraints.md](references/constraints.md) | 所有强制约束规则 |
| **检查清单** | [references/checklist.md](references/checklist.md) | 各阶段检查清单 |
| **输入输出格式** | [references/io_format.md](references/io_format.md) | 输入参数和输出结果格式 |
| **日志搜索脚本** | [scripts/grep_err.sh](scripts/grep_err.sh) | 规范化日志搜索 |

### 知识库参考

| 资源类型 | 文件路径 | 说明 |
|----------|----------|------|
| **知识库索引** | [references/aicpu-ops-knowledge-index.md](references/aicpu-ops-knowledge-index.md) | AICPU 算子模块架构、代码仓路径和知识地图索引 |

### 先验知识库参考（知识地图）

> Agent 在进入根因定位前，应按阶段 2 识别的问题类型查阅对应知识地图；知识地图用于缩小诊断范围，不替代日志证据和代码验证。

| 问题类型 | 知识地图文件 | 关键内容 |
|----------|--------------|----------|
| **aclnn 接口失败或参数校验失败** | [references/knowledge/km_aclnn_aicpu_boundary.md](references/knowledge/km_aclnn_aicpu_boundary.md) | op_api、opbase task、custom registry、opapi 打包和契约定界 |
| **Custom AICPU 安装、编译或加载失败** | [references/knowledge/km_custom_aicpu_boundary.md](references/knowledge/km_custom_aicpu_boundary.md) | custom package、GE compiler、TaskDef/ext_info、GE runtime 和 DFX |
| **引擎选择失败或 unsupported** | [references/knowledge/km_engine_selection.md](references/knowledge/km_engine_selection.md) | 信息库配置、before/after infer、infershape 代码审查 |
| **Constant Folding 相关问题** | [references/knowledge/km_constant_folding.md](references/knowledge/km_constant_folding.md) | V1/V2 流程、CpuKernelRegister、TransData groups 属性 |
| **算子性能劣化** | [references/knowledge/km_operator_performance.md](references/knowledge/km_operator_performance.md) | 变量隔离和结论判定矩阵 |
| **算子精度问题** | [references/knowledge/km_operator_precision.md](references/knowledge/km_operator_precision.md) | 场景识别、环境信息、常见根因和决策树 |
| **性能 profiling 解读** | [profiling_analysis.md](references/profiling_analysis.md) | AICPU CSV 解读、引擎定界和劣化量化 |

---

## 核心原则

**禁止盲目分析**：必须按照5阶段流程系统化分析。

**规范日志搜索**：搜索日志时必须使用 [`scripts/grep_err.sh`](scripts/grep_err.sh) 脚本。

**规范输出格式**：阶段4必须将定位结论保存为JSON文件，阶段5必须检查格式正确性。

**代码级分析**：遇到算子执行问题，必须深入代码仓定位根因，不能仅依赖日志表面信息。

**详细约束请参考 [constraints.md](references/constraints.md)**

---

## 适用场景

| 问题类型 | 关键特征 | 触发条件 | 优先级 |
|----------|----------|----------|--------|
| **算子执行失败** | AICPU算子执行报错，E39999 | E39999, aicpu kernel execution failed, Compute()返回错误 | 高 |
| **算子执行超时** | AICPU算子执行超时被kill | E30008, AICPU operator execution timed out, aclrtSetOpExecuteTimeOut | 高 |
| **自定义算子加载失败** | CUST_KERNEL SO加载错误 | LoadCustAicpuSo failed, libcust_aicpu_kernels.so, dlopen error | 高 |
| **算子注册/查找失败** | 算子未注册或信息配置错误 | OpsKernelInfoStore, aicpu_kernel.json, CheckSupported failed | 高 |
| **算子性能劣化** | AICPU 算子耗时异常增大 | profiling 中目标算子的 Task Type=AI_CPU 且耗时异常 | 高 |
| **算子下发/参数构建失败** | 运行时参数构建错误 | AicpuArgsHandler, LoweringAiCpuNode, BuildCCAicpuArg failed | 中 |
| **算子精度问题** | AICPU算子计算结果不正确 | CpuKernel Compute输出与预期偏差, Eigen计算误差 | 中 |
| **同库多算子 ODR/弱符号冲突** ⭐ | 自定义算子与基线合并后出现诡异报错/析构失败/数据错位 | 共享命名空间（如 namespace aicpu）同名类型布局不同、弱符号被折叠 | 高 |

---

## 技能协作机制

本技能作为 AICPU 算子执行的专项定位技能，可由上层编排技能按 AICPU 算子类关键词匹配调度，也可由用户直接调用。本技能不调用其他子技能，独立完成 AICPU 算子问题的深度分析。

---

## 阶段1：问题确认与信息收集

**核心目标**：确认 AICPU 算子问题存在，收集必要的基础信息。

**日志组件标识**（搜索日志时按此标识定位，**优先级从高到低**）：

| 优先级 | 组件标识 | 含义 | 主要日志位置 | 诊断用途 |
|--------|---------|------|-------------|---------|
| **最高** | `[AICPU]` | AICPU算子内核 (Device侧) | `debug/device-*/` 中 | **算子内部日志，根因总在这里** |
| 高 | `[CCECPU]` | CPU调度框架 (Device侧) | `debug/device-*/` 中 | RunCpuKernel调用链、错误传播 |
| 中 | `[RUNTIME]` | Runtime层 (Host侧) | `debug/plog/` 中 | "AI CPU kernel execute failed"+kernelName |

**信息收集流程**：
1. **首先**在 `debug/device-*/` 搜 `[AICPU]` 标识 → 找到算子内部具体报错行（含源文件名:行号）
2. 然后在 `debug/device-*/` 搜 `[CCECPU]` 标识 → 确认调度框架层面的错误传播（RunCpuKernel → op_executor → event_process）
3. 提取首报错信息（含算子名、源文件、行号、错误消息）
4. 在 `[RUNTIME]` 行中确认 kernelName（确定具体算子）

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 阶段2：问题类型识别

**核心目标**：识别 AICPU 算子问题的具体类型。

| 优先级 | 问题类型 | 关键特征 | 处理策略 |
|--------|----------|----------|----------|
| 高 | 算子加载失败 | so 文件加载错误 | 分析算子路径、依赖库 |
| 高 | 算子执行失败 | 执行过程报错 | 分析算子实现、输入参数 |
| 高 | 算子执行超时 | 超时被 kill | 分析算子计算量、超时配置 |
| 高 | 算子性能劣化 | profiling 中耗时异常 | 量化对比、变量隔离、根因定位 |
| 中 | 算子精度问题 | 计算结果异常 | 分析算子逻辑、数据类型 |
| 中 | 算子注册问题 | 注册/查找失败 | 分析注册机制、算子信息 |

**识别命令**：
```bash
grep -rn "E39999\\|E30008\\|CUST_KERNEL\\|aicpu.*kernel\\|custom.*operator\\|aeCallInterface\\|LoadCustAicpuSo\\|OpsKernelInfoStore" ${log_path}/ --include="*.log" | grep -i "failed\\|error\\|timeout"
grep -rn "aicpu_launch_kernel\\|AicpuArgsHandler\\|LoweringAiCpuNode\\|BuildCCAicpuArg\\|ComputeProcess\\|CpuKernel" ${log_path}/ --include="*.log" | grep -i "failed\\|error"
```

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 阶段2.25：ODR/弱符号冲突专项检查（同库多算子合并场景）⭐

> 来自 QuantLightningIndexerV2Metadata 实战复盘：EZ1001 报错被误判为"常量变更不兼容"，实际根因是同 `aicpu` 库内 qsmla/smlq/mqsmla/li/qli 多算子在共享命名空间下定义**同名结构体但布局不同**（如 li_v2 的 SplitResult 少两个成员，fdRes 偏移 120 vs 128），隐式析构生成**弱符号（COMDAT）**被链接器按 ODR 折叠（保留字母序先链接的 li_v2 版本）→ 本算子构造用己方布局、析构走他方布局 → vector 成员错位 8 字节 → 析构失败。

**触发条件**：自定义 AICPU 算子与旧基线二进制**合并链接**（同 .so / 字母序链接顺序），共享命名空间中的同名类型。

| 检查点 | 内容 | 命令 |
|-------|------|------|
| 同名弱符号是否被折叠 | 库中同名析构/构造符号只剩一个（先链接者胜出） | `nm -C <lib>.so \| grep "类名::~"`（应出现 N 个独立符号，只有 1 个即被折叠） |
| 同命名空间同名类型横向排查 | 同库各算子头文件是否在共享命名空间定义同名 struct 且成员布局不同 | `grep -rn "namespace aicpu" <repo>/ --include="*.h"` 后对比同名 struct 定义 |
| 布局对账 | 同名结构体各算子版本的成员/偏移逐字段对比（如 fdRes 偏移 120 vs 128 = 8 字节错位） | 对照成员定义手工复算偏移 |
| COMDAT 段检查 | 折叠的 COMDAT group 归属 | `objdump -h <lib>.so` / `readelf -g <lib>.so` |

**典型信号（命中 ≥2 即强烈指向 ODR 冲突）**：
- 报错现象与可疑代码变更**对不上**（报错数值无法用常量/逻辑变更解释）
- **多算子同库共存才触发**，单算子独立运行正常
- 析构失败/vector 错位/成员偏移差几个字节的确定性错乱
- 同族算子（如 mqsmla/qsmla/smla/li/qli）共享头文件或命名空间

**修复方向**：每算子独立命名空间隔离（如 `aicpu::<op>_metadata`），隔离构造/赋值/析构符号；头文件保留兼容别名供既有调用方。

---

## 阶段2.5：AICPU 性能劣化专项分析（仅性能劣化场景）

**触发条件**：用户提供 profiling 数据，且目标 AICPU 算子存在性能劣化、耗时增加或异常波动。

**前置要求**：先阅读 [profiling_analysis.md](references/profiling_analysis.md) 和 [km_operator_performance.md](references/knowledge/km_operator_performance.md)，并将 profiling 信号关联到目标算子。

1. **确认 AICPU 归属**：使用 `op_summary` 的 `Task Type=AI_CPU`、`op_statistic` 的 `Core Type=AI_CPU`、`task_time` 的 `kernel_type=KERNEL_AICPU` 或目标算子在 `aicpu.csv` 中出现。`AI_CORE` 和 `AI_VECTOR_CORE` 不属于本专项。
2. **量化劣化程度**：优先对比同一算子在可比基线和待测环境中的 `Compute_time`、`Memcpy_time`、`Task_time`、`Dispatch_time`、`Total_time`；没有基线时，只分析多次调用的分布和趋势。
3. **隔离变量并判断方向**：分别核对硬件平台、CANN/固件版本、输入 shape/dtype 和模型数据。仅当代码路径和可比条件得到证据确认后，才能判定硬件差异或版本变更为根因。

```bash
# 确认目标算子的 AICPU 归属，并提取相关记录
grep "${target_op_name}" ${profiling_path}/mindstudio_profiler_output/op_summary_*.csv | head -3
grep "${target_op_name}" ${profiling_path}/mindstudio_profiler_output/aicpu_*.csv
```

---

## 阶段3：根因定位与代码分析

**核心目标**：深入代码仓定位 AICPU 算子问题的根因。

**分析步骤**：

1. **提取关键错误信息**：从日志中提取 AICPU 算子相关的 ERROR 信息
2. **搜索算子代码**：按下方细分路径搜索（两轮策略）
3. **定位问题代码**：找到触发错误的具体代码位置
4. **分析触发条件**：分析代码中导致问题的触发条件
5. **提取代码片段**：获取问题代码上下文

**代码搜索策略（两轮搜索）**:

```
第一轮（主路径，按以下细分路径搜索）：
  ${source_path}/opbase/                          → 搜内置算子实现(crop_and_resize/nms等)
  ${source_path}/ops-cv/                          → 搜CV域AICPU kernel
  ${source_path}/ops-transformer/                 → 搜Transformer域AICPU kernel
  ${source_path}/ge/compiler/engines/cpu_engine/  → 搜编译侧引擎(OpsKernelInfoStore/KernelInfo)
  ${source_path}/ge/runtime/v2/engine/aicpu/      → 搜运行时引擎(LoweringAiCpuNode/LaunchKernel)

第二轮（兜底，主路径匹配不上时）：
  ${source_path}/runtime/                         → 搜算子执行相关备份实现
```

**代码搜索命令**：
```bash
# 第一轮：主路径搜索
grep -rn "CpuKernel\\|Compute(CpuKernelContext\\|aeCallInterface" ${source_path}/opbase/ --include="*.cpp" --include="*.h" | head -30
grep -rn "OpsKernelInfoStore\\|KernelInfo\\|aicpu_kernel\\|CustBinHandlerManager" ${source_path}/ge/compiler/engines/cpu_engine/ --include="*.cpp" --include="*.h" | head -20
grep -rn "AicpuLaunchCCKernel\\|LoweringAiCpuNode\\|AicpuArgsHandler\\|AicpuBinHandler" ${source_path}/ge/runtime/v2/engine/aicpu/ --include="*.cpp" --include="*.h" | head -20

# 第二轮：兜底路径
grep -rn "CpuKernel\\|aeCallInterface\\|OpsKernelInfoStore" ${source_path}/runtime/ --include="*.cpp" --include="*.h" 2>/dev/null | head -20
```

**代码仓不可用处理**：如果 `source_path` 不可访问，标注"代码仓不可访问，无法定位代码位置"，置信度自动降低一档。

---

## 阶段4：定位结论输出与保存

**核心目标**：将定位结论按标准格式输出，保存为JSON文件，并返回给主技能。

**输出格式**：请参考 [io_format.md](references/io_format.md)

**保存要求**：
- 输出文件命名：`问题IDXXXX_aicpu-ops-debug.json`
- 输出文件位置：与日志目录同级
- 必须包含字段：`skill_name`, `matched`, `confidence`, `root_cause_component`, `analysis`, `evidence`
- 当 `matched=false` 时，必须包含 `recommendations` 字段
- 性能劣化场景必须包含 `degradation_metrics`，并注明基线是否可比

**输出示例**：
```json
{
  "skill_name": "aicpu-ops-debug",
  "matched": true,
  "confidence": "高",
  "root_cause_component": "AICPU",
  "analysis": "AICPU自定义算子XXX在执行时输入shape与实现不匹配",
  "evidence": [
    "2024-03-23 11:30:13 CUST_KERNEL execution failed: shape mismatch (aicpu/kernels/custom_xxx.cpp:78)",
    "input shape [1,128] not supported, expected [1,64]"
  ],
  "recommendations": [
    "检查自定义算子 XXX 的输入 shape 支持",
    "确认算子实现是否覆盖当前输入 shape"
  ]
}
```

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 阶段5：结果检查与验证

**核心目标**：验证输出JSON文件格式正确性，确保符合io_format.md要求。

**检查流程**：
1. 检查JSON文件是否包含所有必需字段
2. 检查字段值类型是否正确
3. 检查 evidence 条目是否包含具体来源
4. 如果检查失败，返回阶段4重新生成输出

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 工具集

| 手段 | 用途 | 关键配置 |
|------|------|----------|
| 日志文件 | 获取算子执行日志 | `<LOG_CONFIG>` |
| 代码仓 | 定位问题代码（按细分路径两轮搜索） | `${source_path}`（由调用方传入） |
| grep_err.sh | 规范化日志搜索 | `./scripts/grep_err.sh <日志目录>` |
| profiling CSV | 性能劣化场景量化分析 | `op_summary.csv`、`op_statistic.csv`、`aicpu.csv` |

---

**技能版本**：v1.0.0
