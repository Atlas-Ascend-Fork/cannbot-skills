---
name: cpu-schedule-debugger
description: 定位 CPU 调度框架相关问题。触发场景包括：调度超时、资源分配异常、tsd 初始化失败等调度框架问题。
tags: [aicpu, schedule, tsd, cpu-schedule]
---

# Debug CPU Schedule 调度框架问题定位技能

> 本技能用于CPU调度框架问题专项定位。采用三层信息架构：概览层→详细层→参考层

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
| **知识库索引** | [references/cpu-schedule-knowledge-index.md](references/cpu-schedule-knowledge-index.md) | 调度框架模块架构、代码仓路径索引、知识地图索引 |

### 先验知识库参考（知识地图）

> Agent 在进入根因定位前，应按已识别的问题类型查阅对应知识地图；知识地图用于补充诊断路径，不替代日志证据和代码验证。

| 问题类型 | 知识地图文件 | 关键内容 |
|----------|--------------|----------|
| **QueueSchedule 服务理解** | [references/knowledge/km_queue_schedule_overview.md](references/knowledge/km_queue_schedule_overview.md) | DgwClient API、调度核心状态机、跨 device 通信 |
| **QueueSchedule 错误日志排查** | [references/knowledge/km_queue_schedule_error_troubleshooting.md](references/knowledge/km_queue_schedule_error_troubleshooting.md) | 模块日志关键词、触发条件、排查步骤、决策树 |
| **AICPU 分裂算子（ParallelFor）** | [references/knowledge/km_aicpu_split_operator.md](references/knowledge/km_aicpu_split_operator.md) | 分裂执行链路、快速诊断、现象速查和日志关联 |
| **DataDump 功能** | [references/knowledge/km_aicpu_datadump.md](references/knowledge/km_aicpu_datadump.md) | 静态/动态 shape dump 流程、core/crash 风险、proto 结构 |
| **AICPU Profiling 机制** | [references/knowledge/km_aicpu_profiling.md](references/knowledge/km_aicpu_profiling.md) | 数据结构、时间戳、采集时序、字段溯源和上报路径 |
| **TsdOpen 包加载流程** | [references/knowledge/km_tsdopen_package_loading.md](references/knowledge/km_tsdopen_package_loading.md) | 包验签、HDC 消息、端到端加载流程和故障场景 |

---

## 核心原则

**禁止盲目分析**：必须按照5阶段流程系统化分析。

**规范日志搜索**：搜索日志时必须使用 [`scripts/grep_err.sh`](scripts/grep_err.sh) 脚本。

**规范输出格式**：阶段4必须将定位结论保存为JSON文件，阶段5必须检查格式正确性。

**代码级分析**：遇到调度框架问题，必须深入代码仓定位根因，不能仅依赖日志表面信息。

**详细约束请参考 [constraints.md](references/constraints.md)**

---

## 适用场景

| 问题类型 | 关键特征 | 触发条件 | 优先级 |
|----------|----------|----------|--------|
| **子进程启动/管理失败** | AICPU/QueueSchedule子进程启动失败 | E39007, E39011, Subprocess_Startup_Timeout | 高 |
| **Device连接/HDC通信失败** | host-device通信断开 | E30005, E39006, E39009, Device_Connection_Failure, HDC | 高 |
| **进程数超限/Cgroup失败** | 调度资源/Cgroup配置问题 | E30003, E30007, E39010, Cgroup_Add_Failure | 高 |
| **包校验/OPP加载失败** | AICPU OPP包校验或加载错误 | E30006, E30009, E39008, Package_Error, Verify | 高 |
| **QueueSchedule初始化失败** | 队列调度服务启动异常 | EM9001, EM9002, Queue_Scheduler_Init_Failed | 高 |
| **调度策略/执行问题** | 调度决策异常但不涉及具体算子 | schedule failed, 调度失败, 资源分配异常 | 中 |

---

## 技能协作机制

本技能作为 CPU 调度框架的专项定位技能，可由上层编排技能按调度框架类关键词匹配调度，也可由用户直接调用。本技能不调用其他子技能，独立完成调度框架问题的深度分析。

---

## 阶段1：问题确认与信息收集

**核心目标**：确认 CPU 调度框架问题存在，收集必要的基础信息。

**日志组件标识**（搜索日志时按此标识定位）：

| 组件标识 | 含义 | 主要日志位置 |
|---------|------|-------------|
| `[TDT]` | Host+Device TSD 模块 | `run/plog/` 中，包加载/TsdOpen流程；Device侧也有TDT日志 |
| `[CCECPU]` | CPU调度框架 (Device侧) | `run/device-*/`、`debug/device-*/` 中 |
| `[TSCH]` | 硬件任务调度器 (Device侧) | device dump的 `log/ts.log` 中（仅辅助参考，不作为诊断证据） |

**信息收集流程**：
1. 在 `run/plog/` 搜 `[TDT]` 标识 → 确认TsdOpen/包加载是否成功
2. 在 `debug/device-*/` 搜 `[CCECPU]` 标识 → 确认调度框架执行状态
3. 提取首报错信息（含时间戳、错误码、源文件行号）
4. 收集环境信息（芯片型号、CANN版本、设备验签配置）

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 阶段2：问题类型识别

**核心目标**：识别 CPU 调度框架问题的具体类型。

| 优先级 | 问题类型 | 关键特征 | 处理策略 |
|--------|----------|----------|----------|
| 高 | 调度初始化失败 | tsd 初始化阶段报错 | 分析初始化流程、环境配置 |
| 高 | 调度超时 | 任务等待超时 | 分析调度队列状态、超时配置 |
| 高 | 资源分配异常 | 资源分配失败或冲突 | 分析资源池状态、分配策略 |
| 中 | 调度策略错误 | 调度决策与预期不符 | 分析调度策略配置、负载情况 |

**识别命令**：
```bash
grep -rn "tsd\\|E3[0-9]{4}\\|EM9[0-9]{3}" ${log_path}/ --include="*.log" | grep -i "failed\\|error\\|timeout\\|abnormal"
grep -rn "aicpu.*sched\\|queue_schedule\\|SubprocessAicpu\\|Cgroup" ${log_path}/ --include="*.log" | grep -i "failed\\|error\\|timeout"
```

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 阶段3：根因定位与代码分析

**核心目标**：深入代码仓定位调度框架问题的根因。

**分析步骤**：

1. **提取关键错误信息**：从日志中提取调度相关的 ERROR 信息
2. **搜索调度框架代码**：按下方细分路径搜索（两轮策略）
3. **定位问题代码**：找到触发错误的具体代码位置
4. **分析触发条件**：分析代码中导致问题的触发条件
5. **提取代码片段**：获取问题代码上下文

**代码搜索策略（两轮搜索）**:

```
第一轮（主路径，按以下细分路径搜索）：
  ${source_path}/runtime/src/tsd            → 搜 tsdclient/ProcessModeManager/PackageWorker/HdcClient
  ${source_path}/runtime/src/aicpu_sched    → 搜 ComputeProcess/ThreadPool/EventProcess/aeCallInterface
  ${source_path}/runtime/src/queue_schedule → 搜 BqsServer/QueueSchedule/QueueManager/DynamicSchedMgr

第二轮（兜底，主路径匹配不上时）：
  ${source_path}/runtime/                   → 搜 SubprocessManager/QsManager/EventServer
```

**代码搜索命令**：
```bash
# 第一轮：主路径搜索
grep -rn "ClientManager\\|ProcessModeManager\\|PackageWorker\\|HdcClient\\|cms verify\\|certType\\|verifyFlag" ${source_path}/runtime/src/tsd/ --include="*.cpp" --include="*.h"
grep -rn "SubprocessManager\\|SubprocessAicpu\\|QsManager\\|EventServer" ${source_path}/runtime/src/tsd/ --include="*.cpp" --include="*.h"
grep -rn "ComputeProcess\\|ThreadPool\\|AicpuEventProcess\\|aeCallInterface\\|aicpusd_" ${source_path}/runtime/src/aicpu_sched/ --include="*.cpp" --include="*.h"
grep -rn "BqsServer\\|QueueSchedule\\|QueueManager\\|DynamicSchedMgr\\|EM9001\\|EM9002" ${source_path}/runtime/src/queue_schedule/ --include="*.cpp" --include="*.h"
grep -rn "E3[0-9]\\{4\\}\\|EM9[0-9]\\{3\\}" ${source_path}/runtime/src/ --include="*.cpp" --include="*.h" | head -30

# 第二轮：兜底路径（仅主路径未匹配时执行）
grep -rn "ComputeProcess\\|QueueSchedule\\|BqsServer" ${source_path}/runtime/ --include="*.cpp" --include="*.h" 2>/dev/null | head -20
```

**代码仓不可用处理**：如果 `source_path` 不可访问，标注"代码仓不可访问，无法定位代码位置"，置信度自动降低一档。

---

## 阶段4：定位结论输出与保存

**核心目标**：将定位结论按标准格式输出，保存为JSON文件，并返回给主技能。

**输出格式**：请参考 [io_format.md](references/io_format.md)

**保存要求**：
- 输出文件命名：`问题IDXXXX_cpu-schedule-debugger.json`（其中问题IDXXXX为问题ID）
- 输出文件位置：与日志目录同级
- 必须包含字段：`skill_name`, `matched`, `confidence`, `root_cause_component`, `analysis`, `evidence`
- 当 `matched=false` 时，必须包含 `recommendations` 字段

**输出示例**：
```json
{
  "skill_name": "cpu-schedule-debugger",
  "matched": true,
  "confidence": "高",
  "root_cause_component": "AICPU",
  "analysis": "AICPU调度初始化失败，环境变量XXX未正确配置",
  "evidence": [
    "2024-03-23 11:30:13 aicpu_sched init failed (aicpu_sched/src/sched_init.cpp:123)",
    "environment variable XXX is not set"
  ],
  "recommendations": [
    "检查环境变量 XXX 是否正确配置",
    "确认 CANN 版本与固件版本兼容"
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

**检查内容**：
- 必需字段存在性验证（skill_name, matched, confidence, root_cause_component, analysis, evidence）
- evidence 条目格式验证（含文件路径或日志来源）
- 当 matched=false 时，recommendations 字段必须存在
- JSON 语法正确性验证

**检查清单请参考 [checklist.md](references/checklist.md)**

---

## 工具集

| 手段 | 用途 | 关键配置 |
|------|------|----------|
| 日志文件 | 获取调度框架执行日志 | `<LOG_CONFIG>` |
| 代码仓 | 定位问题代码（按细分路径两轮搜索） | `${source_path}`（由调用方传入） |
| grep_err.sh | 规范化日志搜索 | `./scripts/grep_err.sh <日志目录>` |

---

**技能版本**：v1.0.0
