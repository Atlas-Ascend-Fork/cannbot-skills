# OPS AICPU 算子知识库索引

## 模块架构

### 代码仓路径映射

| 代码仓标识 | 实际路径 | 说明 |
|-----------|---------|------|
| `${source_path}/opbase/` | 内置AICPU算子实现 | 100+个内置kernel |
| `${source_path}/ops-cv/` | CV域AICPU kernel | CV域算子 |
| `${source_path}/ops-transformer/` | Transformer域AICPU kernel | Transformer域算子 |
| `${source_path}/ge/compiler/engines/cpu_engine/` | 编译侧AICPU引擎 | 算子注册/编译 |
| `${source_path}/ge/runtime/v2/engine/aicpu/` | 运行时AICPU引擎 | 算子下发/调度/执行 |
| `${source_path}/runtime/` | AICPU Device备用路径 | fallback搜索路径 |

### 代码搜索策略

AICPU算子代码散布在多个路径，采用两轮搜索策略：

1. **第一轮（主路径）**：按上表前5个主路径分别搜索
2. **第二轮（兜底）**：在 `${source_path}/runtime/` 中搜索

细分路径配置如下：
- `aicpu-ops-built-in`: `${source_path}/opbase/`
- `aicpu-ops-cv`: `${source_path}/ops-cv/`
- `aicpu-ops-transformer`: `${source_path}/ops-transformer/`
- `aicpu-cpu-engine`: `${source_path}/ge/compiler/engines/cpu_engine/`
- `aicpu-runtime-engine`: `${source_path}/ge/runtime/v2/engine/aicpu/`
- `aicpu-device`: `${source_path}/runtime/`（兜底）

### AICPU算子生命周期

```
1. 注册: aicpu_kernel.json → OpsKernelInfoStore → GE引擎可见
2. 编译: GE → AicpuEngine → AicpuKernelBuilder → TaskDef
3. 下发: LoweringAiCpuNode() → Tf/CC/Host三种lowering
4. 执行: aeCallInterface() → kernel SO的Compute(CpuKernelContext&)
```

## 常见错误码

| 错误码 | 含义 | 可能原因 | 修复建议 |
|--------|------|---------|---------|
| E39999 | AICPU算子执行通用错误 | 算子内部报错/输入参数异常 | 检查算子输入/查看算子实现日志 |
| E30008 | AICPU算子执行超时 | 算子逻辑耗时过长/shape过大 | 优化算子/调整aclrtSetOpExecuteTimeOut |

## 日志路径与组件标识

| 组件标识 | 含义 | 出现位置 | 用途 |
|---------|------|---------|------|
| `[AICPU]` | AICPU算子内核 (Device侧) | `debug/device-*/` 中 | **算子内部日志，根因总在这里** |
| `[CCECPU]` | CPU调度框架 (Device侧) | `run/device-*/`、`debug/device-*/` 中 | 算子执行结果上报链 |
| `[TDT]` | Host+Device TSD 模块 | `run/plog/` 中 | 调度初始化（由 cpu-schedule-debugger 技能定位） |

### 算子执行错误传播路径

```
[AICPU] 算子内部校验失败 (源文件:行号)
  → [CCECPU] RunCpuKernel failed
    → [CCECPU] Aicpu cust engine process failed
      → [RUNTIME] AI CPU kernel execute failed, kernelName=XXX
        → [GE] Run graph failed
```

## 先验知识地图索引

> Agent 在阶段 2 识别具体问题类型后，应先查阅对应知识地图获得诊断路径；最终结论仍须由日志和代码证据支撑。

| 问题场景 | 知识地图 | 诊断要点 |
|----------|----------|----------|
| aclnn 接口失败或参数校验失败 | [knowledge/km_aclnn_aicpu_boundary.md](knowledge/km_aclnn_aicpu_boundary.md) | op_api、opbase task、custom registry、opapi 打包和契约定界 |
| Custom AICPU 图模式不识别 | [knowledge/km_custom_aicpu_boundary.md](knowledge/km_custom_aicpu_boundary.md) | custom package、GE compiler、TaskDef/ext_info、GE runtime 和 DFX |
| 引擎选择失败或 unsupported | [knowledge/km_engine_selection.md](knowledge/km_engine_selection.md) | 信息库配置、before/after infer、infershape 代码审查 |
| Constant Folding 优化问题 | [knowledge/km_constant_folding.md](knowledge/km_constant_folding.md) | CpuKernelRegister 单例、TransData groups 属性 |
| 算子性能劣化 | [knowledge/km_operator_performance.md](knowledge/km_operator_performance.md) | 硬件/软件/数据变量隔离和结论判定矩阵 |
| 算子精度问题 | [knowledge/km_operator_precision.md](knowledge/km_operator_precision.md) | 场景识别、环境信息、常见根因和决策树 |
| 性能 profiling 解读 | [profiling_analysis.md](profiling_analysis.md) | AICPU CSV 解读、引擎定界和劣化量化 |

### 从日志确认算子是否为 AICPU

仅当可将信号关联到目标算子时，以下任一信号可确认 AICPU 归属：

| 方法 | 日志或 profiling 信号 |
|------|-----------------------|
| 图模式编译期引擎分配 | `Assign composite engine` 且为 `DNN_VM_AICPU` 或 `DNN_VM_AICPU_ASCEND` |
| ACLNN 模式函数名 | `Entering function` 且为 `AiCpu` |
| 图模式 kernel library 分配 | `kernel_lib aicpu_ascend_kernel` 或 `aicpu_tf_kernel` |
| 运行时 kernel 启动 | `StreamLaunchCpuKernel` |
| Profiling | `Task Type=AI_CPU`、`kernel_type=KERNEL_AICPU`，或 `aicpu.csv` 含目标算子 |

`Task Type=AI_CORE` 或 `AI_VECTOR_CORE` 表明该 profiling 记录不应按 AICPU 算子处理。

## 典型诊断案例

### 案例: CropAndResize算子输入校验失败

**根因**: box_index[0]=1 超出合法范围[0, batch_size=1) → `crop_and_resize_aicpu.cpp:352`

**修复**: 修正输入数据，使box_index[0]=0
