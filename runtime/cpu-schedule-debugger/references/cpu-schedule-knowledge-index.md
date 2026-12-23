# CPU Schedule 调度框架知识库索引

## 模块架构

### 代码仓路径映射

| 代码仓标识 | 实际路径 | 说明 |
|-----------|---------|------|
| `runtime/src/tsd` | Host侧TSD Client | 框架通过此库与device侧通信 |
| `runtime/src/aicpu_sched` | AICPU调度执行体 | 被打包为so发到device侧执行 |
| `runtime/src/queue_schedule` | Queue调度器 | 队列调度服务 |
| `${source_path}/runtime/aicpu_device` | AICPU Device备用路径 | 主路径匹配不上时的fallback搜索路径 |

### 代码搜索策略

调度框架代码散布在多个独立路径中，采用两轮搜索策略：

1. **第一轮（主路径）**：按上表前3个主路径分别搜索
2. **第二轮（兜底）**：在 `${source_path}/runtime/aicpu_device` 中搜索同名模块

搜索时按以下细分路径配置：
- `aicpu-tsd`: `runtime/src/tsd`
- `aicpu-sched`: `runtime/src/aicpu_sched`
- `aicpu-queue`: `runtime/src/queue_schedule`
- `aicpu-device`: `${source_path}/runtime/aicpu_device`（兜底）

### Host侧核心模块 (runtime/src/tsd/)

| 模块名称 | 关键类 | 说明 |
|----------|--------|------|
| TSD Client API | - | 公共TSD客户端入口 |
| ClientManager | `ClientManager` | 管理Open/Close/InitQs |
| ProcessModeManager | `ProcessModeManager` | 多进程模式，通过HDC与device通信 |
| PackageWorker | `PackageWorker` | SO包加载管理 |
| HDC Client | `HdcClient` | Host-Device通信客户端 |

### AICPU调度执行模块 (runtime/src/aicpu_sched/)

| 模块名称 | 关键类 | 说明 |
|----------|--------|------|
| ComputeProcess | `ComputeProcess` | AICPU计算进程主入口 |
| ThreadPool | `ThreadPool` | 工作线程池 |
| Kernel执行引擎 | `aeCallInterface` | 核函数SO加载和调用接口 |

### 常见错误码

| 错误码 | 含义 | 可能原因 | 修复建议 |
|--------|------|---------|---------|
| E30003 | 启动的NN进程数量超限 | 进程数超过限制 | 退出训练后重试 |
| E30005 | 连接device失败 | 心跳丢失/通道断开 | 重启device |
| E30006 | OPP校验失败 | AICPU OPP被篡改/ECC错误 | 安装正确的OPP |
| E30007 | Cgroup加入失败 | Cgroup配置不正确 | 联系技术支持 |
| E30008 | AICPU算子执行超时 | 算子逻辑耗时过长 | 调整超时配置/优化算子 |
| E30009 | 包校验失败 | 签名类型与验签模式不匹配 | 修改验签配置 |
| E39004 | AICPU调度器初始化异常 | 内部处理异常 | 联系技术支持 |
| E39006 | 发送OPP到device失败 | HDC链路故障 | 联系技术支持 |
| E39007 | 子进程启动超时 | 启动失败/HDC故障 | 联系技术支持 |
| E39010 | Cgroup加入失败 | Cgroup配置不正确 | 联系技术支持 |
| E39011 | 加载包失败 | Cgroup配置不正确 | 联系技术支持 |
| EM9001 | 加入共享内存组失败 | 进程未加入组 | 联系技术支持 |
| EM9002 | QueueSchedule初始化失败 | 内部异常 | 联系技术支持 |

## 日志路径与组件标识

### 组件标识规范

| 组件标识 | 含义 | 出现位置 | 用途 |
|---------|------|---------|------|
| `[TDT]` | Host+Device TSD 模块 | `run/plog/` 中 | 调度初始化、包加载、TsdOpen流程 |
| `[CCECPU]` | CPU调度框架 (Device侧) | `run/device-*/`、`debug/device-*/` 中 | aicpu_scheduler进程 |
| `[TSCH]` | 硬件任务调度器 | device dump `ts.log` 中 | **仅辅助参考** |
| `[AICPU]` | AICPU算子内核 (Device侧) | `debug/device-*/` 中 | 算子内部日志（不属于本skill） |

## 典型诊断案例

### 案例: H2D包验签失败

**根因**: 包签名类型(Huawei)与设备验签模式(Only User)不匹配 → E30009 → TsdOpen全链路失败

**修复**: 修改设备验签配置为 **Huawei or Community(5)**

## 先验知识地图索引

> Agent 在阶段 2 识别具体问题类型后，应先查阅对应知识地图获得诊断路径；最终结论仍须由日志和代码证据支撑。

| 问题场景 | 知识地图 | 诊断要点 |
|----------|----------|----------|
| QueueSchedule 服务理解 | [knowledge/km_queue_schedule_overview.md](knowledge/km_queue_schedule_overview.md) | DgwClient API、调度核心状态机、跨 device 通信 |
| QueueSchedule 错误日志排查 | [knowledge/km_queue_schedule_error_troubleshooting.md](knowledge/km_queue_schedule_error_troubleshooting.md) | 模块日志关键词、触发条件、排查步骤、决策树 |
| AICPU 分裂算子（ParallelFor） | [knowledge/km_aicpu_split_operator.md](knowledge/km_aicpu_split_operator.md) | 分裂执行链路、快速诊断、现象速查和日志关联 |
| DataDump 功能 | [knowledge/km_aicpu_datadump.md](knowledge/km_aicpu_datadump.md) | 静态/动态 shape dump 流程、core/crash 风险和 proto 结构 |
| AICPU Profiling 机制 | [knowledge/km_aicpu_profiling.md](knowledge/km_aicpu_profiling.md) | 数据结构、时间戳、采集时序、字段溯源和上报路径 |
| TsdOpen 包加载流程 | [knowledge/km_tsdopen_package_loading.md](knowledge/km_tsdopen_package_loading.md) | 包验签、HDC 消息、端到端加载流程和故障场景 |
