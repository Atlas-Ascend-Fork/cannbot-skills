# CANN 根因定位领域知识

供调查时参考。CANN（Compute Architecture for Neural Networks，昇腾 Ascend 软件栈）
的运行时分层大致为：应用 → ACL（acl* 接口）→ Runtime（rt* 接口）→ 驱动 → device。
TSCH 负责任务调度。日志里的报错往往要顺着这条链向下追。

## 一、错误分级与时间线（先做这件事）

日志里错误常常成片出现，多数是"被连累的次生错误"，真正的**根因错误**通常满足：

- **时间最早**：device/driver 侧的首个异常，往往早于上层 ACL 报错
- **级别最高**：`[FATAL]` / `[EVENT]` / `EExxxx` 错误码
- **高频源头**：`error_digest.txt` 里 `×N` 很高的，可能是刷屏的次生错误；要找到触发它的第一条

方法：

1. 在 `error_digest.txt` 找到关键错误，回到原始日志该 文件:行号
2. **向上看**该错误**之前**最近的异常/警告——根因常在那里
3. 注意跨进程/跨线程：device 侧异常（aicpu、ts）可能在另一个日志文件里，需对齐时间戳

## 二、常见故障模式与排查切入点


| 现象关键字                                     | 可能方向                                    | 源码/日志切入点                                                |
| ---------------------------------------------- | ------------------------------------------- | -------------------------------------------------------------- |
| `device exception` / `aicore` / `aicpu error`  | device 侧算子执行异常                       | 看 device 日志、task 下发记录；定位是哪个 kernel/task          |
| `stream` / `event` / `synchronize timeout`     | 流/事件同步、依赖死锁                       | stream/event 创建与 wait/record 配对；是否漏 synchronize       |
| `rtMalloc` / `memory` / `out of memory` / 泄漏 | 内存分配/释放不配对                         | rtMalloc/rtFree、内存池、allocator；统计申请与释放次数         |
| `kernel` / `launch` / `args`                   | 算子下发参数/资源                           | launch kernel 的参数、blockDim、资源限制 reslimit              |
| `callback` / `host func`                       | 回调注册/执行异常                           | callback 注册线程、回调里抛错是否被吞                          |
| `model` / `load` / `execute`                   | 模型加载/执行                               | 模型 RI、输入输出 shape/dtype 匹配                             |
| `tdt` / `channel` / `queue`                    | 数据传输通道                                | TDT channel/queue 容量、send/recv 阻塞                         |
| `context` / `device` 初始化                    | 设备/上下文未就绪                           | aclrtSetDevice / context 创建顺序                              |
| `notify` / `ipc`                               | 跨进程同步                                  | notify withpid/withoutpid 配对                                 |
| 某类计算资源任务超时/异常 +换配置后才出现      | 资源容量配置常量与芯片/运行时实际能力不匹配 | 见"六、资源容量配置核验"；搜写死的容量上限常量 vs 实际能力常量 |

> CANN 示例工程的目录划分（可作为模块地图）：`context`、`device`、`stream`、`callback`、
> `kernel`、`label`、`model_ri`、`notify`、`tdt_channel`、`tdt_queue`、
> `memory_advanced`（allocator / cache_maintenance / host_register）、`built_in_task`。

## 三、错误码与返回值

- `EExxxx` / `EWxxxx`：CANN 日志错误/警告码，是定位的强信号，直接据此 grep 源码与文档
- `ret = 0x...` 非零：rt* / acl* 接口返回码，0 为成功；非零去源码找该错误码常量定义
- `ACL_ERROR_*`：ACL 层错误枚举，名字本身即语义（如 `ACL_ERROR_INVALID_PARAM`）

## 四、顺源码追调用链的套路

1. 拿到报错里的函数名/错误码 → `grep -P "^<符号>\t" <src>/tags` 定位定义
2. 读定义，明确：在什么条件下返回这个错误？哪些前置状态会导致它？
3. 反向找调用方：`grep -rn "<函数名>(" <src>` 看谁在什么场景调用
4. 对照日志：调用发生的时间点，参数/状态是否异常
5. 收敛到"哪一步的哪个前提没满足"——这就是根因

## 五、异步操作与流间竞态（高频盲区）

CANN Runtime 中大量操作是异步的（DMA 拷贝、kernel launch、stream submit），
**异步操作提交到哪个流上**是定位概率性故障的关键。

### 5.1 UB vs PCIE args 拷贝机制差异

| 场景 | args 拷贝机制 | 是否涉及流资源 |
|------|-------------|--------------|
| **PCIE 场景** | SVM（Shared Virtual Memory）接口 | 不涉及流，主机端地址直接映射到设备 |
| **UB（Unified Buffer）场景** | 通过 `LoadArgsInfo` → H2DCopyMgr 做异步 DMA | **涉及流**，DMA 提交到特定 stream |

**关键认知**：PCIE 场景的 args 拷贝不涉及流资源，因此不存在流间竞态问题。UB 场景的 args 拷贝是异步 DMA 操作，如果拷贝和消费操作不在同一个流上，就存在竞态风险。

### 5.2 Capture 模式下的双流问题

在 aclgraph（stream capture/execute）场景下，代码中存在两个关键 stream 变量：

| 变量 | 含义 | Capture 模式下的指向 |
|------|------|-------------------|
| `stm` / `davidStm` | 用户传入的单算子流 | 始终指向原始用户流 |
| `dstStm` | `AllocTaskInfoForCapture` 后的实际任务目标流 | 被修改为 capture 内部流 |

**典型 bug 模式**：args 拷贝用 `davidStm`（单算子流），任务发送用 `dstStm`（capture 流）→ 两个流之间 WQE 无法保序 → 概率性 args 拷贝未完成就执行任务 → 内核参数为零或无效。

### 5.3 异步操作追踪清单

当代码出现以下操作时，必须追踪其**流归属**：
- `LoadArgsInfo` / `H2DCopyMgr::CopyAsync`：DMA 拷贝提交到哪个流？
- `rtKernelLaunch` / `DavidSendTask`：kernel 任务发送到哪个流？
- `rtMemcpy` / `rtMemset`（异步版本）：异步内存操作在哪个流上？
- `rtStreamSynchronize`：同步的是哪个流？

### 5.4 "参数为零"的两种解释

当 plog 显示内核参数全为零时（如 `args(0 to N) after execute: 0, 0, 0`），有两种可能：

1. **拷贝被跳过**（确定性）：某个条件判断导致 args 从未被写入设备端 buffer → 每次都失败
2. **拷贝未完成**（概率性）：异步 DMA 拷贝和任务执行在不同流上，无保序 → 概率性失败

区分方法：看故障是否可稳定复现。若概率性出现，优先考虑解释 2。

### 5.5 日志信号与排查桥接

当 plog 中出现以下**组合信号**时，应立即触发对 capture 双流问题的排查：

**信号组合**：
1. `args(0 to N) after execute: 0, 0, 0` —— kernel args 全零
2. `stream_id` 与 `report_stream_id` 不一致（如 301 vs 199）—— 表明实际执行流与上报流不同
3. 用例代码或 plog 中出现 `rtStreamBeginCapture` / `rtStreamEndCapture` / `rtModelExecute` —— capture/aclgraph 场景确认
4. 故障 kernel 执行在 model execute 回放阶段（非 capture 前预执行）

**排查步骤**：
1. 从 plog 的 `Real fault task` 行获取 `stream_id`（实际执行流）和 `report_stream_id`（上报流）
2. 在 runtime `launch/*.cc` 中搜索故障 kernel 对应的 launch 函数
3. 检查函数中 `dstStm` 变量的赋值链（从 `AllocTaskInfoForCapture` 到使用）
4. 检查 `LoadArgsInfo` 是否使用了与 `DavidSendTask` 相同的 stream 变量
5. 若不一致，确认 capture 模式下 `dstStm` 被重定向到 capture 内部流，而 `davidStm`（原始用户流）未变

**关键 grep 命令**：
- `grep -rn "LoadArgsInfo" src/runtime/feature/src/launch/` —— 定位所有 args 加载点
- `grep -rn "davidStm" src/runtime/feature/src/launch/` —— 检查哪些函数使用了原始用户流
- `grep -rn "AllocTaskInfoForCapture" src/runtime/feature/src/launch/` —— 定位 capture 流分叉点
- `grep -rn "dstStm" src/runtime/feature/src/launch/` —— 检查 capture 内部流的使用范围

## 六、资源容量配置核验（换配置后才出现的资源超时类故障）

当 device 侧调度/加速器固件报"某类计算资源任务超时或异常中断"（如 AICPU/AICore/CPU 任务 timeout、加速器 task timeout 中断），且故障在**换芯片配置/换 die 拓扑/开超线程/新部署模式/新需求适配后**才出现时，应优先核验"资源容量上限常量"与"芯片/运行时实际能力常量"是否一致。此类缺陷常在"使能资源数 ≤ 写死值"的旧配置下长期潜伏，在"使能资源数 > 写死值"的新配置下才暴露——因此遇到"换配置/换拓扑后才出现的资源超时类故障"，应把"容量常量是否随配置同步更新"列为首批核验项。

### 6.1 日志侧"数量"信号

故障现场出现以下任一信号时，触发配置核验：

1. 异常打印的资源索引（CPU id / 池 id / 队列 id / 调度 id）出现**大于某个小整数（常见 8）的编号**。
2. 使能位图（`*_enable_status`、`*_own_bitmap`、`*_bit_map`）的置位比特**越过该小整数的位数**。
3. DFX 打印的 `id[0..N]` 序列在**某个小整数处戛然而止**，而位图证据显示系统实际使能了更多资源（打印截断本身就是"配置上限写死"的体现）。
4. 问题描述含配置上下文（如 2auk/超线程/A55/新部署/多 die/新拓扑）——这是根因线索，不是背景噪音。

### 6.2 代码侧核验

1. 在调度/检测/恢复/DFX 打印模块中搜按资源索引遍历的循环（`for (i = 0; i < <某上限常量>; i++)`），记录每个循环的**上限常量**及其所在路径（检测 / 恢复 / kill / 位图清理 / DFX 打印 / 越界保护）。
2. 在同模块及同平台定义头中搜该资源的硬件能力/掩码/调度器最大数类常量（名字常带 `MAX_NUM`、`MASK`、`SCHE_*_MAX`、`*_CAPABILITY`，或注释里写"16-2 reserved""0~15"等），记录其数值。
3. 核验判据：
   - "检测/恢复路径用的上限" **小于**"硬件能力/掩码位数/调度器上限" → 高编号资源处于**不检测、不恢复盲区**，一旦其上任务 hang 即爆超时，且 DFX 打印系统性缺失高编号现场。
   - **同模块内不同路径**对同一物理量用了**不一致的容量常量** → 几乎必有一侧是写死遗留值，高置信根因候选。
4. 反推口诀：异常打印停在 N、但位图/编号证据显示系统使能了 >N 的资源 → 把 N 那个写死的上限常量换成"运行时实际能力常量"，几乎就是修复方向。

### 6.3 结论纪律

区分"已证实"（容量常量写死值、同模块矛盾、日志位图/打印截断）与"待验证"（该不一致触发硬件问题的具体微观机理——通常需芯片侧资源管理细节或修复方说明，日志/源码不足时不要编造）。不要把这类故障误判为"算子偶发慢"或"调度资源泄漏"——这两者是不能解释"为什么旧配置不爆、换配置才爆"的。

## 七、下结论的纪律

- 每个论断都要有据：指向具体日志行（文件:行号）或代码位置（文件:行号）
- 区分"已证实"与"推测"，给出置信度
- 信息不足时说明还需要什么（更完整日志？复现步骤？device 侧日志？），不要硬编根因

