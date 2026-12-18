# AICPU Profiling 知识地图

## 1. 源码文件概览

| 文件 | 行数 | 职责 |
|------|------|------|
| `aicpu_prof.h` | 229 | ProfilingAdp 单例、ProfMessageCount 计数器、C 接口声明 |
| `profiling_adp.cc` | ~800 | ProfMessage 构造/析构（RAII 发送）、时间戳获取、数据上报 |
| `prof_so_manager.h` | 60 | 动态 SO 加载管理器（libprofapi.so / libascend_devprof.so） |
| `prof_so_manager.cpp` | 150 | dlopen/dlsym 加载 profiling SO 中的函数 |
| `aicpusd_util.h` | 130 | `SetProfData()` — 从调度器填充 ProfMessage 所有字段 |
| `aicpusd_event_process.cpp` | ~800 | 调度器事件处理：创建 ProfMessage、执行 kernel、调用 SetProfData |
| `aicpusd_event_manager.cpp` | ~730 | KFC kernel 调度路径中的 profiling 数据采集 |
| `ae_kernel_lib_aicpu_kfc.cpp` | 203 | KFC kernel 执行包装：捕获 runStartTime/runEndTime |
| `ae_kernel_lib_aicpu.cc` | ~180 | 标准 CPU kernel 执行包装：捕获 runStartTime/runEndTime |
| `aicpu_tf_kernel.cc` | ~460 | TF kernel 执行入口：SetProfMessageRunEnd |
| `aicpu_kernel_and_device.cc` | ~490 | TF kernel Run：捕获 computeStartTime/memcpyStartTime/memcpyEndTime |
| `profiling_adp.h` (inc/) | 603 | ProfMessage 类完整声明、SetXXX 链式调用接口 |

所有文件均位于 `ace/execfwk/aicpu_device/` 目录树下。

---

## 2. 核心数据结构

### 2.1 MsprofAicpuProfData（最终上报结构体）

源码位置: `oam-tools/oam-tools/src/msprof/inc/toolchain/prof_common.h:332-361`

```
MsprofAicpuProfData (96 字节 + reserve)
├── magicNumber    : uint16_t = 0x5A5A (MSPROF_DATA_HEAD_MAGIC_NUM)
├── dataTag        : uint16_t = 60     (MSPROF_AICPU_DATA_TAG)
├── streamId       : uint16_t          ← HWTS SQE stream ID
├── taskId         : uint16_t          ← HWTS SQE task ID
├── runStartTime   : uint64_t          ← kernel 执行开始时刻（微秒）
├── runStartTick   : uint64_t          ← kernel 执行开始时刻（ARM cntvct_el0）
├── computeStartTime : uint64_t        ← kernel Compute 开始时刻（微秒，仅 TF kernel）
├── memcpyStartTime  : uint64_t        ← 输出数据拷贝开始时刻（微秒，仅 TF kernel）
├── memcpyEndTime    : uint64_t        ← 输出数据拷贝结束时刻（微秒，仅 TF kernel）
├── runEndTime     : uint64_t          ← kernel 执行结束时刻（微秒）
├── runEndTick     : uint64_t          ← kernel 执行结束时刻（ARM cntvct_el0）
├── threadId       : uint32_t          ← AICPU worker 线程索引
├── deviceId       : uint32_t          ← NPU 设备 ID
├── submitTick     : uint64_t          ← 驱动提交时刻（ARM cntvct_el0）
├── scheduleTick   : uint64_t          ← TS 调度时刻（ARM cntvct_el0）
├── tickBeforeRun  : uint64_t          ← kernel 执行前瞬间（ARM cntvct_el0）
├── tickAfterRun   : uint64_t          ← kernel 执行后瞬间（ARM cntvct_el0）
├── kernelType     : uint32_t          ← kernel 类型枚举
├── dispatchTime   : uint32_t          ← 调度耗时（微秒）= (tickBeforeRun - submitTick) × 1e6 / tickFreq
├── totalTime      : uint32_t          ← 总耗时（微秒）= (tickAfterRun - submitTick) × 1e6 / tickFreq
├── fftsThreadId   : uint16_t          ← FFTS 线程 ID（保留字段，当前未设置）
├── version        : uint8_t = 0       ← 版本号 (AICPU_PROF_VERSION)
└── reserve[9]     : uint8_t           ← 预留字节
```

### 2.2 aicpuProfContext_t（调度器传递给 kernel 的中间上下文）

源码位置: `inc/aicpu/aicpu_schedule/aicpu_sharder/aicpu_context.h:28-33`

```
aicpuProfContext_t (通过 TLS 在调度器和 kernel 之间传递)
├── tickBeforeRun   : uint64_t    ← 调度器在执行 kernel 前采集的 tick
├── drvSubmitTick   : uint64_t    ← 驱动层提交时间戳（来自 HWTS 事件）
├── drvSchedTick    : uint64_t    ← TS 调度器调度时间戳（来自 HWTS 事件）
└── kernelType      : uint32_t    ← kernel 类型（来自 HWTS 事件）
```

### 2.3 ProfIdentity（调度器标识信息）

源码位置: `aicpu_schedule/common/aicpusd_util.h:76-81`

```
ProfIdentity
├── taskId      : uint64_t   ← 任务 ID
├── streamId    : uint64_t   ← 流 ID
├── threadIndex : uint32_t   ← AICPU worker 线程索引
└── deviceId    : uint32_t   ← 设备 ID
```

### 2.4 ProfMessage（RAII 包装器）

源码位置: `inc/aicpu/aicpu_prof/profiling_adp.h:439-603`

```
ProfMessage : public std::basic_ostringstream<char_t>
├── tag_      : const char_t*     ← "AICPU" / "DP"
├── sendData_ : ProfData (union)
│   ├── aicpuProfData  : MsprofAicpuProfData   ← tag="AICPU" 时使用
│   └── dPProfData     : MsprofDpProfData      ← tag="DP" 时使用
├── 构造函数: memset 清零 sendData_；tag="DP" 时设置初始时间戳
└── 析构函数: 自动调用 SendToProfilingForSimplify() 上报数据（RAII）
```

链式 Set 方法 (每个返回 `this` 指针):

| 方法 | 行号 | 目标字段 |
|------|------|---------|
| `SetAicpuMagicNumber(uint16_t)` | 443 | `magicNumber` |
| `SetAicpuDataTag(uint16_t)` | 448 | `dataTag` |
| `SetStreamId(uint16_t)` | 453 | `streamId` |
| `SetTaskId(uint16_t)` | 458 | `taskId` |
| `SetRunStartTime(uint64_t)` | 463 | `runStartTime` |
| `SetRunStartTick(uint64_t)` | 468 | `runStartTick` |
| `SetComputeStartTime(uint64_t)` | 473 | `computeStartTime` |
| `SetMemcpyStartTime(uint64_t)` | 478 | `memcpyStartTime` |
| `SetMemcpyEndTime(uint64_t)` | 483 | `memcpyEndTime` |
| `SetRunEndTime(uint64_t)` | 488 | `runEndTime` |
| `SetRunEndTick(uint64_t)` | 493 | `runEndTick` |
| `SetThreadId(uint32_t)` | 498 | `threadId` |
| `SetDeviceId(uint32_t)` | 503 | `deviceId` |
| `SetKernelType(uint32_t)` | 508 | `kernelType` |
| `SetSubmitTick(uint64_t)` | 513 | `submitTick` |
| `SetScheduleTick(uint64_t)` | 518 | `scheduleTick` |
| `SetTickBeforeRun(uint64_t)` | 523 | `tickBeforeRun` |
| `SetTickAfterRun(uint64_t)` | 528 | `tickAfterRun` |
| `SetDispatchTime(uint32_t)` | 533 | `dispatchTime` |
| `SetTotalTime(uint32_t)` | 538 | `totalTime` |
| `SetFFTSThreadId(uint16_t)` | 543 | `fftsThreadId` |
| `SetVersion(uint8_t)` | 548 | `version` |

---

## 3. 时间戳获取机制

### 3.1 底层硬件计数器（仅在 AICPU 上运行时有效）

源码位置: `profiling_adp.cc:28-36`

```cpp
#ifdef RUN_ON_AICPU
inline void AsmCntvc(uint64_t &cntvct) {
    asm volatile("mrs %0, cntvct_el0" : "=r" (cntvct));  // 读取 ARM 系统计数器
}
inline void AsmCntfrq(uint64_t &cntfrq) {
    asm volatile("mrs %0, cntfrq_el0" : "=r" (cntfrq));  // 读取计数器频率
}
#endif
```

- `cntvct_el0`: ARM generic timer 的当前计数值，单调递增，频率由 `cntfrq_el0` 决定
- `cntfrq_el0`: 计数器频率（Hz），在 AICPU 上通常为几百 MHz 级别

### 3.2 时间戳获取函数

| 函数 | 返回值 | 实现方式 | 用途 |
|------|--------|---------|------|
| `NowMicros()` | uint64_t 微秒 | AICPU: `cntvct * 1e6 / cntfrq`; Host: `clock_gettime(CLOCK_REALTIME)` | `computeStartTime`, `memcpyStartTime`, `memcpyEndTime` |
| `GetSystemTick()` | uint64_t tick | AICPU: `cntvct_el0`; Host: 返回 0 | `tickBeforeRun`, `tickAfterRun`, `submitTick`, `scheduleTick` |
| `GetSystemTickFreq()` | uint64_t Hz | AICPU: `cntfrq_el0`; Host: 返回 0 | 计算 `dispatchTime` / `totalTime` 的除数 |
| `GetMicrosAndSysTick(micros, tick)` | 同时获取两者 | AICPU: 一次读取 cntvct 和 cntfrq; Host: clock_gettime + tick=0 | `runStartTime`/`runStartTick`, `runEndTime`/`runEndTick` |

### 3.3 时间转换函数

源码位置: `aicpu_kernel_and_device.cc:79-86`

```cpp
static inline uint64_t TickInterval2Microsecond(
    uint64_t tick_start, uint64_t tick_end, uint64_t tick_freq) {
    if ((tick_freq == 0) || (tick_end <= tick_start)) { return 0; }
    return ((tick_end - tick_start) * 1000000) / tick_freq;
}
```

**注意**: `tickFreq` 的单位是 Hz（每秒 tick 数），乘以 1e6 转换为微秒。

---

## 4. 完整数据采集时序

```
时间轴 ──────────────────────────────────────────────────────────────────────────►

[Driver/TS]                  [Scheduler]                    [Kernel]                [Scheduler]
    │                             │                            │                        │
    │  submit_timestamp           │                            │                        │
    │  sched_timestamp            │                            │                        │
    │        │                    │                            │                        │
    ▼        ▼                    │                            │                        │
┌──────────────┐                  │                            │                        │
│ HWTS Event   │──────────────────┤                            │                        │
│ (drvEventInfo│                  │                            │                        │
│  .comm.      │                  ▼                            │                        │
│  submit_ts   │         ┌─────────────────┐                   │                        │
│  sched_ts)   │         │ 解析 HWTS 事件  │                   │                        │
│              │         │ 提取 streamId   │                   │                        │
│              │         │ 提取 taskId     │                   │                        │
│              │         │ 提取 kernelType │                   │                        │
└──────────────┘         └────────┬────────┘                   │                        │
                                  │                            │                        │
                                  ▼                            │                        │
                         ┌─────────────────────┐               │                        │
                   T1    │ 创建 ProfMessage    │               │                        │
                         │ "AICPU"             │               │                        │
                         │ SetProfHandle(profMsg) │ ← 存入 TLS │                        │
                         │                     │               │                        │
                   T2    │ tickBeforeRun =     │               │                        │
                         │   GetSystemTick()   │               │                        │
                         │                     │               │                        │
                         │ 构建 aicpuProfContext_t:             │                        │
                         │   .tickBeforeRun    │               │                        │
                         │   .drvSubmitTick    │               │                        │
                         │   .drvSchedTick     │               │                        │
                         │   .kernelType       │               │                        │
                         │ aicpuSetProfContext() │ ← 存入 TLS   │                        │
                         └────────┬────────────┘               │                        │
                                  │                            │                        │
                                  ▼                            │                        │
                         ┌─────────────────────┐               │                        │
                   T3    │ aeCallInterface()   │               │                        │
                         │ (kernel 执行入口)   │               │                        │
                         └────────┬────────────┘               │                        │
                                  │                            │                        │
             ┌────────────────────┼────────────────────────────┼────────────────────────┤
             │                    │                            │                        │
             │  TF Kernel Path    │       KFC/CPU Kernel Path  │                        │
             │                    │                            │                        │
             │  T3a: runStartTime │  T3: runStartTime          │                        │
             │  runStartTick      │  runStartTick              │                        │
             │  (GetMicrosAndSys  │  (GetMicrosAndSys          │                        │
             │   Tick)            │   Tick)                    │                        │
             │                    │                            │                        │
             │  T3b: computeStart │                            │                        │
             │  Time (NowMicros)  │                            │                        │
             │                    │                            │                        │
             │  T3c: 实际计算      │  opFuncPtr(param)          │                        │
             │                    │  ← kernel 执行             │                        │
             │  T3d: memcpyStart  │                            │                        │
             │  Time (NowMicros)  │                            │                        │
             │                    │                            │                        │
             │  T3e: 输出拷贝      │                            │                        │
             │                    │                            │                        │
             │  T3f: memcpyEnd    │                            │                        │
             │  Time (NowMicros)  │                            │                        │
             │                    │                            │                        │
             │  T3g: runEndTime   │  T4: runEndTime            │                        │
             │  runEndTick        │  runEndTick                │                        │
             │  (GetMicrosAndSys  │  (GetMicrosAndSys          │                        │
             │   Tick)            │   Tick)                    │                        │
             │                    │                            │                        │
             └────────────────────┼────────────────────────────┼────────────────────────┤
                                  │                            │                        │
                                  ▼                            │                        │
                         ┌─────────────────────┐               │                        │
                   T5    │ tickAfterRun =      │               │                        │
                         │   GetSystemTick()   │               │                        │
                         │                     │               │                        │
                         │ dispatchTime =      │               │                        │
                         │   (tickBeforeRun -  │               │                        │
                         │    submitTick)      │               │                        │
                         │   × 1e6 / tickFreq  │               │                        │
                         │                     │               │                        │
                         │ totalTime =         │               │                        │
                         │   (tickAfterRun -   │               │                        │
                         │    submitTick)      │               │                        │
                         │   × 1e6 / tickFreq  │               │                        │
                         │                     │               │                        │
                         │ 链式设置所有字段:     │               │                        │
                         │ SetMagicNumber(0x5A5A)              │                        │
                         │ SetDataTag(60)      │               │                        │
                         │ SetStreamId(...)    │               │                        │
                         │ SetTaskId(...)      │               │                        │
                         │ SetThreadId(...)    │               │                        │
                         │ SetDeviceId(...)    │               │                        │
                         │ SetKernelType(...)  │               │                        │
                         │ SetSubmitTick(...)  │               │                        │
                         │ SetScheduleTick(... )│               │                        │
                         │ SetTickBeforeRun(..) │               │                        │
                         │ SetTickAfterRun(...)│               │                        │
                         │ SetDispatchTime(...)│               │                        │
                         │ SetTotalTime(...)   │               │                        │
                         │ SetVersion(0)       │               │                        │
                         │                     │               │                        │
                         │ SetProfHandle(nullptr)│ ← 清理 TLS  │                        │
                         └────────┬────────────┘               │                        │
                                  │                            │                        │
                                  ▼                            │                        │
                         ┌─────────────────────┐               │                        │
                         │ ~ProfMessage()      │               │                        │
                         │ 析构函数自动发送:     │               │                        │
                         │ SendToProfilingFor  │               │                        │
                         │ Simplify()          │               │                        │
                         │ → ProfilingAdp::Send()              │                        │
                         │ → BuildProfAicpu    │               │                        │
                         │   AdditionalData()  │               │                        │
                         │ → SendAdditional    │               │                        │
                         │   Process()         │               │                        │
                         │ → MsprofReport      │               │                        │
                         │   AdditionalInfo()  │               │                        │
                         │   或 reportCallback_│               │                        │
                         └─────────────────────┘               │                        │
```

---

## 5. 每个字段的来源、含义与获取时机

### 5.1 标识字段

| 字段 | 含义 | 值来源 | 获取时机 | 代码位置 |
|------|------|--------|---------|---------|
| `magicNumber` | 数据头魔数 | `MSPROF_DATA_HEAD_MAGIC_NUM` (0x5A5A) | kernel 执行后填充 | aicpusd_util.h:117 |
| `dataTag` | 数据标签 | `MSPROF_AICPU_DATA_TAG` (60, 范围 60~79) | kernel 执行后填充 | aicpusd_util.h:118 |
| `version` | 版本号 | `AICPU_PROF_VERSION` (0) | kernel 执行后填充 | aicpusd_util.h:125 |

### 5.2 标识字段

| 字段 | 含义 | 值来源 | 获取时机 | 代码位置 |
|------|------|--------|---------|---------|
| `streamId` | SQE 流 ID | HWTS 事件 `drvEventInfo` → `tsKernel.streamID` | HWTS 事件解析时提取 | aicpusd_util.h:119 |
| `taskId` | SQE 任务 ID | HWTS 事件 `drvEventInfo` → `tsKernel.taskID` | HWTS 事件解析时提取 | aicpusd_util.h:120 |
| `threadId` | AICPU 线程索引 | 调度器 worker 线程的 `threadIndex` 参数 | kernel 执行后填充 | aicpusd_util.h:120 |
| `deviceId` | NPU 设备 ID | `AicpuDrvManager::GetInstance().GetDeviceId()` | kernel 执行后填充 | aicpusd_util.h:121 |
| `kernelType` | kernel 类型 | HWTS 事件 `tsKernel.kernelType` | HWTS 事件解析时提取 | aicpusd_util.h:122 |

**kernelType 枚举值（参考）**:
- `KERNEL_TYPE_AICPU_KFC`: KFC (Kernel Fusion Core) kernel
- `KERNEL_TYPE_AICPU_CUSTOM_KFC`: 自定义 KFC kernel
- 其他值由 HWTS 事件中的 kernelType 字段直接传递

### 5.3 时间戳字段（tick — 硬件计数器）

| 字段 | 含义 | 值来源 | 获取时机 | 代码位置 |
|------|------|--------|---------|---------|
| `submitTick` | 驱动提交时刻 | `drvEventInfo.comm.submit_timestamp` | HWTS 事件从驱动传递到 AICPU | aicpusd_util.h:122 |
| `scheduleTick` | TS 调度时刻 | `drvEventInfo.comm.sched_timestamp` | HWTS 事件从 TS 传递到 AICPU | aicpusd_util.h:123 |
| `tickBeforeRun` | kernel 执行前瞬间 | `aicpu::GetSystemTick()` = `cntvct_el0` | 调度器在调用 kernel 前立即采集 | aicpusd_event_process.cpp:776 |
| `tickAfterRun` | kernel 执行后瞬间 | `aicpu::GetSystemTick()` = `cntvct_el0` | kernel 执行返回后立即采集 | aicpusd_util.h:111 |
| `runStartTick` | kernel 内部开始 | `aicpu::GetMicrosAndSysTick()` → tick 分量 | kernel 执行函数内部、实际计算前 | ae_kernel_lib_aicpu_kfc.cpp:187 |
| `runEndTick` | kernel 内部结束 | `aicpu::GetMicrosAndSysTick()` → tick 分量 | kernel 执行函数内部、实际计算后 | ae_kernel_lib_aicpu_kfc.cpp:195 |

### 5.4 时间戳字段（微秒）

| 字段 | 含义 | 值来源 | 获取时机 | 代码位置 |
|------|------|--------|---------|---------|
| `runStartTime` | kernel 执行开始（微秒） | `cntvct * 1e6 / cntfrq` 或 `clock_gettime` | kernel 内部、实际计算前 | ae_kernel_lib_aicpu_kfc.cpp:196 |
| `runEndTime` | kernel 执行结束（微秒） | 同上 | kernel 内部、实际计算后 | ae_kernel_lib_aicpu_kfc.cpp:198 |
| `computeStartTime` | 计算开始时刻 | `aicpu::NowMicros()` | TF kernel Run 入口处 | aicpu_kernel_and_device.cc:280 |
| `memcpyStartTime` | 输出拷贝开始 | `aicpu::NowMicros()` | TF kernel 输出拷贝前 | aicpu_kernel_and_device.cc:432 |
| `memcpyEndTime` | 输出拷贝结束 | `aicpu::NowMicros()` | TF kernel 输出拷贝后 | aicpu_kernel_and_device.cc:448 |

### 5.5 计算字段

| 字段 | 含义 | 计算公式 | 代码位置 |
|------|------|---------|---------|
| `dispatchTime` | 调度耗时（微秒） | `(tickBeforeRun - submitTick) × 1e6 / tickFreq` | aicpusd_util.h:113-114 |
| `totalTime` | 总耗时（微秒） | `(tickAfterRun - submitTick) × 1e6 / tickFreq` | aicpusd_util.h:116-117 |

**含义解读**:
- `dispatchTime`: 从驱动提交 kernel 到 AICPU 实际开始执行之间的时间。包含 TS 调度、事件传递、AICPU 唤醒等开销。
- `totalTime`: 从驱动提交 kernel 到 AICPU 完成执行并返回之间的总时间。包含调度时间 + kernel 执行时间。

---

## 6. 各路径字段填充对比

### 6.1 字段填充矩阵

| 字段 | 调度器 (SetProfData) | KFC kernel (ae_kernel_lib_aicpu_kfc.cpp) | CPU kernel (ae_kernel_lib_aicpu.cc) | TF kernel (aicpu_tf_kernel.cc + aicpu_kernel_and_device.cc) |
|------|:---:|:---:|:---:|:---:|
| `magicNumber` | ✓ | - | - | - |
| `dataTag` | ✓ | - | - | - |
| `streamId` | ✓ | - | - | - |
| `taskId` | ✓ | - | - | - |
| `runStartTime` | - | ✓ | ✓ | ✓ |
| `runStartTick` | - | ✓ | ✓ | ✓ |
| `computeStartTime` | - | - | - | ✓ |
| `memcpyStartTime` | - | - | - | ✓ |
| `memcpyEndTime` | - | - | - | ✓ |
| `runEndTime` | - | ✓ | ✓ | ✓ |
| `runEndTick` | - | ✓ | ✓ | ✓ |
| `threadId` | ✓ | - | - | - |
| `deviceId` | ✓ | - | - | - |
| `submitTick` | ✓ | - | - | - |
| `scheduleTick` | ✓ | - | - | - |
| `tickBeforeRun` | ✓ | - | - | - |
| `tickAfterRun` | ✓ | - | - | - |
| `kernelType` | ✓ | - | - | - |
| `dispatchTime` | ✓ (计算) | - | - | - |
| `totalTime` | ✓ (计算) | - | - | - |
| `fftsThreadId` | 0 (未设置) | 0 | 0 | 0 |
| `version` | ✓ | - | - | - |

### 6.2 关键结论

1. **`computeStartTime`、`memcpyStartTime`、`memcpyEndTime` 仅在 TF kernel 路径中被设置**。KFC kernel 和标准 CPU kernel 路径中这三个字段始终为 0。
2. **`fftsThreadId` 在所有路径中均未被设置**，是保留字段。
3. **调度器层（SetProfData）与 kernel 层通过 TLS（thread-local storage）的 `ProfMessage` 桥接**：调度器创建并存入 TLS，kernel 层读取并填充 runStart/runEnd，调度器再填充其余字段。

---

## 7. ProfMessage 生命周期（RAII 模式）

```
┌─────────────────────────────────────────────────────────────────┐
│                    ProfMessage 生命周期                          │
│                                                                 │
│  1. 调度器创建:                                                  │
│     profMsg = make_shared<ProfMessage>("AICPU")                 │
│     → memset 清零 sendData_                                     │
│     → 记录 tag_ = "AICPU"                                      │
│                                                                 │
│  2. 存入 TLS:                                                   │
│     SetProfHandle(profMsg)  → g_prof = profMsg                  │
│                                                                 │
│  3. kernel 执行前:                                               │
│     tickBeforeRun = GetSystemTick()                              │
│     aicpuSetProfContext({tickBeforeRun, submitTick, ...})        │
│                                                                 │
│  4. kernel 执行中 (kernel 层通过 GetProfHandle() 获取):          │
│     profHandle = GetProfHandle()  ← 从 TLS 读取                 │
│     GetMicrosAndSysTick(runStartTime, runStartTick)              │
│     → SetRunStartTime / SetRunStartTick                         │
│     ... kernel 计算 ...                                         │
│     GetMicrosAndSysTick(runEndTime, runEndTick)                  │
│     → SetRunEndTime / SetRunEndTick                             │
│     (TF kernel 额外设置 computeStartTime / memcpyStartTime/End)  │
│                                                                 │
│  5. kernel 执行后 (调度器层):                                     │
│     tickAfterRun = GetSystemTick()                               │
│     dispatchTime = TickInterval2Microsecond(...)                 │
│     totalTime = TickInterval2Microsecond(...)                    │
│     → 链式设置: SetMagicNumber → SetDataTag → ... → SetVersion  │
│     SetProfHandle(nullptr)  ← 清理 TLS                          │
│                                                                 │
│  6. shared_ptr 引用计数归零 → 触发析构:                           │
│     ~ProfMessage()                                              │
│     → SendToProfilingForSimplify(&sendData_.aicpuProfData, "AICPU")│
│     → ProfilingAdp::Send()                                      │
│     → BuildProfAicpuAdditionalData()                             │
│     → SendAdditionalProcess()                                   │
│     → 上报到 profiling 子系统                                    │
└─────────────────────────────────────────────────────────────────┘
```

**关键设计**: ProfMessage 利用 C++ RAII 机制，在析构时自动上报数据。只要 `shared_ptr` 的最后一个引用被释放（调度器调用 `SetProfHandle(nullptr)` 后 kernel 也执行完毕），数据就会被自动发送。

---

## 8. 数据上报路径

### 8.1 两条上报通道

```
Send() ──┬── New Channel (MsprofAdditionalInfo)  ← g_profAdditionalFlag && !reportCallback_
│         │   BuildProfAicpuAdditionalData()
│         │   SendAdditionalProcess()
│         │   → MsprofReportAdditionalInfoFunc()  (libprofapi.so)
│         │   或 AdprofReportAdditionalInfoFunc()  (libascend_devprof.so)
│         │
│         └── Old Channel (ReporterData)  ← 其他情况
│              BuildProfData<MsprofAicpuProfData>()
│              SendProcess()
│              → reportCallback_ (RC 场景)
│              或 AdprofReportDataFunc()  (libascend_devprof.so)
```

### 8.2 ProfSoManager SO 加载策略

```
LoadSo()
  ├── 优先尝试: dlopen("libprofapi.so")
  │   └── 检查 MsprofReportBatchAdditionalInfo 符号
  │       ├── 存在 → isProfApiSo=true, 加载 MsprofInit + MsprofReportAdditionalInfo
  │       └── 不存在 → dlclose, 降级
  │
  └── 降级: dlopen("libascend_devprof.so")
      └── 加载 AdprofAicpuStartRegister + AdprofReportData
          + AdprofReportAdditionalInfo + AdprofAicpuStop
```

### 8.3 ProfilingAdp 单例状态

```
ProfilingAdp (单例)
├── reportCallback_  : MsprofReporterCallback  ← RC 场景下由外部设置的回调函数
├── deviceId_        : uint32_t                ← 初始化时设置
├── hostPid_         : pid_t                   ← 初始化时设置
├── initFlag_        : bool                    ← 标记是否已初始化（决定能否发送数据）
├── channelId_       : uint32_t                ← 区分 aicpu 进程和 cust-aicpu 进程
├── profilingFlag_   : uint32_t                ← KFC profiling 开关
└── isProfApiSo_     : bool                    ← 是否使用新 SO (libprofapi.so)
```

---

## 9. 可能导致问题与解决方案

### 9.1 tick 单调性假设被破坏

**风险等级**: ★★★★★

**涉及的代码**: `aicpu_kernel_and_device.cc:79-86` (`TickInterval2Microsecond`)

**分析**:
- `TickInterval2Microsecond` 假设 `tick_end > tick_start`，当 `tick_end <= tick_start` 时直接返回 0
- `GetMicrosAndSysTick` 中连续两次读取 `cntvct_el0` 和 `cntfrq_el0`，使用的是两次不同的采样
- 如果在两次 `asm volatile` 之间发生了中断或上下文切换，采集到的 micros 和 tick 不属于同一时刻
- **解决方案**: 在一次 `AsmCntvc` 后同时计算 micros 和 tick（当前 `GetMicrosAndSysTick` 已这样实现）

### 9.2 async kernel 路径的 ProfMessage 时序问题

**风险等级**: ★★★★★

**涉及的代码**: `aicpu_tf_kernel.cc:361-363`

**分析**:
- 对于 async kernel，`SetProfMessageRunEnd(prof)` 在异步回调中调用
- 调度器的 `SetProfData()` 在 kernel 返回后同步调用
- **如果异步回调晚于 SetProfData 执行**，则 SetProfData 中的 `tickAfterRun` 采集时机过早（kernel 尚未真正完成）
- 此时 `totalTime` 会偏小，且 `runEndTime`/`runEndTick` 的设置可能因为 shared_ptr 生命周期而在析构后才触发上报
- **解决方案**: async 路径需要在回调完成后才调用 SetProfData，确保 tickAfterRun 反映实际完成时刻

**诊断日志**: `"aicpu prof message details"` 中 `totalTime` 明显小于 `runEndTime - runStartTime` 计算值，或 `runEndTick < tickBeforeRun`（违反时序）。在多线程日志交错场景中特别难以识别（§13.3）。

### 9.3 TLS (thread-local) ProfHandle 竞争

**风险等级**: ★★★★☆

**涉及的代码**: `profiling_adp.cc:23` (`thread_local std::shared_ptr<ProfMessage> g_prof`)

**分析**:
- `g_prof` 是 `thread_local` 变量，理论上每个线程独立
- `SetProfHandle(nullptr)` 在 SetProfData 末尾调用，清除 TLS
- 但如果 kernel 执行过程中发生线程切换（理论上 AICPU 上不应发生），GetProfHandle() 可能返回 nullptr
- 普通场景下 AICPU 不存在线程切换，此问题仅限于 Host 侧模拟运行

### 9.4 dispatchTime / totalTime 溢出

**风险等级**: ★★★★☆

**涉及的代码**: `aicpusd_util.h:113-117`

**分析**:
- `dispatchTime` 和 `totalTime` 计算结果为 `uint64_t`，但写入 `MsprofAicpuProfData` 时强转为 `uint32_t`
- 如果 tick 差值非常大（如计数器回绕），计算结果可能超过 4.2 秒（`UINT32_MAX` 微秒），导致截断
- `tickFreq` 为 0 时 `TickInterval2Microsecond` 返回 0（已有保护）
- `tick_end <= tick_start` 时返回 0（已有保护），但这可能掩盖异常
- **解决方案**: 在强转前增加溢出检查，超过 `UINT32_MAX` 时记录 WARNING

### 9.5 submitTick / scheduleTick 为 0 的场景

**风险等级**: ★★★☆☆

**涉及的代码**: `aicpusd_util.h:122-123`

**分析**:
- `drvSubmitTick` 和 `drvSchedTick` 来自 `drvEventInfo.comm.submit_timestamp` / `sched_timestamp`
- 如果驱动层未填充这些字段（值为 0），则 `dispatchTime` 和 `totalTime` 的计算基于 0 起始
- `tickBeforeRun` 和 `tickAfterRun` 远大于 0，计算结果会极大（远超实际耗时）
- **解决方案**: 在计算前检查 `submitTick != 0`，为 0 时设置 dispatchTime/totalTime 为 0 或标记为无效

### 9.6 Phase One 过滤导致的 profiling 数据丢失

**风险等级**: ★★★☆☆

**涉及的代码**: `aicpusd_util.h:103-110`

**分析**:
- `SetProfData` 检查 `CONTEXT_KEY_PHASE_ONE_FLAG` TLS 变量
- 如果当前是异步算子的第一阶段（phase one），整个 profiling 数据填充被跳过
- 虽然仍然调用 `SetProfHandle(nullptr)` 清理 TLS，但 `sendData_` 全为 0
- 析构时仍会上报，但数据无效（magicNumber=0、dataTag=0）
- **解决方案**: Phase one 场景下不创建 ProfMessage，或在析构时检查 magicNumber 避免上报无效数据

**诊断日志**: 出现 `"sendData_ is initialized"` + `"mark is [AICPU]"` 但后续无 `"aicpu prof message details"`（详见 §13.2）

### 9.7 computeStartTime / memcpyStartTime / memcpyEndTime 仅 TF kernel 可用

**风险等级**: ★★★☆☆

**涉及的代码**: 仅 `aicpu_kernel_and_device.cc:280,432,448` 设置

**分析**:
- 非 TF kernel（KFC/CPU kernel）路径中这三个字段始终为 0
- 上层分析工具如果依赖这些字段判断执行时间分布，可能得出错误结论
- KFC kernel 路径的 runStartTime 实际包含了计算和数据拷贝的总时间，无法细分
- **解决方案**: 文档明确标注这三个字段仅在 TF kernel 路径有效，KFC 路径下应使用 `runEndTime - runStartTime`

**诊断日志**: `"aicpu prof message details"` 中 `kernelType[非TF]` + `computeStartTime[0]`（详见 §13.5）

### 9.8 cntvct_el0 频率稳定性

**风险等级**: ★★☆☆☆

**涉及的代码**: `profiling_adp.cc:32-35`

**分析**:
- 每次 `GetMicrosAndSysTick` / `NowMicros` 都重新读取 `cntfrq_el0`
- ARM generic timer 的频率在系统启动后由固件设置，运行期间不变
- 频繁读取无害但增加了少量开销
- 更重要的是，`submitTick` 和 `scheduleTick` 来自驱动层，其 tick 基准是否与 AICPU 的 `cntvct_el0` 一致，取决于驱动和 AICPU 是否使用相同的计数器
- **解决方案**: 确认驱动层 submit_timestamp/sched_timestamp 的 tick 来源与 AICPU cntvct_el0 一致

---

## 10. 问题汇总表

| 编号 | 场景 | 适用场景 | 触发条件 | 代码位置 | 严重度 |
|------|------|---------|---------|---------|--------|
| 9.1 | tick 单调性 / 采样不一致 | 通用 | tick_end < tick_start | aicpu_kernel_and_device.cc:79 | ★★★★★ |
| 9.2 | async kernel 时序错乱 | TF async kernel | 异步回调晚于 SetProfData | aicpu_tf_kernel.cc:361 | ★★★★★ |
| 9.3 | TLS ProfHandle 竞争 | Host 模拟 | 线程切换 | profiling_adp.cc:23 | ★★★★☆ |
| 9.4 | dispatchTime/totalTime 溢出 | 通用 | tick 差值 > 4.2 秒 | aicpusd_util.h:113 | ★★★★☆ |
| 9.5 | submitTick 为 0 | 通用 | 驱动未填充时间戳 | aicpusd_util.h:122 | ★★★☆☆ |
| 9.6 | Phase One 数据无效 | async kernel | 异步算子第一阶段 | aicpusd_util.h:103 | ★★★☆☆ |
| 9.7 | memcpy 时间仅 TF 路径 | KFC/CPU kernel | 非 TF kernel 执行 | aicpu_kernel_and_device.cc | ★★★☆☆ |
| 9.8 | tick 基准一致性 | 通用 | 驱动与 AICPU tick 基准不同 | profiling_adp.cc:32 | ★★☆☆☆ |

---

## 11. 源码文件完整路径

### 11.1 Profiling 基础设施

| 文件 | 路径 |
|------|------|
| aicpu_prof.h | `ace/execfwk/aicpu_device/utils/aicpu_prof/aicpu_prof.h` |
| profiling_adp.cc | `ace/execfwk/aicpu_device/utils/aicpu_prof/profiling_adp.cc` |
| prof_so_manager.h | `ace/execfwk/aicpu_device/utils/aicpu_prof/prof_so_manager.h` |
| prof_so_manager.cpp | `ace/execfwk/aicpu_device/utils/aicpu_prof/prof_so_manager.cpp` |
| profiling_adp.h (接口) | `inc/aicpu/aicpu_prof/profiling_adp.h` |

### 11.2 AICPU 调度器（事件处理）

| 文件 | 路径 |
|------|------|
| aicpusd_event_process.cpp | `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/core/aicpusd_event_process.cpp` |
| aicpusd_event_manager.cpp | `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/core/aicpusd_event_manager.cpp` |
| aicpusd_util.h | `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/common/aicpusd_util.h` |

### 11.3 Kernel 执行层

| 文件 | 路径 |
|------|------|
| ae_kernel_lib_aicpu_kfc.cpp | `ace/execfwk/aicpu_device/aicpu_processer/ae_kernel_lib_aicpu_kfc.cpp` |
| ae_kernel_lib_aicpu.cc | `ace/execfwk/aicpu_device/aicpu_processer/ae_kernel_lib_aicpu.cc` |
| aicpu_tf_kernel.cc | `ace/execfwk/aicpu_device/aicpu_tfkernel/tf_kernel/aicpu_tf_kernel.cc` |
| aicpu_tf_kernel.h | `ace/execfwk/aicpu_device/aicpu_tfkernel/tf_kernel/aicpu_tf_kernel.h` |
| aicpu_kernel_and_device.cc | `ace/execfwk/aicpu_device/aicpu_tfkernel/tf_kernel/npu/aicpu_kernel_and_device.cc` |
| aicpu_kernel_and_device.h | `ace/execfwk/aicpu_device/aicpu_tfkernel/tf_kernel/npu/aicpu_kernel_and_device.h` |
| tf_adpt_util.h | `ace/execfwk/aicpu_device/aicpu_tfkernel/tf_kernel/tf_adpt_util.h` |

### 11.4 公共头文件

| 文件 | 路径 |
|------|------|
| prof_common.h (MsprofAicpuProfData 定义) | `oam-tools/oam-tools/src/msprof/inc/toolchain/prof_common.h` |
| aicpu_context.h (aicpuProfContext_t 定义) | `inc/aicpu/aicpu_schedule/aicpu_sharder/aicpu_context.h` |

---

## 12. 日志关键字与排查指南（按生命周期阶段组织）

> 以下所有格式串均为源码精确格式，不依赖具体变量值。使用 `grep` 搜索时用关键字即可匹配。
> 不同代码版本行号可能不同，实际日志中会显示 `[文件名:行号]`。

### 12.1 阶段一：调度器初始化

| 阶段 | 格式串（源码精确） | 源码文件:行号 | 含义 | 正常值 |
|------|-------------------|-------------|------|--------|
| 启动 | `"Aicpu scheduler start, hostpid[%d], profilingMode[%u], runMode[%u], vfId[%u], schedMode[%u]"` | aicpusd_threads_process.cpp:101 | 调度器启动参数 | profilingMode=0/1 |
| 初始化 | `"Start initializing profiling data info."` | profiling_adp.cc:166 | profiling 初始化开始 | — |
| SO加载 | `"Load profiling so successfully. [%u]"` | prof_so_manager.cpp:63 | profiling SO 加载成功 | [1]=新SO, [0]=旧SO |
| SO降级 | `"The new profiling so hadn't taken effect. try another old one."` | prof_so_manager.cpp:36 | libprofapi.so 失败，降级到 libascend_devprof.so | 仅旧SO环境出现 |
| 启动完成 | `"Aicpu scheduler start successfully, deviceId[%u], hostpid[%d], profilingMode[%u], runMode[%u]"` | aicpusd_threads_process.cpp:172 | 调度器启动完成 | — |

**异常场景**: 如果日志中有 `"dlopen libprofapi.so was not successful. reason: %s"` 且后续无 `"Load profiling so successfully"` → profiling SO 加载完全失败，所有 profiling 数据将丢失。

### 12.2 阶段二：Profiling 模式切换

| 格式串（源码精确） | 源码文件:行号 | 含义 | 正常值 |
|-------------------|-------------|------|--------|
| `"call AdprofAicpuStartRegister. flag[%x], channelId[%u]"` | profiling_adp.cc:481 | 调用驱动注册 profiling 通道 | flag 为功能位掩码 |
| `"UpdateMode:profilingMode[%s]"` | profiling_adp.cc:226 | profiling 模式更新 | OPEN 或 CLOSE |
| `"UpdateModelMode:module[%s]."` | profiling_adp.cc:235 | 模型级 profiling 开关更新 | OPEN 或 CLOSE |
| `"Begin to update aicpu event profiling mode, flag[%lu], isStart[%d], mode[%d], isModelModeOn[%d]"` | aicpusd_event_process.cpp:195 | 更新事件处理中的 profiling 模式 | isStart=1 开始, 0 停止 |

**关键诊断**: `"UpdateMode:profilingMode[CLOSE]"` 之后仍有 `"aicpu prof message details"` → 数据仍然会上报（因 ProfMessage RAII 析构发生在 mode 更新之前创建的对象上），属于正常行为。

### 12.3 阶段三：单条 Kernel Profiling 数据生成

这是最核心的日志阶段。每个 kernel 的 profiling 数据产生一条完整的日志链：

| 顺序 | 格式串（源码精确） | 源码文件:行号 | 含义 |
|------|-------------------|-------------|------|
| ① | `"sendData_ is initialized"` | profiling_adp.cc:300 | ProfMessage 构造完成（memset 清零） |
| ② | `"mark is [%s]."` | profiling_adp.cc:305 | 标记数据类型（tag="AICPU" 时打印，tag="DP" 时不打印） |
| ③ | `"aicpu prof message details: streamId[%hu], taskId[%hu], runStartTime[%llu], runStartTick[%llu], computeStartTime[%llu], memcpyStartTime[%llu], memcpyEndTime[%llu], runEndTime[%llu], runEndTick[%llu], threadId[%u], deviceId[%u], submitTick[%llu], scheduleTick[%llu], tickBeforeRun[%llu], tickAfterRun[%llu], kernelType[%u], dispatchTime[%u]us, totalTime[%u]us, fftsThreadId[%u], version[%u], dataLen[%u]."` | profiling_adp.cc:642-650 | **完整 profiling 字段输出（最关键）** |
| ④ | `"Call MsprofReportAdditionalInfoFunc to report message."` | profiling_adp.cc:391 | 新 SO 通道上报 |
| 或④ | `"Call AdprofReportAdditionalInfo to report message."` | profiling_adp.cc:395 | 旧 SO 通道上报 |
| ⑤ | `"End of report profiling data"` | profiling_adp.cc:207 | 单条数据上报完成 |

**每条 kernel 的正常日志序列**:
```
sendData_ is initialized  →  mark is [AICPU]  →  aicpu prof message details:...  →  Call MsprofReportAdditionalInfoFunc...  →  End of report profiling data
```

**异常场景（见 §13 详细分析）**:
- 只有 ①②，没有 ③④⑤ → `SetProfData` 被跳过（如 Phase One 场景），析构上报无效数据
- ① 后无 ② → tag 不是 "AICPU"（DP 类型不打印 mark）
- 多条 ①② 交错出现后批量 ③④⑤ → 多线程并发，数据乱序但内容正确

### 12.4 阶段四：驱动层采样线程

| 格式串（源码精确） | 源码文件:行号 | 含义 |
|-------------------|-------------|------|
| `"drv sample aicpu data, total size:%zu"` | devprof_drv_aicpu.cpp (旧版) | 驱动层周期采样，size=0 表示该周期无新数据 |
| `"Sample thread start. (dev_id=%u, chan_id=%u)"` | prof_user.c | 采样线程启动 |
| `"Sample thread exit. (dev_id=%u; chan_id=%u)"` | prof_user.c | 采样线程退出 |

**诊断**: `"drv sample aicpu data, total size:0"` 周期性重复出现（约每 100ms 一次）属于**正常行为**，表示采样线程运行中但当前周期无 AICPU 数据。持续大量 size:0 后突然出现数据 → 说明之前无 kernel 在执行。

### 12.5 阶段五：Profiling 停止与统计

| 格式串（源码精确） | 源码文件:行号 | 含义 |
|-------------------|-------------|------|
| `"Already registered"` | devprof_drv_aicpu.cpp:723/451 | 重复注册（收到 prof_stop 后再收到 prof_start） |
| `"The total data is: aicpu[%llu], dp[%llu], model[%llu], aicpumi[%llu]"` | aicpu_prof.h:66 | 进程退出时上报总计数 |

### 12.6 异常/错误日志关键字

| 格式串（源码精确） | 源码文件:行号 | 含义 | 是否代码Bug |
|-------------------|-------------|------|------------|
| `"Report invalid."` | profiling_adp.cc:771 | initFlag_ 为 false 时丢弃数据 | **可能**（见 §13.1） |
| `"Profiling was not initialized."` | profiling_adp.cc:413 | 上报时未初始化 | **可能**（见 §13.1） |
| `"Failed to init profiling(%d)."` | profiling_adp.cc:154/175 | 初始化失败 | 否（环境问题） |
| `"Failed send profiling data, ret[%d]."` | profiling_adp.cc:206 | Send 失败 | 否（可能是 SO 缺失） |
| `"make shared for ProfMessage failed."` | aicpusd_event_process.cpp | 内存分配失败 | 否（资源问题） |
| `"memset error ret:%d"` | profiling_adp.cc:298 | ProfMessage 清零失败 | 否 |
| `"Data format is not as expected."` | profiling_adp.cc:698 | 数据类型不匹配 | **是**（逻辑错误） |
| `"No mark was set, use 'DEFAULT' as tag"` | profiling_adp.cc:776 | mark 为空 | **是**（调用方未设 tag） |
| `"Will not send data, mark=%s."` | profiling_adp.cc:322 | mark 不合法，跳过发送 | **是**（见 §13.2） |
| `"Failed to get function [%s]"` | prof_so_manager.cpp:77 | SO 符号查找失败 | 否（SO 版本不匹配） |

### 12.7 新人排查步骤

**第一步**: 搜索 `"Aicpu scheduler start"` 确认调度器是否启动成功，记下 `profilingMode` 值（0=关，1=开）。

**第二步**: 搜索 `"Load profiling so successfully"` 确认 SO 加载结果。如果未出现，搜索 `"dlopen"` 看失败原因。

**第三步**: 搜索 `"aicpu prof message details"` 确认 profiling 数据是否生成。这是**最关键的日志**，后面包含所有字段的值。

**第四步**: 在第三步结果中逐条检查：
- `streamId[0]` + `taskId[0]` + `runStartTime[0]` 全为 0 → kernel 路径未设置字段（§9.6 Phase One 问题）
- `computeStartTime[0]` + `memcpyStartTime[0]` + `memcpyEndTime[0]` 全为 0 → 非 TF kernel（§9.7，正常）
- `dispatchTime[0]` + `totalTime[0]` → 可能 submitTick 为 0（§9.5）
- `fftsThreadId[0]` → 当前版本正常（保留字段未实现）

**第五步**: 检查日志时间戳顺序。`"aicpu prof message details"` 的日志时间戳应随 taskId 递增。如果出现乱序（同一 taskId 出现多次、或 taskId 小的后出现）→ 多线程并发（正常，但数据可能交错）。

**第六步**: 搜索 `"Report invalid"` 或 `"Profiling was not initialized"` → profiling 未初始化就被调用，属于代码时序问题（§13.1）。

**第七步**: 搜索 `"The total data is: aicpu"` 确认最终上报的总数据条数。如果 `aicpu[0]` → 整个过程无有效数据上报。

---

## 13. 日志场景分析与 AICPU 代码问题判定

> 基于 prof_log 两份实际日志的深度分析，归纳日志中出现各种模式的根因，
> 并标注哪些是 AICPU 代码的设计缺陷/bug 导致的。

### 13.1 场景一：`"Report invalid."` — Profiling 未初始化就被调用

**日志模式**:
```
[INFO] sendData_ is initialized
[INFO] mark is [AICPU].
... kernel 执行 ...
[WARN] Report invalid.
```

**根因**: ProfMessage RAII 析构时调用 `SendToProfilingForSimplify()` → `ProfilingAdp::Send()` → `GetReportValid()` 返回 false（`initFlag_` 未设置）。

**是否代码Bug**: **是**。这是设计缺陷：
- 调度器创建 ProfMessage 时没有检查 profiling 是否已初始化
- 应在创建 ProfMessage 之前检查 `IsProfilingValid()`，避免构造-析构无效对象
- 或在析构函数中增加 magicNumber 检查（当前 magicNumber=0 时仍上报）

**定位日志**: 搜索 `"Report invalid."` + 文件名 `profiling_adp.cc`

**代码位置**: `profiling_adp.cc:771` 和 `aicpusd_event_process.cpp`（创建 ProfMessage 处）

### 13.2 场景二：`"sendData_ is initialized"` 后无 `"aicpu prof message details"` — Phase One 数据丢失

**日志模式**:
```
[INFO] sendData_ is initialized          ← ProfMessage 构造
[INFO] mark is [AICPU].                  ← tag 确认
... 无 "aicpu prof message details" ...
... 可能有 "End of report profiling data" ...
```

**根因**: `SetProfData()` 在 `aicpusd_util.h:103-110` 中检查 `CONTEXT_KEY_PHASE_ONE_FLAG` TLS 变量。如果是异步算子的第一阶段，整个填充被跳过，`sendData_` 全为 0，但析构仍上报。

**是否代码Bug**: **是**。Phase One 场景下：
- 仍然创建 ProfMessage 并调用 `SetProfHandle(nullptr)`，产生无效的构造/析构开销
- 析构上报 magicNumber=0、dataTag=0 的无效数据到 profiling 子系统
- 应在 Phase One 时直接不创建 ProfMessage

**定位日志**: 搜索 `"sendData_ is initialized"` 后看下一条是否为 `"mark is [AICPU]"` 且无后续 `"aicpu prof message details"`

**代码位置**: `aicpusd_util.h:103-110`

### 13.3 场景三：多线程日志交错 — `"aicpu prof message details"` 时间戳乱序

**日志模式**（实际日志 log2 中观察到的）:
```
[INFO] profiling_adp.cc:650] aicpu prof message details: streamId[65535], taskId[11], threadId[4]...
[INFO] profiling_adp.cc:650] aicpu prof message details: streamId[65535], taskId[11], threadId[0]...
[INFO] profiling_adp.cc:650] aicpu prof message details: streamId[65535], taskId[11], threadId[3]...
```

注意三条日志的**源码时间戳**呈乱序（threadId[4] 的日志输出时间早于 threadId[0]，但在文件中先出现），且**同一个 taskId 出现在不同 threadId 上**。

**根因**:
- log2 中 `streamId[65535]` + `kernelType[5]` 表明这是一种特殊调度模式（可能是 FFRT/FFTS 调度），同一 taskId 的 kernel 被多个 worker 线程并发执行
- 每个线程独立产生日志，但共享同一个日志文件输出
- 日志行的源码时间戳乱序是**多线程并发写入的固有特征**，不代表逻辑错误

**是否代码Bug**: **否**。这是多线程并发的正常表现。但 **如果数据解读时忽略线程交错**，可能得出错误结论（如误认为同一 task 被重复执行）。

**定位方法**: 在 `"aicpu prof message details"` 行中检查 `threadId` 字段和源码时间戳的前后顺序。

**衍生问题**: 对比 log1（旧版，单线程每 task，`streamId[3]`, `kernelType[2]`）和 log2（新版，多线程并发，`streamId[65535]`, `kernelType[5]`），说明 **不同调度模式下的 profiling 数据结构相同，但并发语义不同**。上层分析工具需要按 `(streamId, taskId, threadId)` 三元组去重或关联。

### 13.4 场景四：`"drv sample aicpu data, total size:0"` 持续大量重复

**日志模式**（log1 中超过 10000 行）:
```
[DEBUG] devprof_drv_aicpu.cpp:80] drv sample aicpu data, total size:0
[DEBUG] devprof_drv_aicpu.cpp:80] drv sample aicpu data, total size:0
[DEBUG] devprof_drv_aicpu.cpp:80] drv sample aicpu data, total size:0
...（持续数百行）
```

**根因**: 驱动层采样线程以约 100ms 为周期轮询 AICPU profiling 数据缓冲区。当没有 kernel 在执行时，缓冲区为空，size=0。

**是否代码Bug**: **部分是**。日志本身的 `size:0` 不是 bug，但**问题在于日志级别不合理**：
- `size:0` 是常规情况（kernel 执行间隙），不应以 DEBUG 级别打印
- 每秒产生约 10 行无意义日志，一个训练过程可能产生数万行，**严重稀释有用的 DEBUG 日志**
- **建议**: 将 `"drv sample aicpu data, total size:0"` 改为 TRACE 级别，或仅在 size > 0 时打印

**影响**: log1 文件 10652 行中约 9900 行是此重复日志（占比 93%），导致难以定位真正有用的日志。

### 13.5 场景五：`computeStartTime[0], memcpyStartTime[0], memcpyEndTime[0]` 始终为 0

**日志模式**（log2 中所有条目）:
```
aicpu prof message details: ..., computeStartTime[0], memcpyStartTime[0], memcpyEndTime[0], ..., kernelType[5], ...
```

**根因**: 这三个字段仅在 TF kernel 路径中设置（`aicpu_kernel_and_device.cc`）。log2 中所有 kernel 的 `kernelType[5]` 表明都不是 TF kernel。

**是否代码Bug**: **设计缺陷，非运行时 bug**。
- `kernelType[5]` 路径的 kernel 执行不细分 compute/memcpy 阶段
- 上层分析工具依赖这三个字段判断执行时间分布时，在非 TF kernel 路径下得到全 0，可能导致误判
- **建议**: 在 `"aicpu prof message details"` 日志中增加 `kernelType` 值的含义注释，或在上层工具中根据 kernelType 自动选择正确的耗时计算公式

**日志中如何判定**: 看 `kernelType` 值。如果非 TF 类型，则 `computeStartTime/memcpyStartTime/memcpyEndTime` 为 0 是预期行为。

**对应的耗时计算**:
| kernelType | 可用耗时字段 | 计算公式 |
|-----------|-------------|---------|
| TF kernel | `computeStartTime` ~ `memcpyEndTime` | compute + memcpy 分别可用 |
| KFC/CPU kernel | `runStartTime` ~ `runEndTime` | `runEndTime - runStartTime` |
| 其他 (kernelType=5 等) | `dispatchTime` + `totalTime` | 已计算好，直接使用 |

### 13.6 场景六：`"Already registered"` — 重复注册

**日志模式**（log1 中观察到）:
```
[INFO] prof_so_manager.cpp:21] Already loaded libascend_devprof.so
[INFO] profiling_adp.cc:470] call AdprofAicpuStartRegister. flag[1e]
[INFO] devprof_drv_aicpu.cpp:212] Already registered
[INFO] profiling_adp.cc:225] UpdateMode:profilingMode[CLOSE]
```

**根因**: 这是 profiling stop 流程中的日志。收到 `prof_stop` 事件后，调用 `AdprofAicpuStartRegister(flag & ~AICPU_PROFILING_MODULE)` 关闭 profiling。由于之前已注册，返回 `"Already registered"`。

**是否代码Bug**: **否**。这是正常的停止流程。`flag[1e]`（或 `flag[0x1e]`）表示 `0x1f & ~0x01 = 0x1e`，关闭模块级 profiling 但保留基础注册。
- `"UpdateMode:profilingMode[CLOSE]"` 确认关闭成功
- 之后的 `"Sample thread exit"` 确认采样线程退出

### 13.7 场景七：Profiling 启动后的无效数据上报（所有字段为 0）

**日志模式**:
```
[INFO] sendData_ is initialized
[INFO] mark is [AICPU].
[INFO] End of report profiling data    ← 没有 "aicpu prof message details"
```

注意 `sendData_ is initialized` → `mark is [AICPU]` → 直接到 `End of report profiling data`，中间**缺少** `"aicpu prof message details"` 和 `"Call ...ReportAdditionalInfo..."` 。

**根因**: 这与 §13.2 类似，但更隐蔽。可能的原因：
1. Phase One 过滤（§9.6）
2. `GetProfHandle()` 返回 nullptr（kernel 执行层未获取到 ProfMessage）
3. 数据格式校验失败（tag 不匹配），走入了 `BuildProfDpAdditionalData` 而非 `BuildProfAicpuAdditionalData`

**是否代码Bug**: **是**。ProfMessage 析构上报时没有检查数据有效性：
- `magicNumber` 应为 `0x5A5A`，如果为 0 则数据未填充
- `dataTag` 应为 `60`，如果为 0 则未填充
- 当前代码在 `Send()` 方法中不检查这两个字段，直接上报

**代码位置**: `profiling_adp.cc` 的 `Send()` 方法中缺少 magicNumber 校验

---

## 14. 日志中的 AICPU 代码问题汇总

| 编号 | 问题 | 严重度 | 判定日志模式 | 代码位置 | 是否Bug |
|------|------|--------|-------------|---------|---------|
| 13.1 | Profiling 未初始化时仍创建并析构 ProfMessage | ★★☆☆☆ | `"Report invalid."` | profiling_adp.cc:771 | **是** |
| 13.2 | Phase One 创建无效 ProfMessage 并上报 | ★★★☆☆ | `"sendData_ is initialized"` 后无 `"aicpu prof message details"` | aicpusd_util.h:103 | **是** |
| 13.3 | 多线程日志交错导致阅读困难 | ★☆☆☆☆ | 同一 taskId 多个 threadId 的 `"aicpu prof message details"` | — | 否 |
| 13.4 | `"drv sample aicpu data, total size:0"` 大量重复稀释日志 | ★★☆☆☆ | 连续数十/数百行 `total size:0` | devprof_drv_aicpu.cpp | **部分是**（日志级别不当） |
| 13.5 | 非 TF kernel 的 compute/memcpy 时间字段始终为 0 | ★★★☆☆ | `kernelType[非TF]` + `computeStartTime[0]` | aicpu_kernel_and_device.cc | **设计缺陷** |
| 13.6 | `"Already registered"` 日志易误解 | ★☆☆☆☆ | `"Already registered"` + `"UpdateMode:profilingMode[CLOSE]"` | devprof_drv_aicpu.cpp:723 | 否 |
| 13.7 | 无效数据（全0）仍被上报到 profiling 子系统 | ★★★☆☆ | `"sendData_ is initialized"` → `"End of report"` 无 `"aicpu prof message details"` | profiling_adp.cc Send() | **是** |

**总结**: 在 7 个场景中，4 个是 AICPU 代码的设计缺陷或 bug（13.1/13.2/13.5/13.7），1 个是日志级别问题（13.4），2 个是正常行为（13.3/13.6）。核心问题集中在 **ProfMessage 生命周期管理**（不应创建无效对象、不应上报无效数据）和 **字段语义的 kernel 路径差异**（上层分析工具需感知 kernelType）。
