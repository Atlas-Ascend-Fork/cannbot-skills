# AICPU 分裂算子问题定位框架

本文用于快速定位 AICPU 算子调用 `ParallelFor` 后出现的分裂执行类问题。这里的 `ParallelFor` 可能是 `CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, work)`，也可能是仓内封装后的同名接口；底层 sharder/调度代码可能来自 runtime 仓，也可能来自其他仓或产物包。只要代码结构和日志语义一致，都可以按本文框架定位。

本文不假设算子侧一定有固定的阈值、分支名或日志格式。算子侧逻辑可能完全不同，但明显特征通常是：某处构造了 `work(begin, end)` 或类似 lambda，并调用 `ParallelFor` 将 `[0, total)` 拆成多个区间执行。

## 0. 进入本框架的条件与日志寻找办法

满足以下条件时，可以优先按本文的分裂算子框架定位：

1. RUNTIME 侧报错 AICPU 算子执行失败或超时。
   - 例如 runtime 报 AICPU task 执行失败、执行超时、算子返回异常状态等。
   - 先记录 RUNTIME 报错中的 device、pid、stream/task 信息、算子名和时间点。

2. 查看算子实现或已有日志，确认该算子调用了分裂接口。
   - 典型接口是 `CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, work)`。
   - 也可能是仓内封装后的 `ParallelFor`、`Shard`、`Sharder` 等同源接口。
   - 关键特征是存在 `work(begin, end)` 或类似 lambda，并将 `[0, total)` 拆成多个区间执行。

3. 在 AICPU 日志中，根据 RUNTIME 报错的 pid 找到对应文件，检查是否有 `ERROR`，以及 `ERROR` 是否和分裂算子流程有关。
   - 如果 `ERROR` 出现在分片计算、事件提交、取事件、`TaskMap`、`work func`、等待完成等位置，优先按本文继续定位。
   - 如果 `ERROR` 与参数校验、shape/dtype、内存申请、算子自身计算逻辑有关，则应先回到算子普通执行流程定位。
   - 如果没有 `ERROR`，但 RUNTIME 表现为超时或卡住，也可以继续按“提交成功但事件未被取到”“work 卡死”“等待完成卡住”等路径排查。

4. 性能劣化，未开启并行计算的
   - 看下cann包版本，老的驱动包libaicpu_sharder.so在/usr/lib64下，新驱动包这个so的路径发生变化，但是cann包找libaicpu_sharder.so的时候还是固定在/usr/lib64下找的，导致找不到该so。
   ```
   Device sharder dlopen so [/usr/lib64/libaicpu_sharder.so] failed, error:/usr/lib64/libaicpu_sharder.so: cannot open shared object file: No such file or directory
   ```

日志寻找办法：

1. 日志位置
   DC全量日志
   由于aicpu异常可能有多种原因导致，例如GE下发问题、进程coredump、算子执行报错、so未定义符号等，因此建议提供全量日志，避免后续多次获取日志。
   Host侧日志
   plog日志
   \$HOME/ascend/log/路径下的device-\*日志
   /var/log/message日志
   Device侧日志
   使用msnpureport工具获取到的所有日志，这个日志路径是这样的
   aicpu日志会由device回传到host上，并落盘到plog同级目录下，路径为$HOME/ascend/log/，device-{pid}_ *.log文件名中的pid与plog中的pid相对应，当在该目录中未发现device-{pid}_ *.log，则说明日志未回传host，依旧在device侧，需要使用msnpureport工具拉取device日志。
   获取的Host日志tree为：
      ./log
   ├── debug
   │   ├── device-0
   │   │   └── device-5431_20260630080506801.log
   │   └── plog
   │       ├── plog-5431_20260630080505360.log
   │       └── plog-5495_20260630080717472.log
   ├── run
   │   ├── device-0
   │   │   └── device-5431_20260630080509723.log
   │   └── plog
   │       ├── plog-5431_20260630080505522.log
   │       └── plog-5495_20260630080717673.log
   └── security
   获取的device日志tree为:
   2026-07-03-07-24-20/
├── hisi_logs
│   ├── device-0
│   │   ├── 20260703072420-474966000
│   │   │   ├── bin
│   │   │   │   ├── bios_hiss.bin
│   │   │   │   ├── chip_dfx_full.bin
│   │   │   │   ├── chip_dfx_min.bin
│   │   │   │   ├── debug_device_fw_log.bin
│   │   │   │   ├── debug_device_os_log.bin
│   │   │   │   ├── hbm_sram.bin
│   │   │   │   ├── hdr_snapshot.bin
│   │   │   │   ├── hsm_log.bin
│   │   │   │   ├── imp_log.bin
│   │   │   │   ├── imu_log.bin
│   │   │   │   ├── kernel_log.bin
│   │   │   │   ├── run_device_os_log.bin
│   │   │   │   ├── run_event_log.bin
│   │   │   │   ├── sec_device_os_log.bin
│   │   │   │   ├── sram_snapshot.bin
│   │   │   │   └── ts_log.bin
│   │   │   ├── DONE
│   │   │   ├── log
│   │   │   │   ├── hsm.log
│   │   │   │   ├── imp.log
│   │   │   │   ├── imu.log
│   │   │   │   ├── kernel.log
│   │   │   │   ├── slog
│   │   │   │   │   ├── debug
│   │   │   │   │   │   ├── device_fw.log
│   │   │   │   │   │   └── device_os.log
│   │   │   │   │   ├── run
│   │   │   │   │   │   ├── device_os.log
│   │   │   │   │   │   └── event.log
│   │   │   │   │   └── security
│   │   │   │   │       └── device_os.log
│   │   │   │   └── ts.log
│   │   │   ├── mntn
│   │   │   │   ├── bios_hiss-r52.txt
│   │   │   │   ├── chip_dfx_full.txt
│   │   │   │   ├── chip_dfx_min.txt
│   │   │   │   ├── hbm.txt
│   │   │   │   └── snapshot.txt
│   │   │   └── snapshot
│   │   │       ├── hdr.log
│   │   │       └── hdr_status.txt
│   │   └── history.log
│   └── device_info.txt
├── message
│   └── dev-os-0
│       ├── messages
│       └── messages.0
├── slog
│   ├── dev-os-0
│   │   ├── debug
│   │   │   ├── device-0
│   │   │   │   ├── device-0_20260703064446964.log
│   │   │   │   └── device-0_20260703071431616.log
│   │   │   └── device-os
│   │   │       └── device-os_20260703064447304.log
│   │   ├── device_sys_init.log
│   │   ├── run
│   │   │   ├── device-os
│   │   │   │   └── device-os_20260703064447004.log
│   │   │   └── event
│   │   │       └── event_20260703064446968.log
│   │   └── slogd
│   │       └── slogdlog
│   └── host
│       └── host_kernel.log
├── stackcore
│   └── dev-os-0
└── system_info
    └── dev-os-0
        └── event_sched
            ├── cpu_cur_thread
            ├── cpu_event_resource
            ├── cpuid_in_node
            ├── cpu_list
            ├── cpu_sched_track
            ├── cpu_thread_info
            ├── cpu_usage_sample
            ├── event_sample
            ├── event_trace
            ├── node_cur_event_num
            ├── node_debug
            ├── node_event_resource
            ├── node_event_summary
            ├── node_id
            ├── node_list
            ├── node_sched_event_list
            ├── node_sched_proc_abnormal_event
            ├── node_sched_proc_abnormal_time_in_microsecond
            ├── node_sched_publish_in_kernel_abnormal_event
            ├── node_sched_publish_in_kernel_abnormal_time_in_microsecond
            ├── node_sched_publish_subscribe_abnormal_event
            ├── node_sched_publish_subscribe_abnormal_time_in_microsecond
            ├── node_sched_publish_syscall_abnormal_event
            ├── node_sched_publish_syscall_abnormal_time_in_microsecond
            ├── node_sched_thread_run_abnormal_event
            ├── node_sched_thread_run_abnormal_time_in_microsecond
            ├── node_sched_wakeup_abnormal_event
            ├── node_sched_wakeup_abnormal_time_in_microsecond
            ├── pid
            ├── proc_event_num
            ├── proc_event_pri
            ├── proc_gid
            ├── proc_group_cur_event_num
            ├── proc_group_event_list
            ├── proc_group_list
            ├── proc_group_thread
            ├── proc_list
            ├── proc_list_del
            ├── proc_pri
            ├── proc_status
            ├── sample_period
            ├── sched_cpu_mask
            └── sched_record_num
   aicpu sd的日志集中在log/debug/device-0/device-\*.log以及log/run/device-0/device-\*.log
   tsd的日志集中在 2026-07-03-07-24-20/slog/dev-os-0/debug/device-os/device-os_\*.log以及2026-07-03-07-24-20/slog/dev-os-0/run/device-os/device-os_\*.log
1. 优先使用 RUNTIME 报错里的 pid 匹配 `device-pid-*.log`。

2. 在对应日志中按以下关键字搜索：

```text
ERROR
parallelId
算子名
ParallelFor
split kernel
work func
EVENT_SPLIT_KERNEL
TaskMap
sem_wait
```

需要注意日志级别差异：

- `run` 日志通常是稳定打印的，优先作为证据。
- `info` 日志依赖当前日志等级，未开启时可能缺失。
- `debug` 日志更依赖日志等级和编译/运行配置，缺失不能直接说明流程没有发生。

因此，现场判断时不要只依赖单条 `debug` 或 `info` 日志。优先用稳定 `run` 日志、错误日志、卡住现象、`parallelId` 串联关系、`TaskMap` 残留和是否有 finished 日志共同判断。

## 1. 总体流程

分裂算子的主链路可以拆为 5 层：

1. 算子侧决定是否调用 `ParallelFor`。
   - 可能因数据量、shape、dtype、广播模式或特殊分支选择串行执行。
   - 也可能直接构造 `work(begin, end)` 并调用 `CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, work)` 或仓内封装接口。

2. `ParallelFor` 进入底层 sharder/并行调度实现。
   - 常见实现会先进入导出的 `ParallelFor(total, perUnitSize, work)`。
   - 再进入类似 `SharderNonBlock::ParallelFor(total, perUnitSize, work)` 的分片入口。
   - 不同仓或不同产物中函数名可能略有差异，但核心语义通常一致：根据 `total`、`perUnitSize` 和 CPU 核数计算分片。

3. 底层 sharder 计算分片。
   - 生成本次调用的 `parallelId`。
   - 检查 `total`、`work`、调度器注册状态和 AICPU 核数。
   - 计算 `shardNum` 和 `blockSize`。
   - 若不满足并行条件或最终 `shardNum == 1`，在当前线程串行执行 `work(0, total)`。

4. 底层 sharder 提交分片任务。
   - `ExecuteParallelFor` 为每个 `[start, limit)` 创建一个 closure。
   - closure 内执行 `work(start, limit)`。
   - 所有 closure 放入 `taskQueue`。
   - 调用 `splitKernelScheduler_(parallelId, shardNum, taskQueue)` 提交分裂事件。

5. AICPU 调度侧或等价 worker 执行任务并等待完成。
   - `SubmitSplitKernelTask` 将任务队列放入 `TaskMap`。
   - 提交 `EVENT_SPLIT_KERNEL`。
   - worker 收到事件后调用 `DoSplitKernelTask`。
   - 从 `TaskMap` 中 `PopTask` 并执行 closure。
   - 每个 closure 执行结束后 `sem_post`。
   - 主线程通过 `sem_wait` 等待所有 shard 完成。

## 2. 常见分片算法

常见 `aicpu_sharder.cc` 或同源实现中的核心分片逻辑如下：

```cpp
maxShardNum = cpuCoreNum_ * 2;

blockSize = max(1, min(total, perUnitSize));
shardNum = ceil(total / blockSize);
shardNum = min(maxShardNum, shardNum);

blockSize = ceil(total / shardNum);
shardNum = ceil(total / blockSize);
```

关键含义：

- `perUnitSize` 是上层传入的期望分片粒度。
- 底层实现通常会限制最大分片数为 `2 * cpuCoreNum_`，避免提交过多事件导致调度延迟。
- `blockSize` 会被重新计算，因此最终分片不一定等于上层传入的粒度。
- 如果最终 `shardNum == 1`，不会提交事件，而是在当前线程直接执行。

排查分片是否合理时，重点看 `total`、`perUnitSize`、`cpuCoreNum_`、`shardNum`、`blockSize`。

## 3. 快速定位路径

本节中的日志需要结合日志等级判断。不同仓或不同版本的宏名可能不同，但现场可按以下原则使用：

- `run` / `err` / `warn` 类日志通常更稳定，可作为强证据。
- `info` 类日志依赖日志等级，出现时有价值，缺失时不能直接证明流程未发生。
- `debug` 类日志只作为辅助证据，缺失时优先检查日志等级。
- 如果某一步依赖 `info/debug` 日志，必须结合卡住点、返回码、后续日志、`parallelId` 串联关系和 `TaskMap` 状态共同判断。

### 3.1 判断算子是否调用 ParallelFor

先看算子侧代码和日志。不同算子的并行判定逻辑可能不同，有的按元素数，有的按字节数，有的按行数、外层维度或特殊分支决定是否并行。常见代码形态如下：

```cpp
auto work = [&](int64_t begin, int64_t end) {
    // process [begin, end)
};
return CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, work);
```

如果算子侧有日志，通常会包含以下信息中的一部分：

```text
op=%s, branch=%s, total=%ld, cpu_num=%ld, per_unit_size=%ld
op=%s, branch=%s, serial path: total=%ld, ...
op=%s, branch=%s, parallel path: total=%ld, ...
```

判断：

- 算子没有调用 `ParallelFor`：问题不在分裂调度链路，应优先检查算子自身串行逻辑。
- 算子调用前已因阈值、shape、dtype 或分支条件回退串行：优先检查算子侧并行判定。
- 算子确认调用了 `ParallelFor`：继续检查是否进入底层 sharder。

### 3.2 判断是否进入底层 sharder

底层 sharder 入口日志，常见为 `info` 级别：

```text
In parallel for. parallelId=%u, total=%ld, perUnitSize=%ld
```

判断：

- 算子侧确认调用了 `ParallelFor`，但没有该日志：怀疑未进入预期底层实现、链接到非预期库、使用了其他仓的同源实现，或日志级别未打开。
- 该日志存在：记录 `parallelId`，后续按该字段串联 sharder 和 schedule 日志。

如果环境中可能同时存在多套同源 sharder 实现，需要额外确认实际加载的是哪套动态库或产物：

- 查看算子运行环境的 `LD_LIBRARY_PATH`、包安装路径和实际加载库。
- 对目标库搜索 `In parallel for`、`Op parallel process start` 等唯一日志字符串。
- 如果不同仓代码相同，优先按日志字段和行为定位，不要只按源码仓路径判断。

### 3.3 判断是否因条件不足回退串行

关键日志，常见为 `info` 级别：

```text
Work itself all. parallelId=%u, cpuCoreNum=%u
```

出现该日志说明底层 sharder 没有提交分裂事件，而是直接执行：

```cpp
work(0, total);
```

常见原因：

- `splitKernelScheduler_ == nullptr`
- `splitKernelGetProcesser_ == nullptr`
- `cpuCoreNum_ <= 1`

优先检查 `RegisterScheduleTask()` 是否成功执行，以及 `aicpuNum_` 是否符合预期。

### 3.4 判断是否退化为单 shard

关键日志，常见为 `info` 级别：

```text
Executes on the current thread by shardNum is 1. parallelId=%u, total=%ld, perUnitSize=%ld
```

出现该日志说明调度器已注册，但底层 sharder 计算后认为只需要一个 shard。

常见原因：

- `total` 太小。
- `perUnitSize` 太大。
- 算子侧传入粒度单位不合理，例如把 byte 粒度当成 element 粒度传入，导致 `blockSize` 过大。

### 3.5 判断是否真正开始并行

关键日志，常见为 `info` 级别：

```text
Op parallel process start. parallelId=%u, shardNum=%ld, blockSize=%ld
```

这是确认底层 sharder 真正进入分裂执行的关键日志。重点检查：

- `shardNum` 是否符合预期。
- `blockSize` 是否过大或过小。
- 同一个 `parallelId` 是否能贯穿后续提交和执行日志。

### 3.6 判断分裂事件是否提交成功

调度提交链路：

```text
splitKernelScheduler_
  -> SubmitSplitKernelTask
  -> BatchAddTask
  -> SubmitBatchSplitKernelEventOneByOne / SubmitBatchSplitKernelEventDc
```

成功日志，常见为 `info` 级别：

```text
Submit split kernel event success. parallelId=%u, submitNum=%ld
Batch submit split kernel event success, parallelId=%u, submitNum=%u
```

异常日志，通常比 `info` 更稳定，可作为强证据：

```text
Submit split kernel task failed, ret=%u, parallelId=%u
Add split kernel task to map failed, parallelId=%u
Submit batch split kernel event failed. parallelId=%u, submitNum=%ld
Submit split kernel event failed. ret=%d, parallelId=%u
```

优先检查：

- `TaskMap` 是否已有未消费完的同类任务。
- 事件队列是否满。
- `halEschedSubmitEvent` 或 `halEschedSubmitEventBatch` 返回值。
- `submitNum` 是否等于预期 `shardNum`。

### 3.7 判断 worker 是否取到事件并执行

关键日志，常见为 `info` 级别：

```text
Begin to process split kernel event. parallelId=%u, threadIdx=%u, type=get
Start call work func. parallelId=%u, shardNum=%ld, taskIndex=%u
End call work func. parallelId=%u, shardNum=%ld, taskIndex=%u
```

判断：

- 有提交成功日志，但没有 `Begin to process split kernel event`：怀疑事件未被 worker 取到、worker 线程异常、event group 或 device 调度异常。
- 有 `Begin to process split kernel event`，但没有 `Start call work func`：重点检查 `TaskMap::PopTask` 是否失败。

相关异常日志，通常比 `info` 更稳定，可作为强证据：

```text
Get split kernel task from map failed, parallelId=%u, ...
Get task from map failed. parallelId=%u
Pop task queue from empty. parallelId=%u
```

### 3.8 提交成功但事件未被下发或未被取到

需要先区分两个概念：

- 提交成功：提交接口返回成功，说明任务队列已放入 `TaskMap`，并且 submit event 接口认为事件提交成功。
- 事件被取到并执行：worker 或当前线程通过 get event 拿到 `EVENT_SPLIT_KERNEL`，随后从 `TaskMap` 弹出 closure 并执行 `work(begin, end)`。

因此，只有提交成功日志不能证明分片已经执行。可用证据需要按 `parallelId` 串起来看。

提交成功的证据，常见为 `info` 级别：

```text
Submit split kernel event success. parallelId=%u, submitNum=%ld
Batch submit split kernel event success, parallelId=%u, submitNum=%u
```

事件被取到的证据，常见为 `info` 级别：

```text
Begin to process split kernel event. parallelId=%u, threadIdx=%u, type=get
```

work 被执行的证据，常见为 `info` 级别：

```text
Start call work func. parallelId=%u, shardNum=%ld, taskIndex=%u
End call work func. parallelId=%u, shardNum=%ld, taskIndex=%u
```

典型异常现象：

- 有 `Submit split kernel event success`，但没有同一 `parallelId` 的 `Begin to process split kernel event`。
- 有 `Op parallel process start`，但长期没有 `Start call work func`。
- 有 `Op parallel process start`，但没有 `Op parallel process finished`，调用线程疑似卡在等待所有 shard 完成。
- `TaskMap` 中任务未被消费，后续同类任务可能触发“上一次队列未消费完”的错误。
- 如果主线程会调用 `DoTaskItself` 辅助取事件，可能看到取事件次数过多的告警。

相关日志，其中 `Get event num has exceeded` 一类通常更适合作为强证据：

```text
Get event num has exceeded %u. parallelId=%u, cpuNumCounter=%ld, shardNum=%ld, opName=%s
Try to add new task queue, but last queue is not been consumed. parallelId=%u, size=%lu, shardNum=%ld
Get split kernel task from map failed, parallelId=%u, ...
```

定位时重点确认：

- `submitNum` 是否等于 `shardNum`。
- `parallelId` 是否一致，避免把其他算子的事件日志误认为当前任务。
- worker 线程是否存活，是否能取到其他类型事件。
- event group、threadIndex、device id 是否与提交侧一致。
- 事件队列是否满，是否存在 submit 成功但后续调度阻塞。
- 当前线程是否进入 `DoTaskItself`，以及 `cpuNumCounter` 是否持续不下降。

结论判断：

- 只有提交成功日志，没有取事件日志：优先怀疑事件调度未下发、worker 未取到事件、线程或 device 调度异常。
- 有取事件日志，但没有 `Start call work func`：优先怀疑 `TaskMap::PopTask` 失败或 taskInfo key 不匹配。
- 有 `Start call work func`，但没有 `End call work func`：优先怀疑 `work(begin, end)` 内部卡死、异常退出或访问非法内存。
- 有所有 `End call work func`，但没有 finished：优先怀疑 semaphore 计数、任务数量和等待数量不一致。

### 3.9 判断 work 本身是否异常

常见底层实现会捕获 `std::exception` 并打印日志，该类异常日志通常可作为强证据：

```text
Exception occurred in work func. parallelId=%u, shardNum=%ld, taskIndex=%u, exception=%s
Run split kernel task failed. parallelId=%u, exception=%s
```

出现该类日志说明调度链路已到达算子 work，重点回到算子分片函数：

- `[begin, end)` 边界是否正确。
- 输入输出指针是否越界。
- 多个 shard 是否写同一地址。
- lambda 捕获对象生命周期是否安全。
- 标量广播、逐元素分支、特殊 dtype 分支是否区分正确。

### 3.10 判断所有 shard 是否完成

正常结束日志，常见为 `info` 级别：

```text
Op parallel process finished. parallelId=%u
```

如果存在 `Op parallel process start`，但没有 finished，优先怀疑：

- 某个 shard 没有执行到 `sem_post`。
- worker 卡死。
- work 内部死循环或阻塞。
- 事件提交数量和实际 closure 数量不一致。
- 主线程卡在 `sem_wait`。

## 4. 关键日志串联模板

排障时建议按 `parallelId` 串联完整链路：

```text
[op]       call ParallelFor: total=..., cpu_num=..., per_unit_size=...
[sharder]  In parallel for. parallelId=X, total=..., perUnitSize=...
[sharder]  Op parallel process start. parallelId=X, shardNum=..., blockSize=...
[sched]    Submit split kernel event success. parallelId=X, submitNum=...
[sched]    Begin to process split kernel event. parallelId=X, threadIdx=...
[sharder]  Start call work func. parallelId=X, shardNum=..., taskIndex=...
[sharder]  End call work func. parallelId=X, shardNum=..., taskIndex=...
[sharder]  Op parallel process finished. parallelId=X
```

如果这条链完整，说明底层分裂调度基本正常；如果结果仍错误，优先检查算子 `work(begin, end)` 的区间计算和内存访问。

## 5. 常见现象速查

| 现象 | 优先怀疑点 |
| --- | --- |
| 算子侧未调用 `ParallelFor` | 算子侧阈值、shape、dtype 或分支条件选择了串行 |
| 算子确认调用 `ParallelFor`，但没有 `In parallel for` | 未进入预期底层实现、链接到其他产物、日志级别问题 |
| 出现 `Work itself all` | 调度器未注册、`cpuCoreNum_ <= 1` |
| 出现 `shardNum is 1` | `perUnitSize` 过大、数据量小、粒度单位传错 |
| `Op parallel process start` 后提交失败 | event 队列满、driver 返回错误、`TaskMap` 添加失败 |
| `PopTask` 失败 | 事件数量和任务队列不匹配、`TaskMap` key 异常、任务已被消费 |
| 并行调用卡住不返回 | 某个 shard 未完成、work 卡死、`sem_wait` 等不到 |
| 并行流程完整但结果错误 | 算子分片边界错误、共享写冲突、lambda 捕获问题、广播逻辑问题 |

## 6. 建议补充的算子侧定位日志

对新写或问题频发的 AICPU 分裂算子，建议在进入 `ParallelFor` 前打印。字段不要求完全一致，但至少应能回答“哪个分支、多少任务、传给 ParallelFor 的粒度是多少”：

```text
op=%s, branch=%s, total=%ld, total_bytes=%ld, cpu_num=%ld, cores=%ld, per_unit=%ld, per_unit_bytes=%ld, parallel_grain=%ld
```

其中：

- `branch`：标识当前 dtype、广播模式或特殊分支。
- `total`：总 work unit 数，通常是元素数或行数。
- `total_bytes`：总处理字节数。
- `cpu_num`：`CpuKernelUtils::GetCPUNum(ctx)` 返回值。
- `cores`：算子侧实际决定使用的核数。
- `per_unit`：期望每个 shard 处理的 work unit 数。
- `per_unit_bytes`：单个 work unit 对应字节数。
- `parallel_grain`：传给 `ParallelFor` 的 `per_unit_size`，如果算子侧没有单独命名，可直接打印实际入参。

如果 work 内部复杂，可以只在 debug 版本中打印首尾 shard：

```text
op=%s, branch=%s, shard begin=%ld, end=%ld, total=%ld
```

避免在高频循环中每个 shard、每个元素都打印，防止日志影响调度时序。

## 7. 定位原则

按以下顺序收敛问题：

1. 有没有满足算子侧调用 `ParallelFor` 的条件。
2. 有没有真正调用 `ParallelFor`。
3. 有没有进入底层 sharder。
4. 有没有计算出多个 shard。
5. 有没有成功提交 `EVENT_SPLIT_KERNEL` 或等价分裂任务事件。
6. worker 有没有取到事件。
7. closure 有没有执行 `work(begin, end)`。
8. 所有 shard 有没有完成。
9. 若流程完整但结果错误，再回查算子 work 的边界、内存和并发写。

最关键的三个字段是 `parallelId`、`shardNum`、`blockSize`。`parallelId` 用于串联 sharder 和 schedule 日志，`shardNum` 与 `blockSize` 用于判断分片是否符合预期。
