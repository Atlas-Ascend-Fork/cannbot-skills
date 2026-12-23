# AICPU DataDump知识地图

## 1. 源码文件概览

| 文件 | 行数 | 职责 |
|------|------|------|
| `dump_task_manager.cpp` | 895 | 单例管理器，负责 dump 配置加载/卸载、任务查找、KFC dump 调度、动态shape/单算子dump |
| `dump_task.cpp` | 1585 | 单个 dump 任务实体，负责预处理、数据搬运、统计计算、文件写出 |
| `dump_task_kfc.cpp` | 56 | KFC（Kernel Fusion Core）dump 的 C 接口包装层 |
| `dump_task.h` | 706 | 类声明、数据结构定义、`DataStats` 统计模板类 |

---

## 2. 核心类结构

```
OpDumpTaskManager (单例)
├── dumpTaskMap_       : multimap<TaskInfo, shared_ptr<OpDumpTask>>   // 已加载的dump任务（静态shape模型场景）
├── modelIdToTask_     : map<uint32_t, set<TaskInfo>>                 // modelId → 任务集合
├── kfcDumpTaskMap_    : map<KfcDumpTask, shared_ptr<OpDumpTask>>     // KFC dump 任务映射
├── kfcDumpInfoMap_    : map<KfcDumpTask, shared_ptr<KfcDumpInfo>>    // KFC dump 信息映射
├── custDumpTaskMap_   : map<TaskInfo, bool>                          // 自定义dump标记
├── dumpTaskMapMtx_    : mutex  // 保护 dumpTaskMap_ 和 modelIdToTask_
└── kfcDumpTaskMapMtx_ : mutex  // 保护 kfcDumpTaskMap_ 和 kfcDumpInfoMap_

OpDumpTask (单任务实体)
├── baseDumpData_         : toolkit::dumpdata::DumpData (protobuf)      // dump 元数据
├── inputsBaseAddr_       : vector<uint64_t>                             // 输入地址列表
├── outputsBaseAddr_      : vector<uint64_t>                             // 输出地址列表
├── buff_ / buffSize_     : unique_ptr<char[]> + uint64_t               // 搬运缓冲区（128MB分片）
├── dumpMtx_              : mutex                                       // 任务级锁
├── isSingleOrUnknowShapeOp_ : bool                                     // ★ 是否为动态shape/单算子场景
├── kfcDumpFunc_          : 函数指针 (dlsym 动态获取)
└── dumpMode_             : DumpMode (TENSOR_DUMP_DATA / STATS_DUMP_DATA)

DumpSessionManager (单例)
├── sessionsMap_       : unordered_map<threadId, IDE_SESSION>        // 线程级IDE会话
└── mutex_             : mutex

DataStats<T> (模板统计类)
├── Stats()           : 遍历数据，计算 max/min/avg/nan/inf
└── 子类: NormalDataStats, EigenDataStats, Uint8DataStats, Int8DataStats
```

---

## 3. DataDump 两大业务场景

DataDump 存在两条核心业务路径，对应不同的使用场景：

| 维度 | DumpOpInfo（静态shape模型场景） | DumpOpInfoForUnknowShape（动态shape / 单算子场景） |
|------|------|------|
| **触发方式** | 调度器每个算子执行完毕后触发 | Host 侧直接发送 protobuf 请求 |
| **任务生命周期** | Load → DumpOpInfo × N → Unload（持久化） | 临时创建 → 单次 Dump → 立即清理 |
| **任务存储** | 存入 `dumpTaskMap_`（multimap） | **不存入** `dumpTaskMap_`，栈上临时变量 |
| **地址解析** | 需间接解引用（RAW_ADDR/NOTILING_ADDR） | `isSingleOrUnknowShapeOp_=true`，直接使用原始地址 |
| **NOTILING 处理** | `ProcessngNoTiliInput/Output` 解析 TensorDesc | **跳过**（直接 return OK） |
| **dumpSwitch 支持** | 无 | 支持位图开关（溢出检测/统计/tensor） |
| **task 数量** | 可包含多个 task（含 FFTS_PLUS 多 context） | DoDump: 仅1个；DoDumpBySwitchBitmap: 最多2个 |
| **modelId 关联** | 支持 `modelIdToTask_` 映射 + EndGraph 步数更新 | 无 modelId 管理 |
| **锁操作** | 手动 lock/unlock `dumpTaskMapMtx_` | 无锁（const 方法，无需访问共享 map） |

---

## 4. 业务流程详解

### 4.1 静态 Shape 模型场景（DumpOpInfo）

#### 4.1.1 总体流程

```
Host (GE/ACL)
  │
  ├── [1] 发送 OpMappingInfo protobuf 到设备侧
  │       flag=0x01 → Load; flag=0x00 → Unload
  │
  ▼
OpDumpTaskManager::LoadOpMappingInfo(infoAddr, len)          ← dump_task_manager.cpp:288
  │
  ├── 解析 protobuf (OpMappingInfo)
  ├── 提取 optionalParam (modelName, modelId, stepIdAddr, ...)
  ├── 解析 dumpStep 字符串 ("0|5-10" → DumpStep)
  │
  ├── flag=0x01 → Load()
  │   ├── 遍历 task 列表
  │   │   ├── 普通任务: 创建 OpDumpTask → PreProcessOpMappingInfo(isSingleOrUnknowShapeOp=false)
  │   │   │                                → 存入 dumpTaskMap_
  │   │   └── FFTS_PLUS: 按 context 拆分为多个 OpDumpTask → 分别存入
  │   └── 关联 modelId → TaskInfo 映射
  │
  └── flag=0x00 → Unload()
      ├── 遍历 task 列表，从 dumpTaskMap_ 清除
      └── 清除 modelId 映射
```

#### 4.1.2 调度器触发 Dump（每个算子执行完毕后）

```
调度器触发 dump:
  │
  ▼
OpDumpTaskManager::DumpOpInfo(streamId, taskId)              ← dump_task_manager.cpp:321
  │
  ├── 构造 TaskInfo，在 dumpTaskMap_ 中查找
  ├── 拷贝 shared_ptr 到局部 vector（释放锁）
  │
  ├── 遍历匹配的 OpDumpTask:
  │   ├── MakeDumpOpInfoforKfc()  → 注册到 kfcDumpTaskMap_
  │   ├── OpDumpTask::DumpOpInfo()
  │   │   ├── GetDumpNumber()     → 获取当前 step（读取 HBM 上的 stepIdAddr）
  │   │   ├── ProcessngNoTiliInput/Output() → 处理 NOTILING 地址（解引用 HBM TensorDesc）
  │   │   ├── NeedDump(step)      → 判断当前 step 是否需要 dump
  │   │   ├── UpdateDumpData()    → 解析间接地址（RAW_ADDR/NOTILING_ADDR 二次解引用）
  │   │   └── ProcessDumpOpInfo() → 按 dumpMode 分发:
  │   │       ├── TENSOR_DUMP_DATA → ProcessDumpTensor()
  │   │       │   ├── 分配 buff_ (max=128MB)
  │   │       │   ├── 序列化 protobuf 到 buff_
  │   │       │   ├── ProcessInputDump()   → memcpy HBM→DDR, 分片写出
  │   │       │   ├── ProcessOutputDump()  → memcpy HBM→DDR, 分片写出
  │   │       │   ├── ProcessOpBufferDump()
  │   │       │   ├── ProcessOpWorkspaceDump()
  │   │       │   └── 通过 IdeDumpData() 写出到 IDE daemon
  │   │       │
  │   │       └── STATS_DUMP_DATA → ProcessDumpStatistic()
  │   │           ├── 检查是否支持 KFC dump
  │   │           ├── 支持 → ProcessKfcDumpStats() → 调用 KFC 算子
  │   │           └── 不支持 → ProcessDumpStats()
  │   │               ├── GenerateDataStatsInfo() → 统计 max/min/avg/nan/inf
  │   │               └── 输出 CSV 文件
  │   │
  │   └── ClearKfcDumpTaskInfo() → 清理 KFC 映射
  │
  └── ProcessEndGraph() → 更新 model 内所有 task 的 dumpNum
```

### 4.2 动态 Shape / 单算子场景（DumpOpInfoForUnknowShape）

此场景下 `isSingleOrUnknowShapeOp_=true`，其核心特点是：
- **不经过 Load/Unload 周期**，无需在 `dumpTaskMap_` 中注册
- **不进行间接地址解引用**，直接使用 protobuf 中的原始地址
- **不进行 NOTILING TensorDesc 解析**
- **支持 dumpSwitch 位图开关**，可实现溢出检测后条件 dump

#### 4.2.1 入口流程

```
Host (GE/ACL 单算子 / 动态shape算子)
  │
  ├── 发送 OpMappingInfo protobuf（包含完整的 input/output 地址信息）
  │   地址直接为数据实际存放地址，非指针的指针
  │
  ▼
OpDumpTaskManager::DumpOpInfoForUnknowShape(opMappingInfoAddr, opMappingInfoLen) ← dump_task_manager.cpp:415
  │
  ├── 校验 opMappingInfoAddr 非0
  ├── 从设备内存构造 protobuf 字符串并解析 OpMappingInfo
  ├── 提取 optionalParam
  ├── 检查 dumpSwitch 位图:
  │   ├── 无 dumpSwitch → DoDump()                        ← dump_task_manager.cpp:441
  │   └── 有 dumpSwitch → DoDumpBySwitchBitmap()           ← dump_task_manager.cpp:549
  │
  └── 返回结果
```

#### 4.2.2 DoDump 分支（无 dumpSwitch 开关）

```
DoDump(opMappingInfo, optionalParam)                         ← dump_task_manager.cpp:441
  │
  ├── 校验 task_size == 1（动态shape/单算子仅允许1个task）
  ├── 提取 dumpPath、dumpStepStr → 解析 DumpStep
  ├── 创建临时 OpDumpTask
  │
  ├── PreProcessOpMappingInfo(task, ..., isSingleOrUnknowShapeOp=true)  ← dump_task.cpp:290
  │   ├── 设置 isSingleOrUnknowShapeOp_ = true
  │   ├── 解析 task 中的 input/output/buffer/workspace 到 baseDumpData_
  │   ├── 记录 inputsBaseAddr_、outputsBaseAddr_（RAW地址）
  │   └── 注意: NOTILING_ADDR 类型的 shape/size 也在此时从 protobuf 填充
  │            （静态shape场景下 NOTILING 的 shape 在运行时才解析）
  │
  ├── 构造 KfcDumpTask + TaskInfoExt + DumpFileName
  ├── MakeDumpOpInfoforKfc() → 注册 KFC 映射
  │
  ├── OpDumpTask::DumpOpInfo(dumpTaskInfo, dumpFileName)     ← dump_task.cpp:833
  │   ├── GetDumpNumber() → 获取 dumpNumber
  │   ├── ProcessngNoTiliInput()  → isSingleOrUnknowShapeOp_=true → 直接 return OK
  │   ├── ProcessngNoTiliOutput() → isSingleOrUnknowShapeOp_=true → 直接 return OK
  │   ├── NeedDump(step) → 判断是否需要 dump
  │   ├── UpdateDumpData() → GetInputDataAddr / GetOutputDataAddr
  │   │   ├── isSingleOrUnknowShapeOp_=true → 直接使用 baseAddr（不做间接解引用）
  │   │   └── 静态shape场景: addrType != RAW_ADDR 时需一次/二次解引用
  │   └── ProcessDumpOpInfo() → 同静态shape的后续流程
  │
  ├── ClearBaseDumpData() → 清理临时任务的 protobuf 数据
  └── ClearKfcDumpTaskInfo() → 清理 KFC 映射
```

#### 4.2.3 DoDumpBySwitchBitmap 分支（有 dumpSwitch 位图开关）

```
DoDumpBySwitchBitmap(opMappingInfo, optionalParam, switchBitMap) ← dump_task_manager.cpp:549
  │
  ├── 检查位图有效性:
  │   ├── switchBitMap==0 → 关闭 dump，直接返回 OK
  │   └── OVERFLOW_DUMP_BIT 置位但 halTsdrvCtl/drvDeviceOpen 不可用 → 返回 OK
  │
  ├── 根据 switchBitMap 确定 dumpMode:
  │   ├── STATS_DUMP_BIT(0x02) 置位 → STATS_DUMP_DATA
  │   ├── TENSOR_DUMP_BIT(0x01) 置位 → TENSOR_DUMP_DATA（优先级更高）
  │   └── 默认 → TENSOR_DUMP_DATA
  │
  ├── 解析 dumpStep，获取 hostPid / deviceId
  ├── 校验 taskSize <= 2（MAX_TASK_SIZE）
  │
  ├── 遍历每个 task:
  │   ├── 创建临时 OpDumpTask
  │   │
  │   ├── [溢出检测] OVERFLOW_DUMP_BIT(0x04) 置位时:
  │   │   ├── EnsureDeviceOpened() → 通过 static once_flag 打开设备
  │   │   ├── GetAndClearOverflowStatus() → halTsdrvCtl 查询溢出状态
  │   │   └── overflowStatus==0 → 未溢出，跳过 dump
  │   │
  │   ├── PreProcessOpMappingInfo(task, ..., isSingleOrUnknowShapeOp=false)
  │   │   └── ★ 注意: 此处 isSingleOrUnknowShapeOp=false，会走静态shape的地址解析逻辑
  │   │
  │   ├── 构造 KfcDumpTask + TaskInfoExt + DumpFileName
  │   ├── MakeDumpOpInfoforKfc() → 注册 KFC 映射
  │   ├── OpDumpTask::DumpOpInfo() → 执行 dump
  │   ├── ClearBaseDumpData() → 清理
  │   └── ClearKfcDumpTaskInfo() → 清理 KFC 映射
  │
  └── 返回结果
```

### 4.3 KFC Dump 流程（统计dump的硬件加速路径）

```
KFC 算子侧调用:
  │
  ├── AicpuGetOpTaskInfo(taskKey, &ptr)                     ← dump_task_kfc.cpp:15
  │   └── OpDumpTaskManager::GetDumpOpTaskDataforKfc()
  │       ├── 在 kfcDumpTaskMap_ 中查找 OpDumpTask
  │       ├── 创建 KfcDumpInfo，提取 input/output/shape 信息
  │       └── 返回 KfcDumpInfo 指针给 KFC 算子
  │
  └── AicpuDumpOpTaskData(taskKey, dumpPtr, length)         ← dump_task_kfc.cpp:34
      └── OpDumpTaskManager::DumpOpTaskDataforKfc()
          ├── 获取 dump 路径和 IDE session
          └── 调用 OpDumpTask::Dump() 写出数据
```

---

## 5. 地址解析机制对比

这是动态shape/单算子场景与静态shape场景最关键的区别之一：

### 5.1 GetInputDataAddr / GetOutputDataAddr 行为差异

```
GetInputDataAddr(dataAddr, i)                                ← dump_task.cpp:354
  │
  ├── baseAddr = inputsBaseAddr_[i]
  ├── dataAddr = baseAddr
  │
  ├── isSingleOrUnknowShapeOp_ == true (动态shape/单算子):
  │   └── 直接返回 baseAddr ★ 无间接解引用
  │
  └── isSingleOrUnknowShapeOp_ == false (静态shape模型):
      ├── baseAddr==0 → 返回0
      ├── addrType == RAW_ADDR → 返回 baseAddr
      ├── addrType != RAW_ADDR → dataAddr = *(uint64_t*)baseAddr  ← 一次间接解引用
      └── addrType == NOTILING_ADDR → dataAddr = *(uint64_t*)dataAddr  ← 二次间接解引用
```

### 5.2 ProcessngNoTiliInput / ProcessngNoTiliOutput 行为差异

```
ProcessngNoTiliInput()                                       ← dump_task.cpp:667
  │
  ├── isSingleOrUnknowShapeOp_ == true → 直接 return OK ★ 跳过 NOTILING 处理
  │
  └── isSingleOrUnknowShapeOp_ == false:
      └── 遍历 input，对于 NOTILING_ADDR 类型:
          ├── 一次解引用 baseAddr → dataAddr
          ├── 从 dataAddr 处读取 RuntimeTensorDesc（HBM 地址）
          ├── 解析 shape、originalShape、dtype
          └── 计算真实数据 size
```

---

## 6. 数据搬运路径（TENSOR_DUMP_DATA 模式）

```
HBM (设备内存)                    DDR (AICPU 内存)                    Host (IDE daemon)
─────────────────────────────────────────────────────────────────────────────────────
input.address ────┐
                  │ memcpy_s (128MB分片)
output.address ───┤─────────────────► buff_ [unique_ptr<char[]>] ────► IdeDumpData()
buffer.address ───┤                  │                                  ↓
workspace.addr ───┘                  │    前缀: uint64_t protobuf_size   写出到文件
                                     │    + protobuf 序列化数据
                                     │    + 原始 tensor 数据
                                     │
                                     └──→ Dump() 函数循环调用 IdeDumpData()
                                          isLastSlice=true 标记最后一片
```

---

## 7. dumpSwitch 位图开关机制（动态shape/单算子专属）

```
dumpSwitch 位图定义:
  ├── bit0 (0x01): TENSOR_DUMP_BIT → 张量数据 dump
  ├── bit1 (0x02): STATS_DUMP_BIT  → 统计信息 dump
  └── bit2 (0x04): OVERFLOW_DUMP_BIT → 溢出检测后条件 dump

DumpOpInfoForUnknowShape
  │
  ├── CheckAndGetDumpBitmap() → 读取 dumpSwitchAddr 处的 uint64_t
  │
  ├── 无 dumpSwitch:
  │   └── DoDump() → task_size==1, dumpMode 由 protobuf 的 dump_data 字段决定
  │
  └── 有 dumpSwitch:
      └── DoDumpBySwitchBitmap()
          ├── switchBitMap==0 → 不 dump
          ├── OVERFLOW_DUMP_BIT + (halTsdrvCtl==null || drvDeviceOpen==null) → 不 dump
          ├── bit2 置位: 查询溢出状态，未溢出则跳过
          ├── bit1 置位: STATS_DUMP_DATA
          ├── bit0 置位: TENSOR_DUMP_DATA（覆盖 stats）
          └── 遍历 task（最多2个），逐个 dump
```

---

## 8. 可能导致进程 Core 的场景分析

### 8.1 静态 Shape 场景 — HBM 地址无效解引用

**风险等级**: ★★★★★

**涉及的代码**:

| 位置 | 代码 | 崩溃点 |
|------|------|--------|
| dump_task.cpp:368 | `dataAddr = *(PtrToPtr<void, uint64_t>(ValueToPtr(baseAddr)))` | `baseAddr` 是 HBM 地址，直接解引用 → 若地址非法则 SIGSEGV |
| dump_task.cpp:371 | `dataAddr = *(PtrToPtr<void, uint64_t>(ValueToPtr(dataAddr)))` | NOTILING 二次间接解引用 |
| dump_task.cpp:450-453 | output 同样的间接解引用 | 同上 |
| dump_task.cpp:408 | `memcpy_s(buff_.get()+offset, ..., ValueToPtr(srcAddr), actSize)` | `srcAddr` 为 HBM 地址，memcpy 直接读取设备内存 |
| dump_task.cpp:53 | `*(optionalParam_.stepIdAddr)` | stepIdAddr 指向 HBM，若地址无效 → SIGSEGV |
| dump_task.cpp:62 | `*(optionalParam_.iterationsPerLoopAddr)` | 同上 |
| dump_task.cpp:70 | `*(optionalParam_.loopCondAddr)` | 同上 |

**分析**: 仅在静态shape场景（`isSingleOrUnknowShapeOp_=false`）下会发生间接地址解引用。动态shape/单算子场景直接使用 baseAddr，跳过这些解引用。

**典型触发场景**:
- 模型已销毁但 dump 任务仍存在，input/output 地址指向已释放的 HBM 区域
- FFTS_PLUS 场景中 context 的 input/output 地址在算子执行前就变了
- `stepIdAddr`、`loopCondAddr` 等在 Host 侧分配但生命周期短于 dump 任务

### 8.2 DataStats 统计中空数据/零元素访问

**风险等级**: ★★★★★

**涉及的代码**: `dump_task.cpp:1380-1383`（`DataStats<T>::Stats()`）

```cpp
maxValue_ = minValue_ = data_[0];   // 如果 count_==0 (dataSize < sizeof(T))
for (uint64_t i = 0UL; i < count_; ++i) {
    T ele = data_[i];               // data_ 指向无效地址
```

**分析**:
- 构造函数 `count_ = dataSize_ / sizeof(T)`，如果 `dataSize < sizeof(T)`，则 `count_ = 0`
- 但 `data_[0]` 仍然被执行 → 如果 `data_` 指向刚好不够 sizeof(T) 的区域 → 越界读
- 此问题对**两种场景**都存在 — 统计路径共用同一段 `GenerateDataStatsInfo` 代码

### 8.3 DumpOpInfo 中的锁管理异常（仅静态 Shape 场景）

**风险等级**: ★★★★☆

**涉及的代码**: `dump_task_manager.cpp:349-364`

```cpp
dumpTaskMapMtx_.lock();                          // 手动加锁
const auto range = dumpTaskMap_.equal_range(curTaskInfo);
if (range.first == range.second) {
    dumpTaskMapMtx_.unlock();                     // 提前解锁路径1
    return AICPU_SCHEDULE_OK;
} else {
    std::vector<std::shared_ptr<OpDumpTask>> opDumptasks;
    for (auto item = range.first; item != range.second; ++item) {
        std::shared_ptr<OpDumpTask> opDumpTask = item->second;
        opDumptasks.push_back(std::move(opDumpTask));  // move 导致原 shared_ptr 变空
    }
    dumpTaskMapMtx_.unlock();                     // 解锁路径2
    ...
}
```

**分析**:
- 使用手动 `lock()/unlock()` 而非 `lock_guard`，异常路径容易遗漏解锁
- `std::move(opDumpTask)` 移动的是局部副本（`opDumpTask = item->second` 是拷贝），不会使 map 中元素变空，但 `DumpOpInfo` 中 `std::move(item->second)` 改为了移动 map 中的元素
- 此问题**仅影响静态shape场景**，动态shape场景不涉及 `dumpTaskMap_` 操作

### 8.4 DoDumpBySwitchBitmap 中 isSingleOrUnknowShapeOp=false 的问题

**风险等级**: ★★★★★

**涉及的代码**: `dump_task_manager.cpp:604`

```cpp
ret = opDumpTaskPtr->PreProcessOpMappingInfo(task, dumpPath, optionalParam, dumpStep, dumpMode, false);
//                                                                                       ↑ false
```

**分析**:
- `DoDumpBySwitchBitmap` 中调用 `PreProcessOpMappingInfo` 时传入 `isSingleOrUnknowShapeOp=false`
- 这意味着即使在动态shape/单算子场景中，如果走了 `DoDumpBySwitchBitmap` 路径，后续 `GetInputDataAddr`/`GetOutputDataAddr` 仍然会执行间接地址解引用
- `ProcessngNoTiliInput/Output` 也不会被跳过
- **这可能是一个设计问题**：如果调用方传入的地址是 RAW 地址而非指针的指针，间接解引用会导致读取到错误数据甚至 SIGSEGV

### 8.5 EnsureDeviceOpened 中的静态变量问题（仅 dumpSwitch 场景）

**风险等级**: ★★★☆☆

**涉及的代码**: `dump_task_manager.cpp:532-547`

```cpp
static std::once_flag drvOpenflag;
static bool isDeviceOpen = false;
std::call_once(drvOpenflag, [&]() {
    drvDeviceOpen(..., deviceId);
});
```

**分析**:
- `static` 变量在整个进程生命周期只初始化一次
- 如果第一个调用的 `deviceId` 打开失败，后续所有 deviceId 的调用都会返回 false
- `deviceId` 参数被忽略——第一次成功后，后续不同的 deviceId 也不会重新打开
- 此问题**仅影响动态shape/单算子场景中的溢出检测路径**（`DoDumpBySwitchBitmap` 中 `OVERFLOW_DUMP_BIT` 置位时）

### 8.6 PreProcessUdfOpMappingInfo 中的指针运算越界

**风险等级**: ★★★★★

**涉及的代码**: `dump_task.cpp:1484-1498`

```cpp
char_t *addr = PtrToPtr<void, char_t>(ValueToPtr(PtrToValue(dumpInfo) + sizeof(uint64_t *)));
uint64_t addrLength = *(PtrToPtr<uint8_t, uint64_t>(dumpInfo));
char_t *path = PtrToPtr<void, char_t>(ValueToPtr(PtrToValue(addr) + addrLength + sizeof(uint64_t *)));
uint64_t pathLength = *(PtrToPtr<char_t, uint64_t>(addr + addrLength));
```

**分析**:
- 直接对用户传入的 `dumpInfo` 做指针偏移运算
- `addrLength` 从 `dumpInfo` 头部读取，若值被篡改或数据损坏 → `addr + addrLength` 越界
- `pathLength` 的读取在 `addr + addrLength` 处，越界可能已经发生
- 此问题与场景无关，UDF dump 是独立入口

### 8.7 SerializeToArray 缓冲区不足

**风险等级**: ★★★★☆

**涉及的代码**: `dump_task.cpp:888-910`

**分析**:
- `buffSize_` = `min(totalSize, 128MB)`
- 确保 `buffSize_ >= ByteSizeLong() + sizeof(uint64_t)`
- `ByteSizeLong()` 返回 `size_t`，强转为 `int32_t` 前已有校验
- 但 protobuf 元数据 + 所有 tensor 总大小可能超过 2GB（INT_MAX），虽有校验但保护在 DumpOpInfo 入口而非 ProcessDumpTensor 内部
- **两种场景共用此路径**

### 8.8 UpdateDumpNumByModelId 中的 shared_ptr 移动

**风险等级**: ★★★★☆

**涉及的代码**: `dump_task_manager.cpp:645-665`

**分析**:
- 使用 `lock_guard` 保护（比 DumpOpInfo 安全）
- `std::move(opDumpTask)` 移动的是局部副本，不会使 map 中元素变空
- 当前代码安全，但与 DumpOpInfo 中的 `std::move(item->second)` 风格不一致
- **仅静态shape场景**涉及（EndGraph 触发）

### 8.9 protobuf 解析 — 无长度校验的字符串构造

**风险等级**: ★★★☆☆

**涉及的代码**:
- 静态shape: `dump_task_manager.cpp:304` — `string(infoAddr, len)` infoAddr 由外部传入
- 动态shape: `dump_task_manager.cpp:424` — 从 `opMappingInfoAddr` 构造字符串，地址为 0 已有校验

**分析**:
- 静态shape入口已有 `nullptr` 检查（:299），动态shape入口已有 `==0` 检查（:419）
- `ParseFromString` 解析失败返回 false，不会 core

### 8.10 DumpSessionManager 会话泄漏

**风险等级**: ★★★☆☆

**涉及的代码**: `dump_task.cpp:1524-1584`

**分析**:
- `sessionsMap_` 以线程 ID 为 key，每个线程创建一个 `IDE_SESSION`
- AICPU 调度器创建大量短命线程 → session 泄漏
- `IdeDumpStart()` 连接 `127.0.0.1:22118`，IDE daemon 未运行 → session 为 nullptr
- dump_task.cpp:643 处 `ideSession == nullptr` 返回错误，但 `IdeDumpStart` 返回非空但无效指针 → 后续 `IdeDumpData` 可能 core
- **两种场景共用**

---

## 9. Core 场景汇总表

| 编号 | 场景 | 适用场景 | 触发条件 | 崩溃类型 | 代码位置 | 严重度 |
|------|------|---------|---------|---------|---------|--------|
| 8.1 | HBM 地址无效解引用 | 静态shape | 模型销毁后触发 dump | SIGSEGV | dump_task.cpp:368,450,408 | ★★★★★ |
| 8.2 | DataStats 零元素访问 | 通用 | dataSize < sizeof(T) | SIGSEGV | dump_task.cpp:1383 | ★★★★★ |
| 8.3 | 锁管理 + shared_ptr move | 静态shape | 并发 DumpOpInfo + Unload | 数据竞争/SIGSEGV | dump_task_manager.cpp:349-364 | ★★★★☆ |
| 8.4 | DoDumpBySwitchBitmap 地址解引用 | 动态shape(位图开关) | RAW地址被间接解引用 | 数据错误/SIGSEGV | dump_task_manager.cpp:604 | ★★★★★ |
| 8.5 | EnsureDeviceOpened 静态变量 | 动态shape(溢出检测) | 多设备/首次打开失败 | 功能错误 | dump_task_manager.cpp:532 | ★★★☆☆ |
| 8.6 | UDF dump 指针运算越界 | UDF场景 | dumpInfo 数据损坏 | SIGSEGV | dump_task.cpp:1491-1494 | ★★★★★ |
| 8.7 | buffSize 截断 + 序列化越界 | 通用 | 超大 protobuf 元数据 | SIGSEGV | dump_task.cpp:888-910 | ★★★★☆ |
| 8.8 | UpdateDumpNumByModelId move | 静态shape | 代码重构风险 | 潜在 SIGSEGV | dump_task_manager.cpp:655 | ★★★★☆ |
| 8.9 | protobuf 解析 nullptr | 通用 | infoAddr 为空 | SIGSEGV | dump_task_manager.cpp:304/424 | ★★★☆☆ |
| 8.10 | IDE session 无效 | 通用 | daemon 未运行/连接断开 | SIGSEGV | dump_task.cpp:643 | ★★★☆☆ |

---

## 10. 最常见 Core 路径详解

### 10.1 静态 Shape 场景 — 模型销毁后 dump 触发 SIGSEGV

```
[Host] GE 销毁模型，释放 HBM 内存
  │
[AICPU] 调度器触发算子完成事件
  │
  └── OpDumpTaskManager::DumpOpInfo(streamId, taskId)
      ├── 在 dumpTaskMap_ 找到 OpDumpTask（尚未 Unload）
      ├── OpDumpTask::DumpOpInfo()
      │   ├── UpdateDumpData()
      │   │   └── GetInputDataAddr(i)  [isSingleOrUnknowShapeOp_=false]
      │   │       └── dataAddr = *(PtrToPtr<void, uint64_t>(ValueToPtr(baseAddr)))
      │   │           └── ❌ SIGSEGV — baseAddr 指向已释放的 HBM 区域
      │   └── 或者进入 ProcessInputDump()
      │       └── memcpy_s(buff_, emptySize, ValueToPtr(srcAddr), actSize)
      │           └── ❌ SIGSEGV — srcAddr 在已释放的 HBM 区域
```

### 10.2 动态 Shape 场景 — DoDumpBySwitchBitmap 中间接解引用 RAW 地址

```
[Host] 发送动态shape算子的 dump 请求，带 dumpSwitch 位图
  │
[AICPU] DumpOpInfoForUnknowShape
  ├── CheckAndGetDumpBitmap() → switchBitMap != 0
  └── DoDumpBySwitchBitmap()
      ├── PreProcessOpMappingInfo(..., isSingleOrUnknowShapeOp=false)  ← ★ 传了 false
      ├── OpDumpTask::DumpOpInfo()
      │   ├── UpdateDumpData()
      │   │   └── GetInputDataAddr(i)  [isSingleOrUnknowShapeOp_=false]
      │   │       └── dataAddr = *(PtrToPtr<void, uint64_t>(ValueToPtr(baseAddr)))
      │   │           └── ❌ baseAddr 是 RAW 数据地址，解引用后得到的是数据内容而非地址
      │   │               → 后续 memcpy_s 使用错误地址 → SIGSEGV 或数据错乱
```

### 10.3 DataStats 零大小统计导致 SIGSEGV（两种场景共用）

```
GenerateDataStatsInfo(dataAddr=0x1000, dataSize=2, DT_FLOAT)    // float=4字节, dataSize=2
  │
  └── NormalDataStats<float>(dataAddr=0x1000, dataSize=2)
      ├── count_ = 2 / 4 = 0    // 不足一个 float
      └── Stats()
          ├── maxValue_ = minValue_ = data_[0]   // ❌ SIGSEGV — data_ 可能在边界
          │   (dataSize=2 但 float 需要 4 字节)
```

---

## 11. 问题与解决方案

| 编号 | 问题 | 适用场景 | 解决方案 |
|------|------|---------|----------|
| 8.1 | HBM 地址在 dump 时可能已失效 | 静态shape | 在 `GetInputDataAddr`/`GetOutputDataAddr` 中增加地址有效性校验（如通过驱动接口查询）；或在 Unload 时确保调度器不再触发该 task 的 dump |
| 8.2 | DataStats 零元素访问 | 通用 | 在 `Stats()` 入口增加 `if (count_ == 0) return` |
| 8.3 | 手动锁管理不安全 | 静态shape | 将 `dumpTaskMapMtx_.lock()/unlock()` 替换为 `std::lock_guard` |
| 8.4 | DoDumpBySwitchBitmap 中 isSingleOrUnknowShapeOp 应为 true | 动态shape(位图) | 将 `PreProcessOpMappingInfo` 的最后一个参数改为 `true`，或者在调用前校验地址类型 |
| 8.5 | EnsureDeviceOpened 只打开一次 | 动态shape(溢出) | 移除 `static`，改用 per-device map 管理设备打开状态 |
| 8.6 | UDF dump 指针运算越界 | UDF | 先校验 `addrLength + 2*sizeof(uint64_t) <= length`，再读取 pathLength |
| 8.7 | buffSize 截断导致越界 | 通用 | 确保 `buffSize_` 不小于 `baseDumpData_.ByteSizeLong() + sizeof(uint64_t)`（已实现，建议加 assert） |
| 8.10 | IDE session 可能无效 | 通用 | 在 `Dump()` 函数中对 `ideSession` 做更严格的校验，考虑 heartbeat 检测 |

---

## 12. 日志体系与关键关键字

### 12.1 日志文件分布

一次 DataDump 测试/训练后收集的日志通常包含以下文件：

```
log/
├── debug/
│   ├── plog/<pid>_<timestamp>.log        ← Host 侧 GE/RUNTIME/IDEDD 全量日志（debug 级别）
│   └── device-0/device-<pid>_<ts>.log    ← Device 侧 AICPU scheduler 全量日志（debug 级别）
├── run/
│   ├── plog/<pid>_<timestamp>.log        ← Host 侧关键路径日志（run 级别，精简）
│   └── device-0/device-<pid>_<ts>.log    ← Device 侧关键路径日志（run 级别，精简）
├── dmesg_host.log                        ← Host 内核日志（含 segfault/coredump 信息）
└── msnpureport.log                       ← 日志收集工具自身的运行记录
```

**阅读顺序建议**: 先看 `run/device-0` 快速定位问题阶段，再看 `debug/device-0` 获取详细信息，必要时查看 `plog` 关联 Host 侧行为。

### 12.2 关键日志关键字速查表

按 DataDump 流程阶段组织。"代码格式串"列是源码中的原始日志格式字符串（`%` 占位符表示运行时变化的值），"grep 搜索词"列是建议在日志文件中搜索的固定关键字。

#### 阶段一：Dump 初始化（Host 侧）

| 代码格式串 | grep 搜索词 | 源码文件:行号 | 含义 | 正常 vs 异常 |
|-----------|------------|-------------|------|-------------|
| `"start to do dump init"` | `start to do dump init` | adx_datadump_server.cpp:71 | IDEDD 线程启动 | 有此日志说明 ACL 层 dump 开关已生效 |
| `"AdxDumpRecord init failed."` | `AdxDumpRecord init failed` | adx_datadump_server.cpp:77 | IDEDD 初始化失败 | 出现说明 IDE daemon 内部错误 |
| `"dumpPath prefix is %s"` | `dumpPath prefix is` | adx_dump_record.cpp:233 | dump 文件输出路径 | 检查路径是否合法、磁盘是否可写 |
| `"record remote dump temp path: %s"` | `record remote dump temp path` | adx_dump_record.cpp:238 | 远端 dump 临时路径 | 路径非法会导致后续写文件失败 |
| `"start dump thread, remote dump record temp path : %s."` | `start dump thread` | adx_dump_record.cpp:655 | dump 写盘线程启动 | 无此日志说明线程未启动 |
| `"dump init number: %d"` | `dump init number` | adx_dump_record.cpp:176 | dump 初始化计数 | 用于追踪多次 init/uninit 配对 |

#### 阶段二：LoadOpMapping（Device 侧 — dump 配置加载）

| 代码格式串 | grep 搜索词 | 源码文件:行号 | 含义 | 正常 vs 异常 |
|-----------|------------|-------------|------|-------------|
| `"Begin to load op mapping event."` | `Begin to load op mapping event` | aicpusd_event_process.cpp:567 | 收到 Load 事件 | 有 Load 必须有此日志 |
| `"Load op mapping info, size[%u], streamId[%u], taskId[%u]"` | `Load op mapping info` | dump_task_manager.cpp:299 | protobuf 大小和 stream/task | size=0 或 streamId 异常需关注 |
| `"op mapping info addr is null"` | `op mapping info addr is null` | dump_task_manager.cpp:301 | 地址为空 | 不应出现 |
| `"parse op mapping info failed"` | `parse op mapping info failed` | dump_task_manager.cpp:308 | protobuf 解析失败 | 不应出现 |
| `"Flag [%d] invalid, allow [0x00, 0x01]"` | `Flag.*invalid` | dump_task_manager.cpp:316 | flag 参数非法 | 不应出现 |
| `"Step need to dump[%s]."` | `Step need to dump` | dump_task_manager.cpp:715 | 解析 dump step 配置 | `[]` 表示 dump 所有 step |
| `"MallocMemory, func=new, size=%zu, purpose=data dumper"` | `MallocMemory.*data dumper` | dump_task_manager.cpp:136 | 为每个 dump task 分配内存 | 每个算子一次，次数应与 task 数一致 |
| `"Load Dump data is %d"` | `Load Dump data is` | dump_task_manager.cpp:142 | dump 模式标记 | `0`=TENSOR 模式；非零需确认 |
| `"Base path[%s], has model name[%d], model name[%s], has model id[%d], model id[%u]."` | `Base path.*has model name` | dump_task.cpp:299 | 路径和模型信息 | 路径为空或 model id 异常需关注 |
| `"[stream id:%u, task id:%u, context id:%u] op name[%s], op type[%s]"` | `stream id.*task id.*context id.*op name` | dump_task.cpp:349 | 算子名、类型、流信息 | 确认是否为期望的算子 |
| `"[stream id:%u, task id:%u, context id:%u, thread id:%u]"` | `stream id.*task id.*context id.*thread id` | dump_task_manager.cpp:158 | dump task 注册完成 | context_id/thread_id=65535 为普通模式；其他值代表 FFTS_PLUS |

#### 阶段三：DumpOpInfo 执行（Device 侧 — 每次 dump 触发）

| 代码格式串 | grep 搜索词 | 源码文件:行号 | 含义 | 正常 vs 异常 |
|-----------|------------|-------------|------|-------------|
| `"task required to dump does not exist, stream id[%u], task id[%u], context id[%u], thread id[%u]."` | `task required to dump does not exist` | dump_task_manager.cpp:354 | dump task 未找到 | 可能是正常现象（已 Unload）或 dump 丢失（参见 14.2 现象 6） |
| `"require to dump op info, stream id=%u, task id=%u, context id=%u, thread id=%u, task number=%zu"` | `require to dump op info` | dump_task_manager.cpp:366 | 调度器触发 dump (RUN) | 每个 kernel 完成后触发一次 |
| `"start to dump op info, stream id=%u, task id=%u, context id=%u, thread id=%u, op name=%s"` | `start to dump op info` | dump_task_manager.cpp:375 | 开始执行 dump (RUN) | 有 require 必须有 start |
| `"end of dump op info, result=%d, stream id=%u, task id=%u, context id=%u, thread id=%u, op name=%s, cost time is [%.2lf]us"` | `end of dump op info` | dump_task_manager.cpp:381 | dump 完成 (RUN) | **result=0** 成功；**result!=0** dump 失败 |
| `"Begin to process op dump task. dumpMode=%d, threadId=%u"` | `Begin to process op dump task` | dump_task.cpp:808 | 开始处理 dump 任务 | dumpMode: 0=TENSOR, 1=STATS |
| `"Dump failed. ret=%d, dumpMode=%d, threadId=%u, dumpFilePath=%s"` | `Dump failed` | dump_task.cpp:825 | dump 执行失败 | 出现 = dump 写出过程出错 |
| `"op name[%s], dump data success, path[%s], data size[%llu]"` | `dump data success` | dump_task.cpp:963 | dump 数据写出成功 | 正常完成标志 |

#### 阶段四：Unload（Device 侧 — dump 配置卸载）

| 代码格式串 | grep 搜索词 | 源码文件:行号 | 含义 | 正常 vs 异常 |
|-----------|------------|-------------|------|-------------|
| `"Unload op mapping info, stream id[%u], task id[%u], ..."` | `Unload op mapping info` | dump_task_manager.cpp:258 | 卸载 dump 配置 (INFO) | 每次模型结束必须有，缺少 = 资源泄漏 |
| `"clear all resource of data dump"` | `clear all resource of data dump` | dump_task_manager.cpp:739 | 清理全部 dump 资源 (RUN) | 进程结束时出现 |
| `"Check and clean data dump task resource, stream id[%u], task id[%u] context id[%u], thread id [%u]."` | `Check and clean data dump task resource` | dump_task_manager.cpp:273 | 逐个清理 dump task | Unload 过程中的清理日志 |

#### 跨阶段关联

| 代码格式串 | grep 搜索词 | 源码文件:行号 | 含义 |
|-----------|------------|-------------|------|
| `"aicpu bind by self success"` | `aicpu bind by self success` | aicpusd_cust_dump_process.cpp:125 | dump 线程绑核成功 (RUN) |
| `"Binding datadump thread to control CPU was not successful..."` | `Binding datadump thread.*not successful` | aicpusd_cust_dump_process.cpp:121 | dump 线程绑核失败，降级运行 |
| `"op name[%s], start to call IdeDumpData, size[%u], isLastChunk[%u]"` | `start to call IdeDumpData` | dump_task.cpp:641 | 向 IDE daemon 发送数据 |
| `"op name[%s], end of call IdeDumpData, size[%lu], cost time is [%.2lf]us..."` | `end of call IdeDumpData` | dump_task.cpp:656 | IDE daemon 数据发送完成 |
| `"op name[%s], ide session is null, size[%u]."` | `ide session is null` | dump_task.cpp:660 | IDE session 为空 |

---

## 13. 通用流程梳理指南

### 13.1 完整时序（正常路径）

收到一份新日志后，按以下时序梳理 datadump 的完整生命周期：

```
=== Host 侧（plog 日志）===

[1] Runtime 初始化
    关键字: BootRuntime, CheckHaveDevice, rtGetSocVersion
    确认: 芯片类型、SOC 版本、运行模式(online/offline)

[2] Dump 基础设施初始化
    关键字: AdxDataDumpInit, start to do dump init, dumpPath
    确认: IDE daemon 是否启动、dump 路径是否合法

[3] TSD Client 初始化 + AICPU scheduler 启动
    关键字: TsdClient, OpenProcess, TsdStartupResponse
    确认: AICPU 包已下发、scheduler 已启动

[4] 模型创建 + Stream 绑定
    关键字: rtModelCreate, ModelBindStream
    确认: stream 数量是否匹配、modelId 是否正确

[5] Dump 配置下发（Load）
    关键字: ProtoBufSetDumpHead, ProtoBufAddTask, rtDatadumpInfoLoad
    确认: dump mode、dump step、op name 是否符合预期

[6] Kernel 下发（带 dumpFlag）
    关键字: rtKernelLaunchWithFlag, ConstructAICoreSqeForDavinciTask.*dumpflag
    确认: dumpFlag != 0、blockDim 正确、无 error

=== Device 侧（device-0 日志）===

[A] AICPU Scheduler 启动
    关键字: Aicpu scheduler start, InitSocType, BatchLoadKernelSo
    确认: chipType 正确、6 个 worker 线程启动、内核 SO 加载成功

[B] Dump 线程绑核
    关键字: SetDataDumpThreadAffinity
    确认: dump 线程绑定到 CCPU

[C] LoadOpMapping（dump 配置加载）
    关键字: ProcessLoadOpMappingEvent → LoadOpMappingInfo → GetDumpStepFromString
    → MallocMemory(data dumper) → PreProcessOpMappingInfo → Load
    逐条检查: stream id / task id / op name / context id / model id
    关键检查点:
    - Load 的 task 数量是否与 Host 侧下发的 kernel 数量一致
    - context id 是否为 65535（普通）或非 65535（FFTS_PLUS）
    - Step need to dump 是否符合配置

[D] DumpOpInfo 执行（每次 kernel 完成后触发）
    关键字: require to dump op info → start to dump → end of dump op info
    逐条检查:
    - 每个 start 是否有对应 end
    - result 是否为 0
    - stream id / task id 是否与 Load 阶段匹配
    - task number 是否为 1（普通）或 >1（FFTS_PLUS 多 context）

[E] Unload（dump 配置卸载）
    关键字: Unload op mapping info
    确认: 与 Load 配对，task 数量匹配

=== 回到 Host 侧 ===

[7] Dump 数据接收 + 写盘
    关键字: RecordDumpDataToDisk（ADX daemon 侧）
    确认: dump 文件已生成、大小合理
```

### 13.2 新人快速上手步骤

**第一步：确认 dump 是否开启**

在 `plog` 中搜索 `dumpFlag`。如果所有 `rtKernelLaunchWithFlag` 都显示 `dumpFlag=[0]`，说明 dump 未开启，不是 datadump 问题。

**第二步：确认 Load 是否成功**

在 `device-0` 中搜索 `ProcessLoadOpMappingEvent`。如果没有此日志，说明 TS 未将 Load 事件下发到 AICPU，排查 Host 侧配置和 TS 调度。

**第三步：确认 Load 的 task 数量**

统计 `MallocMemory.*data dumper` 的出现次数，应与下发的 kernel 数量一致。不一致说明 protobuf 中 task 列表有误。

**第四步：确认 DumpOpInfo 数量**

统计 `end of dump op info` 出现次数，应与 Load 的 task 数量 × 执行步数匹配。不匹配则参考第 14 章排查。

**第五步：确认 result 值**

所有 `end of dump op info.*result=` 后面的值应为 0。非零则查看第 14 章对应场景。

---

## 14. 基于日志定位问题

### 14.1 日志完整性校验

拿到一份 datadump 日志后，首先进行完整性校验：

| 检查项 | 搜索方法 | 正常预期 | 异常处理 |
|--------|---------|---------|---------|
| Load 与 Unload 配对 | 统计 `LoadOpMappingInfo` 和 `Unload op mapping info` 次数 | 二者相等 | 不等 → 资源泄漏，可能导致后续 Load 失败 |
| Load 与 DumpOpInfo 数量 | 统计 `MallocMemory.*data dumper` 和 `end of dump op info` 次数 | DumpOpInfo = Load × 执行步数 | 不等 → 调度器未正确触发或 stream/task ID 不匹配 |
| start 与 end 配对 | 统计 `start to dump op info` 和 `end of dump op info` 次数 | 二者相等 | 不等 → 进程在 dump 执行中崩溃 |
| 每个 kernel 都带 dumpFlag | 在 plog 搜索 `rtKernelLaunchWithFlag` 和 `dumpFlag` | 所有 launch 的 dumpFlag != 0 | dumpFlag=0 说明未开启 dump |

### 14.2 按日志现象定位代码问题

#### P0：进程崩溃类

**现象 1：device-0 日志突然中断**

```
排查步骤:
1. 查看 device-0 日志最后一条是哪条关键字
   - 最后一条是 "start to dump op info"  → ProcessDumpOpInfo 内部崩溃
   - 最后一条是 "LoadOpMappingInfo"       → Load 或 PreProcessOpMappingInfo 内部崩溃
   - 最后一条是 "ProcessngNoTili"          → NOTILING 地址解引用崩溃
2. 查看 dmesg_host.log 是否有 segfault/SIGSEGV 记录
3. 如果有 coredump，用 gdb 加载查看调用栈

可能的代码问题:
- 8.1: HBM 地址无效解引用（模型销毁后 dump 仍触发）
- 8.2: DataStats 零元素访问（统计模式，dataSize < sizeof(T)）
- 8.6: UDF dump 指针运算越界（dumpInfo 数据损坏）
- 8.1 的 FFTS_PLUS 变体: context 地址在算子执行前已变更
```

**现象 2：`end of dump op info.*result!=0`**

```
排查步骤:
1. 记录 result 值，搜索源码中对应的错误码定义
2. 查看该 stream/task 的 Load 阶段日志，确认配置是否正确
3. 检查 plog 中对应时间点是否有 Host 侧异常日志

常见的 result 值:
- result=-1 (通用错误): protobuf 序列化失败、地址解析失败
- result=507000+ (AICPU 错误码): dump 内部错误，查 dump_task.cpp 错误码定义
```

**现象 3：有 `start to dump op info` 但无 `end of dump op info`**

```
排查步骤:
1. 查看 start 后面紧跟的日志是哪个线程输出的
2. 如果紧接着输出了其他 stream 的日志（不同 tid），说明该线程崩溃后 worker 线程继续工作
3. 确认崩溃发生在哪个函数:
   - 如果 msnpureport.log 或 dmesg 显示 aicpu scheduler 进程异常退出 → 整个 AICPU 进程崩溃
   - 如果仅单个 worker 线程无响应 → 线程级崩溃（不太可能，通常会导致进程级崩溃）
```

#### P1：配置/匹配异常类

**现象 4：Load 的 task 数量与预期不符**

```
排查步骤:
1. 统计 "MallocMemory.*data dumper" 出现次数
2. 与 Host 侧下发的 kernel 数量对比（搜索 plog 中 rtKernelLaunchWithFlag 次数）
3. 如果 Load 数量 > kernel 数量 → protobuf 中包含了多余的 task
4. 如果 Load 数量 < kernel 数量 → protobuf 解析出错或 FFTS_PLUS 拆分逻辑异常

关键字段:
- PreProcessOpMappingInfo 中的 stream id / task id / context id
- 如果 context id != 0 且 != 65535 → FFTS_PLUS 场景，一个 kernel 对应多个 dump task
```

**现象 5：`context id` 不为 65535**

```
含义: FFTS_PLUS 场景，一个 stream/task 组合下有多个 context

需要额外关注:
- FFTS_PLUS 的 input/output 地址在运行时可能变更（参见 8.1 FFTS_PLUS 变体）
- 同一 stream+task 下会有多个 OpDumpTask 实例
- DumpOpInfo 时会遍历所有 context 进行 dump
```

**现象 6：`task required to dump does not exist` 或 DumpOpInfo 数量不足**

源码位置: `dump_task_manager.cpp:354`

源码日志: `"task required to dump does not exist, stream id[%u], task id[%u], context id[%u], thread id[%u]."`

此日志有两种可能:

- **情况 A — 正常现象**: 如果该 stream/task 已经执行了 Unload，则后续调度器仍可能触发该 task 的 dump 事件，此时 `dumpTaskMap_` 中已无对应条目，属于正常情况（卸载后残留事件）。
- **情况 B — dump 数据丢失（需要关注）**: 如果该 stream/task 尚未 Unload，说明 Load 的 task 未被正确注册或已被意外清除，导致该算子的 dump 数据丢失。

判断方法:
1. 对比该日志的时间戳与 Unload 时间戳
   - Unload 之前出现 → 情况 B（dump 丢失）
   - Unload 之后出现 → 情况 A（正常）
2. 检查日志中的 stream id / task id 是否与 Load 阶段一致
3. 如果是情况 B，进一步排查:
   - 是否有并发 Load/Unload 导致 `dumpTaskMap_` 竞争（参见 8.3）
   - FFTS_PLUS 场景中 context id 是否匹配
   - 是否有 `"erase key of dump task map"` 日志表明该 task 已被提前清理

#### P2：功能/配置问题类

**现象 7：dump 输出文件未生成或为空**

```
排查步骤:
1. 检查 plog 中 "dumpPath prefix is %s" 确认输出路径
2. 检查该路径的磁盘空间和写权限:
   - 源码: "don't have enough free disk %u bytes" → adx_dump_record.cpp:307
3. 检查 Host 侧 IDE daemon 是否运行:
   - 搜索 "start dump thread" 确认写盘线程已启动
   - 搜索 "end of call IdeDumpData" 确认数据已发送
4. 检查 device-0 中 "end of dump op info.*result=0" 确认 dump 执行成功
5. 如果 dump 成功但文件为空 → ADX daemon 写盘问题:
   - 搜索 "record dump data success: %s" 确认写盘成功
   - 搜索 "WriteFile failed, fileName: %s" 查看写盘失败原因
```

**现象 8：`Step need to dump` 配置了 step 范围但行为不符**

源码位置: `dump_task_manager.cpp:715` → `"Step need to dump[%s]."`
```
排查步骤:
1. 查看 "Step need to dump[%s]" 输出的 step 范围
2. 查看是否有 "the stepid needs to be filtered, but no stepid addr" → NeedDump 无法获取 step
3. 查看是否有 "the step[%llu] is not in dump list %s" → step 不在 dump 范围内（正常跳过）
4. 查看是否有 "no data need to dump" → NeedDump 判断不需要 dump
5. 如果应在某 step dump 但未触发 → stepIdAddr 指向的 HBM 值异常（参见 8.1）
```

### 14.3 按 dump 场景分类的排查要点

| 场景 | 识别方法 | 关键排查点 |
|------|---------|-----------|
| 静态 shape（Load/Dump/Unload） | device-0 有 `LoadOpMappingInfo` + `Unload op mapping info` | Load/Unload 配对、DumpOpInfo 数量匹配、HBM 地址有效性 |
| 动态 shape（DumpOpInfoForUnknowShape） | device-0 有 `DumpOpInfoForUnknowShape` 或 `DoDump`/`DoDumpBySwitchBitmap` 日志 | task 数量应为1（DoDump）或 <=2（Bitmap）、isSingleOrUnknowShapeOp 标记 |
| FFTS_PLUS | Load 阶段 `context id` 非 65535 | 同一 stream+task 下多 context、运行时地址变更 |
| KFC 统计 dump | 搜索 `KFC`/`kfcDump` 相关日志 | KFC 映射注册和清理配对 |
| UDF dump | 搜索 `UdfDatadump`/`PreProcessUdfOpMappingInfo` | 指针运算越界风险 |
| dumpSwitch 位图 | 搜索 `switchBitMap`/`OVERFLOW_DUMP_BIT` | bitmap 值、溢出状态查询、EnsureDeviceOpened |

### 14.4 常见 WARNING 日志说明

以下 WARNING 为预期行为，无需关注：

| WARNING | 来源 | 说明 |
|---------|------|------|
| `ASCEND_WORK_PATH is null` | ATRACE | 环境变量未设置，不影响 dump |
| `ASCEND_COREDUMP_SIGNAL is null` | ATRACE | 同上 |
| `ReadHeterogenousModeFromConfigIni.*failed` | RUNTIME | 非异构模式，正常 |
| `Get env.*ASCEND_RT_VISIBLE_DEVICES failed` | TDT | 无设备可见性限制 |
| `have been commopt registered` | IDEDD | 重复注册，无害 |
| `Notify: not reg stream state callback func` | RUNTIME | 未注册流状态回调，符合 dump 测试场景 |
| `CQE warning.*errType=0x20` | RUNTIME | 首个 stream 创建时的软件状态警告，自动恢复 |

---

## 15. 源码文件完整路径映射

### 15.1 AICPU 调度器（Device 侧）

以下文件均位于 `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/` 目录下：

| 文件 | 相对路径 |
|------|---------|
| dump_task.h | `core/dfx/dump_task.h` |
| dump_task.cpp | `core/dfx/dump_task.cpp` |
| dump_task_manager.cpp | `core/dfx/dump_task_manager.cpp` |
| dump_task_kfc.cpp | `core/dfx/dump_task_kfc.cpp` |
| aicpusd_event_process.cpp | `core/aicpusd_event_process.cpp` |
| aicpusd_interface_process.cpp | `core/aicpusd_interface_process.cpp` |
| aicpusd_cust_dump_process.cpp | `core/dfx/aicpusd_cust_dump_process.cpp` |
| datadump_event_process.cpp | `datadump/datadump_event_process.cpp` |

### 15.2 Host 侧 Runtime

| 文件 | 路径 |
|------|------|
| dump_task.h (Runtime SQE) | `runtime/src/runtime/core/src/task/inc/dump_task.h` |

### 15.3 ADX Dump Daemon（Host 侧 IDE 服务）

| 文件 | 路径 |
|------|------|
| adx_datadump_server.cpp | `runtime/src/dfx/adump/adump/host/adx_datadump_server.cpp` |
| adx_datadump_server_soc.cpp | `runtime/src/dfx/adump/adump/device/adx_datadump_server_soc.cpp` |
| adx_dump_record.cpp | `runtime/src/dfx/adump/adump/adx_dump_record.cpp` |
| adx_datadump_callback.cpp | `runtime/src/dfx/adump/adump/host/adx_datadump_callback.cpp` |

### 15.4 源码中关键函数 → 日志关键字对应关系

| 源码函数 | 源码文件:行号 | 日志格式串 |
|---------|-------------|-----------|
| `OpDumpTaskManager::LoadOpMappingInfo` | dump_task_manager.cpp:299 | `"Load op mapping info, size[%u], streamId[%u], taskId[%u]"` |
| `OpDumpTaskManager::Load` | dump_task_manager.cpp:136 | `"MallocMemory, func=new, size=%zu, purpose=data dumper"` |
| `OpDumpTaskManager::Load` | dump_task_manager.cpp:142 | `"Load Dump data is %d"` |
| `OpDumpTask::PreProcessOpMappingInfo` | dump_task.cpp:299 | `"Base path[%s], has model name[%d], model name[%s], ..."` |
| `OpDumpTask::PreProcessOpMappingInfo` | dump_task.cpp:349 | `"[stream id:%u, task id:%u, context id:%u] op name[%s], op type[%s]"` |
| `OpDumpTaskManager::DumpOpInfo` | dump_task_manager.cpp:354 | `"task required to dump does not exist, stream id[%u], task id[%u], ..."` |
| `OpDumpTaskManager::DumpOpInfo` | dump_task_manager.cpp:366 | `"require to dump op info, stream id=%u, task id=%u, ..."` |
| `OpDumpTaskManager::DumpOpInfo` | dump_task_manager.cpp:375 | `"start to dump op info, stream id=%u, task id=%u, ..."` |
| `OpDumpTaskManager::DumpOpInfo` | dump_task_manager.cpp:381 | `"end of dump op info, result=%d, stream id=%u, ..."` |
| `OpDumpTask::DumpOpInfo` | dump_task.cpp:833 | 调用 ProcessDumpOpInfo，同上三个日志 |
| `OpDumpTask::GetDumpNumber` | dump_task.cpp:52-75 | `"op name[%s], step id is[%llu]"` / `"step id addr is null"` |
| `OpDumpTask::NeedDump` | dump_task.cpp | `"the stepid needs to be filtered, but no stepid addr"` / `"the step[%llu] is not in dump list %s"` / `"no data need to dump"` |
| `OpDumpTask::ProcessDumpOpInfo` | dump_task.cpp:808 | `"Begin to process op dump task. dumpMode=%d, threadId=%u"` |
| `OpDumpTask::ProcessDumpOpInfo` | dump_task.cpp:825 | `"Dump failed. ret=%d, dumpMode=%d, ..."` |
| `OpDumpTask::ProcessDumpTensor` | dump_task.cpp:641 | `"op name[%s], start to call IdeDumpData, size[%u], isLastChunk[%u]"` |
| `OpDumpTask::ProcessDumpTensor` | dump_task.cpp:656 | `"op name[%s], end of call IdeDumpData, ..."` |
| `OpDumpTask::ProcessDumpTensor` | dump_task.cpp:963 | `"op name[%s], dump data success, path[%s], data size[%llu]"` |
| `OpDumpTask::ProcessDumpStatistic` | dump_task.cpp:1168-1208 | `"Kfc dump API not get."` / `"Get kfc dump statistical api."` |
| `OpDumpTaskManager::Unload` | dump_task_manager.cpp:258 | `"Unload op mapping info, stream id[%u], task id[%u], ..."` |
| `OpDumpTaskManager::Unload` | dump_task_manager.cpp:273 | `"Check and clean data dump task resource, ..."` |
| `OpDumpTaskManager::Unload` | dump_task_manager.cpp:739 | `"clear all resource of data dump"` |
| `OpDumpTaskManager::DumpOpInfoForUnknowShape` | dump_task_manager.cpp:417 | `"load op mapping info for single op or unknown shape op, size[%llu]"` |
| `OpDumpTaskManager::DoDump` | dump_task_manager.cpp:484 | `"start to dump op info, op name=%s"` / `"end of dump op info, result=%d, ..."` |
| `OpDumpTaskManager::DoDumpBySwitchBitmap` | dump_task_manager.cpp:547 | `"Get op mapping info dump bitmap is [%llx], ..."` |
| `OpDumpTaskManager::DoDumpBySwitchBitmap` | dump_task_manager.cpp:608 | `"Start dumping operation information: op name is %s."` |
| `ProcessLoadOpMappingEvent` | aicpusd_event_process.cpp:567 | `"Begin to load op mapping event."` |
| `ProcessDumpDataEvent` | aicpusd_event_process.cpp:470 | `"Begin to dump data, stream id[%u], task id[%u], ..."` |
| `ProcessFFTSPlusDumpDataEvent` | aicpusd_event_process.cpp:505 | `"Begin to dump FFTSPlus data, stream id[%u], ..."` |
| `SetDataDumpThreadAffinity` | aicpusd_cust_dump_process.cpp:116-125 | `"aicpu bind by self success"` / `"Binding datadump thread to control CPU was not successful..."` |
| `AdxDataDumpInit` | adx_datadump_server.cpp:71 | `"start to do dump init"` |
| `AdxDumpRecord::RecordDumpInfo` | adx_dump_record.cpp:655 | `"start dump thread, remote dump record temp path : %s."` |
| `AdxDumpRecord::RecordDumpDataToDisk` | adx_dump_record.cpp:296 | `"start to record dump data to disk path: %s"` |

---

## 16. Protobuf 结构与字段含义（op_mapping_info.proto）

源码位置: `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/proto/op_mapping_info.proto`

这是 Host 侧向 Device 侧下发 dump 配置时使用的核心 protobuf。Host 构造 `OpMappingInfo` 并序列化后通过 HBM 地址传递给 AICPU，AICPU 通过 `ParseFromString()` 反序列化后逐字段解析。

### 16.1 OpMappingInfo（顶层消息）

```
OpMappingInfo
├── dump_path          (string, field 1)      ← dump 输出根路径
├── model_name         (string, oneof, field 2) ← 模型名称（可选）
├── model_id           (uint32, oneof, field 3) ← 模型 ID（可选）
├── step_id_addr       (uint64, oneof, field 4) ← step 计数器 HBM 地址（可选）
├── iterations_per_loop_addr (uint64, oneof, field 5) ← 循环迭代次数 HBM 地址（可选）
├── loop_cond_addr     (uint64, oneof, field 6) ← 循环条件 HBM 地址（可选）
├── flag               (uint32, field 7)      ← 0x01=Load, 0x00=Unload
├── task               (repeated Task, field 8) ← dump 任务列表
├── dump_step          (string, field 9)      ← dump step 过滤字符串，如 "0|5-10"
├── dump_data          (DumpData enum, field 10) ← dump 模式: TENSOR=0, STATS=1
└── dump_switch_addr   (uint64, oneof, field 11) ← dumpSwitch 位图 HBM 地址（可选）
```

| 字段 | 类型 | 含义 | 代码使用 |
|------|------|------|---------|
| `dump_path` | string | dump 文件输出根目录 | `dump_task_manager.cpp:86` → `PreProcessOpMappingInfo` → `baseDumpPath_` → 拼接最终文件路径 |
| `model_name` | string (oneof) | 模型名称，用于文件路径二级目录 | `dump_task_manager.cpp:46-49` → `optionalParam.modelName` → 文件路径 `/<dump_path>/<model_name>/...` |
| `model_id` | uint32 (oneof) | 模型 ID，用于 EndGraph 步数更新和文件路径 | `dump_task_manager.cpp:51-53` → `modelIdToTask_` 映射 → 文件路径 `/<dump_path>/<model_name>/<model_id>/...` |
| `step_id_addr` | uint64 (oneof) | 指向 HBM 上的 step 计数器（uint64） | `dump_task.cpp:50-56` → `*(optionalParam_.stepIdAddr)` 解引用读取当前 step 编号 |
| `iterations_per_loop_addr` | uint64 (oneof) | 指向 HBM 上的循环迭代次数 | `dump_task.cpp:59-65` → 解引用读取 iterationsPerLoop |
| `loop_cond_addr` | uint64 (oneof) | 指向 HBM 上的循环条件值 | `dump_task.cpp:67-73` → 解引用读取 loopCond |
| `flag` | uint32 | 控制操作类型 | `dump_task_manager.cpp:311-316` → `0x01` 调用 `Load()`，`0x00` 调用 `Unload()` |
| `task` | repeated Task | 每个需要 dump 的算子任务 | `dump_task_manager.cpp:111-195` → 遍历创建 `OpDumpTask` |
| `dump_step` | string | dump step 过滤配置 | `dump_task_manager.cpp:89` → `GetDumpStepFromString()` 解析为 `DumpStep` 结构（singleStep 集合 + intervalStep 向量） |
| `dump_data` | DumpData enum | dump 模式选择 | `dump_task_manager.cpp:141` → `dumpMode_` → `ProcessDumpOpInfo` 根据 mode 分发到 TENSOR 或 STATS 路径 |
| `dump_switch_addr` | uint64 (oneof) | 指向 HBM 上的 64 位 dump 开关位图 | `dump_task_manager.cpp:70-72` → `CheckAndGetDumpBitmap()` 读取位图 → 走 `DoDumpBySwitchBitmap` 路径 |

**dump_number 计算公式**: `dumpNum = stepId * (iterationsPerLoop + 1) + loopCond`（`dump_task.cpp:78`）

### 16.2 Task（dump 任务描述）

```
Task
├── task_id        (uint32, field 1)      ← 任务 ID
├── stream_id      (uint32, field 2)      ← 流 ID
├── op             (Op, field 3)          ← 算子名称和类型
├── output         (repeated Output, field 4) ← 输出张量列表
├── end_graph      (bool, field 5)        ← 是否为 EndGraph 标记任务
├── input          (repeated Input, field 6) ← 输入张量列表
├── buffer         (repeated OpBuffer, field 7) ← L1 buffer 列表
├── tasktype       (TaskType enum, field 8) ← 任务类型
├── context_id     (uint32, field 9)      ← context ID（FFTS_PLUS 场景）
├── attr           (repeated OpAttr, field 10) ← 算子属性
├── space          (repeated Workspace, field 11) ← workspace 列表
├── context        (repeated Context, field 12) ← FFTS_PLUS 多 context 列表
└── thread_id      (uint32, field 13)      ← 线程 ID
```

| 字段 | 类型 | 含义 | 代码使用 |
|------|------|------|---------|
| `task_id` | uint32 | SQE 任务 ID | `dump_task.cpp:307` → `taskInfo_.taskId_` → TaskInfo 查找键 + 文件名 |
| `stream_id` | uint32 | SQE 流 ID | `dump_task.cpp:308` → `taskInfo_.streamId_` → TaskInfo 查找键 + 文件名 |
| `op` | Op | 算子名称和类型 | `dump_task.cpp:346-348` → `opName_`、`opType_` → dump 文件路径 `/<opType>.<opName>.<taskId>.<streamId>.<timestamp>` |
| `output` | repeated Output | 输出张量描述 | `PreProcessOutput()` → `outputsBaseAddr_`、`outputsAddrType_`、`outputsSize_` |
| `end_graph` | bool | EndGraph 标记 | `dump_task.cpp:311` → `endGraph_` → `NeedDump()` 中直接返回 false（不 dump），触发 `UpdateDumpNumByModelId` |
| `input` | repeated Input | 输入张量描述 | `PreProcessInput()` → `inputsBaseAddr_`、`inputsAddrType_`、`inputsSize_` |
| `buffer` | repeated OpBuffer | L1 buffer | `PreProcessOpBuffer()` → `opBufferAddr_`、`opBufferTotalSize_` |
| `tasktype` | TaskType | 任务类型枚举 | 决定是否走 FFTS_PLUS 拆分逻辑（见下表） |
| `context_id` | uint32 | Context ID | `dump_task.cpp:309` → `taskInfo_.contextId_` → FFTS_PLUS 时作为查找键的一部分 |
| `attr` | repeated OpAttr | 算子属性 | `dump_task.cpp:317-327` → 直接拷贝到输出 DumpData |
| `space` | repeated Workspace | workspace | `PreProcessWorkspace()` → `opWorkspaceAddr_`、`opWorkspaceTotalSize_` |
| `context` | repeated Context | FFTS_PLUS 多 context | `dump_task_manager.cpp:126-162` → 每个 Context 创建一个 OpDumpTask，覆盖 input/output 地址 |
| `thread_id` | uint32 | 线程 ID | FFTS_PLUS 场景中从 Context.thread_id 获取，作为查找键的一部分 |

#### TaskType 枚举

| 值 | 名称 | 行为 |
|----|------|------|
| 0 | AICORE | 普通任务，创建单个 OpDumpTask |
| 1 | AICPU | 同 AICORE |
| 2 | DEBUG | 同 AICORE，但 dump 文件名使用 debug stream/task ID |
| 3 | SDMA | 同 AICORE |
| 4 | FFTSPLUS | **特殊处理**: 每个 Context 创建一个 OpDumpTask，每个有独立的 input/output 地址 |

### 16.3 Output（输出张量描述）

```
Output
├── data_type              (int32, field 1)    ← 数据类型枚举
├── format                 (int32, field 2)    ← 数据格式
├── shape                  (Shape, field 3)    ← 张量形状
├── address                (uint64, field 4)   ← 数据地址（可能为间接地址）
├── original_name          (string, field 5)   ← 原始算子名称
├── original_output_index  (int32, field 6)    ← 原始算子输出索引
├── original_output_data_type (int32, field 7) ← 原始数据类型
├── original_output_format (int32, field 8)    ← 原始格式
├── size                   (uint64, field 9)   ← 数据大小（字节）
├── origin_shape           (Shape, field 10)   ← 原始形状
├── addr_type              (AddressType, field 11) ← 地址类型
├── offset                 (uint64, field 12)  ← 地址偏移
└── dim_range              (repeated DimRange, field 13) ← 维度范围
```

| 字段 | 含义 | 代码使用 |
|------|------|---------|
| `data_type` | 数据类型（DT_FLOAT=1, DT_INT32=7 等） | `PreProcessOutput` → 写入 DumpData.OpOutput.data_type |
| `format` | 数据格式（FORMAT_NCHW=0, FORMAT_ND=2 等） | 分解为 primary_format + sub_format 写入 DumpData |
| `shape` | 张量维度信息 | `addr_type != NOTILING_ADDR` 时写入 DumpData；`NOTILING_ADDR` 时在运行时从 RuntimeTensorDesc 解析 |
| `address` | 数据在 HBM 上的地址 | 根据 `addr_type` 决定是否需要间接解引用（见 §5） |
| `original_name` | 融合前原始算子名 | 写入 DumpData.OpOutput.original_op.name |
| `original_output_index` | 原始算子输出索引 | 写入 DumpData.OpOutput.original_op.output_index |
| `original_output_data_type` | 原始数据类型 | 写入 DumpData.OpOutput.original_op.data_type |
| `original_output_format` | 原始格式 | 写入 DumpData.OpOutput.original_op.format |
| `size` | 数据字节数 | `addr_type != NOTILING_ADDR` 时直接使用；`NOTILING_ADDR` 时运行时计算 |
| `origin_shape` | 转换前的原始形状 | `addr_type != NOTILING_ADDR` 时写入 DumpData |
| `addr_type` | 地址解析方式（见下表） | 决定 `GetOutputDataAddr` 的解引用层数（见 §5.1） |
| `offset` | 地址偏移量 | 写入 DumpData.OpOutput.offset |
| `dim_range` | 维度范围（动态 shape） | 写入 DumpData.OpOutput.dim_range |

#### AddressType 枚举

| 值 | 名称 | 解引用行为 | 适用场景 |
|----|------|-----------|---------|
| 0 | TRADITIONAL_ADDR | 一次解引用: `dataAddr = *(uint64_t*)baseAddr` | 静态 shape，地址指向真实数据地址 |
| 1 | NOTILING_ADDR | 二次解引用: 第一次获取 RuntimeTensorDesc 指针，第二次获取数据地址；运行时从 TensorDesc 读取 shape/size | 动态 shape 场景，shape 在运行时才确定 |
| 2 | RAW_ADDR | 不解引用: `dataAddr = baseAddr` | 动态 shape/单算子场景，地址直接为数据地址 |

### 16.4 Input（输入张量描述）

结构与 Output 类似，但不含 `original_*` 字段：

| 字段 | 类型 | 含义 |
|------|------|------|
| `data_type` | int32 | 数据类型 |
| `format` | int32 | 数据格式 |
| `shape` | Shape | 张量形状 |
| `address` | uint64 | 数据地址 |
| `size` | uint64 | 数据大小 |
| `origin_shape` | Shape | 原始形状 |
| `addr_type` | AddressType | 地址类型（同 Output） |
| `offset` | uint64 | 地址偏移 |

### 16.5 Context（FFTS_PLUS 多 context）

```
Context
├── context_id  (uint32, field 1)  ← context 标识
├── thread_id   (uint32, field 2)  ← 线程标识
├── input       (repeated RealAddressAndSize, field 3) ← 覆盖的输入地址和大小
└── output      (repeated RealAddressAndSize, field 4) ← 覆盖的输出地址和大小

RealAddressAndSize
├── address (uint64, field 1) ← 真实数据地址
└── size    (uint64, field 2) ← 真实数据大小
```

**使用方式**: FFTS_PLUS 场景下，一个 Task 包含多个 Context，每个 Context 代表一次独立的执行上下文。Load 时为每个 Context 创建一个独立的 `OpDumpTask`，用 `Context.input/output` 覆盖 Task 模板中的地址。每个 OpDumpTask 以 `(stream_id, task_id, context_id, thread_id)` 四元组为键存入 `dumpTaskMap_`。

### 16.6 其他子消息

| 消息 | 字段 | 含义 |
|------|------|------|
| `Op` | `op_name`, `op_type` | 算子名称和类型 |
| `OpAttr` | `name`, `value` | 算子自定义属性 |
| `Shape` | `repeated uint64 dim` | 张量维度列表 |
| `DimRange` | `dim_start`, `dim_end` | 维度范围（动态 shape） |
| `Workspace` | `type`(SpaceType), `data_addr`, `size` | workspace 描述 |
| `OpBuffer` | `buffer_type`(BufferType), `address`, `size` | L1 buffer 描述 |
| `DumpData` enum | `TENSOR_DUMP_DATA=0`, `STATS_DUMP_DATA=1` | dump 模式选择 |

---

## 17. Protobuf 结构与字段含义（dump_data.proto）

源码位置: `ace/execfwk/aicpu_device/aicpu_schedule/aicpu_schedule/proto/dump_data.proto`

这是 Device 侧 dump 执行时构造的输出 protobuf。`DumpData` 消息在 `OpDumpTask` 的 `PreProcessOpMappingInfo` 阶段从 `OpMappingInfo` 转换构建，在 `ProcessDumpTensor` 阶段序列化后通过 `IdeDumpData` 发送给 Host 侧 IDE daemon。

### 17.1 DumpData（输出顶层消息）

```
DumpData (toolkit::dumpdata)
├── version      (string, field 1)  ← 固定 "2.0"
├── dump_time    (uint64, field 2)  ← dump 时间戳（微秒）
├── output       (repeated OpOutput, field 3) ← 输出张量列表
├── input        (repeated OpInput, field 4)  ← 输入张量列表
├── buffer       (repeated OpBuffer, field 5) ← buffer 数据
├── op_name      (string, field 6)  ← 算子名称
├── attr         (repeated OpAttr, field 7)   ← 算子属性
├── space        (repeated Workspace, field 8) ← workspace 数据
└── dfx_message  (string, field 9)  ← DFX 消息（当前未使用）
```

| 字段 | 含义 | 代码赋值位置 |
|------|------|-------------|
| `version` | 版本号 | `dump_task.cpp:315` → 硬编码 `"2.0"` |
| `dump_time` | dump 执行时刻的时间戳 | `dump_task.cpp:855` → `baseDumpData_.set_dump_time(nowTime)` |
| `output` | 输出张量（含元数据） | `PreProcessOutput()` 逐个添加 |
| `input` | 输入张量（含元数据） | `PreProcessInput()` 逐个添加 |
| `buffer` | L1 buffer | `PreProcessOpBuffer()` 逐个添加 |
| `op_name` | 算子名称 | `dump_task.cpp:348` → `set_op_name(opName_)` |
| `attr` | 算子属性 | `dump_task.cpp:317-327` → 从 OpMappingInfo.Task.attr 拷贝 |
| `space` | workspace | `PreProcessWorkspace()` 逐个添加 |

### 17.2 序列化与传输格式

```
IdeDumpData 传输格式:
┌─────────────────────────────────────────────────────────────┐
│ uint64_t protobuf_size    ← DumpData 序列化后的字节长度      │
│ bytes   protobuf_data     ← DumpData.SerializeToArray()    │
│ bytes   input_tensor_data ← 从 HBM memcpy 的输入张量原始数据  │
│ bytes   output_tensor_data← 从 HBM memcpy 的输出张量原始数据  │
│ bytes   buffer_data       ← 从 HBM memcpy 的 buffer 原始数据 │
│ bytes   workspace_data    ← 从 HBM memcpy 的 workspace 数据  │
└─────────────────────────────────────────────────────────────┘
总计大小: sizeof(uint64_t) + ByteSizeLong() + inputTotalSize_ + outputTotalSize_
         + opBufferTotalSize_ + opWorkspaceTotalSize_
最大分片: 128MB (DUMP_SLICE_SIZE)
```

数据从 `buff_` 缓冲区分片发送，每片通过 `IdeDumpData()` 发送，最后一片标记 `isLastChunk=1`。

### 17.3 OpOutput / OpInput（输出/输入张量元数据）

| OpOutput 字段 | 类型 | 含义 |
|--------------|------|------|
| `data_type` | OutputDataType enum | 数据类型（DT_FLOAT=1 等，完整列表见 proto 定义） |
| `format` | OutputFormat enum | 数据格式（FORMAT_NCHW=0 等） |
| `shape` | Shape | 张量形状 |
| `original_op` | OriginalOp | 原始算子信息（融合前） |
| `data` | bytes | 实际张量数据（统计模式下为空） |
| `size` | uint64 | 数据大小 |
| `original_shape` | Shape | 原始形状 |
| `sub_format` | int32 | 子格式 |
| `address` | uint64 | 解析后的真实数据地址 |
| `dim_range` | repeated DimRange | 维度范围 |
| `offset` | uint64 | 地址偏移 |

| OpInput 字段 | 类型 | 含义 |
|-------------|------|------|
| `data_type` | OutputDataType enum | 数据类型 |
| `format` | OutputFormat enum | 数据格式 |
| `shape` | Shape | 张量形状 |
| `data` | bytes | 实际张量数据 |
| `size` | uint64 | 数据大小 |
| `original_shape` | Shape | 原始形状 |
| `sub_format` | int32 | 子格式 |
| `address` | uint64 | 解析后的真实数据地址 |
| `offset` | uint64 | 地址偏移 |
| `arg_index` | uint32 | 参数索引 |
| `input_type` | uint32 | 输入类型 |

### 17.4 其他子消息

| 消息 | 字段 | 含义 |
|------|------|------|
| `OriginalOp` | `name`, `output_index`, `data_type`, `format` | 融合前的原始算子信息 |
| `OpBuffer` | `buffer_type`, `data`, `size` | buffer 数据（L1 类型） |
| `Workspace` | `type`(SpaceType), `data`, `size` | workspace 数据 |
| `OpAttr` | `name`, `value` | 算子属性 |
| `Shape` | `repeated uint64 dim` | 张量维度 |
| `DimRange` | `dim_start`, `dim_end` | 维度范围 |

### 17.5 输出数据类型枚举（OutputDataType）

| 值 | 名称 | 说明 |
|----|------|------|
| 0 | DT_UNDEFINED | 未定义 |
| 1 | DT_FLOAT | 32位浮点 |
| 2 | DT_FLOAT16 | 16位浮点 |
| 3 | DT_INT8 | 8位有符号整数 |
| 4 | DT_UINT8 | 8位无符号整数 |
| 5 | DT_INT16 | 16位有符号整数 |
| 6 | DT_UINT16 | 16位无符号整数 |
| 7 | DT_INT32 | 32位有符号整数 |
| 8 | DT_INT64 | 64位有符号整数 |
| 9 | DT_UINT32 | 32位无符号整数 |
| 10 | DT_UINT64 | 64位无符号整数 |
| 11 | DT_BOOL | 布尔 |
| 12 | DT_DOUBLE | 64位浮点 |
| 27 | DT_BF16 | BFloat16 |
| 28-40 | DT_INT4 ~ DT_FLOAT4_E1M2 | 低精度浮点/整数类型 |
