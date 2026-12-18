# queue_schedule ERROR日志排查指南

本文档梳理 queue_schedule 全部 ERROR 日志，按模块分类给出原因分析和排查思路，用于指导问题快速定位。

---

## 目录

- [一、DgwClient 客户端错误](#一dgwclient-客户端错误)
- [二、QueueManager 队列管理错误](#二queuemanager-队列管理错误)
- [三、QueueSchedule 核心调度错误](#三queueschedule-核心调度错误)
- [四、RouterServer 路由服务错误](#四routerserver-路由服务错误)
- [五、Entity/FSM 实体与状态机错误](#五entityfsm-实体与状态机错误)
- [六、HCCL 通信错误](#六hccl-通信错误)
- [七、BindRelation 绑定关系错误](#七bindrelation-绑定关系错误)
- [八、SubscribeManager 订阅管理错误](#八subscribemanager-订阅管理错误)
- [九、Strategy 分发策略错误](#九strategy-分发策略错误)
- [十、系统初始化与参数错误](#十系统初始化与参数错误)
- [十一、Profiling 性能采集错误](#十一profiling-性能采集错误)
- [附录：按严重程度速查表](#附录按严重程度速查表)
- [附录：定界结论速查](#附录定界结论速查)

---

## 一、DgwClient 客户端错误

### 1.1 初始化未完成

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Please check whether datagw client has been initialized` | `CreateHcomHandle`/`DestroyHcomHandle`/`UpdateConfig`/`QueryConfig`/`QueryConfigNum`/`WaitConfigEffect` | `initFlag_ == false` |

**可能原因**：未调用 `Initialize()` 或初始化失败后直接调用业务接口

**排查思路**：
1. 确保调用顺序：`Initialize()` → 业务API
2. 检查 `Initialize()` 返回值是否为 `BQS_STATUS_OK`
3. 查看初始化阶段的前置错误日志

### 1.2 驱动层错误（HAL接口失败）

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Failed to attach device[%u], result[%d]` | `Initialize:119` | `halEschedAttachDevice` 返回异常 |
| `halQueueInit error, ret=%d` | `Initialize:158` | `halQueueInit` 返回异常 |
| `Attach queue failed, queue id[%u]` | `Initialize:164` | `halQueueAttach` 失败 |
| `Failed to halBuffInit, ret=[%d]` | `Initialize:172` | `halBuffInit` 返回异常 |
| `Failed to get mbuf data, ret=[%d]` | `SetDataAndEnqueueForMbuf` | `halMbufGetBuffAddr` 失败或返回空 |
| `Failed to set data len[%zu] for mbuf` | `SetDataAndEnqueueForMbuf` | `halMbufSetDataLen` 失败 |
| `Call halQueueEnQueue error, queue id[%u]` | `SetDataAndEnqueueForMbuf` | `halQueueEnQueue` 失败 |
| `failed to alloc mbuf, size[%zu]` | `OperateToServerOnSameSide` | `halMbufAlloc` 失败 |
| `halQueueDeQueue from queue[%u] failed` | `OperateToServerOnSameSide` | `halQueueDeQueue` 失败 |
| `halQueueEnQueueBuff ... failed` | `OperateToServerOnOtherSide` | proxy模式下跨侧入队失败 |
| `halQueuePeek ... failed` | `OperateToServerOnOtherSide` | proxy模式下peek失败 |
| `halQueueDeQueueBuff ... failed` | `OperateToServerOnOtherSide` | proxy模式下跨侧出队失败 |

**可能原因**：设备不存在/被占用、驱动未加载/版本不匹配、队列资源耗尽、Host-Device通信链路异常、mbuf损坏

**排查思路**：
1. 确认 deviceId 有效（`npu-smi info`）
2. 检查驱动加载状态（`dmesg` 查看NPU相关报错）
3. 确认 QS 服务端进程存活
4. 检查设备内存/队列资源水位
5. proxy模式下检查Host-Device PCIe/网络链路

### 1.3 参数无效

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Rank table is empty!` | `CreateHcomHandle:196` | rankTable为空字符串 |
| `mbufLen[%u] is invalid` | `CreateHcomHandle:207` | uint32加法溢出 |
| `routes is nullptr` | `CalcConfigInfoLen:1050` | bind/unbind时routes指针为空 |
| `route num[%u] is invalid, max [%u]` | `CalcConfigInfoLen:1055` | routeNum==0 或 >8000 |
| `endpoints is nullptr` | `CalcConfigInfoLen:1097` | group操作时endpoints指针为空 |
| `endpointNum [%u] is invalid` | `CalcConfigInfoLen:1110` | endpointNum==0 或 >1000 |
| `calculate config info len failed, cmd[%d]` | `CalcConfigInfoLen:1171` | ConfigCmd枚举值无效 |
| `Param error! endpointNum in query [%u] vs [%u]` | `CheckConfigNum:1190` | 查询数量与服务端不一致 |
| `Param error! routeNum in query [%u] vs [%u]` | `CheckConfigNum:1213` | 同上，路由数量不匹配 |
| `please check rsv value:%d` | `WaitConfigEffect:1383` | rsv参数非0 |
| `please check timeout value:%ds` | `WaitConfigEffect:1387` | timeout<=0 |

**排查思路**：
1. 先调用 `QueryConfigNum` 获取正确数量再分配缓冲区
2. 确保routes/endpoints指针非空、数量在合法范围
3. 检查 `ConfigCmd`/`QueryMode` 枚举值是否正确

### 1.4 版本不兼容

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `isServerOldVersion CLIENT_Q function interception` | `UpdateConfig:308` | 服务端版本<v3，不支持CLIENT_Q |
| `CLIENT_Q interception` | `EndpointTransformMemQ2Q` | 版本兼容转换时CLIENT_Q不支持 |
| `QsProcMsgRsp event_reply event message invalid` | `SendEventToQsSync:743` | 客户端与服务端结构体大小不一致 |

**排查思路**：升级服务端QS版本使其与客户端匹配

### 1.5 超时/建链失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `WaitConfigEffect Failed` | `WaitConfigEffect:1375/:1421` | 超时时间内建链查询始终失败 |
| `SendEventToQsSync failed ret[%d]` | `WaitConfigEffect` | 事件发送超时或QS无响应 |

**排查思路**：
1. 确认QS进程存活且响应正常
2. 检查设备间网络/PCIe链路是否正常
3. 增大timeout参数
4. 查看QS服务端是否有建链错误日志

---

## 二、QueueManager 队列管理错误

### 2.1 队列创建/订阅失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Create buff queue[%s] error, ret=%d` | `CreateQueue:91` | `halQueueCreate` 失败 |
| `Fail to attach queue[%u]` | `CreateQueue:96` | `halQueueAttach` 失败 |
| `Subscribe buff queue[name:%s, id:%u] failed` | `CreateAndSubscribeQueue:134` | `halQueueSubscribe` 失败 |
| `CreateAndSubscribeQueue memcpy_s failed` | `CreateQueue:80` | 队列名过长 |

**可能原因**：驱动队列资源耗尽、depth超限、队列名冲突、groupId无效、设备内存不足

**排查思路**：
1. 确认 `depth` 在合理范围、队列名不超 `QUEUE_MAX_STR_LEN`
2. 检查当前设备已创建队列数量是否达上限
3. 确认 `deviceId`/`groupId` 组合是否合法

### 2.2 核心队列初始化失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halQueueInit error, ret=[%d]` | `InitQueue:246/:278` | 驱动队列子系统初始化失败 |
| `Create and subscribe relation queue error` | `InitQueue:252/:284` | 关系事件队列创建失败 |
| `Create and subscribe F2NF queue error` | `InitQueue:260/:291` | F2NF事件队列创建失败 |
| `Create and subscribe AsyncMemBuff queue error` | `InitQueue:298/:304` | 异步内存缓冲队列创建失败 |
| `QueueManager Init failed, deviceId[%u]` | `InitQueueManager:219` | 上述任何子步骤失败的级联错误 |

**排查思路**：
1. 关系事件队列失败 → 所有绑定操作无法执行
2. F2NF队列失败 → 背压机制失效，可能引起生产端阻塞
3. 定位到具体子步骤后参考2.1排查

### 2.3 Mbuf内存操作失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halMbufAlloc error, queue id:[%u]` | `EnqueueRelationEventToQ:447` | 设备内存不足/mbuf池耗尽 |
| `Failed to malloc mbuf` | `MakeUpMbuf:511` | F2NF事件mbuf分配失败 |
| `Failed to malloc mbuf for f2nf event, index %u` | `EnqueueFullToNotFullEvent:554` | mbufForF2nf为nullptr |

**排查思路**：检查设备内存使用情况，确认是否存在mbuf未释放导致内存泄漏

### 2.4 事件入队/出队失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halQueueEnQueue error, queue id:[%u]` | 多处 | 队列满/已损坏 |
| `halQueueDeQueue error, queue id:[%u]` | 多处 | 队列状态异常/驱动内部错误 |
| `halMbufFree error` | `HandleRelationEvent:489` | mbuf双重释放或已损坏 |

**排查思路**：
1. 检查队列深度是否已满
2. 确认消费端工作线程是否阻塞
3. 利用 `LogErrorQueueStatus` 中的enqueCnt/dequeCnt统计信息分析

---

## 三、QueueSchedule 核心调度错误

### 3.1 子系统初始化失败（致命）

| 日志关键字 | 位置 | 后果 |
|-----------|------|------|
| `BqsServer Init failed` | `StartQueueSchedule:114` | QS启动失败 |
| `RouterServer Init failed` | `StartQueueSchedule:119` | 路由服务不可用 |
| `InitDrvSchedModule failed` | `StartQueueSchedule:163/:216` | 驱动调度模块不可用 |
| `QueueManager Init failed` | `StartQueueSchedule:169` | 队列管理不可用 |
| `InitSem failed` | `StartQueueSchedule:186` | 线程同步失败 |
| `StartThreadGroup failed` | `StartQueueSchedule:192/:241` | 工作线程创建失败 |
| `SetCallback failed` | `InitExtraSchedule:247` | HCCL回调注册失败 |

**排查思路**：查找同时间段更底层的错误日志，按驱动/HAL/资源分类定位

### 3.2 驱动事件调度错误（致命）

| 日志关键字 | 位置 | 后果 |
|-----------|------|------|
| `halEschedSubscribeEvent failed, groupId[%u]` | `EnqueueThreadTask:365`/`F2NFThreadTask:478` | 事件订阅失败 |
| `Failed to attach device[%u] for eSched` | `InitDrvSchedModule:847` | 设备attach失败 |
| `Failed to create enqueGroup/f2nfGroup` | `InitDrvSchedModule:889/:898` | 事件组创建失败 |
| `Failed to call halEschedSetGrpEventQos` | `EnqueueThreadTask:379/:492` | QoS设置失败 |
| `halEschedWaitEvent ... DRV_ERROR_PARA_ERROR` | `LoopProcessEnqueueEvent:447`/`F2NFThreadTask:513` | **线程永久退出** |

**排查思路**：
1. DRV_ERROR_PARA_ERROR → 致命错误，线程退出不可恢复，检查设备是否被热拔插或驱动重置
2. 其他错误 → 检查groupId/deviceId有效性，确认驱动状态

### 3.3 CPU绑定失败

| 日志关键字 | 位置 | 后果 |
|-----------|------|------|
| `sched_setscheduler failed, errno:%d` | `BindAicpu:395` | 线程退出，无实时调度能力 |
| `enqueue thread[%u] bind cpu[%u] failed` | `BindAicpu:402` | 线程退出 |

**排查思路**：确认进程有 `CAP_SYS_NICE` 权限或root权限，检查AICPU物理索引映射

### 3.4 心跳超时（严重）

| 日志关键字 | 位置 | 后果 |
|-----------|------|------|
| `Enqueue thread has missed heartbeat for %u seconds` | `ReportAbnormal:907` | 调度线程疑似死锁 |

**排查思路**：
1. 检查线程堆栈（gdb/pstack）确认阻塞位置
2. 检查AICPU是否在线、驱动是否存在挂起
3. 检查系统负载和CPU占用

### 3.5 动态调度实体错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Can't get entity by key[%u], globalId[%u]` | `DynamicScheduleByResponse:59/:69` | 动态调度响应引用的实体不存在 |
| `Dynamic response's index[%u] > group size[%u]` | `DynamicScheduleByResponse:75` | index超出组内成员数 |
| `Get entity ptr for entity[%s] failed` | `ProcessDstEntity:787` | 实体弱引用过期 |
| `Skip scheduler for routes maybe has been modified` | `ScheduleDataBuffAll:743/:750/:763` | 调度遍历中路由被并发修改 |

**排查思路**：确认实体生命周期未被提前释放；检查是否有并发bind/unbind操作与调度循环冲突

---

## 四、RouterServer 路由服务错误

### 4.1 事件解析与分发错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Queue schedule does not support [%d] event` | `HandleBqsMsg:136` | event_id非EVENT_QS_MSG |
| `Thread mode[%u] does not support event[%u] from aicpu` | `HandleBqsMsg:164` | 线程模式收到aicpu事件 |
| `RouterServer receive unsupported msg type:%d` | `PreProcessEvent:180` | subEventId未知 |
| `Bind initial event message invalid, msgLen[%u]` | `ProcessBindInit:463` | 消息长度与QsBindInit结构体不匹配 |

**排查思路**：检查驱动版本与QS版本是否匹配；确认发送端event_id/subEventId赋值正确

### 4.2 Pipeline队列操作失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halQueueDeQueue from queue[%u] failed` | `ProcessConfigEvent:243`/`ParseRelationInfo:762` | pipelineQueue出队失败 |
| `halQueueEnQueue into queue[%u] failed` | `ProcessConfigEvent:261`/`ProcessQueueRelationEvent:327` | pipelineQueue入队失败 |
| `halMbufGetBuffAddr ... failed` | `ParseRelationInfo:770` | mbuf已释放或损坏 |
| `RouteNum[%d] inconsistence with dataLen[%d]` | `ParseRelationInfo:786/:797` | 消息体长度与routeNum不一致 |

**排查思路**：检查pipelineQueue深度和状态；对比发送端和接收端结构体版本

### 4.3 组管理与初始化错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `QS should be add sharepool group before initial` | `AttachAndInitGroup:374` | 进程不属于任何sharepool组 |
| `Group[%s] attach failed for slave aicpusd[%d]` | `AttachAndInitGroup:386` | halGrpAttach失败 |
| `Buffer initial failed for qs` | `AttachAndInitGroup:399` | halBuffInit失败 |
| `Fail to allocate GroupQueryOutput` | `AttachAndInitGroup:359` | 内存不足 |
| `Group info size[%d] is invalid` | `AttachAndInitGroup:378` | 驱动返回组信息长度不匹配 |

**排查思路**：确认aicpu-sd已将QS进程加入sharepool组；检查进程启动顺序和依赖关系

### 4.4 绑定关系处理错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Src[%s] or Dst[%s] is invalid` | `ParseBindUnbindMsg:822` | queueId >= MAX_QUEUE_ID_NUM |
| `Src[%s] Dst[%s] do attach queue and check auth failed` | `ParseBindUnbindMsg:834` | 队列attach或权限检查失败 |
| `QueryType[%d] is not supported` | `GetBindRspBySingle:893`/`GetBindRspByDouble:976` | 无效查询类型 |
| `Prepare number[%d] different with real [%zu]` | `ProcessGetBindMsg:1026` | 预分配数量与实际查询结果不一致 |

**排查思路**：确认queueId合法；检查队列权限配置；先查询数量再分配缓冲区

### 4.5 同步等待超时

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `update config ... stage [server:wait], timeout` | `WaitSyncMsgProc:1209` | 等待工作线程处理完成超时 |

**排查思路**：
1. 查看关系队列enqueue/dequeue计数判断是否有事件积压
2. 检查工作线程是否死锁或阻塞
3. 检查BindMsgProc中是否存在耗时操作（如HCCL调用）

### 4.6 管理线程初始化失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Failed to attach device[%u] for eSched` | `PrePareForManageThread:1084` | eSched设备attach失败 |
| `Failed to create bindQueueGroup` | `PrePareForManageThread:1091` | 事件调度组创建失败 |
| `halEschedSubscribeEvent failed` | `PrePareForManageThread:1102` | 事件订阅失败 |
| `Fail to attach group` | `PrePareForManageThread:1109` | 组attach失败 |
| `RouterServer thread fail to start` | `InitRouterServer:746` | 管理线程初始化失败 |
| `malloc memory for cfgInfoOperator_ failed` | `InitRouterServer:719` | 内存不足 |

**排查思路**：管理线程初始化是前置条件，失败后QS完全不可用。按设备attach→组创建→事件订阅→组attach顺序排查

---

## 五、Entity/FSM 实体与状态机错误

### 5.1 FSM状态机

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `[FSM] Entity qid:[%u] type:[%s] state:[%s] get state failed` | `entity.cpp:128` | 状态未注册或curState_/type_被篡改 |
| `[FSM] Failed id:%d eType:%d` | `state_manager.cpp:29` | 请求的状态+实体类型组合未注册 |

**排查思路**：检查REGISTER_STATE宏是否完整；确认FsmState和EntityType枚举值合法

### 5.2 队列出队/入队错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `DeQueue from queueId[%u] failed, ret:[%d]` | `simple_entity.cpp:76` | DRV_ERROR_NOT_EXIST/驱动内部错误 |
| `halQueueEnQueue queue id:[%u] FAILED` | `simple_entity.cpp:193` | 目标队列已销毁/驱动错误 |
| `halQueueEnQueueBuff queue id:[%u] FAILED` | `client_entity.cpp:284` | Client队列buff入队失败 |
| `halQueueGetStatus failed, queueId=[%u]` | `idle_state.cpp:45` | 驱动层队列状态查询失败 |

**排查思路**：
1. DRV_ERROR_NOT_EXIST → 队列已销毁，entity转入ERROR_STATE等待自动恢复
2. 连续失败（>10次）→ 检查设备/驱动健康状态

### 5.3 SDMA跨设备拷贝错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halMbufGetDataLen error` | `simple_entity.cpp:206` | mbuf已释放或损坏 |
| `Fail to get buff addr for mbuf` | `simple_entity.cpp:212/:272` | mbuf内存映射异常 |
| `halMbufGetPrivInfo fail` | `simple_entity.cpp:219/:289` | mbuf私有信息获取失败 |
| `halSdmaCopy error ret:%d` | `simple_entity.cpp:277/:298` | SDMA硬件异常/地址不可达 |
| `dstHeadBufSize[%u] vs srcHeadBufSize[%u]` | `simple_entity.cpp:293` | 设备间mbuf head配置不一致 |
| `Allocate Mbuf fail` / `halMbufAllocEx failed` | `simple_entity.cpp:225/:254` | 设备内存不足 |

**排查思路**：
1. 确认源/目标设备mbuf head配置一致
2. 检查SDMA引擎状态和设备间链路
3. 确认mbuf生命周期未被提前释放

### 5.4 Entity创建与Group错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Create [%s] entity failed` | `entity_manager.cpp:161` | 内存不足/EntityType未知 |
| `Init entity failed` | `entity_manager.cpp:173` | 子类Init虚函数失败 |
| `No entities in group` | `group_entity.cpp:67` | Group无成员 |
| `Strategy in group:%u ... is null` | `group_entity.cpp:210` | GroupPolicy策略未注册 |
| `Entity is nullptr` | `group_entity.cpp:88` | Group内entity列表含空指针 |
| `Invalid UpdateSendObject` | `entity.cpp:219` | DataObj接收实体列表已被清理 |

**排查思路**：确认Group创建时成员正确添加；检查GroupPolicy枚举值和策略注册

### 5.5 Client异步实体错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `create async mem buff thread object failed` | `client_entity.cpp:35/:194` | 系统资源不足（线程数限制） |
| `failed to EnqueueAsynMemBuffEvent` | `client_entity.cpp:60/:226` | 异步事件队列满或提交失败 |
| `halQueuePeek ... failed` | `client_entity.cpp:89` | Client队列peek失败 |
| `mbuf head size:%u is invalid` | `client_entity.cpp:130/:244` | mbuf head区域配置不符合预期 |

**排查思路**：检查系统线程限制（`ulimit -u`）；确认Client队列mbuf分配参数正确

---

## 六、HCCL 通信错误

### 6.1 通信链路错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `entity[%s] link setup timeout` | `hccl_process.cpp:215` | 链路建立超过~60s |
| `curtick/setuptick ... linkSetUp timeout` | `hccl_process.cpp:378` | 链路建立耗时超阈值 |
| `cur tick is smaller than SetUpTick` | `hccl_process.cpp:384` | CPU tick回绕或时钟不同步 |
| `Comm channel[%s] test some failed` | `hccl_process.cpp:266` | HCCL测试完成状态中error非0 |
| `Failed to test some, ret is [%d]` | `hccl_process.cpp:236` | HcclTestSome API返回错误 |
| `WARNING! Receive congestion relief event` | `hccl_process.cpp:175` | 通信通道拥塞后恢复 |

**排查思路**：
1. 链路超时 → 检查对端设备是否在线、网络连通性
2. test some failed → 根据error类型（TCP/RoCE）检查网络传输层
3. 拥塞事件 → 检查数据流量和下游消费速度

### 6.2 HCCL SO库加载错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Failed to get function [%s]` | `hccl_so_manager.cpp:39` | dlsym查找HCCL函数符号失败 |

**排查思路**：用 `nm -D libhccd.so` 检查符号是否存在；确认HCCL库版本兼容

### 6.3 CommChannelQueue错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Invalid parameter, depth:[%u]` | `comm_channel_queue.h:52` | 深度为0或超过16385 |
| `Failed to kzalloc memory for queue` | `comm_channel_queue.h:59` | ring buffer内存分配失败 |

**排查思路**：检查depth参数合法性；确认系统内存充足

---

## 七、BindRelation 绑定关系错误

### 7.1 绑定约束冲突

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Bind relation[%s->*] already exists` | `bind_relation.cpp:47` | 已有通配符绑定 |
| `can't bind to self` | `bind_relation.cpp:141` | src和dst相同 |
| `maximum number of relation supported is %u` | `bind_relation.cpp:159` | 绑定数超过65536上限 |
| `orderedSubscribeQueueId.size ... is not equal ... may be with loop` | `bind_relation.cpp:559` | 检测到绑定环路 |

**排查思路**：检查绑定关系是否存在环路（A→B→A）；修正绑定关系避免多层约束冲突

### 7.2 实体查找失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Missing entity [%s]` | `bind_relation.cpp:203` | EntityManager中实体不存在 |
| `Bind relation add [%s->%s] failed because of missing entity` | `bind_relation.cpp:215/:245` | SetEntityPtr失败 |
| `Create entityPtr for entity[%s] failed` | `bind_relation.cpp:743` | CreateEntity返回nullptr |

**排查思路**：确认实体在Bind之前已成功创建；检查queueType/deviceId/type/id/direction参数

### 7.3 订阅/取消订阅失败

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Bind relation add [%s->%s] failed, as subscribe failed` | `bind_relation.cpp:225` | enqueue事件订阅失败 |
| `Bind relation add [%s->%s] failed, as subscribe f2nf failed` | `bind_relation.cpp:255/:338` | F2NF事件订阅失败 |
| `Unsubscribe queue[%s] failed` | `bind_relation.cpp:427` | 取消订阅失败 |

**排查思路**：查看SubscribeManager中的详细错误日志

### 7.4 Group操作错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `entity is empty` | `bind_relation.cpp:625` | 创建group时成员列表为空 |
| `create group [%u] failed` | `bind_relation.cpp:634` | group ID已存在 |
| `group[%u] still exist in routes` | `bind_relation.cpp:653` | 未先解绑就删除group |
| `dst entity[%s] has exist in src group entity` | `bind_relation.cpp:74` | 重复绑定 |

**排查思路**：先UnBind再DeleteGroup；检查group成员是否有重复

---

## 八、SubscribeManager 订阅管理错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halQueueSubscribe queue[%u] ... failed, ret=%d` | 多处 | 驱动层订阅失败 |
| `ReSubscribeBuffQueue queue[%u] ... failed` | 多处 | 重新订阅失败 |
| `halQueueUnsubscribe queue[%u] failed` | 多处 | 驱动层取消订阅失败 |
| `queue[%u] is not subscribed, can't resume` | `ResumeSubscribe:167` | 队列未订阅就尝试恢复 |
| `halQueueSubF2NFEvent ... failed` | 多处 | F2NF事件订阅失败 |
| `Subscribe queue[%u] ... failed because it is not supported` | `DefalutSubscribe:284` | 跨设备订阅不支持 |
| `Invalid event type %d` | `DefalutSubscribe:297/:332` | 内部代码逻辑错误 |

**排查思路**：
1. 确认queueId/deviceId/groupId参数有效
2. 检查跨设备场景是否使用扩展驱动接口
3. Invalid event type → 代码bug，需修复

---

## 九、Strategy 分发策略错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `No entities in group, groupId:%u` | `hash_strategy.cpp:17`/`broadcast_strategy.cpp:17` | Group无成员 |
| `transId is invalid, transId:%lu` | `hash_strategy.cpp:21` | hash策略需要有效transId但传入0 |
| `[FSM] Failed policy:%d` | `strategy_manager.cpp:33/:43` | 策略类型未注册 |

**排查思路**：确认Group有成员且已创建；hash策略下src实体需设置needTransId

---

## 十、系统初始化与参数错误

### 10.1 启动参数解析

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `Must specify param with [%s]` | `qs_args_parser.cpp:55` | 缺少必需参数 |
| `Parse deviceId/pid/vfId/deployMode failed` | 多处 | 参数格式错误 |
| `DeviceId/Pid/VfId/deployMode param invalided` | 多处 | 参数值超出有效范围 |
| `Parse SchedPolicy failed` | `qs_args_parser.cpp:302` | schedPolicy格式错误 |

**排查思路**：确认启动参数包含 `deviceId=`、`hostPid=`、`groupName=`（host模式）

### 10.2 模块注册与启动

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `cannot find StartAicpuSchedulerModule/StopAicpuSchedulerModule` | `main.cpp:97/:118/:152` | SO符号缺失 |
| `reg StartAicpuSchedulerModule/StopAicpuSchedulerModule failed` | `main.cpp:108/:131` | TSD回调注册失败 |
| `QueueSchedule start failed` | `main.cpp:281`/`qs_interface_process.cpp:87` | 初始化任何步骤失败 |
| `GetDevCpuInfo error` | `qs_interface_process.cpp:59` | CPU信息获取失败 |
| `Fail to allocate QueueSchedule` | `qs_interface_process.cpp:66` | 内存不足 |
| `BindHostPid failed` | `qs_interface_process.cpp:77` | 进程hostPid绑定校验失败 |
| `CheckBindHostPid failed, hostpid not right` | `qs_interface_process.cpp:181` | hostPid不匹配 |
| `CheckBindHostPid failed, try timeout` | `qs_interface_process.cpp:186` | 120s超时等待进程注册 |
| `Get aicpu index error` | `qs_interface_process.h:80/:92` | NUMA CPU索引越界 |

**排查思路**：
1. SO符号缺失 → 检查libaicpu_scheduler.so完整性
2. hostPid校验失败 → 确认启动参数中hostPid正确，TSD/驱动层已注册
3. hostPid超时 → 检查TSD服务状态和进程注册流程

### 10.3 子模块接口

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `halGrpAttach group[%s] failed` | `queue_schedule_sub_module_interface.cpp:105` | 组attach失败 |
| `Read aicpu submodule start paras from file failed` | `queue_schedule_sub_module_interface.cpp:166` | 参数文件不存在 |
| `AttachHostGroup error` | `queue_schedule_sub_module_interface.cpp:171` | 组attach失败 |
| `Start file[%s] open failed` | `queue_schedule_sub_module_interface.cpp:65` | 参数文件打开失败 |

**排查思路**：确认参数文件路径和权限；检查组名是否正确

---

## 十一、Profiling 性能采集错误

| 日志关键字 | 位置 | 触发条件 |
|-----------|------|---------|
| `[Prof]Profiling flag set to true but so load failed` | `msprof_manager.cpp:30` | libprofapi.so加载失败 |
| `[Prof]Regist profiling callback failed` | `msprof_manager.cpp:36/:61` | 回调注册失败 |
| `[Prof]Init msprof failed` | `msprof_manager.cpp:42/:101` | MsprofInit失败 |
| `[Prof]Regist profiling type failed` | `msprof_manager.cpp:48/:128` | 类型注册失败 |
| `[Prof]Malloc profiling config struct failed` | `msprof_manager.cpp:74` | 内存不足 |
| `[Prof]Copy data to profiling config failed` | `msprof_manager.cpp:89` | cfgData/路径过长 |
| `[Prof]Report api/event failed` | `msprof_manager.cpp:225/:250` | 性能数据上报失败 |
| `[Prof]Call %s failed` | `msprof_api_adapter.cpp`多处 | msprof API调用失败 |

**排查思路**：确认libprofapi.so存在且版本兼容；检查profiling输出目录可写；性能采集错误不影响调度功能

---

## 附录：按严重程度速查表

### 致命（调度不可用/线程退出）

| 严重程度 | 日志摘要 | 后果 | 关键排查 |
|---------|---------|------|---------|
| **初始化** | `BqsServer/RouterServer/QueueManager/InitDrvSchedModule Init failed` | QS启动失败 | 查找更底层日志定位具体子步骤 |
| **初始化** | `StartThreadGroup/InitSem/SetCallback failed` | 工作线程不可用 | 检查资源限制/权限 |
| **驱动** | `halEschedWaitEvent ... DRV_ERROR_PARA_ERROR` | **线程永久退出** | 检查设备是否被热拔插或驱动重置 |
| **心跳** | `Enqueue thread has missed heartbeat for %u seconds` | 调度线程疑似死锁 | 检查线程堆栈、AICPU状态 |
| **路由** | `RouterServer thread fail to start` | 管理线程不可用 | 排查eSched/组/事件订阅链路 |

### 严重（功能降级）

| 严重程度 | 日志摘要 | 后果 | 关键排查 |
|---------|---------|------|---------|
| **绑定** | `Bind relation ... failed, as subscribe/subscribe f2nf failed` | 绑定关系无法建立 | 查看SubscribeManager日志 |
| **队列** | `Create buff queue ... error`/`Subscribe ... failed` | 核心队列不可用 | 检查驱动资源/参数 |
| **实体** | `Create entity failed`/`Missing entity` | 实体不可用 | 检查内存/参数 |
| **HCCL** | `entity[%s] link setup timeout` | 跨芯片通信不可用 | 检查对端设备和网络 |
| **HCCL** | `Comm channel ... test some failed` | 通信通道异常 | 检查TCP/RoCE链路 |
| **MBUF** | `halMbufAllocEx failed`/`Allocate Mbuf fail` | 内存分配失败 | 检查设备内存水位 |

### 中等（临时性/可恢复）

| 严重程度 | 日志摘要 | 后果 | 关键排查 |
|---------|---------|------|---------|
| **调度** | `Skip scheduler for routes maybe has been modified` | 当前轮次调度中断 | 检查并发bind/unbind |
| **队列** | `halQueueDeQueue error`/`halQueueEnQueue error` | 单次操作失败 | 检查队列状态，多数可重试 |
| **CPU** | `sched_setscheduler failed`/`bind cpu failed` | 线程无实时优先级 | 检查CAP_SYS_NICE权限 |
| **版本** | `isServerOldVersion CLIENT_Q function interception` | CLIENT_Q功能不可用 | 升级服务端版本 |

### 低（辅助诊断/不影响主流程）

| 严重程度 | 日志摘要 | 后果 | 关键排查 |
|---------|---------|------|---------|
| **MBUF** | `halMbufFree error` | 可能内存泄漏 | 检查双重释放场景 |
| **Prof** | `[Prof]Report api/event failed` | 性能数据丢失 | 不影响调度，检查profiling配置 |
| **事件** | `halEschedWaitEvent ... event recover` | 之前的临时错误已恢复 | 关注之前的错误日志 |
| **参数** | `mbuf head size:%u is invalid` | mbuf head配置不一致 | 检查mbuf分配参数 |

---

## 附录：定界结论速查

以下定界结论用于快速判断问题归属层级，缩小排查范围。按典型故障场景组织，每条给出 **日志关键字 → 定界结论 → 下一步动作**。

### A. 调度服务完全不可用

**现象**：数据不流转，所有队列停滞

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `QueueSchedule start failed` / `BqsServer/RouterServer/QueueManager Init failed` | **QS初始化阶段失败**。问题在服务端启动流程，非运行时问题 | 查找同时间段的更底层初始化错误，定位具体子步骤 |
| `RouterServer thread fail to start` / `Fail to attach group` | **路由服务管理线程初始化失败**。无法接收bind/unbind/query事件 | 排查eSched设备attach→组创建→事件订阅→组attach链路中哪一步失败 |
| `StartThreadGroup failed` / `InitSem failed` | **工作线程创建失败**。调度线程未启动，无数据处理能力 | 检查线程数限制（`ulimit -u`）、信号量资源（`ipcs -s`） |
| `Enqueue thread has missed heartbeat for %u seconds` | **调度线程死锁/阻塞**。线程已启动但卡死 | 检查线程堆栈（gdb/pstack），确认AICPU在线、驱动未挂起 |
| `halEschedWaitEvent ... DRV_ERROR_PARA_ERROR` | **调度线程因参数错误永久退出**。调度能力永久丧失 | 检查设备是否被热拔插/驱动重置；此错误不可恢复，需重启QS |

### B. 客户端初始化/操作失败

**现象**：acl侧调用DgwClient接口返回错误

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `Please check whether datagw client has been initialized` | **客户端未初始化**。调用顺序错误 | 确保先调用 `Initialize()` 且返回成功 |
| `Failed to attach device[%u]` / `halQueueInit error` | **驱动层初始化失败**。设备不可达或驱动异常 | `npu-smi info` 确认设备在线；`dmesg` 查看驱动报错 |
| `WaitConfigEffect Failed` | **HCCL建链超时**。Tag建链在timeout内未完成 | 检查对端设备是否在线、网络/PCIe链路是否正常 |
| `Failed to submit event to qs` / `SendEventToQsSync failed` | **客户端→服务端通信失败**。事件通道不可达 | 确认QS进程存活；检查驱动事件调度模块状态 |
| `failed to alloc mbuf` / `failed to alloc memory` | **内存分配失败**。系统或设备内存不足 | 检查系统内存（`free -h`）和设备内存水位 |
| `QsProcMsgRsp event_reply event message invalid` | **客户端与服务端版本不匹配**。结构体大小不一致 | 确认客户端与服务端使用相同版本头文件 |
| `isServerOldVersion CLIENT_Q function interception` | **服务端版本过低**。不支持CLIENT_Q特性 | 升级服务端QS版本 |

### C. 绑定/解绑操作失败

**现象**：BindQueue/UnbindQueue返回错误，数据通路未建立

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `Src[%s] or Dst[%s] is invalid` | **队列ID无效**。srcId/dstId >= MAX_QUEUE_ID_NUM | 检查绑定参数中的queueId是否在合法范围 |
| `Src[%s] Dst[%s] do attach queue and check auth failed` | **队列权限不足**。源队列无读权限或目的队列无写权限 | 检查队列创建方与使用方的进程组关系和权限配置 |
| `Missing entity [%s]` / `Create entityPtr failed` | **实体不存在或创建失败**。Bind时EntityManager中找不到对应实体 | 确认队列已创建且参数（queueType/deviceId/type/id/direction）匹配 |
| `Bind relation ... already exists` / `can't bind to self` | **绑定约束冲突**。重复绑定或自绑定 | 检查已有绑定关系，修正绑定参数 |
| `maximum number of relation supported is %u` | **绑定数量超限**。超过65536上限 | 清理不再使用的绑定关系 |
| `update config ... stage [server:wait], timeout` | **服务端处理绑定超时**。工作线程未在预期时间内完成 | 检查BindMsgProc是否死锁/阻塞；查看关系队列是否有积压 |
| `Bind relation ... subscribe/subscribe f2nf failed` | **事件订阅失败**。绑定关系已建立但事件订阅不成功 | 查看SubscribeManager日志，检查驱动订阅资源 |
| `group[%u] still exist in routes` | **未先解绑就删除Group**。操作顺序错误 | 先UnBind再DeleteGroup |
| `QueryType[%d] is not supported` | **查询类型无效**。客户端传入了不支持的queryType | 检查查询参数的queryType枚举值 |

### D. 数据传输中断/性能下降

**现象**：数据部分传输或不传输，吞吐下降

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `DeQueue from queueId[%u] failed` / `DRV_ERROR_NOT_EXIST` | **源队列已销毁**。entity将转入ERROR_STATE等待恢复 | 确认队列生命周期是否被异常终止 |
| `halQueueEnQueue queue id:[%u] FAILED` / `DRV_ERROR_NOT_EXIST` | **目标队列已销毁**。推送失败 | 确认目标队列是否存在；检查是否有并发销毁 |
| `Skip scheduler for routes maybe has been modified` | **调度遍历期间路由被并发修改**。当前轮次调度中断 | 检查是否有并发bind/unbind操作；下轮可自动恢复 |
| `halMbufAllocEx failed` / `Allocate Mbuf fail` | **设备内存不足**。跨设备数据拷贝时mbuf分配失败 | 检查设备内存使用情况；确认是否存在mbu未释放的泄漏 |
| `halSdmaCopy error` | **SDMA硬件异常**。跨设备DMA拷贝失败 | 检查SDMA引擎状态；确认源/目标设备间链路正常 |
| `Strategy in group:%u ... is null` | **组策略未注册**。数据无法分发 | 确认GroupPolicy枚举值合法，策略已通过REGISTER_STRATEGY注册 |
| `No entities in group` | **Group无成员**。无法选择发送目标 | 确认Group创建时成员是否正确添加 |
| `QueueManager CreateAndSubscribe F2NF queue error` | **F2NF队列创建失败**。背压机制不可用 | 检查F2NF队列资源；缺失后可能导致生产端阻塞 |
| `Failed to find subscribeManager` | **订阅管理器未初始化**。无法订阅/取消订阅队列 | 确认InitSubscribeManagers已执行且覆盖该deviceId |

### E. 跨芯片/HCCL通信故障

**现象**：跨设备数据不通或延迟高

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `entity[%s] link setup timeout` | **HCCL建链超时（>60s）**。对端设备无响应 | 检查对端设备运行状态、网络连通性、rank/tag配置 |
| `Comm channel[%s] test some failed` | **HCCL通信通道错误**。TCP/RoCE传输失败 | 根据error字段检查网络传输层；检查物理连接 |
| `Failed to get function [HcclInitComm/...]` | **HCCL SO库加载失败**。dlsym符号查找失败 | `nm -D libhccd.so` 检查符号；确认HCCL库版本兼容 |
| `WARNING! Receive congestion relief event` | **通信通道拥塞**。发送/接收队列出现full后恢复 | 检查数据流量是否异常；查看F2NF事件计数是否频繁 |
| `cur tick is smaller than SetUpTick` | **CPU时钟异常**。tick回绕或多核时钟不同步 | 检查系统时钟是否正常；排查CPU频率调节 |
| `SetCallback failed` / `HcclSetGrpIdCallback` | **HCCL回调注册失败**。动态调度不可用 | 确认HCCL库版本与驱动版本兼容 |

### F. 进程启动/注册问题

**现象**：QS进程启动失败或功能异常

| 日志关键字 | 定界结论 | 下一步 |
|-----------|---------|--------|
| `cannot find StartAicpuSchedulerModule` | **SO库符号缺失**。libaicpu_scheduler.so版本不匹配 | `nm -D libaicpu_scheduler.so` 检查符号 |
| `Must specify param with [%s]` | **启动参数缺失**。缺少deviceId/hostPid等必需参数 | 检查启动参数完整性 |
| `CheckBindHostPid failed, hostpid not right` | **进程hostPid不匹配**。启动参数中的hostPid与驱动记录不一致 | 确认启动参数hostPid正确 |
| `CheckBindHostPid failed, try timeout` | **进程注册超时（120s）**。TSD/驱动层未完成进程注册 | 检查TSD服务状态和进程注册流程 |
| `QS should be add sharepool group before initial` | **进程未加入sharepool组**。aicpu-sd未将QS加入组 | 检查aicpu-sd的加组逻辑和启动顺序 |
| `Read aicpu submodule start paras from file failed` | **参数文件不存在**。TSD未写入启动参数文件 | 检查参数文件路径（/home/HwHiAiUser/queue_schedule_start_param_*） |
| `QueueSchedule run exception` | **未捕获异常**。代码中存在未处理的异常 | 开启core dump分析 |

### 定界决策树

遇到ERROR日志时，按以下路径快速定界：

```
1. 是否为初始化阶段日志？
   ├─ 是 → 检查启动参数 → 驱动状态 → 资源限制
   └─ 否 ↓

2. 日志来源模块？
   ├─ DgwClient → 客户端参数/版本/驱动通信问题
   ├─ RouterServer → bind/unbind通道/组管理/pipeline队列问题
   ├─ QueueSchedule → 调度线程/事件等待/CPU绑定问题
   ├─ QueueManager → 核心队列/mbuf内存问题
   ├─ Entity/FSM → 实体生命周期/状态机/SDMA拷贝问题
   ├─ BindRelation → 绑定约束/实体查找/事件订阅问题
   ├─ HCCL → 跨芯片通信/SO库/建链问题
   └─ SubscribeManager → 驱动层队列订阅/取消订阅问题

3. 错误码类型？
   ├─ DRV_ERROR_NOT_EXIST → 资源已销毁，检查生命周期
   ├─ DRV_ERROR_PARA_ERROR → 参数无效或设备/组已失效（致命）
   ├─ DRV_ERROR_QUEUE_FULL → 队列满，检查消费端是否阻塞
   ├─ DRV_ERROR_SCHED_WAIT_TIMEOUT → 事件等待超时，检查对端响应
   ├─ BQS_STATUS_NOT_INIT → 初始化顺序错误
   ├─ BQS_STATUS_PARAM_INVALID → 参数不合法
   └─ BQS_STATUS_DRIVER_ERROR → 驱动层异常，检查驱动/固件状态
```
