# queue_schedule 核心功能简介

**Queue Scheduler (QS)** 是 Ascend AICPU 设备上的**队列数据流转调度引擎**，负责建立队列间的数据通路并自动调度数据搬运。客户端通过 `DgwClient` 以 Route/Group 为核心抽象声明数据拓扑，服务端自动完成后续调度。

---

## 一、客户端 API（`DgwClient`）

### 1. 实例获取与生命周期

| API | 功能 |
|------|------|
| `GetInstance(deviceId, qsPid, proxy)` | 按 `(deviceId, qsPid, proxy)` 三元组获取客户端单例，`proxy=true` 为宿主侧代理模式 |
| `Initialize(dgwPid, procSign, isProxy, timeout)` | 初始化：attach设备 → 同步事件握手 → 获取pipeline queue → 初始化队列和buff |
| `Finalize()` | 销毁客户端资源 |

### 2. 路由（Route）管理 — 数据通路配置

路由即 **源Endpoint → 目的Endpoint** 的数据绑定关系。

| 操作 | ConfigCmd | 功能 |
|------|-----------|------|
| 批量绑定路由 | `DGW_CFG_CMD_BIND_ROUTE` | 建立一条或多条 src→dst 数据通路 |
| 批量解绑路由 | `DGW_CFG_CMD_UNBIND_ROUTE` | 拆除已有数据通路 |
| 查询路由数量 | `QueryConfigNum(query)` | 支持按 src / dst / src+dst / 全量四种查询模式 |
| 查询路由详情 | `DGW_CFG_CMD_QRY_ROUTE` | 返回 Route 数组（含 status/src/dst） |

**统一入口**：`UpdateConfig(cfgInfo, cfgRets, timeout)`

### 3. 组（Group）管理 — 多目标聚合

将多个 Endpoint 聚合为一个逻辑组，支持一对多数据分发。

| 操作 | ConfigCmd | 功能 |
|------|-----------|------|
| 创建组 | `DGW_CFG_CMD_ADD_GROUP` | 服务端分配 groupId 并返回 |
| 删除组 | `DGW_CFG_CMD_DEL_GROUP` | 按 groupId 删除组 |
| 查询组详情 | `DGW_CFG_CMD_QRY_GROUP` | 返回组内所有 Endpoint |

组策略（`GroupPolicy`）：`HASH`（按key散列）、`BROADCAST`（广播）、`DYNAMIC`（动态调度）

### 4. Endpoint 类型

| EndpointType | 含义 | 关键属性 |
|--------------|------|----------|
| `QUEUE` | 设备队列 | `queueId` |
| `MEM_QUEUE` | 内存队列（localQ/clientQ） | `queueId` + `queueType` |
| `GROUP` | 端点组 | `groupId` + `policy` |
| `COMM_CHANNEL` | HCCL通信通道 | `handle` + `localTagId/peerTagId` + `localRankId/peerRankId` |

### 5. HCCL 通信通道管理

| API | 功能 |
|-----|------|
| `CreateHcomHandle(rankTable, rankId, handle)` | 创建 HCCL 通信句柄，用于跨芯片通信 |
| `DestroyHcomHandle(handle)` | 销毁 HCCL 通信句柄 |
| `WaitConfigEffect(rsv, timeout)` | 轮询等待 HCCL Tag 建链完成（100ms间隔），建链成功后数据通路可用 |

### 6. 动态调度与运维

| ConfigCmd | 功能 |
|-----------|------|
| `INIT_DYNAMIC_SCHEDULE` | 初始化动态调度，配置 requestQ/responseQ |
| `STOP_SCHEDULE` | 按 rootModelId 列表停止调度 |
| `CLEAR_AND_RESTART_SCHEDULE` | 按 rootModelId 列表重启调度 |
| `UPDATE_PROFILING` | 开关 Profiling |
| `SET_HCCL_PROTOCOL` | 设置 HCCL 协议（RDMA/TCP） |

---

## 二、调度核心机制

1. **FSM 状态机驱动**：每个队列实体按 `IDLE → PEEK → TRY_PUSH → WAIT_PUSH → PUSH → FULL` 状态流转，自动完成 dequeue→决策→push 的数据搬运周期，异常时进入 `ERROR_STATE` 自动恢复。

2. **组播/哈希分发策略**（`Strategy`）：一对多绑定场景下支持 **HASH**（按 key 散列）和 **BROADCAST**（广播）两种数据分发策略。

3. **背压控制**：目的队列满时自动暂停源端订阅（`PauseSubscribe`），队列恢复非满状态后通过 **F2NF (Full-to-Not-Full)** 事件自动恢复（`ResumeSubscribe`），避免数据溢出。

4. **事件驱动调度**：基于驱动的 buff group 事件机制，工作线程绑定 AICPU 核心独占运行，支持守护线程周期性重调度（`reschedInterval`）。

## 三、跨设备通信

- **HCCL 通道管理**（`CommChannelManager`）：通过 HCCL Isend/Imrecv 实现跨芯片数据传输，支持多 rank 多 tag 的通信通道管理。
- **动态调度**（`DynamicSchedMgr`）：对接 FlowGW 实现多设备间的动态调度决策。

## 四、客户端-服务端通信机制

```
Client (DgwClient)               QS Server
  |                                 |
  |-- mbufAlloc(配置数据) ---------->|
  |-- halQueueEnQueue(pipelineQ) -->|  数据写入 pipeline queue
  |-- halEschedSubmitEventSync() -->|  发送同步事件通知服务端
  |<-- event_reply(retCode) --------|  服务端同步返回结果码
  |-- halQueueDeQueue(pipelineQ) -->|  从 pipeline queue 取回响应 mbuf
  |-- 从 mbuf 提取 cfgRets --------|
```

- **同侧模式**（设备→设备）：mbuf enqueue/dequeue + 同步事件
- **代理模式**（宿主→设备）：`halQueueEnQueueBuff`/`halQueueDeQueueBuff` 跨侧通信

## 五、运维能力

- **Profiling**（`ProfileManager`）：提供调度延迟、吞吐量、HCCL 通信耗时等性能统计。
- **进程级通信**（`RouterServer`）：支持单进程/多进程/多线程三种部署模式，通过 pipeline queue 与宿主进程交互。

## 六、典型使用流程

```
1. auto client = DgwClient::GetInstance(deviceId);
2. client->Initialize(qsPid, procSign);
3. // HCCL 通信准备（跨芯片场景）
   client->CreateHcomHandle(rankTable, rankId, handle);
4. // 配置路由：建立队列间数据通路
   ConfigInfo cfgInfo; cfgInfo.cmd = DGW_CFG_CMD_BIND_ROUTE;
   cfgInfo.cfg.routesCfg = { routeNum, routes };  // 填充 Route[src→dst]
   client->UpdateConfig(cfgInfo, cfgRets);
5. // 等待建链生效
   client->WaitConfigEffect(0, timeout);
6. // 之后 QS Server 自动调度数据流转
7. // 销毁路由和清理
   cfgInfo.cmd = DGW_CFG_CMD_UNBIND_ROUTE;
   client->UpdateConfig(cfgInfo, cfgRets);
   client->DestroyHcomHandle(handle);
```

**一句话总结**：queue_schedule 是一个**事件驱动的队列间数据自动搬运调度器**，用户通过 `DgwClient` 以 Route 和 Group 为核心抽象声明"谁连谁、怎么分发"（Bind），QS Server 负责数据的高效、可靠、自动化流转。
