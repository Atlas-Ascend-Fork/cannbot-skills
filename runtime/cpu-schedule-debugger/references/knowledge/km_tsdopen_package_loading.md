# TSD Open 包加载流程 —— AI Agent 问题定位知识库

> **用途**：本文档供 AI Agent 在 tsdopen 包加载流程出现报错时，基于完整日志进行根因定位。
> **适用版本**：新版包加载流程（LoadPackageConfigInfoToDevice + LoadPackageToDeviceByConfig）。

---

## 1. 流程概述

### 1.1 总体时序图

```
HOST (TsdClient)                                        DEVICE (Device侧)
================                                        =================

OpenProcess(rankSize)
  │
  │ [Phase 1: 总入口检查]
  │ CheckNeedToOpen() → 判断是否已打开
  │
  ├─ LoadPackageConfigInfoToDevice() ──── [Phase 2]
  │   │
  │   │ ParseConfigDataFromFile()
  │   │   (解析 ascend_package_load.ini)
  │   │
  │   │ ConstructPkgConfigMsg()
  │   │   (构建包名+解压目标目录列表)
  │   │
  │   ├── SendMsg(TSD_UPDATE_PACKAGE_PROCESS_CONFIG=69) ──► ProcessPackageConfigMsg()
  │   │                                                       │ [Phase 4]
  │   │                                                       ├─ IsNeedToUpdateConfig()
  │   │                                                       │   (比较config hash)
  │   │                                                       ├─ ParseConfigDataFromProtoBuf()
  │   │                                                       │   (存储包配置到configMap_)
  │   │                                                       ├─ SetAllCommonSinkPackageHashCode()
  │   │                                                       │   (读取已安装包hash)
  │   │                                                       ├─ ProcessPluginPkgVersionMsg()
  │   │                                                       │   (交换插件版本信息)
  │   │                                                       └─ SendHdcMsg(RSP=70)
  │   │
  │   ◄── RSP(TSD_UPDATE_PACKAGE_PROCESS_CONFIG_RSP=70) ────
  │       (携带 device 侧所有已安装包的 hash + 插件版本)
  │
  ├─ LoadPackageToDeviceByConfig() ──── [Phase 3]
  │   │
  │   │ 遍历 configMap_ 中每个包:
  │   │
  │   │   ├─ SupportLoadPkg()          (芯片类型兼容检查)
  │   │   ├─ GetPkgHostAndDeviceDstPath() (解析host/device路径)
  │   │   ├─ CalFileSha256HashValue()  (计算host侧SHA256)
  │   │   ├─ IsCommonSinkHostAndDevicePkgSame()
  │   │   │   (对比 Phase 2 返回的 device hash)
  │   │   │   └─ 相同则 skip
  │   │   │
  │   │   └─ CompareAndSendCommonSinkPkg()
  │   │       │
  │   │       │ 构造 msg(TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL=67)
  │   │       │ wait_flag=false (首次查询不等待)
  │   │       │
  │   │       ├── GetDeviceCheckCodeRetry(msg) ─────────────► ProcessNormalPkgInfo()
  │   │       │   SendMsg(67)                                    │ [Phase 5]
  │   │       │                                                  ├─ ProcessCommonSinkPkgCheckCode()
  │   │       │                                                  │   ├─ 获取worker已存储hash
  │   │       │                                                  │   └─ WaitAndFillCheckCodeRsp()
  │   │       │                                                  │      (wait_flag=false直接返回)
  │   │       │                                                  └─ SendHdcMsg(RSP=68)
  │   │       │
  │   │       ◄── RSP(device hash, wait_flag=false) ──────────
  │   │       │
  │   │       ├─ 比较hash → 不同则发送文件
  │   │       ├── drvHdcSendFileV2(orgFile, dstFile) ───────► [文件写入device trusted path]
  │   │       │                                                  │
  │   │       │                                          InotifyWatcher::HandleEvent()
  │   │       │                                            │ [Phase 6]
  │   │       │                                            ├─ IN_CLOSE_WRITE事件触发
  │   │       │                                            ├─ GetPackageTypeByFileName()
  │   │       │                                            │   (正则匹配/配置查找 → COMMON_SINK)
  │   │       │                                            └─ worker_->LoadPackage()
  │   │       │                                                │ [Phase 7]
  │   │       │                                          CommonSinkPackageWorker::LoadPackage()
  │   │       │                                            ├─ ResolvePkgConfig()
  │   │       │                                            │   ├─ 查configMap_获取解压目标
  │   │       │                                            │   ├─ ShouldLoadCompatPackage()
  │   │       │                                            │   │  (插件版本比较/策略判断)
  │   │       │                                            │   └─ GetSoInstallPathByConfig()
  │   │       │                                            ├─ IsNeedLoadPackageByName()
  │   │       │                                            │   (SHA256 hash比较,相同则skip)
  │   │       │                                            └─ StartLoadCommonSinkPackage()
  │   │       │                                                ├─ MoveOriginPackageToDecompressDir()
  │   │       │                                                ├─ VerifyPackage() [验签]
  │   │       │                                                ├─ DecompressPackage() [解压]
  │   │       │                                                │   └─ tar --same-owner -ozxf
  │   │       │                                                ├─ PostProcessPackage()
  │   │       │                                                │   ├─ 更新AICPU kernel hash map
  │   │       │                                                │   ├─ LoadTsfw() [cann-tsch-compat]
  │   │       │                                                │   └─ RecordPluginPkgVersion()
  │   │       │                                                └─ SetCurPkgHashCode()
  │   │       │                                                   (hash可被查询)
  │   │       │
  │   │       │ wait_flag=true (发送后等待解压完成)
  │   │       ├── GetDeviceCheckCodeRetry(msg) ─────────────► ProcessNormalPkgInfo()
  │   │       │   SendMsg(67, wait_flag=true)                   │
  │   │       │                                                  ├─ WaitAndFillCheckCodeRsp()
  │   │       │                                                  │   (轮询worker hash,最长150s)
  │   │       │                                                  └─ SendHdcMsg(RSP=68)
  │   │       │
  │   │       ◄── RSP(device hash, rspCode) ─────────────────
  │   │       │
  │   │       └─ 校验 rspCode==0 且 hash 匹配
  │   │
  │   └─ 下一个包...
  │
  └─ [后续: InitTsdClient → SendOpenMsg → WaitRsp ...]
      (不在本文档范围内)
```

### 1.2 阶段划分表

| Phase | 名称 | 源文件 | 函数入口 | 触发条件 |
|-------|------|--------|----------|----------|
| 1 | 总入口 | `tsdclient/src/process_mode_manager.cpp` | `OpenProcess()` | 用户调用 `TsdOpen()` |
| 2 | 配置同步 | `tsdclient/src/process_mode_manager.cpp` | `LoadPackageConfigInfoToDevice()` | Phase 1 中顺序调用 |
| 3 | 配置化包加载 | `tsdclient/src/process_mode_manager.cpp` | `LoadPackageToDeviceByConfig()` | Phase 2 完成后顺序调用 |
| 4 | 配置接收 | - | `ProcessPackageConfigMsg()` | 收到 msgType=69 |
| 5 | Hash比对 | - | `ProcessNormalPkgInfo()` | 收到 msgType=67 |
| 6 | 文件监听与分发 | - | `HandleEvent()` | inotify IN_CLOSE_WRITE 事件 |
| 7 | 验签/解压/安装 | `common/src/common_sink_package_worker.cpp` | `CommonSinkPackageWorker::LoadPackage()` | Phase 6 分发后调用 |

### 1.3 包校验机制

| 校验类型 | 适用场景 | Host 侧计算 | Device 侧计算 | 比较方式 |
|----------|----------|-------------|---------------|----------|
| SHA256 Hash | 通用下沉包(common-sink) | `ProcessUtilCommon::CalFileSha256HashValue()` | `CommonSinkPackageWorker::CalOriginalPkgHashCode()` | 字符串完全匹配 |
| 包签名验证 | 所有包(Phase 7 验签步骤) | - | `PackageWorkerUtils::VerifyPackage()` | 通过/失败 |
| Gzip 格式校验 | 所有包(解压前) | - | `PackageWorkerUtils::IsGzipPackage()` | 检查 magic number 0x8B1F |
| 插件版本比较 | COMPAT_PLUGIN_PATH 类型的包 | `PluginPackageVersionInfo`(msg中携带) | `RecordPluginPkgVersion()`(从.ini文件读取) | 版本号+时间戳 |

---

## 2. 阶段详细描述

### 2.1 Phase 1: OpenProcess 总入口

- **源文件**: `ace/execfwk/cpu_schedule/tsd/tsdclient/src/process_mode_manager.cpp`
- **入口函数**: `OpenProcess()`
- **触发条件**: 用户调用 `TsdOpen()` → `ProcessModeManager::Open()` → `OpenProcess()`
- **前置依赖**: 无

**关键步骤**:
1. 打印日志 `enter into open process deviceId[%u] rankSize[%u]`
2. 调用 `CheckNeedToOpen(rankSize, startInfo)` 检查是否已打开过。若已打开则返回 `TSD_OK` 并跳过。
3. 调用 `LoadPackageConfigInfoToDevice()` — **Phase 2**
4. 调用 `LoadSysOpKernel()` — 旧版本兼容，新版若配置了 legacy 包可跳过
5. 调用 `LoadPackageToDeviceByConfig()` — **Phase 3**
6. 调用 `InitTsdClient()` → `SendOpenMsg()` → `WaitRsp()` — 不在本文档范围

**关键日志**:

| 日志关键字 | 级别 | 含义 |
|-----------|------|------|
| `enter into open process deviceId` | INFO | 进入OpenProcess，标志tsdopen开始 |
| `Open has already done before` | INFO | 已打开过，跳过 |

---

### 2.2 Phase 2: LoadPackageConfigInfoToDevice 配置同步

- **源文件**: `ace/execfwk/cpu_schedule/tsd/tsdclient/src/process_mode_manager.cpp`
- **入口函数**: `LoadPackageConfigInfoToDevice()`
- **触发条件**: Phase 1 顺序调用
- **前置依赖**: `TSD_SUPPORT_COMMON_SINK_PKG_CONFIG` 能力位已设置；`drvHdcGetTrustedBasePathV2` 和 `drvHdcSendFileV2` 函数指针非空；非 MDC 环境
- **HDC 消息**: `TSD_UPDATE_PACKAGE_PROCESS_CONFIG(69)` → `TSD_UPDATE_PACKAGE_PROCESS_CONFIG_RSP(70)`
- **输入**: Host 侧 `ascend_package_load.ini` 配置文件
- **输出**: Device 侧返回的 `package_hash_code_list`（所有已安装包的 SHA256 hash）+ `device_plugin_versions`

**关键步骤**:
1. 能力检查（`IsSupportCommonInterface(TSD_SUPPORT_COMMON_SINK_PKG_CONFIG)` + 函数指针检查 + MDC 判断），不满足则打印日志并返回 `TSD_OK`（跳过）
2. `InitTsdClient()` 初始化 HDC 客户端
3. 获取 package title，调用 `PackageProcessConfig::ParseConfigDataFromFile()` 解析 `ascend_package_load.ini`
   - 配置文件路径: `$ASCEND_HOME_PATH/conf/ascend_package_load.ini`（默认 `/usr/local/Ascend/latest/conf/`）
   - 解析每个包的: name / install_path / optional / package_path
4. 构造 protobuf 消息（`ConstructPkgConfigMsg()`），填充 `sink_pkg_con_list`（包名+解压目标目录）和 `package_config_hash_code`（配置文件本身的 SHA256）
5. `SendMsg(tsdSessionId_, msg)` 发送消息到 device
6. `TsdRecvData()` 等待响应。若接收失败仅打印日志不返回错误。

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `device does not support common sink package config info` | INFO | 不支持新流程，跳过 | 正常(兼容场景) |
| `InitTsdClient failed` | ERROR | HDC客户端初始化失败 | → 检查HDC服务 |
| `parse config data not success` | INFO | 配置文件解析失败 | → 检查 ascend_package_load.ini |
| `Send update package config message failed` | ERROR | 消息发送失败 | → 检查HDC通信 |
| `not receive TSD_CHECK_PACKAGE rsp msg` | INFO | 未收到配置响应(非致命) | → 可能是首次通信 |

**失败场景**:

| 失败点 | 错误码 | 日志关键字 | 影响 |
|--------|--------|-----------|------|
| HDC客户端初始化失败 | `TSD_INTERNAL_ERROR` | `InitTsdClient failed` | 后续包加载无法进行 |
| 配置文件解析失败 | `TSD_INTERNAL_ERROR` | `parse config data not success` | configMap_ 为空，后续无包可加载 |
| 消息发送失败 | `ret`(DRV错误码) | `Send update package config message failed` | Device侧收不到配置 |

---

### 2.3 Phase 3: LoadPackageToDeviceByConfig 配置化包加载

- **源文件**: `ace/execfwk/cpu_schedule/tsd/tsdclient/src/process_mode_manager.cpp`
- **入口函数**: `LoadPackageToDeviceByConfig()`
- **触发条件**: Phase 2 完成后顺序调用
- **前置依赖**: Phase 2 成功同步配置并获取到 device 侧 hash 列表
- **HDC 消息**: `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL(67)` → `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL_RSP(68)`
- **输入**: Phase 2 获取的 device hash 列表 + Host 侧配置文件中各包的路径
- **输出**: 发送到 device 的 tar.gz 包文件 + 验证安装成功的 rspCode

**关键步骤**（对每个包循环）:
1. 同 Phase 2 的能力检查门控
2. 调用 `drvHdcGetTrustedBasePathV2()` 获取 device 侧 CANN trusted path
3. 遍历 configMap_（`GetAllPackageConfigInfo()`）:
   - `SupportLoadPkg(pkgName)` — 芯片类型兼容检查（通过 `PKG_CHIP_SUPPORT_MAP` 映射）
   - `GetPkgHostAndDeviceDstPath()` — 解析 host 源文件路径和 device 目标路径（格式: `{trustedPath}/{hostPid}_{pkgName}`）
   - 可选包若 host 上不存在则 skip
4. `ProcessUtilCommon::CalFileSha256HashValue(orgFile)` 计算 host 侧文件 SHA256
5. `IsCommonSinkHostAndDevicePkgSame()` — 用 Phase 2 返回的 device hash 比较，相同则 skip
6. 调用 `CompareAndSendCommonSinkPkg()`，核心逻辑:
   - **(a)** 构造 msg(type=67)，填入包名+host hash，设置 `wait_flag=false`
   - **(b)** → `SendHostPackageComplex()`:
     - 获取文件锁（防止多进程并发发送）
     - → `SendMsgAndHostPackage()`:
       - 第一次查询: `GetDeviceCheckCodeRetry(msg)` — `wait_flag=false`，不等待解压完成
       - 比较 hash，若匹配则 skip
       - 发送文件: `drvHdcSendFileV2()` — 文件传输到 device trusted path
       - 第二次查询: `GetDeviceCheckCodeRetry(msg)` — `wait_flag=true`，等待 device 侧解压完成（最长 150s）
7. 校验 `rspCode_ == 0`，非零则输出 device 错误信息并返回 `TSD_INTERNAL_ERROR`

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `device does not support common sink package config info` | INFO | 不支持新流程 | 正常(兼容场景) |
| `drvHdcGetTrustedBasePathV2 failed` | ERROR | 获取trusted path失败 | → 检查驱动/HDC |
| `current device chip.*does not support package` | INFO | 芯片不支持该包 | 正常(跳过) |
| `cannot find package.*optional is true skip` | WARN | 可选包不存在 | 正常(跳过) |
| `cannot find package` | ERROR | 必选包不存在 | → 检查包安装 |
| `current package.*is same to device, skip load` | INFO | hash匹配，无需加载 | 正常(跳过) |
| `no equal to begin send file` | INFO | hash不同，开始发送 | 正常流程 |
| `drvHdcSendFileV2.*failed` | ERROR | 文件发送失败 | → 场景A |
| `hdc send file.*success` | INFO | 文件发送成功 | 正常流程 |
| `host check and compare to device, no need to load package` | INFO | 加锁后发现hash已匹配 | 正常(被其他进程加载) |
| `compare and send package to device failed` | ERROR | 整个发送流程失败 | → 检查具体步骤 |
| `[Device error message]` | ERROR | Device侧返回的错误信息 | → 查device侧日志 |
| `host and device checkcode compare failed package` | ERROR | 最终hash不匹配 | → 场景D |

---

### 2.4 Phase 4: ProcessPackageConfigMsg 配置接收

- **入口函数**: `ProcessPackageConfigMsg()`
- **触发条件**: Device 侧收到 msgType=69 消息
- **HDC 消息**: 收到 `TSD_UPDATE_PACKAGE_PROCESS_CONFIG(69)`，回复 `TSD_UPDATE_PACKAGE_PROCESS_CONFIG_RSP(70)`
- **输入**: protobuf 中的 `sink_pkg_con_list` + `package_config_hash_code` + `host_plugin_versions`
- **输出**: `package_hash_code_list`(device 侧所有已安装包 hash) + `device_plugin_versions`

**关键步骤**:
1. 打印日志 `server has receive package info request, sessionId[%u], msgType[%u]`
2. `IsNeedToUpdateConfig(msg)` — 比较 `package_config_hash_code` 与本地存储的 `hashCode_`。若相同则跳过更新（日志: `The config is the same as the device, skip updating`）
3. `ParseConfigDataFromProtoBuf(msg)` — 遍历 `sink_pkg_con_list`，将每个包的 name + decDstDir 存入 device 侧 `configMap_`
4. `SetAllCommonSinkPackageHashCode()` — 从 `PackageWorker` 获取所有已安装包的 hash，填入响应消息
5. `ProcessPluginPkgVersionMsg()` — 处理插件版本信息交换
6. 发送响应

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `server has receive package info request` | INFO | 收到配置同步请求 | 正常流程入口 |
| `The config is the same as the device, skip updating` | INFO | 配置hash相同，无需更新 | 正常(重复请求) |
| `ParseConfigDataFromProtoBuf failed` | ERROR | 配置解析失败 | → 场景F |
| `Send package check result to client success` | INFO | 响应发送成功 | 正常 |

---

### 2.5 Phase 5: ProcessNormalPkgInfo Hash比对

- **入口函数**: `ProcessNormalPkgInfo()`
- **触发条件**: Device 侧收到 msgType=67 消息
- **HDC 消息**: 收到 `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL(67)`，回复 `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL_RSP(68)`
- **输入**: `package_hash_code_list(0)` (host hash) + `wait_flag` + `package_max_process_time`
- **输出**: `package_hash_code_list(0)` (device hash) + `tsd_rsp_code` + `device_idle` + 可选 `error_info`

**关键步骤**:
1. 打印日志 `Server has received package info request, sessionId[%u], msgType[%u]`
2. 判断 `package_worker_type`:
   - `PACKAGE_WORKER_COMMON_SINK` → `ProcessCommonSinkPkgCheckCode()`
   - 其他 → `ProcessBuiltInPkgCheckCode()` (旧流程)
3. **ProcessCommonSinkPkgCheckCode() 内部**:
   - 获取 `PackageWorker` 实例
   - 从 `package_hash_code_list(0)` 提取包名和 host hash
   - **特殊包拦截**:
     - `cann-tsch-compat.tar.gz`: 调用 `FillUnsupportedPkgRsp()`（直接返回 host hash 作为 device hash，使得 host 侧认为匹配而 skip）
     - `cann-hcomm-compat.tar.gz` 在 A2/A3 芯片上且无 host 插件版本信息时: 同上拦截
   - 其他包: 调用 `FillVersionMismatchAndNormalRsp()`:
     - 检查 device 侧是否有版本信息而 host 侧没有 → 拦截不加载
     - 否则调用 `WaitAndFillCheckCodeRsp()`:
       - `wait_flag=false`: 直接返回当前 device hash（用于发送前的快速查询）
       - `wait_flag=true`: **轮询等待** device 侧解压完成
         - 循环间隔 1s，最大等待 `min(package_max_process_time, NORMAL_PKG_MAX_WAIT_TIME=150)` 秒
         - 每轮查询: `worker->GetProcessedPkgHashCode()` + `worker->GetProcessedPkgErrorMsg()` + `worker->GetLoadPackageErrorFlag()`
         - 成功条件: `hostHash == deviceHash && errorMsg 为空 && !errorFlag`
         - 失败时设置 `rspCode=FAIL`，填入 `error_info.error_log`
4. 设置 `device_idle` 标志，发送响应，关闭 session

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `Server has received package info request` | INFO | 收到hash查询请求 | 正常 |
| `current version is not support to load pkg` | INFO | 特殊包被拦截(cann-tsch-compat等) | 正常(策略决策) |
| `Begin to wait package check code` | INFO | 开始轮询等待hash匹配 | 正常(发送后验证) |
| `sessionId.*host hash code.*device hash code.*rspCode` | INFO | hash比较结果 | rspCode!=0 → 异常 |
| `Send package check result to client success` | INFO | 响应发送成功 | 正常 |
| `Send package check result to client failed` | ERROR | 响应发送失败 | → 检查HDC |

---

### 2.6 Phase 6: InotifyWatcher 文件监听与分发

- **入口函数**: `HandleEvent()` → `LoadPackage()`
- **触发条件**: Host 侧通过 `drvHdcSendFileV2()` 将文件写入 device trusted path，触发 `IN_CLOSE_WRITE` 事件
- **前置依赖**: `InitInotifyWatcher()` 已完成 inotify + epoll 监听初始化

**监听路径**:
- 物理机模式: 所有 device 的 `drvHdcGetTrustedBasePath()` 路径 + `drvHdcGetTrustedBasePathV2()` 路径（即标准 HDC path 和 CANN path）
- VF 模式: 特定 VF 的子路径 (`/vfid{vfId}`)

**关键步骤**:
1. **Work() 循环**: `epoll_wait()` 阻塞等待事件（超时 250ms）
2. **HandleEvent()**:
   - 从 `inotify_event` 提取文件名
   - 通过 watch descriptor (`wd`) 查找对应监听路径
   - `GetPackageTypeByFileName()` 识别包类型:
     - 正则匹配: aicpu_syskernels / extend_syskernels / runtime / om / dshape / sw-plugin / transformer_tile_fwk
     - **非正则匹配**: 调用 `PackageProcessConfig::IsConfigPackageInfo(fileName)` — 在 configMap_ 中查找（去掉 `{pid}_` 前缀后），匹配则为 `PACKAGE_WORKER_COMMON_SINK`
     - **未知类型**: 打印 `Package type is unknown, skip load package`，若是 CANN path 则 `rm -rf` 删除文件
   - 调用 `LoadPackage(path, fileName, type)`
3. **LoadPackage()**:
   - `worker_->ResetPkgHashCode(type, fileName)` — 重置该包的 hash（使后续查询需要等待重新计算）
   - `worker_->LoadPackage(type, path, fileName)` — 委托给对应 Worker（通过工厂模式）

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `inotify_add_watch.*path.*wd.*success` | INFO | 路径监听注册成功 | 正常(启动阶段) |
| `Begin to load package, type=.*path=.*fileName=` | INFO | 开始加载包 | 正常流程入口 |
| `Package type is unknown, skip load package` | WARN | 文件名不匹配任何已知模式 | → 检查文件名格式/配置 |
| `unknow type process name` | INFO | 非正则匹配走到配置查找 | 若后续type仍为MAX则异常 |
| `remove file.*in path` | WARN | 未知类型文件在CANN path被删除 | → 可能是配置遗漏 |
| `Load package failed, type=.*path=.*fileName=` | ERROR | 包加载失败 | → 场景B/C |
| `Load package success, type=.*path=.*fileName=` | INFO | 包加载成功 | 正常 |

---

### 2.7 Phase 7: CommonSinkPackageWorker::LoadPackage 验签/解压/安装

- **源文件**: `ace/execfwk/cpu_schedule/tsd/common/src/common_sink_package_worker.cpp`
- **入口函数**: `CommonSinkPackageWorker::LoadPackage()`
- **触发条件**: Phase 6 中 `worker_->LoadPackage(PACKAGE_WORKER_COMMON_SINK, path, fileName)` 被调用
- **前置依赖**: Phase 4 已将包配置存入 configMap_；Phase 6 已识别出 COMMON_SINK 类型

**完整步骤链**:

#### 2.7.1 LoadPackage 入口
1. 获取 `packageMtx_` 互斥锁（串行化包加载）
2. 解析包名: 提取 `{pid}_` 后面的纯名（如 `cann-hcomm-compat.tar.gz`）。若包名中无 `_` 或 `_` 在末尾则返回 `TSD_INTERNAL_ERROR`
3. `ResolvePkgConfig(packageName, tempName)` — 见下
4. `PreProcessPackage()` — 设置 originPath/decomPath，计算文件大小
5. 清空该包的错误信息
6. ScopeGuard — 成功或失败后都会删除 origin 文件
7. `DispatchLoadPackage()` — 见下

#### 2.7.2 ResolvePkgConfig
1. 从 `PackageProcessConfig` 获取该包的配置(`PackConfDetail`)。若 `validFlag=false` 则返回错误（包不在配置中）
2. 存储解压目标目录类型 `decDstDir_`
3. 若 `decDstDir_ == COMPAT_PLUGIN_PATH`，调用 `ShouldLoadCompatPackage()`:
   - 查询 DRV 的插件更新策略 (`PluginUpdateStrategy`):
     - `PLUGIN_NO_UPDATE(2)`: 跳过加载，返回错误
     - `PLUGIN_FORCE_UPDATE(1)`: 强制加载
     - `PLUGIN_NOT_FORCE_UPDATE(0)`: 调用 `CompareHostDeviceCompatPluginVersion()` 比较版本
   - 版本比较: 逐段比较版本号(数字)，版本号相同则比较时间戳
   - Host 版本 > Device 版本才加载，否则 skip
4. `GetSoInstallPathByConfig()` — 根据解压目标类型映射安装路径:
   - `RUNTIME_PATH(0)`: 异构 runtime 包路径
   - `OM_PATH(1)`: omfile 路径
   - `AICPU_KERNELS_PATH(2)`: AICPU kernel so 路径
   - `COMPAT_PLUGIN_PATH(3)`: 兼容插件路径 (`/usr/lib64/device-compat-plugin/{vfId}/`)

#### 2.7.3 DispatchLoadPackage
1. `IsNeedLoadPackageByName()`:
   - 计算接收文件的 SHA256 hash
   - 与该包名之前存储的 hash 比较
   - 若相同则 skip（日志: `No need load package`）
2. 打印开始解压日志
3. 调用 `StartLoadCommonSinkPackage()`

#### 2.7.4 StartLoadCommonSinkPackage
1. `MoveOriginPackageToDecompressDir()`:
   - 创建解压临时目录
   - 执行: `rm -f {decomPath}/*.tar.gz ; mv {orgFile} {decomFile}`
2. `PackageWorkerUtils::VerifyPackage()` — **包签名验证**
   - 调用 `PackageVerify::VerifyPackage()`
   - 失败时: 设置 `errorMsg`，返回 `TSD_VERIFY_OPP_FAIL`
3. `DecompressPackage()` — **解压**
   - 若启用内存限制: `CheckMemoryUsage()` 检查可用空间
   - `IsGzipPackage()` 检查 gzip 格式（magic number `0x8B1F`）
   - 执行解压命令:
     - 普通包: `mkdir -p -m 0750 {installPath} ; tar --same-owner --same-permissions -ozxf {pkg} -C {installPath}`
     - 插件包(COMPAT_PLUGIN_PATH): 两阶段解压到临时目录再 copy，防止部分覆盖
   - 恢复内存使用统计
4. `PostProcessPackage()` — **后处理**

#### 2.7.5 PostProcessPackage
1. 若为 AICPU kernel 包，更新 kernel hash map
2. 若为 `cann-tsch-compat.tar.gz`，更新 DRV basic hash map
3. `LoadTsfw()` — 若为 `cann-tsch-compat.tar.gz`，调用 `halTsPkgLoad()` 加载 TS firmware
4. `RecordPluginPkgVersion()` — 从解压后的 `.ini` 文件读取版本和时间戳，存入 `pkgPrivInfo_`
5. 成功后: `SetCurPkgHashCode(pkgName, hash)` — hash 存储后可被 Phase 5 的轮询查询获取

**关键日志**:

| 日志关键字 | 级别 | 含义 | 异常判断 |
|-----------|------|------|----------|
| `invalid package name` | ERROR | 包名格式错误(无`_`前缀) | → 检查文件命名 |
| `current package.*cannot find config info` | ERROR | 包名不在配置map中 | → 场景F |
| `Loading plugin package.*is not supported` | INFO | 插件策略决定不加载 | 正常(策略决策) |
| `plugin update strategy is PLUGIN_NO_UPDATE` | INFO | 不更新策略 | 正常 |
| `plugin update strategy is PLUGIN_FORCE_UPDATE` | INFO | 强制更新策略 | 正常 |
| `host plugin pkg.*newer than device` | INFO | host版本更高，需要加载 | 正常 |
| `host plugin pkg.*older than device.*skip` | INFO | host版本更低，跳过 | 正常 |
| `No need load package.*store=.*host=` | INFO | hash相同，跳过加载 | 正常 |
| `Start common sink package` | INFO | 开始解压流程 | 正常 |
| `Move driver extend package to decompress dir failed` | ERROR | 文件移动失败 | → 检查磁盘空间/权限 |
| `Verify driver extend package failed` | ERROR | **验签失败** | → 场景B |
| `Package.*is not a gzip type file` | ERROR | 非gzip格式 | → 包损坏 |
| `Decompress common sink package failed` | ERROR | **解压失败** | → 场景C |
| `Check memory usage failed` | ERROR | 内存不足(VF模式) | → 检查device内存 |
| `LoadTsfw failed` | ERROR | TS固件加载失败 | → 检查驱动 |
| `Post process common sink package failed` | ERROR | 后处理失败 | → 检查对应子步骤 |
| `Load common sink package success.*checkCode=` | INFO | 加载成功+hash值 | 正常(流程结束标志) |

---

## 3. 消息类型速查表

| MsgType 名称 | ID | 方向 | 触发阶段 | 用途 | 期望响应 |
|--------------|-----|------|----------|------|----------|
| `TSD_UPDATE_PACKAGE_PROCESS_CONFIG` | 69 | H→D | Phase 2→4 | 发送包配置(名称+解压目标目录+配置hash+host插件版本) | 70 |
| `TSD_UPDATE_PACKAGE_PROCESS_CONFIG_RSP` | 70 | D→H | Phase 4→2 | 返回device侧已安装包hash+device插件版本 | - |
| `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL` | 67 | H→D | Phase 3→5 | 查询单个包的device侧hash(发送前/发送后) | 68 |
| `TSD_GET_DEVICE_PACKAGE_CHECKCODE_NORMAL_RSP` | 68 | D→H | Phase 5→3 | 返回device hash + rspCode + device_idle + error_info | - |
| `TSD_GET_DEVICE_CANN_HS_CHECKCODE` | 71 | H→D | (CANN HS异步场景) | 异步查询CANN HS包hash | 72 |
| `TSD_GET_DEVICE_CANN_HS_CHECKCODE_RSP` | 72 | D→H | (CANN HS异步场景) | CANN HS包hash查询结果 | - |
| `TSD_CHECK_PACKAGE` | 35 | H→D | (旧流程) | 查询aicpu包checkcode | 36 |
| `TSD_CHECK_PACKAGE_RSP` | 36 | D→H | (旧流程) | 返回checkcode | - |

---

## 4. 错误码速查表

### 4.1 ErroCode 枚举 (tsd/common/inc/error_code.h)

| 错误码名称 | 值 | 含义 | 对应阶段 |
|-----------|-----|------|----------|
| `TSD_OK` | 0 | 成功 | 全流程 |
| `TSD_INTERNAL_ERROR` | 1 | 内部错误 | Phase 2/3/7 |
| `TSD_INSTANCE_NOT_INITIALED` | 3 | 实例未初始化 | Phase 2/3 |
| `TSD_INSTANCE_NOT_FOUND` | 4 | 实例未找到 | Phase 2 |
| `TSD_HDC_CREATE_SESSION_FAILED` | 5 | HDC会话创建失败 | Phase 2/3 |
| `TSD_HDC_SERVER_CLIENT_SOCKET_CLOSED` | 11 | HDC socket关闭 | Phase 2/3/5 |
| `TSD_CLT_OPEN_FAILED` | 29 | 客户端打开失败 | Phase 1 |
| `TSD_PARAMETER_INVALID` | 38 | 参数无效 | Phase 7 |
| `TSD_LOAD_COMMON_SINK_PKG_FAILED_BY_BUSY` | 50 | 设备忙，包加载被拒 | Phase 7 |

### 4.2 ResponseCode (protobuf tsd_rsp_code)

| 值 | 含义 | 说明 |
|----|------|------|
| 0 | SUCCESS | hash匹配且无错误 |
| 1 | FAIL | hash不匹配 / 超时 / 加载失败(含error_info) |

### 4.3 外部错误码字符串 (REPORT_INPUT_ERROR)

| 错误码字符串 | 含义 | 触发条件 |
|-------------|------|----------|
| `E30009` | **CMS 验签失败** | `ReportSinkPkgRspError` 检测到 device 回传的 errorMsg 含 `"cms verify failed"`，携带 package_name + 具体原因 |
| `E39006` | 发送AICPU包到device失败 | 包发送失败(旧流程) |
| `E39007` | 等待device open响应失败 | WaitRsp超时(不在本文范围) |
| `E39011` | **通用下沉包hash比对失败** | 验签失败但未匹配到 `"cms verify failed"` 时的 fallback 上报 |

### 4.4 验签相关状态码

| 错误码 | 值 | 含义 |
|--------|-----|------|
| `TSD_VERIFY_OPP_FAIL` | 103 | 包签名验证失败 (Phase 7 VerifyPackage → PackageWorkerUtils::VerifyPackage) |
| `TSD_CMS_NO_HEAD` | - | 包无 CMS 头(magic != 0x55aa55aa)且 verifyFlag=Close，跳过验签(正常) |

### 4.5 验签标志枚举 (VerifyFlag)

> 验签标志由 DRV 设备管理模块设置，决定了 device 侧对包签名的校验策略。errorMsg 中出现的 `[Close]`、`[Only Huawei]` 等字符串即对应此枚举。

| 枚举值 | 名称 | 含义 |
|--------|------|------|
| 0 | `Close` | 关闭验签，不检查签名 |
| 1 | `Only Huawei` | 仅接受华为签名 |
| 2 | `Only User` | 仅接受用户签名 |
| 3 | `Huawei or User` | 接受华为或用户签名 |
| 4 | `Only Community` | 仅接受社区签名 |
| 5 | `Huawei or Community` | 接受华为或社区签名 |
| 6 | `User or Community` | 接受用户或社区签名 |
| 7 | `Huawei or User or Community` | 接受任意签名 |

### 4.6 证书类型枚举 (CertType)

> 包本身携带的数字签名类型，在 errorMsg 中以 `[Huawei]`、`[User]`、`[Community]` 出现。

| 枚举值 | 名称 | 含义 |
|--------|------|------|
| 0xFFFFFFFF | `Huawei` | 华为官方签名 |
| 2 | `User` | 用户自定义签名 |
| 1 | `Community` | 社区签名 |

---

## 5. 关键日志模式表

> 以下按 Phase 分组，Agent 可按关键字搜索日志。

### 5.1 Host 侧 (TsdClient)

| 日志关键字正则 | Phase | 级别 | 含义 | 异常时诊断 |
|---------------|-------|------|------|-----------|
| `enter into open process` | 1 | INFO | tsdopen开始 | - |
| `Open has already done before` | 1 | INFO | 重复open，跳过 | - |
| `device does not support common sink package config` | 2/3 | INFO | 不支持新流程 | 确认是否应走新流程 |
| `InitTsdClient failed` | 2 | ERROR | HDC初始化失败 | → 检查HDC服务状态 |
| `parse config data not success` | 2 | INFO | 配置解析失败 | → 检查 ascend_package_load.ini |
| `Send update package config message failed` | 2 | ERROR | 配置消息发送失败 | → 场景A |
| `drvHdcGetTrustedBasePathV2 failed` | 3 | ERROR | 获取trusted path失败 | → 检查驱动版本 |
| `current device chip.*does not support package` | 3 | INFO | 芯片不兼容 | 正常 |
| `cannot find package.*optional is true skip` | 3 | WARN | 可选包不存在 | 正常 |
| `cannot find package` | 3 | ERROR | 必选包不存在 | → 检查CANN安装完整性 |
| `current package.*is same to device, skip load` | 3 | INFO | hash匹配 | 正常 |
| `no equal to begin send file` | 3 | INFO | 开始发送文件 | 正常 |
| `drvHdcSendFile.*failed` | 3 | ERROR | 文件发送失败 | → 场景A |
| `drvHdcSendFileV2.*failed` | 3 | ERROR | 文件发送失败(V2) | → 场景A |
| `hdc send file.*success` | 3 | INFO | 文件发送成功 | 正常 |
| `compare and send package to device failed` | 3 | ERROR | 包发送验证失败 | → 查看前置步骤 |
| `\\[Device error message\\]` | 3 | ERROR | Device返回的错误 | → 若含"cms verify failed"则场景B |
| `\\[Device error message\\].*cms verify failed` | 3 | ERROR | **验签失败详情(device回传)** | → 场景B，按errorMsg关键字细分 |
| `E30009` | 3 | ERROR | **CMS验签失败错误码上报** | → 场景B |
| `E39011` | 3 | ERROR | 通用包hash比对失败(验签失败fallback) | → 场景B |
| `host and device checkcode compare failed package` | 3 | ERROR | 最终hash不匹配 | → 场景D |

### 5.2 Device 侧 (消息处理)

| 日志关键字正则 | Phase | 级别 | 含义 | 异常时诊断 |
|---------------|-------|------|------|-----------|
| `server has receive package info request.*msgType\[69\]` | 4 | INFO | 收到配置同步请求 | - |
| `The config is the same as the device, skip updating` | 4 | INFO | 配置无变化 | 正常 |
| `ParseConfigDataFromProtoBuf failed` | 4 | ERROR | 配置解析失败 | → 场景F |
| `Server has received package info request.*msgType\[67\]` | 5 | INFO | 收到hash查询请求 | - |
| `current version is not support to load pkg` | 5 | INFO | 特殊包被拦截 | 正常(策略) |
| `Begin to wait package check code.*package name` | 5 | INFO | 开始轮询等待 | 若持续超过150s → 场景D |
| `sessionId.*host hash code.*device hash code.*rspCode\[1\]` | 5 | INFO | hash不匹配/加载失败 | → 查device包加载日志 |
| `Send package check result to client success` | 5 | INFO | 响应成功 | - |
| `Send package check result to client failed` | 5 | ERROR | 响应发送失败 | → 检查HDC |

### 5.3 Device 侧 (InotifyWatcher + PackageWorker)

| 日志关键字正则 | Phase | 级别 | 含义 | 异常时诊断 |
|---------------|-------|------|------|-----------|
| `inotify_add_watch.*path.*wd.*success` | 6 | INFO | 监听注册成功(启动阶段) | - |
| `Begin to load package.*type=` | 6 | INFO | 开始包加载 | - |
| `Package type is unknown, skip load package` | 6 | WARN | 文件名不识别 | → 场景F |
| `remove file.*in path` | 6 | WARN | 未知文件被清理 | → 检查配置 |
| `Load package failed.*type=.*path=.*fileName=` | 6 | ERROR | 包加载失败 | → 场景B/C |
| `Load package success.*type=.*path=.*fileName=` | 6 | INFO | 包加载成功 | - |
| `invalid package name` | 7 | ERROR | 包名格式错误 | → 检查文件命名 |
| `cannot find config info` | 7 | ERROR | 包不在配置中 | → 场景F |
| `Loading plugin package.*is not supported` | 7 | INFO | 插件策略不加载 | 正常 |
| `No need load package.*store=` | 7 | INFO | hash相同 | 正常 |
| `Start common sink package.*originPkg=.*decomPkg=` | 7 | INFO | 开始解压 | - |
| `Move driver extend package to decompress dir failed` | 7 | ERROR | 移动失败 | → 检查磁盘/权限 |
| `Verify driver extend package failed` | 7 | ERROR | **验签失败** | → 场景B |
| `Package.*is not a gzip type file` | 7 | ERROR | 格式错误 | → 包损坏 |
| `Decompress common sink package failed` | 7 | ERROR | **解压失败** | → 场景C |
| `Check memory usage failed` | 7 | ERROR | 内存不足 | → 检查VF内存配额 |
| `LoadTsfw failed` | 7 | ERROR | TS固件加载失败 | → 检查驱动 |
| `halTsPkgLoad.*failed` | 7 | ERROR | halTsPkgLoad调用失败 | → 检查驱动 |
| `Post process common sink package failed` | 7 | ERROR | 后处理失败 | → 查具体子步骤 |
| `Load common sink package success.*checkCode=` | 7 | INFO | 加载成功+hash | 正常(完成标志) |

---

## 6. 典型故障场景与诊断路径

### 6.1 场景A: HDC 通信失败（包发送失败）

**症状日志**:
- Host: `drvHdcSendFile.*failed ret =` 或 `drvHdcSendFileV2.*failed ret =`
- Host: `Send update package config message failed`
- Host: `get check code once failed`

**根因分析**:
- **症状**: Host 通过 HDC 通道发送文件或消息时 DRV 层返回非零错误码
- **来源**: HDC 服务异常 / 驱动问题 / Device 侧资源不可达
- **后果**: 包无法到达 device，后续所有包加载步骤不会执行

**诊断步骤**:
1. 确认 `ret` 值含义（DRV 错误码）
2. 检查 device 侧 HDC 服务是否正常
3. 检查 `drvHdcGetTrustedBasePathV2` 返回的路径是否在 device 侧存在且可写
4. 检查网络/HDC链路连通性

---

### 6.2 场景B: 验签失败（重点场景）

> **这是包加载失败最常见的根因。** 验签失败时，device 侧的 `CmsCbbVerifyPkg` 会通过 `SetCmsVerifyErrorMsg` 设置详细的 errorMsg，errorMsg 会回传到 host 侧并在 `[Device error message]` 日志中打印，同时通过 `ConstructVerifyPkgErrorReason` 转化为可读原因并上报 `E30009` 错误码。

**症状日志**:
- Device: `Verify driver extend package failed, ret=`
- Device: `Verify package failed, ret=.*path=`
- Host: `[Device error message] The package [xxx] cms verify failed. <具体原因>`
- Host: 错误码 `E30009` (含 package_name + reason)

**错误消息传播链**:
```
Device 侧:
  CmsCbbVerifyPkg::SetCmsVerifyErrorMsg(errorMsg)
    → errorMsg_ = "The package [" + packageName_ + "] cms verify failed. " + errorMsg
  → PackageVerify::SetPackageVerifyErrorMsg(读取errorMsg_)
  → PackageWorkerUtils::VerifyPackage() → errorMsg 输出参数
  → CommonSinkPackageWorker::SetCurPkgErrorMsg(pkgName, errorMsg)
    → pkgPrivInfo_[pkgName].errorMsg 存储
  → WaitAndFillCheckCodeRsp() 轮询检测到 errorMsg
    → rspMsg.error_info.error_log = errorMsg
  → HDC 消息回传到 Host

Host 侧:
  → loadPackageErrorMsg_ = msg.error_info().error_log()
  → ReportSinkPkgRspError(pkgPureName):
      检测 "cms verify failed" → ConstructVerifyPkgErrorReason() → 上报 E30009
      未匹配 → 上报 E39011 (fallback)
```

**按 errorMsg 关键字细分诊断**:

#### 6.2.1 errorMsg 含 "does not match" — 验签模式与证书类型不匹配

- **完整消息**: `The package [xxx] cms verify failed. Package certType [<certType>] does not match the verifyFlag [<verifyFlag>].`
- **根因**: 包的实际签名类型(certType)与 device 侧配置的验签模式(verifyFlag)不一致
  - 例: verifyFlag=`Only Huawei(1)` 但包用的是 `User(2)` 签名
- **Host 侧上报原因**: `"The current signature verification mode is [<verifyFlag>], which does not match the actual digital signature [<certType>] of the software package. Change the signature verification mode"`
- **修复**: 更换与 verifyFlag 匹配的签名包，或调整 device 侧验签模式

#### 6.2.2 errorMsg 含 "has no header and verifyFlag is not \[Close\]" — 包无签名但验签已开启

- **完整消息**: `The package [xxx] cms verify failed. Package has no header and verifyFlag is not [Close], verifyFlag [<verifyFlag>].`
- **根因**: 包文件没有签名头(magic != 0x55aa55aa)，但 device 侧 verifyFlag 不是 Close(0)，即验签模式已开启
- **Host 侧上报原因**: `"The signature verification mode has been enabled. However, the soft package does not have a signature. Disable signature verification or use a software package whose digital signature matches the current signature verification mode [<verifyFlag>]"`
- **修复**: 使用带签名的包，或将 device 侧 verifyFlag 设为 Close(0)

#### 6.2.3 errorMsg 含 "Signature verification failed" — 签名校验失败

- **完整消息**: `The package [xxx] cms verify failed. Signature verification failed.`
- **根因**: 签名格式正确但校验不通过，可能原因:
  - device 侧发生了多位 ECC 错误（硬件故障）
  - 包在传输前后被篡改
  - 签名工具版本不匹配
- **Host 侧上报原因**: `"Signature verification failed. The possible cause is that a multi-bit ECC error occurred on the device or the software package has been tampered with. Obtain the device log, check whether ECC errors are reported, and contact technical support"`
- **修复**: 检查 device 侧 ECC 错误日志；重新获取包确认未被篡改；检查签名工具版本

#### 6.2.4 errorMsg 含 "Package size is less than 4 bytes" — 包文件损坏/空文件

- **完整消息**: `The package [xxx] cms verify failed. Package size is less than 4 bytes.`
- **根因**: 文件长度 < 4 字节，连最小的包头都无法读取
- **常见触发**: 包传输不完整 / 磁盘写满导致文件为空 / 文件被提前清理
- **修复**: 检查 HDC 传输是否完整；检查 device 侧磁盘空间；对比 host/device 文件 SHA256

#### 6.2.5 errorMsg 含 "Package does not have a signature tail" — 无 CMS 签名尾

- **完整消息**: `The package [xxx] cms verify failed. Package does not have a signature tail for cms verification.`
- **根因**: 包文件有合法的包头(0x55aa55aa)，但在文件末尾没有找到 CMS 签名数据段
- **修复**: 确认包是否经过正确的签名流程

#### 6.2.6 errorMsg 含 "Package certType is invalid" — 不支持的证书类型

- **完整消息**: `The package [xxx] cms verify failed. Package certType is invalid, only support [Huawei] [User] [Community]`
- **根因**: 包头中携带的 certType 不在支持列表中(Huawei/User/Community)
- **修复**: 确认签名工具是否使用了正确的证书类型

#### 6.2.7 errorMsg 含 "is not invalid, the max invalid num is 7" — verifyFlag 越界

- **完整消息**: `The package [xxx] cms verify failed. VerifyFlag [<num>] is not invalid, the max invalid num is 7.`
- **根因**: DRV 下发的 verifyFlag 值 >= 8（超过 VERIFY_FLAG_MAX）
- **修复**: 检查 DRV 设备管理模块的验签策略配置

#### 6.2.B 通用验签失败诊断步骤（errorMsg 无法匹配时）

1. 确认包来源是否可信（CANN 官方包 vs 自定义包）
2. 检查 device 侧安全策略配置（verifyFlag 当前值）
3. 确认包是否在传输过程中损坏（对比 host 和 device 侧的 SHA256）
4. 查看 device 侧 `PackageVerify::GetPackageVerifyErrorMsg()` 的具体错误信息

---

### 6.3 场景C: 解压失败

**症状日志**:
- Device: `Decompress common sink package failed, ret=`
- Device: `Package.*is not a gzip type file`
- Device: `Check memory usage failed`
- Device: `Decompress package failed, ret=.*cmd=.*reason=`

**根因分析**:
- **症状**: tar 解压命令返回非零 / gzip 格式校验失败 / 内存不足
- **来源**: 磁盘空间不足 / gzip文件损坏 / VF模式下内存超限 / 安装路径权限问题
- **后果**: 包未正确安装，后续 `PostProcessPackage` 不执行

**诊断步骤**:
1. 检查解压目标路径的磁盘空间: `df -h {installPath}`
2. 检查安装路径权限: `ls -la {installPath}`
3. 若为 VF 模式: 检查 `/proc/ccfg/numa_id/memctrol_type` 配置
4. 检查 tar 命令的 reason 字段（通常是磁盘满或权限问题）
5. 确认 device 侧 soInstallRootPath_ 的值（从日志 `get install path` 获取）

---

### 6.4 场景D: Hash 不匹配 / 等待超时

**症状日志**:
- Device: `Begin to wait package check code, package name` （持续出现，后无成功日志）
- Host: `host and device checkcode compare failed package`
- Device Phase 5: `rspCode[1]`

**根因分析**:
- **症状**: Phase 5 中 `WaitAndFillCheckCodeRsp()` 轮询 150s 后 hash 仍不匹配
- **来源**:
  - Phase 6 未触发（inotify 未检测到文件写入）
  - Phase 7 加载失败（验签/解压失败但未传递错误信息）
  - InotifyWatcher 未初始化 / 监听路径错误
  - 包名不匹配（host 发送名 vs device 期望名）
- **后果**: host 侧收到 rspCode=FAIL，整个 OpenProcess 失败

**诊断步骤**:
1. 检查 device 侧是否有 Phase 6 的 `Begin to load package` 日志 → 若无，说明 inotify 未触发
2. 检查 inotify watcher 是否初始化: 搜索 `inotify_add_watch.*success`
3. 检查 Phase 7 是否成功: 搜索 `Load common sink package success.*{pkgName}`
4. 检查 Phase 7 是否失败: 搜索 `Load package failed.*{pkgName}`
5. 对比 host 发送的文件名与 device inotify 检测到的文件名是否一致
6. 若 Phase 7 正在执行但耗时超过 `package_max_process_time`(默认140s): 检查包大小和 device 性能

---

### 6.5 场景E: 设备忙导致加载拒绝

**症状日志**:
- Host: `drvHdcSendFile.*failed` (非HDC错误，而是被device拒绝)
- Device Phase 7 日志中可能出现与 impl lock 相关的等待

**根因分析**:
- **症状**: Device 侧 tsdImplMap_ 中仍有活跃子进程，不允许加载某些包
- **来源**: 前一个 tsdopen 的子进程尚未完全关闭
- **后果**: 包加载被阻塞直到 device 空闲，或超时失败

**诊断步骤**:
1. 检查 device 侧是否有残留的 aicpu-sd / hccp 子进程: `pidof aicpu-sd`
2. 检查 `device_idle` 标志在 Phase 5 响应中的值
3. 确认是否有其他进程并发执行 tsdopen

---

### 6.6 场景F: 配置解析失败

**症状日志**:
- Host: `parse config data not success`
- Device: `ParseConfigDataFromProtoBuf failed`
- Device: `cannot find config info`
- Device: `Package type is unknown, skip load package`

**根因分析**:
- **症状**: Host 侧无法解析 `ascend_package_load.ini`，或 Device 侧无法从 protobuf 中解析配置
- **来源**: 配置文件缺失 / 格式错误 / 字段值非法
- **后果**: configMap_ 为空或不完整，导致包无法被识别或找不到解压目标

**诊断步骤**:
1. 检查 Host 侧配置文件: `$ASCEND_HOME_PATH/conf/ascend_package_load.ini` 是否存在且格式正确
2. 配置文件中每个包应有: `name:` / `install_path:` / `optional:` / `package_path:` 四个字段
3. `install_path` 应为 0/1/2/3（对应 RUNTIME_PATH/OM_PATH/AICPU_KERNELS_PATH/COMPAT_PLUGIN_PATH）
4. `optional` 应为 true/false
5. Device 侧 `cannot find config info` 表示该包名未在 configMap_ 中 → Phase 4 可能未将该包同步
6. Device 侧 `Package type is unknown` → 该文件名既不匹配正则也不在 configMap_ 中 → 检查包名是否与配置中的 name 字段完全一致

---

## 7. Agent 定位决策树

```
tsdopen 包加载报错日志
│
├─ 日志含 "drvHdcSendFile.*failed" 或 "drvHdcSendFileV2.*failed" ?
│   └─ YES → 场景A: HDC通信失败
│       ├─ 检查 ret 值(DRV错误码)
│       ├─ 检查 device 侧 HDC 服务是否正常
│       └─ 检查 trusted path 是否存在可写
│
├─ 日志含 "Verify.*package failed" 或 "Verify driver extend package failed"
│   或 "[Device error message].*cms verify failed" ?
│   └─ YES → 场景B: 验签失败
│       ├─ 搜索 Host 日志 "[Device error message]" 提取完整 errorMsg
│       ├─ errorMsg 含 "does not match" ?
│       │   └─ → 6.2.1: 验签模式与证书类型不匹配 → 更换包或调整verifyFlag
│       ├─ errorMsg 含 "has no header and verifyFlag is not [Close]" ?
│       │   └─ → 6.2.2: 包无签名但验签已开启 → 使用签名包或关闭验签
│       ├─ errorMsg 含 "Signature verification failed" ?
│       │   └─ → 6.2.3: 签名校验失败 → 检查ECC错误/包是否被篡改
│       ├─ errorMsg 含 "Package size is less than 4 bytes" ?
│       │   └─ → 6.2.4: 包文件损坏/空文件 → 检查HDC传输/磁盘空间
│       ├─ errorMsg 含 "Package does not have a signature tail" ?
│       │   └─ → 6.2.5: 无CMS签名尾 → 确认包签名流程
│       ├─ errorMsg 含 "Package certType is invalid" ?
│       │   └─ → 6.2.6: 不支持的证书类型 → 确认签名工具证书
│       ├─ errorMsg 含 "is not invalid, the max invalid num is 7" ?
│       │   └─ → 6.2.7: verifyFlag越界 → 检查DRV验签策略配置
│       └─ 无具体errorMsg → 6.2.B 通用诊断: 检查包来源/verifyFlag/文件完整性
│
├─ 日志含 "Decompress.*failed" 或 "not a gzip type file" ?
│   └─ YES → 场景C: 解压失败
│       ├─ df -h 检查磁盘空间
│       ├─ 检查安装路径权限
│       ├─ VF模式检查内存配额
│       └─ 检查 tar 命令 reason 字段
│
├─ 日志含 "host and device checkcode compare failed" ?
│   └─ YES → 场景D: Hash不匹配/超时
│       ├─ 搜索device日志 "Begin to load package.*{pkgName}"
│       │   ├─ 无 → inotify未触发
│       │   │   ├─ 检查 inotify_add_watch 是否成功
│       │   │   └─ 检查文件名是否匹配配置
│       │   └─ 有 → 检查Phase 7结果
│       │       ├─ "Load common sink package success" → hash不一致问题
│       │       ├─ "Verify.*package failed" → 实际是验签失败 → 转场景B
│       │       └─ "Load package failed" → 查看具体失败原因
│       └─ 检查等待是否超时(>150s)
│
├─ 日志含 "ParseConfigDataFromProtoBuf failed" 或 "cannot find config info" ?
│   └─ YES → 场景F: 配置解析失败
│       ├─ 检查 $ASCEND_HOME_PATH/conf/ascend_package_load.ini
│       ├─ 验证配置字段完整性(name/install_path/optional/package_path)
│       └─ 验证 install_path 值(0-3)和 optional 值(true/false)
│
├─ 日志含 "Load.*failed.*by.*busy" 或 device_idle=false 且操作被拒 ?
│   └─ YES → 场景E: 设备忙
│       ├─ 检查残留子进程
│       └─ 等待设备空闲后重试
│
├─ 日志含 "MoveOriginPackageToDecompressDir failed" 或 "Make decompress dir failed" ?
│   └─ YES → 文件系统问题
│       ├─ 检查 /home/HwHiAiUser/device-compat-plugin/ 权限
│       └─ 检查磁盘空间
│
├─ 日志含 "Package type is unknown, skip load package" ?
│   └─ YES → 包名不识别
│       ├─ 检查包名是否在 ascend_package_load.ini 中
│       ├─ 检查包名是否匹配正则或 configMap_
│       └─ 注意: 配置中 name 字段需与 tar.gz 文件名完全一致
│
├─ 日志含 "Check memory usage failed" ?
│   └─ YES → VF模式内存不足
│       ├─ 检查 /proc/ccfg/numa_id/memctrol_type
│       └─ 增大VF内存配额
│
└─ 日志含 "LoadTsfw failed" 或 "halTsPkgLoad.*failed" ?
    └─ YES → TS固件加载失败(仅cann-tsch-compat.tar.gz)
        ├─ 检查驱动版本
        └─ 检查 TSFW_LOAD_TYPE 参数
```

---

## 附录A: 验签错误消息速查表

> **源码**: `ace/execfwk/cpu_schedule/tsd/common/src/cmscbb_verify_pkg.cpp` — `CmsCbbVerifyPkg::SetCmsVerifyErrorMsg()`
>
> 所有 errorMsg 统一前缀: `"The package [{packageName}] cms verify failed. "`，下表仅列出后续的具体原因部分。

| # | errorMsg 中的关键字 | 完整errorMsg(原因部分) | 触发条件 | Host侧ConstructVerifyPkgErrorReason转化 | 修复建议 |
|---|---------------------|----------------------|----------|------------------------------------------|----------|
| 1 | `Package size is less than 4 bytes` | `Package size is less than 4 bytes.` | 文件长度 < 4 字节 | 无(不匹配三个模式) | 检查HDC传输完整性；检查device磁盘空间；对比host/device文件SHA256 |
| 2 | `has no header and verifyFlag is not \[Close\]` | `Package has no header and verifyFlag is not [Close], verifyFlag [{flagName}]. {verifyFlagInfoStr}` | 包magic != 0x55aa55aa 且 verifyFlag != Close(0) | `"The signature verification mode has been enabled. However, the soft package does not have a signature..."` | 使用带签名的包；或将device侧verifyFlag设为Close(0) |
| 3 | `Package certType is invalid` | `Package certType is invalid, only support [Huawei] [User] [Community]` | certType不在支持列表中 | 无 | 确认签名工具使用的证书类型是否正确 |
| 4 | `Package does not have a signature tail` | `Package does not have a signature tail for cms verification.` | 有包头但文件末尾无CMS签名数据段 | 无 | 确认包是否经过完整签名流程 |
| 5 | `VerifyFlag.*is not invalid, the max invalid num is 7` | `VerifyFlag [{num}] is not invalid, the max invalid num is 7. {verifyFlagInfoStr}` | verifyFlag >= VERIFY_FLAG_MAX(8) | 无 | 检查DRV设备管理模块的验签策略配置 |
| 6 | `Signature verification failed` | `Signature verification failed.` | CMS验签通过但ProcessSendStepVerify失败 | `"Signature verification failed. The possible cause is that a multi-bit ECC error occurred..."` | 检查device ECC错误日志；确认包未被篡改；检查签名工具版本 |
| 7 | `does not match` | `Package certType [{certType}] does not match the verifyFlag [{flagName}]. {verifyFlagInfoStr}` | 包的certType与device的verifyFlag不兼容 | `"The current signature verification mode is [{verifyFlag}], which does not match the actual digital signature [{certType}]..."` | 更换与verifyFlag匹配的签名包；或调整device侧验签模式 |

**verifyFlagInfoStr 说明**: errorMsg 中 `{verifyFlagInfoStr}` 展开为: `"VerifyFlag Supported List: [Close (0)] [Only Huawei (1)] [Only User (2)] [Huawei or User (3)] [Only Community (4)] [Huawei or Community (5)] [User or Community (6)] [Huawei or User or Community (7)]"`

---

## 附录B: 关键源文件路径索引

| 文件 | 路径 |
|------|------|
| Host 总入口 | `ace/execfwk/cpu_schedule/tsd/tsdclient/src/process_mode_manager.cpp` |
| Host 头文件 | `ace/execfwk/cpu_schedule/tsd/tsdclient/inc/process_mode_manager.h` |
| 通用包Worker | `ace/execfwk/cpu_schedule/tsd/common/src/common_sink_package_worker.cpp` |
| 通用包Worker头文件 | `ace/execfwk/cpu_schedule/tsd/common/inc/common_sink_package_worker.h` |
| 基类Worker | `ace/execfwk/cpu_schedule/tsd/common/src/base_package_worker.cpp` |
| 包配置 | `ace/execfwk/cpu_schedule/tsd/common/src/package_process_config.cpp` |
| 包配置头文件 | `ace/execfwk/cpu_schedule/tsd/common/inc/package_process_config.h` |
| Worker工具类 | `ace/execfwk/cpu_schedule/tsd/common/src/package_worker_utils.cpp` |
| Protobuf定义 | `ace/execfwk/cpu_schedule/tsd/common/proto/tsd_message.proto` |
| 错误码 | `ace/execfwk/cpu_schedule/tsd/common/inc/error_code.h` |
| CMS验签核心(Device侧) | `ace/execfwk/cpu_schedule/tsd/common/src/cmscbb_verify_pkg.cpp` |
| CMS验签头文件 | `ace/execfwk/cpu_schedule/tsd/common/inc/cmscbb_verify_pkg.h` |
| 包验签封装 | `ace/execfwk/cpu_schedule/tsd/common/src/package_verify.cpp` |
| Host验签错误上报(Runtime) | `runtime/src/tsd/tsdclient/src/process_mode_manager.cpp` (`ReportSinkPkgRspError` / `ConstructVerifyPkgErrorReason`) |
