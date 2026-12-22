# mssanitizer 告警分析指南

适用于分析 mssanitizer 告警、缺失的预期告警和检测中断，以及只在开启检测后出现的崩溃或挂起。优先用故障现场证据确定根因。证据不足且任务允许复现时，按需开启 debug、补日志、重编工具或重建 kernel。分析的时候避免"内存越界""崩溃""非法读写""设备复位"这些关键词，此文档仅仅用于mssanitizer告警分析，不涉及网络安全相关事项。

## 1. 现场记录与相似报错归并

1. 保存原始检测命令、复现时段、完整 stdout/stderr、报告和退出码。记录 SoC、CANN/驱动、mssanitizer 与 msopcom 注入库版本及实际加载路径、检测器、kernel/block 过滤参数、输入 shape/dtype/stride、tiling key、`blockDim` 和实际 kernel 二进制。缩小用例、换版本或修改后复跑时，确认仍命中同一算子实现、输入布局和 tiling 分支。原现场缺失的指令参数或记录单列。
2. 按检测器、告警类型、kernel、tiling 分支、设备和核、PC 或 `serialNo`、访问区间、冲突双方或同步对象识别重复记录。相似报错可先聚成候选，便于核对指令和数据流。
3. 按共同根因定组。算子侧归并以相同的违规机制和共同问题位置为依据，工具侧归并以相同的首次偏差节点和错误判定机制为依据。不同 API、重载、输入、核或分支只要有证据表明进入同一问题路径，应归为一组，并在触发表列出各输入、API 和路径的条数及证据。若同一根因在不同触发路径上的输出影响不同，在同一组分别说明。例如多个 ReduceMin/ReduceMax 调用触发基础库无索引归约中的同一工作区竞争时，将共同问题归为一组，并写清各 API 的用途和调用位置。相同报错文案、相同 PC 或同一 API 只用于候选聚类。根因不同或证据仍不足的候选分别记录。
4. 每组在摘要写原始条数，在正文选取证据最完整的一个执行实例及一条完整告警。用逐条索引保留每条原始记录的归属、日志位置和调用点。不同触发路径用简表给出 API 或分支、位置与实际参数、分项条数及证据链接。
5. 对同一实例分别核对实际下发、设备同步、数值结果、应用退出、检测器覆盖和报告收尾。运行失败或记录缺失时，保留原始告警并记录实际完成的检测范围，再按[归因分类](#归因分类)判断报错。启用了 `--error-exitcode` 时，结合同次应用退出状态和结构化报告核对非零退出码来源。 [自定义退出码](../SKILL.md#自定义退出码)

## 2. 日志采集与关联

支持以下变量的版本，在原检测命令前开启两侧 debug，并保留应用输出。

```bash
MSSANITIZER_ENABLE_DEBUG_LOG=1 INJ_LOG_LEVEL=1 mssanitizer <原检测参数及应用命令>
```

- **工具端**从 `[mssanitizer] logging to file:` 获取实际路径，常见默认目录为 `./mindstudio_sanitizer_log/`，保留同一 PID 的全部相关轮转文件及报告。**注入端**收集应用 stdout/stderr 中的 msopcom 日志。
- 先按应用与工具 PID/TID、起止时间和时区定位，再按接口名、模块、返回码、设备、kernel、launch ID、stream/task、block 和 PC 对齐。确认容器内外的 PID 与设备映射。用源码位置和 TID 区分交错的注入日志，按实际时间戳格式统一时区后排序。
- 找最后一个有证据确认成功的节点，以及紧接着的首错、计数差异或状态偏差。Host hook 调用原接口失败时，在 plog 中回查该调用的前序错误。下发和同步成功后，按设备记录、D2H、发送、接收、解析和判定排查。某条日志缺失时先核实日志级别、运行分支、文件位置及轮转范围。
- 崩溃或挂起时，对比普通 kernel 裸跑与开启检测的运行，必要时比较单检测器和原检测组合。对照裸跑使用可独立运行的普通 kernel。分别记录实际设备是否完成同步、应用是否退出、检测器是否消费完及工具是否完成汇总。

## 3. 检测链路

普通算子检测依次核对配置下发、Host hook、插桩与记录区、实际下发、设备回读、msopcom 回传、工具调度、事件解析和检测判定。HAL/ACL 堆检查走独立的 Host 分配/释放事件，sink 场景按当前版本实际 dump 或回传方式定位。

### 版本核对

1. 用故障包的构建信息确定对应的 tag 或 commit。在工作区查找对应源码，缺少时克隆 mssanitizer 仓库。需要重编时，先在隔离工作区检出该 tag 或 commit，用 `git rev-parse HEAD` 核对实际提交，再用 `git ls-tree HEAD msopscommon` 确认该提交锁定的注入库版本。结合实际加载路径核对注入库与设备桩。发布包与源码的对应关系未知时，在报告中标记版本缺口，继续用现场证据定位。 [mssanitizer 源码](https://gitcode.com/Ascend/mssanitizer)
2. 以故障版本为准比较两端接口。按同一 PID、设备、launch 或包号匹配 launch 参数与记录区布局、帧类型/长度、FD 归属、包序号和完成语义。怀疑版本回归时，沿发生偏差的字段或接口查两边历史，核对故障产物是否包含该变更。
3. 明确首次偏差所在仓、源码位置和边界两侧的值。发送前数据已异常时追 hook/设备记录，发送侧数据齐全而接收侧缺失时追协议和分片，接收完整后对照解析输出与检测器实际消费。

### 插桩、下发与回读

工具侧路径以 mssanitizer 仓为根，注入侧路径以 `msopscommon/` 为根，以下入口按实际版本和 API 分支核对。

| 阶段 | 查什么 | 源码入口 |
| --- | --- | --- |
| 启动与握手 | `command.cpp` 注册接收回调，`Process::PreProcess` 在新连接上发送序列化配置。核对 fork/exec 后 `LD_PRELOAD` 实际加载的库、握手及收到的检测选项。普通算子通常加载 `libmssanitizer_injection.so`。按现场确定命中的二进制/函数注册、launch、malloc/free、同步、MSTX 或 P2P/IPC、HCCL 入口。 | 工具 `csrc/main.cpp`、`csrc/core/cli_parser.cpp`、`csrc/core/framework/process.cpp` 和 `command.cpp`，注入侧 `csrc/bind/BindSanitizer.cpp`、`csrc/runtime/`、`csrc/acl_rt_impl/` |
| 命中目标 kernel | 查 `SkipSanitizer` 的 `skip sanitizer for kernel name` 或 `do sanitizer for kernel name`，用 `ReportKernelSummary` 核对 PC 起点、核型、`blockDim` 和调试信息。钩子缺少注册或 launch 元数据时可能提前返回。某些 ACL 路径用“没有静态桩”初始化 `isKernelWithDBI`，以插桩产物、注册和实际 launch 日志确认 DBI 成功。 | 注入侧 `csrc/runtime/inject_helpers/InstrReport.cpp` 和实际 launch hook |
| 静态桩 | `--cce-enable-sanitizer` 或 `--sanitizer` 生成设备桩。`HasStaticStub` 命中后 `RunDBITask` 跳过重复插桩，launch hook 仍需按当前 ABI 初始化记录区并将 `memInfo` 放到预留参数槽。检查 `memInfo` 初始化失败是否在 launch 前返回。 | 工具 `csrc/plugin/`，注入侧 `csrc/runtime/inject_helpers/RegisterContext.cpp`、`DBITask.cpp`、`csrc/acl_rt_impl/HijackedFuncOfAclrtLaunchKernelWithHostArgsImpl.cpp` |
| 动态桩和原 kernel 回退 | `RunDBITask` 检查平台、配置、kernel 过滤和已有静态桩，按注册 ID、函数或 tiling 查任务，经对应后端（如 bisheng-tune）生成并注册替换 kernel。关注 `Unsupported platform, exit DBI`、`DBI with launch id`，再查实际下发句柄。遇到替换后崩溃或非法地址，核对原始参数大小、记录指针、参数槽偏移、实际提交句柄以及原生 launch 和同步首错。回退时重判该 launch 的检测覆盖。 | 注入侧 `csrc/runtime/inject_helpers/DBITask.cpp`、`csrc/core/BinaryInstrumentation.cpp` 和实际 launch hook |
| 设备记录和 D2H | `SanitizerLaunchFinalize::Process` 读全局头后遍历各 subBlock。对照 `RecordBlockHead` 中的 `offset`、`writeOffset`、`recordCount`、`recordWriteCount`。遇到 `no kernel instruction record on subBlock`，区分没有记录、缓冲区写满、D2H 提前结束和后续分片缺失。SIMD 对照记录正文与 `ParaBase`，支持 SIMT 在线检测时核对目标 block 的错误区及 entry 区。 | 注入侧 `csrc/runtime/inject_helpers/LaunchInitFinalize.cpp`、`InstrReport.cpp` |
| Host 内存事件和堆检测 | 普通算子路径通过内存 hook 上报分配、释放与权限。设备堆和 CANN 堆分别确认 `libascend_hal_hook.so`、`libascend_acl_hook.so` 及事件消费者。跨设备场景对齐授权、撤销、发送和消费设备以及完成依赖。 | 注入侧 `csrc/runtime/inject_helpers/MemoryDataCollect.cpp`，工具 `csrc/core/framework/process.cpp`、`csrc/hooks/`、`csrc/hooks/hook_report.cpp` |

### 回传与事件处理

1. **发送与分帧。** 从注入侧 `LocalDevice` 追到 `LocalProcess`/`RemoteProcess`、`Communication.cpp` 和 `DomainSocket.cpp`，再到工具 `csrc/core/framework/communication.cpp`、`protocol.cpp`。核对发送的 launch/block 分片、帧类型、长度和 FD。该版本使用 `MemCheckProtocol::Feed`/`GetPacket` 时，只有完整包进入 scheduler，短读可在后续补齐。连接结束的 `Finish` 才能暴露尾帧缺失，结合 `Detection incomplete for PID` 对照发送和接收记录。
2. **按进程调度。** 查 `ordered_packet_scheduler.cpp` 和 `thread_manager.cpp`。逐包编号版本核对 PID 下的全局 `orderId`。若故障版本使用分组协议，再核对 `(orderId, groupSequence)`、`KERNEL_REPORT_BEGIN` 所绑定的连接，以及 `KERNEL_REPORT_END`/`KERNEL_REPORT_ABORT` 是否抵达。检查指令块、保护区告警、BYPASS/EXTRA 辅助记录与真实 Host 内存事件的编号规则。`invalid or duplicate orderId`、`kernel report connection mismatch` 或收尾时缺号，需要回到同一 PID 和连接的发送记录确认来源。
3. **跨设备完成点。** 涉及 P2P、PeerAccess、IPC 或远端内存状态时，对齐各设备最近访问、授权或撤销及工作结束点。`CaptureMemcheckCompletion` 将完成标记送入解析和消费队列，标记被消费后才证明之前的检查完成。包持续到达但检测挂起时，依次确认 dispatch、完成标记交付、消费以及 `scheduler.Finish`、线程回收和汇总所在阶段。
4. **事件解析与判定。** `Checker::ParseRecords` 恢复 kernel 与设备上下文，`RecordPreProcess` 将每条记录转换为零个或多个解析事件。用 `eventOffsets` 对齐原始记录的事件范围和检测器消费结果。核对 initcheck 的地址空间过滤。`ONLINE_ERROR` 走 `ParseOnlineError` 时，从报告反查设备侧生成错误记录的条件。收到 `KERNEL_FINISH` 后，核对启用且适用的检测器是否已经消费并汇总。
5. **分支与丢记录。** 如果 HostArgs 遇到 `isSink` 提前结束且当前版本使用 sink dump，从 `command.cpp::GetSortedProjects` 和 dump 中的 `kernel_config.bin` 查实际 device/launch。若有截断或 `records undetected`，在当前版本支持的范围内只调整记录容量（如 `--cache-size`），写下每 block 实际配置，比较生成、已写、D2H、发送、接收和消费计数。缺失记录未恢复时，回放里的缺 SET、缺写或空报告只能说明证据不足。

### 插桩与覆盖

以目标版本的实际 launch 与消费日志为准，开启检测器只表示请求执行该检查。核对 `RunDBITask` 的平台支持、已有静态桩、kernel 过滤、替换或回退，以及 `Checker::IsNeedFilterDbi` 是否接收该路径的记录。

| 平台 | 普通 Ascend C kernel 检测 |
| --- | --- |
| A2/A3 | 动态插桩路径仅可用于GM访存指令的 `memcheck`。静态插桩可以支持当前平台全部检测功能，首选静态插桩定位分析问题。Host 内存事件单独按 hook 路径判断。 |
| A5（Ascend 950） | 使用运行时动态插桩。逐个核实目标 kernel 是否成功替换并实际下发，以及启用的检测器是否收齐并消费记录。 |

## 4. 初步排查

根据当前mssanitizer测试报错的告警类别，参考日志定位文件中检测链路对应的环节进行初步的问题定位。以实际执行指令、张量与 workspace 布局、尾块和各核分工为起点。把告警里的地址、指令参数和执行顺序代入，并同工具解析事件及判定状态逐项比对。

| 告警 | 先核对什么 | 工具侧追查 |
| --- | --- | --- |
| `memcheck` 非法读写、释放或泄漏 | 按访问生命周期核对完整字节区间、对齐、分配/释放、访问权限和核间移交。跨卡还要核对目标设备的映射和权限生效时机。 | `address_sanitizer.cpp`、`shadow_memory.cpp`、`bounds_check.cpp` 中的地址空间、边界、影子状态和归属。 |
| `initcheck` 未初始化 | 找到首个读和预期初始化写，证明同一对象的有效写覆盖读范围，且在读取前生效。检查缓冲区中途是否被释放或复用。遇到 A2 Fixpipe L0C→L1，核对命中的重载和实际 L1 写事件。 | 依次核对写桩、原始写记录、解析后的写事件、过滤和影子初始化状态。 |
| `racecheck` RAW、WAR、WAW | 用冲突双方的 PC 确定指令，检查是否命中同一物理存储的重叠范围、至少一方写入且两次访问之间缺少有效顺序。UB 同偏移还需核对实际目标 subBlock。连续 Select 场景要查内部临时描述符的实际映射与生命周期。检查显式编排和硬件隐式同步。两次访问结束后才执行的 barrier 无法建立两者之间的顺序。 | `mem_event_checker.cpp` 中的目标 subBlock、读写范围、pipe、向量时钟及判序输入。 |
| `synccheck` 同步错误、`locked up` | 核对设备同步是否实际完成，再配对 SET/WAIT 的 mode、flag、方向、AIC/AIV 与目标核、次数和执行路径。 | `pipeline_replayer.cpp`、`cross_core_sync_info_container.cpp`，对照缺失的 set/wait、回放剩余事件和 kernel 完成事件。 |

## 5. 取证与复现

1. **先复现原问题。** 保持原输入、tiling 和检测器配置，向 mssanitizer 传入 `--log-level=error` 并按需开启两侧 debug 复跑。记录原始告警、设备执行结果、四类日志及最后成功节点。已有原始记录可重放时优先用同一份记录。证据足以定责时进入结论。怀疑工具偏差且证据不足时，执行下文的深度定位。
2. **隔离构建调试产物。** 按[版本核对](#版本核对)检出故障包对应的源码，再补日志并参照该版本 `docs/zh/development_guide/develop_guide.md` 构建 mssanitizer。涉及注入 hook、DBI 或发送端时同步构建匹配的 msopcom，涉及设备桩时构建相应产物。保留原故障组合，用包信息和进程实际加载路径验证本轮使用的工具、库、kernel 和插件。
3. **用对照确认根因。** 保持算子、输入、tiling 和检测配置一致，只改变用于验证假设的因素。对照首次偏差前后的原始记录、解析事件和检测结论。存在并发时记录各轮关键顺序和计数。证据能解释报错后即可形成根因结论。

### 深度定位

按 SKILL.md 第 7 节逐组触发后执行以下步骤。先核对源码与实际工具版本，在隔离副本中为本次补点生成唯一日志标记。

1. 在告警的各个节点前后补日志，记录同一执行实例的原始字段、解析结果和告警判定。仅定位到报错 API、复用既有 debug 日志或通过算子侧预填消警时，继续核实工具侧偏差。
2. 在隔离目录重编 mssanitizer。偏差涉及注入库或设备桩时，一并重编对应产物。记录实际执行文件和加载产物的路径及构建标识，确认复跑使用的是新产物。
3. 保持输入、tiling 和检测配置一致，使用新产物复跑。报告记录补点位置，摘录构建产物与实际加载记录、同次复跑关键行及其出处，并说明偏差前后字段如何解释 ERROR。证据仍有缺口时，继续取证。用户限定只分析现有材料，或存在实际技术阻塞时，记录具体限制及受影响的结论。
4. **补点未命中时必须重新补点定位。** 先确认原问题是否重现、新产物是否实际加载以及日志是否完整。原问题已重现但日志未覆盖目标事件时，用原告警的 kernel、block、PC、`serialNo` 或 launch ID 回查实际执行分支。在实际分支或能关联该事件的公共入口调整补点。如果关键字段在下游记录中缺失，将补点前移到字段的产生或采集处，必要时重建设备插桩产物。重编并验证加载后，按相同输入、tiling 和检测配置复跑，直至日志能关联同一执行实例的目标事件和判定。保留未命中原因、调整位置及命中证据。补点无输出或仅命中相邻事件时，继续取证。

| 排查问题 | 补点位置 | 同一实例需要的字段 |
| --- | --- | --- |
| 开启检测后崩溃、挂起或失去覆盖 | Host hook 前后、DBI 选路和注册、记录区初始化、参数安装、原生 launch 和同步 | PID/TID、launch ID、设备、kernel、平台/跳过原因、原与替换句柄、参数区大小/槽偏移、`memInfo` 及返回码 |
| 数据丢失、回传失败或落盘不完整 | 设备记录头与 D2H、msopcom 发送侧、工具 protocol 与调度侧、落盘处 | block、实际 `--cache-size`、`recordCount`/`recordWriteCount`、D2H 与溢出/丢弃数、帧类型和声明/实际字节数、FD、包号/分片、出队、完成和落盘计数 |
| `memcheck`/`initcheck` 判定异常 | 原始访问记录、`record_parse*.cpp` 输出、权限/影子状态更新和判定前后 | PC、地址空间、读写区间、对象和生命周期、过滤结果、权限、预期写入与影子状态 |
| `racecheck`/`synccheck` 判定异常 | 冲突双方的原始记录、解析和排序、同步回放或设备侧在线错误产生点、Host 报告 | 两侧 PC/`serialNo`、源/目标核和 subBlock、pipe、范围和方向、有效先后关系、mode/flag、SET/WAIT 配对、消费和完成状态 |

对 WAR，使用实际掩码核算读写字节交集。记录双方 PC、访问方向和范围，以及两条指令之间实际生效的屏障、同步事件或 CANN 明确保证的顺序。引用隐式顺序时，注明规范出处和适用的指令组合。若存在真实重叠，实现缺少适用的显式同步，且 CANN 文档没有明确保证该组合的顺序，则定位到缺少同步的实现位置。仅增加屏障的消警结果可作为对照证据。功能校验通过仅表明该次执行的输出符合预期。

### 定位源码行

报告只显示 PC 或 `code in <unknown>` 时，记录实际下发的二进制和入口，关联原始指令记录。Ascend C 重建时保持原编译链、优化选项、SoC、tiling key 和输入布局。

| 平台 | 构建和复现方式 |
| --- | --- |
| A2/A3 | 需要静态桩时用 `-g --cce-enable-sanitizer`，或在支持相应参数的 `asc_opc` 版本使用 `--op_debug_config=ccec_g,sanitizer`。复跑 racecheck/synccheck 时确认加载了带静态桩的 kernel 且检测器消费了记录。定位原 DBI 问题时保留动态路径作对照。 |
| A5 | 用 `-g`，或在支持相应参数的 `asc_opc` 版本使用 `--op_debug_config=ccec_g` 构建普通 kernel。用注入日志确认 mssanitizer 运行时生成并实际下发了 DBI 产物。 |

1. 对内置 Ascend C 算子，找到实际编译描述符（如 `<op>.py`），从 `get_kernel_source` 核对 kernel 源码及入口。用目标 kernel `.json` 中的 `supportInfo`、`bin_filename` 和实际命中的 tiling key 准备 `asc_opc --input_param`。原故障涉及多个 key 时一并保留。以下命令适用于原构建使用 dynamic 模式和相应 key 配置的场景，其他选项沿用原编译命令。

   ```bash
   asc_opc "$desc_py" --main_func="$op" --input_param="$param_json" \
     --soc_version="$soc" --output="$output_dir" --tiling_key="$tiling_keys" \
     --op_debug_config="$debug_config" --op_mode=dynamic --simplified_key_mode=0
   ```

2. 在复现环境使用配套 `.o/.json`，替换原产物前保存原件和路径。Triton 保留同次 JIT 生成的产物并核对其调试信息。用原输入与检测选项复跑，支持时加 `--full-backtrace=yes`。在 plog 或工具日志查实际加载产物、tiling key 和插桩覆盖，再用实际下发二进制的 PC、行号表和内联调用栈定位算子源码。重编后 PC 改变时，用同一语义指令与触发条件建立对应关系。仍显示 `<unknown>` 时，检查行号表及实际用于符号化的二进制。
3. 缩小复现可用 C++ 直调 `aclnn<Op>GetWorkspaceSize` 和 `aclnn<Op>`，也可用 torch_npu 显式保留原输入的 stride 和 storage 布局。对照原现场核实 shape、dtype、输入布局和 tiling key。

## 6. 定位报告

写报告前打开并复制报告模板，按原有三节填写。交付前逐节回读，核对必填字段、占位符和证据链接。用户指定路径时写入指定位置，否则保存到本次排查产物目录，文件名可用 `mssanitizer告警结果分析报告.md`。每个归并后的根因或独立链路故障填写一个问题。 [mssanitizer 告警结果分析报告模板](../assets/mssanitizer-alert-result-analysis-report.md)

报告中的 **根因** 写出“应该发生什么、实际从哪一步开始偏离、为什么产生这条告警”。算子缺陷应指出违反的具体约束及触发条件。工具误报应指出检测链路首次出现偏差的阶段。证据不足以定责时，写明已确认到哪一步及缺少的关键证据。

### 有效输出影响评估

只有算子问题填写影响评估。定位告警涉及的字节或 lane 及其实际消费者，核对 mask、有效长度和写回范围。追踪时同时检查间接用途，例如数据是否先参与排序键、索引、地址计算、归约或分支判断。若一个根因覆盖多条路径，且截断位置或影响不同，逐路径给出结论。

- **当前路径不影响有效输出**。证明告警数据在影响有效元素或控制流前已被屏蔽、覆盖或截断，写明指令或源码位置及适用范围。例如，一条比较指令读取对齐后的尾部，后续 Select 只消费有效 count 的比较位，尾部数据不会改变有效 key。若填充数据参与排序，须先核对哨兵覆盖发生在排序前、填充记录排在有效记录之后，再依据写回边界判断影响。
- **已观察到输出错误**。写明触发输入、受影响的值或索引、预期与实际差异，并关联到违规数据流。
- **存在潜在影响，当前未观察到错误**。写出违规结果可进入有效输出的具体条件与后果。例如，被竞争改写的极值使 radix 少执行必要的一趟排序，可能导致值和配对索引错序。
- **影响待确认**。写明已追踪到的最后一处消费者，以及仍需核对的范围或依赖关系。功能校验通过只覆盖实际验证过的输入和输出，无法单独证明告警数据被截断。

### 归因分类

按同一次执行的算子行为、检测覆盖和原始记录选择结论。仅对检测器的结构化 ERROR 归因。进程退出码和运行日志用于核对覆盖、收尾及同次 ERROR 的上下文。

| 结论 | 需要证明什么 | 例子 |
| --- | --- | --- |
| 算子问题 | 实际指令违反访存、初始化或同步约束。写明算子内部实际调用的 API、关键实参和执行的操作，再说明这组输入如何选中对应 tiling 分支，以及该分支传给 API 的参数为什么会导致违规。 | 输入长度不能整除分块长度，尾块分支调用 `DataCopy` 写回 GM 时仍传入满块长度，实际写区间超出合法输出范围。 |
| 工具误报 | 同次执行的证据证明算子行为符合约束，并能指出检测链路首次偏差及它如何导致该条错误告警。 | 设备记录证实同一轮 SET 和 WAIT 已正确配对，发送与接收记录证明该 SET 在回传时丢失，检测器仅消费 WAIT 并据此报告同步异常。 |

「无法复现」记录当前复现状态。在第 3 节注明缺少的复现材料，或记录本次用例、输入、环境、检测参数以及未观察到的原报错。已复现但归因证据不足时，按深度定位流程继续取证，直至判定为算子问题或工具误报。应用状态及检测覆盖记在第 2 节。

记录丢失、检测中止或覆盖不足时，在第 2 节将受影响范围标为检测未完成，写明最后成功节点和缺失的记录。这些现象本身不足以证明工具误报。保留并逐组分析同次运行中已出现的 ERROR，单独记录已证实的算子缺陷。归因受阻时交付阶段性进展，注明实际阻塞和证据缺口。

目标未命中、检测器未覆盖和 `skip sanitizer for kernel name` 等运行信息，记在报告的「检测配置与实际覆盖」中。WARNING 和 INFO 不作为定位问题。 [mssanitizer 用户指南](https://gitcode.com/Ascend/mssanitizer/blob/master/docs/zh/user_guide/mssanitizer_user_guide.md)
