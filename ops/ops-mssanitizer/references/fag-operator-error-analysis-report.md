# mssanitizer 告警结果分析报告

<!-- 此案例保留原始记录的定位信息。日志、补丁和构建产物存于当次复现工作区，文中以代码格式标注其位置。 -->

## 1. 结论摘要

按告警分析指南的证据标准选择归因。 [归因分类](mssanitizer-alert-analysis-guide.md#归因分类)

### 算子缺陷

| 问题 | 代表现象 | 归因 | 根因与发生位置 | 影响评估 |
| --- | --- | --- | --- | --- |
| <a id="summary-1"></a> [1](#analysis-1) | InitOutput 与 FAG 前处理复用 UB，7 条 ERROR | 算子问题 | UB 0x0 至 0x5ff 被早期清零和输入装载重叠使用，后续归约也复用起始区域 | 有潜在精度影响。晚到的清零可覆盖 dY，随 SoftmaxGradFront 归约进入 dQ/dK。此次结果通过 CPU 校验。 |
| <a id="summary-2"></a> [2](#analysis-2) | 两次 InitOutput 复用清零栈缓冲，2 条 ERROR | 算子问题 | PostProcess 中 dk workspace 和 dv 的 InitOutput 复用同一 UB 段 | 当前两次写入的值都是全零，观测到的重叠写不会改变清零结果。此次结果通过 CPU 校验。 |
| <a id="summary-3"></a> [3](#analysis-3) | DropOutBitModeInit 原地乘零，1 条 ERROR | 算子问题 | CANN DropOutBitModeInit 对新栈缓冲执行原地 int16 Muls | 当前路径不影响有效输出。整数乘零清除所有读入值，且 keep_prob=1 关闭 dropout 消费。 |
| <a id="summary-4"></a> [4](#analysis-4) | Matmul KFC 固定长度消息拷贝，10 条 ERROR | 算子问题 | PostMessage 固定传输 128 字节，消息有 48 字节未定义 | 当前触发路径不影响有效输出。未写区间主要是未启用的字段。五条批乘消息的 dataPtr 被保存到私有状态，完整指令记录中未被回读参与计算。 |
| <a id="summary-5"></a> [5](#analysis-5) | Batch Matmul L1 对齐尾行，1 条 ERROR | 算子问题 | ND→NZ 只填 3 行，LoadData3D 读满 16 行 | 当前路径不影响有效输出。Mmad 的 m=3，只用三个有效行。 |

### 工具误报

| 问题 | 代表现象 | 归因 | 根因与发生位置 |
| --- | --- | --- | --- |
| <a id="summary-6"></a> [6](#analysis-6) | KFC 邮箱探测误判为阻塞等待，1 条 ERROR | 工具误报 | synccheck 回放把未就绪的邮箱探测停在 WAIT_CROSS |

## 2. 复现环境和原始材料

| 项目 | 现场值 |
| --- | --- |
| 算子与调用入口 | ops-transformer eb9e170147c5c4f255592eb55a51aab824641f12，torch_npu.npu_fusion_attention_grad，FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558。产物见 compiled（`compiled`） 和 校验值（`load-evidence.log`）。 |
| 输入与 tiling | BF16 BSH，B=2，N=2，Sq=3，Skv=16，D=64，seed=147558，keep_prob=1。Q/dY 为 (2,3,128)，K/V 为 (2,16,128)，均连续、storage offset=0，stride 分别为 (384,128,1) 和 (2048,128,1)。key=147558，blockDim=1，1 AIC + 2 AIV。key 147558 的生成模板为 UB0=9、UB1=9、Block=0、BF16、BSH，命中 FlashAttentionScoreGradUngs1s2Bb 的普通 Matmul 和 ND 输出分支。 |
| 设备与软件 | Ascend 910B4 device 0，CANN 9.2.0，npu-smi 25.5.1，torch_npu 2.8.0.post5。容器映射未单独获取。 |
| 工具与注入库 | 随包 mssanitizer 26.2.0，提交 ec8b9896111f569580115f7b435774f31cb3acff，包内注入版本 892c3ca76b71c3167804977c12db9000abf0b9df。该提交 gitlink 为 177950214c72f22de8ff7a96977cab6277325b2b，隔离调试按包版本准备依赖并沿用发行版注入 so。见 版本（`version.log`） 与 加载记录（`load-evidence.log`）。 |
| 检测配置与实际覆盖 | 各检测器分别运行，--log-level=error、--kernel-name=FlashAttentionScoreGrad、--full-backtrace=yes。无 block 过滤，默认 cache=100 MB。DBITask 识别并转储静态桩，日志记录启动和收尾，launch_4，三 subBlock 完整回读。 |
| 运行标识 | 2026-12-21，Asia/Shanghai。基线时间、PID 和设备见各 run.log/window。调试行时间为 UTC。stream/task 未获取。 |
| 应用、设备、检测结果 | 四项工具退出均为 0，FAG_DONE 表明设备同步成功。目标 memcheck/racecheck/initcheck/synccheck 分别 0/9/12/1。initcheck 另有 3 条输入准备记录，在 FAG_START 前。CPU 对照用本次脚本在 memcheck 下验证，原版和屏障版误差 dq=0、dk=0.000244140625、dv=0。直接执行静态插桩产物时同步报 507015，改用带记录区的检测入口后成功。 |

**原始复现命令**

```bash
bash ../build-147558.sh "$PWD"  # 在新建隔离工作区内
bash scan.sh racecheck initcheck synccheck memcheck
```

| 材料 | 路径或定位信息 |
| --- | --- |
| 原始 stdout/stderr 和检测报告 | 输入目录保留 汇总（`../FAG_147558_问题记录.md`）。本轮原始日志见 memcheck（`memcheck/run.log`）、racecheck（`racecheck/run.log`）、initcheck（`initcheck/run.log`）、synccheck（`synccheck/run.log`） 和 逐条索引（`ERROR索引.md`）。本轮命令的环境和选项见 scan.sh（`scan.sh`）。 |
| mssanitizer debug 及轮转日志 | racecheck（`racecheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）、initcheck（`initcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）、synccheck（`synccheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）、memcheck（`memcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。 |
| msopcom 注入日志 | 上述各 run.log 中的 DBITask、LaunchInitFinalize 及应用 PID。调试复跑另保留动态加载路径。 |
| CANN/HiSi plog、设备日志 | initcheck 同次应用 plog（`<ASCEND_LOG_DIR>/run/plog/plog-<pid>_<timestamp>.log`）。静态桩直接执行失败 plog（`<ASCEND_LOG_DIR>/run/plog/plog-<pid>_<timestamp>.log`）。 |
| 原始指令记录、dump、编译产物 | checker.cpp:517 的完整记录见上方四份 debug 日志。见 构建记录（`build.log`）、符号化复跑（`symbolized`）、版本及加载校验（`load-evidence.log`）。 |

## 3. 报错现象与原因分析

### 算子缺陷

<a id="analysis-1"></a>

#### 问题 1 InitOutput 与 FAG 前处理复用 UB

[返回摘要中的问题 1](#summary-1)

##### 现象与触发条件

- **代表告警**。本组 7 条，见 原文（`racecheck/run.log#L298`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: Potential WAW hazard detected at UB in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558:
======    PIPE_V Write at WAW()+0x0 in block 0 (aiv) on device 0 at pc current 0x622f4 (serialNo:127)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:42:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:73:9
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../matmul/kfc/../../../../basic_api/kernel_operator_common_intf_impl.h:126:5
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:410:5
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #5 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
======    PIPE_MTE2 Write at WAW()+0x0 in block 0 (aiv) on device 0 at pc current 0x710cc (serialNo:137)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h:528:9
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/kernel_operator_data_copy_intf_impl.h:1568:9
======    #2 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:815:13
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1623:13
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #5 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIV(0) 的 VEC_DUP 127 / 0x622f4、MTE3 读取 130 / 0x62560，撞上 MTE2 的 137、143、149、155 / 0x710cc 和归约 172 / 0x8d640、179 / 0x9203c。
- **告警对象**。AIV(0) 的 VEC_DUP 127 / 0x622f4、MTE3 读取 130 / 0x62560，撞上 MTE2 的 137、143、149、155 / 0x710cc 和归约 172 / 0x8d640、179 / 0x9203c。

##### 算子问题

- **API 调用与实际操作**。FAG Init 调用 `InitOutput<int32_t>(syncGlobal[block*8], 8, 0)`。基础库用 PopStackBuffer 获得 UB，VEC_DUP 的 count=0x7f8（8160 字节），随后 MTE3 从 [0,32) 写回 GM。FAG 第 815 行的 DataCopyPad 以 3×128 字节装载 dY，目标起点依次为 0、0x180、0x300、0x480。Sq=3 还选中第 849 行的 `SoftmaxGradFront<float, false>`，其归约结果复用 vecInQue1。
- **根因与位置**。InitOutput 内部只有 V→MTE3 的前向同步，调用返回后栈上的物理 UB 继续被 TPipe 队列使用。记录 127 至 137 之间没有保证旧 V 写或 MTE3 读已完成的相应顺序。WAW 四个相交区间分别为 [0,384)、[384,768)、[768,1152)、[1152,1536)。MTE3 的 [0,32) 还与首次 dY 装载及归约结果写重叠。
- **原始证据**。指令记录（`racecheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。

**有效输出影响**。有潜在精度影响。晚到的清零可覆盖 dY，随 SoftmaxGradFront 归约进入 dQ/dK。此次结果通过 CPU 校验。 Cast 与 SoftmaxGradFront 消费 dY，随后第 855 行的 Add 将归约结果送入 softmax 梯度。因此原始代码存在把受影响的有效数据送入 dQ/dK 的路径。MTE3 读取受覆盖还可能改变写入 syncGlobal 的 32 字节。

同输入屏障对照的 9 条 UB 告警全部消失。两处同时修改，单组归因由原始指令确定。CPU 对照用 atol=0.004、rtol=0.02。 补丁（`race-control/control.diff`） 对照日志（`race-control/racecheck/run.log`） CPU 原版（`numerics/baseline.log`） CPU 对照（`numerics/control.log`）

<a id="analysis-2"></a>

#### 问题 2 两次 InitOutput 复用清零栈缓冲

[返回摘要中的问题 2](#summary-2)

##### 现象与触发条件

- **代表告警**。本组 2 条，见 原文（`racecheck/run.log#L432`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: Potential WAW hazard detected at UB in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558:
======    PIPE_V Write at WAW()+0x2ed00 in block 0 (aiv) on device 0 at pc current 0xfd1f4 (serialNo:371)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:42:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:73:9
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../matmul/kfc/../../../../basic_api/kernel_operator_common_intf_impl.h:126:5
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1384:13
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1634:13
======    #5 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #7 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
======    PIPE_V Write at WAW()+0x2ed00 in block 0 (aiv) on device 0 at pc current 0xfd65c (serialNo:378)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:42:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_duplicate_impl.h:73:9
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../matmul/kfc/../../../../basic_api/kernel_operator_common_intf_impl.h:126:5
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1386:9
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1634:13
======    #5 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #7 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIV(0)，两个 VEC_DUP 为 371 / 0xfd1f4 和 378 / 0xfd65c。
- **告警对象**。AIV(0)，两个 VEC_DUP 为 371 / 0xfd1f4 和 378 / 0xfd65c。

##### 算子问题

- **API 调用与实际操作**。普通 ND 分支在 FAG 第 1384、1386 行调用 `InitOutput<float>(dkWorkspaceGm[...], num, 0)` 与 `InitOutput<bf16>(dvGm[...], num, 0)`。num=4096，两次 Duplicate 分别以 1184 个 FP32 零及 2368 个 BF16 零填同一临时区 [0x2ed00,0x2ff80)。
- **根因与位置**。两次 Duplicate 之间没有 PIPE_V barrier 或传递性顺序，第一次 InitOutput 的 MTE3 仍可读取同一临时区。原始报告的 0x2ed00 和 0x2ff00 是同一对 PC 的两段重叠。
- **原始证据**。指令记录（`racecheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。

**有效输出影响**。当前两次写入的值都是全零，观测到的重叠写不会改变清零结果。此次结果通过 CPU 校验。 两种浮点格式的 +0 都是全零字节，且第一次的 V→MTE3 事件先建立了从第一次 Duplicate 到其 GM 写回的依赖。就这两次重叠清零而言，两份写入交叠字节一致。

同输入屏障对照的 9 条 UB 告警全部消失。两处同时修改，单组归因由原始指令确定。CPU 对照用 atol=0.004、rtol=0.02。 补丁（`race-control/control.diff`） 对照日志（`race-control/racecheck/run.log`） CPU 原版（`numerics/baseline.log`） CPU 对照（`numerics/control.log`）

<a id="analysis-3"></a>

#### 问题 3 DropOutBitModeInit 原地乘零

[返回摘要中的问题 3](#summary-3)

##### 现象与触发条件

- **代表告警**。本组 1 条，见 原文（`initcheck/run.log#L313`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: uninitialized read of size 256
======    at 0x2ed00 on UB in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    in block aiv(0) on device 0
======    code in pc current 0x6424c (serialNo:311)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_binary_scalar_impl.h:99:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_binary_scalar_impl.h:124:9
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/basic_api/../../impl/basic_api/kernel_operator_vec_binary_scalar_intf_impl.h:282:5
======    #3 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/filter/../../../impl/adv_api/detail/filter/dropout/dropout_membase_impl.h:42:5
======    #4 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/filter/../../../impl/adv_api/detail/filter/dropout/dropout_membase_impl.h:55:5
======    #5 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:545:5
======    #6 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #7 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #8 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIV(0) PC 0x6424c，serialNo 311，UB [0x2ed00,0x2ee00)。
- **告警对象**。AIV(0) PC 0x6424c，serialNo 311，UB [0x2ed00,0x2ee00)。

##### 算子问题

- **API 调用与实际操作**。FAG 第 545 行在检查 keepProb 前执行 DropOutBitModeInit()。CANN 从 LCM 栈分配临时 UB，对同一栈地址调用 `Muls<int16_t, false>(dst, src, 0, ...)`，然后 SetCmpMask。
- **根因与位置**。实际读取 256 字节，initcheck 影子状态中整段为未定义。原地乘零执行之前没有初始写入。
- **原始证据**。指令记录（`initcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。

**有效输出影响**。当前路径不影响有效输出。整数乘零清除所有读入值，且 keep_prob=1 关闭 dropout 消费。 int16 元素与 0 相乘使输入值在写 SetCmpMask 前被截断。FAG 的 isDrop 仅在 keepProb<1 且有 dropout workspace 时置位，当前输入的矢量路径不消费该 dropout mask。

影子状态补点确认实际读请求与未定义子区间。工具补点仅记录状态，保持原始 kernel。 补点源码（`tool-debug.diff`） 构建（`tool-build-init-retry.log`） 复跑（`debug-runs/initcheck/run.log`） 运行加载（`load-evidence.log`）

<a id="analysis-4"></a>

#### 问题 4 Matmul KFC 固定长度消息拷贝

[返回摘要中的问题 4](#summary-4)

##### 现象与触发条件

- **代表告警**。本组 10 条，见 原文（`initcheck/run.log#L327`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: uninitialized read of size 48
======    at 0x2ff80 on UB in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    in block aiv(0) on device 0
======    code in pc current 0xa411c (serialNo:1099)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kfc/kfc_comm_client.h:165:9
======    #1 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/matmul_client.h:1901:17
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/matmul_client.h:1052:9
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:890:34
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1623:13
======    #5 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #7 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIV(0) PC 0xa411c，serialNo 1099。源 UB [0x2ff80,0x30000)，异常区为消息偏移 [56,88) 与 [112,128)。
- **告警对象**。AIV(0) PC 0xa411c，serialNo 1099。源 UB [0x2ff80,0x30000)，异常区为消息偏移 [56,88) 与 [112,128)。

##### 算子问题

- **API 调用与实际操作**。FAG 的五组 IterateBatch 与 End 经 matmul_client.h 的 PostMessage 将消息送给 KFC。kfc_comm_client.h:165 一次发送 4 个 32 字节块。
- **根因与位置**。KfcMsg 由 8 字节头部和 120 字节联合体组成。当前 Matmul 消息只构造启用字段，发送时仍整包读取。影子日志显示偏移 56/112 的 32/16 字节均未写。
- **原始证据**。指令记录（`initcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。

| 同根因触发点 | 位置与关键参数 | 原扫描条数 | 原始证据 |
| --- | --- | --- | --- |
| IterateBatch | FAG 第 890、996、1039、1075、1225 行，共用 128B KfcMsg。 | 5 | 逐条索引（`ERROR索引.md`） |
| End | FAG 第 894、1003、1046、1081、1229 行，共用同一发送路径。 | 5 | 逐条索引（`ERROR索引.md`） |

**有效输出影响**。当前触发路径不影响有效输出。未写区间主要是未启用的字段。五条批乘消息的 dataPtr 被保存到私有状态，完整指令记录中未被回读参与计算。 对照了十条发送记录与 AIC 侧对应 GM 消息槽的所有 LOAD。五条 End 没有读取异常区间。五条 IterateBatch 各读取偏移 120 的 8 字节 dataPtr（serialNo 5863、7135、8687、9770、10856），随后分别保存到 PRIVATE 0x94720、0x94720、0x94f60、0x957a0、0x95fe0。完整 AIC 记录中，这些私有字节没有后续回读。其余异常字节没有对应的 AIC LOAD。 AIC 代表记录（`initcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log#L6003`）

影子状态补点确认实际读请求与未定义子区间。工具补点仅记录状态，保持原始 kernel。 补点源码（`tool-debug.diff`） 构建（`tool-build-init-retry.log`） 复跑（`debug-runs/initcheck/run.log`） 运行加载（`load-evidence.log`）

<a id="analysis-5"></a>

#### 问题 5 Batch Matmul L1 对齐尾行

[返回摘要中的问题 5](#summary-5)

##### 现象与触发条件

- **代表告警**。本组 1 条，见 原文（`initcheck/run.log#L457`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: uninitialized read of size 1664
======    at 0x800 on L1 in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    in block aic(0) on device 0
======    code in pc current 0x3dd68 (serialNo:6211)
======    #0 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/../../../impl/adv_api/detail/matmul/policy/../scheduler/batch/batch_scheduler_base.h:327:34
======    #1 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/../../../impl/adv_api/detail/matmul/policy/../scheduler/batch/batch_scheduler.h:289:26
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/../../../impl/adv_api/detail/matmul/policy/../scheduler/batch/batch_scheduler.h:265:13
======    #3 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/../../../impl/adv_api/detail/matmul/policy/../scheduler/batch/batch_scheduler.h:165:29
======    #4 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/../../../impl/adv_api/detail/matmul/batch_matmul_impl.h:149:15
======    #5 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../matmul/kfc/matmul_server_impl_c220.h:235:9
======    #6 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../matmul/kfc/matmul_server.h:442:24
======    #7 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/kernel_kfc.h:338:58
======    #8 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/kernel_kfc.h:187:34
======    #9 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #10 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #11 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIC(0) PC 0x3dd68，serialNo 6211。读 L1 [0x800,0x1000)，合计 1664 个尾部字节未初始化。
- **告警对象**。AIC(0) PC 0x3dd68，serialNo 6211。读 L1 [0x800,0x1000)，合计 1664 个尾部字节未初始化。

##### 算子问题

- **API 调用与实际操作**。BatchSchedulerBase::MacroCompute 调用 LoadToA2::Load。BF16 数据按 16 行对齐，ND2NZ 记录 6125 的 n=3、d=64，只写入 3×64 个 BF16 元素。Load3D 的 mstep=16、kstep=64。
- **根因与位置**。四个 16×16 BF16 小块中，每块有效前 96 字节，余 416 字节未写。影子日志的四个偏移为 96、608、1120、1632，合计 1664 字节。
- **原始证据**。指令记录（`initcheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log`）。

**有效输出影响**。当前路径不影响有效输出。Mmad 的 m=3，只用三个有效行。 同轮记录 6217 的 MATRIX_MUL_OP 参数 m=3、k=64、n=16，LOAD_3D 搬运的后 13 行不会进入有效输出行。

影子状态补点确认实际读请求与未定义子区间。工具补点仅记录状态，保持原始 kernel。 补点源码（`tool-debug.diff`） 构建（`tool-build-init-retry.log`） 复跑（`debug-runs/initcheck/run.log`） 运行加载（`load-evidence.log`）

### 工具误报

<a id="analysis-6"></a>

#### 问题 6 KFC 邮箱探测误判为阻塞等待

[返回摘要中的问题 6](#summary-6)

##### 现象与触发条件

- **代表告警**。本组 1 条，见 原文（`synccheck/run.log#L298`） 和 索引（`ERROR索引.md`）。

```text
====== ERROR: Sync error detected. kernel locked up at
======    
======    WAIT_FLAG_DEV in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    by PIPE_S in block aiv(0) on device 0
======    code in pc current 0xa4340 (serialNo:244)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_sync_impl.h:504:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/include/basic_api/../../impl/basic_api/kernel_operator_block_sync_intf_impl.h:279:5
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/matmul_client.h:1058:13
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:890:34
======    #4 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/arch22/flash_attention_score_grad_bngs1s2_b.h:1623:13
======    #5 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #6 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #7 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
======    
======    WAIT_FLAG_DEV in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    by PIPE_S in block aiv(1) on device 0
======    code in pc current 0x105744 (serialNo:691)
======    #0 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/../../../../include/adv_api/matmul/matmul_client.h:0:13
======    #1 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #2 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #3 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
======    
======    MSTX_WAIT_CROSS in FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_147558
======    by PIPE_S in block aic(0) on device 0
======    code in pc current 0x241d8 (serialNo:1011)
======    #0 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kfc/kfc_comm.h:501:5
======    #1 <CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kfc/kfc_comm_server.h:109:36
======    #2 <CANN_ROOT>/aarch64-linux/asc/include/adv_api/../../impl/adv_api/detail/kfc/kernel_kfc.h:177:24
======    #3 <OPS_TRANSFORMER_ROOT>/build/binary/ascend910b/src/flash_attention_score_grad/op_kernel/flash_attention_score_grad.cpp:807:25
======    #4 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3454:5
======    #5 <WORK_DIR>/kernel_meta_FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb/kernel_meta/FlashAttentionScoreGrad_8254dd3bbe4c41cee428ca44ed7821fb_<build_pid>_kernel.cpp:3464:5
======    
====== SUMMARY: 3 pipe(s) locked up.
```

- **执行实例**。BF16 BSH，key 147558，launch_4，device 0，AIC(0) 0x241d8 / 1011，连带 AIV(0) 0xa4340 / 244 与 AIV(1) 0x105744 / 691。
- **告警对象**。AIC PIPE_S 探测 GM 0x12c041404000，WAIT_CROSS flag 0、isMore=1。两个 AIV 的 WAIT_FLAG_DEV 分别等 flag 0 与 14。三条记录计作同一条结构化 ERROR。

##### 工具误报

| 核对节点 | 预期行为 | 实际行为 | 原始证据 |
| --- | --- | --- | --- |
| 最后成功节点 | 设备正常执行探测并同步完成 | AIC 在 1011 探测后读取消息头，随后到 1015 探测另一邮箱。应用输出 FAG_DONE | 设备记录（`synccheck/mindstudio_sanitizer_log/mssanitizer_<timestamp>_<pid>.log#L1115`） |
| 首次出现偏差的节点 | 未就绪探测允许推进，后续才可消费实际 SET | 回放全量预缓存同键未来 SET=1，当前 ready=0，处理进入 STALLED | 标记复跑（`replay-baseline/synccheck/run.log`） 补点（`tool-debug-v2.diff`） |
| 告警、无告警或挂起结果 | AIC 可继续轮询，联动的真实 AIV WAIT 获得对应 SET | 基线报告三队首，诊断模式仅允许未就绪探测推进后对照消警 | 对照（`replay-control/synccheck/run.log`） |

- **根因与位置**。CANN RcvMessageImpl 探测邮箱时先记录 isMore=1 的 WAIT_CROSS，然后读取 head。邮箱没有待处理消息时返回 nullptr，AIC 可继续轮询下一个地址。 工具在事件收集时预缓存整次执行的 SET 数量。回放看到未来 SET 的计数为 1，真实 SET 尚未执行，ready=0，仍返回 PROCESS_STALLED。阻塞使两个 AIV 的设备等待也无法在回放中前进。 CANN 探测（`<CANN_ROOT>/aarch64-linux/asc/impl/basic_api/dav_c220/kfc/kfc_comm.h#L501`） 回放（`tool-src/csrc/core/framework/pipeline_replayer.cpp`）
