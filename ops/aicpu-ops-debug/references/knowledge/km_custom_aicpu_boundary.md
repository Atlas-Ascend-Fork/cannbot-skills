# GE Custom AICPU 问题定界知识地图

## 使用目标

本文件用于定位 `GE 图模式下 AICPU 自定义算子` 相关问题。输入是一段问题描述或日志，输出应能初步判断问题落在 custom 包交付件、GE compiler 信息挂载、TaskDef/ext_info、GE runtime load/launch，还是 DFX dump/cache。

本文件为自包含的问题定位参考资料，可供人工排查或工具辅助定界使用。

## 适用范围

优先使用本文件的场景：

- 自定义 AICPU 算子安装后，GE 图模式无法发现、编译、加载或执行。
- custom AICPU 信息没有进入 OpDesc、TaskDef 或 ext_info。
- runtime 未进入 custom AICPU 分支，或 custom so load/launch 失败。
- 图模式 kernel cache、session info、kernel id 相关问题。
- 自定义 AICPU dump 文件缺失、dump task 找不到、stream/task 标识不一致。

不优先使用本文件的场景：

- aclnn 单接口内部 dtype/shape/optional/nullptr/l0op 调用契约问题。
- libopapi 接口导出、aclnn 接口文档、SOC/dtype 支持矩阵问题。

## 总体流程

```mermaid
flowchart LR
  A["ops-* custom AICPU 交付件"] --> B["custom json / kernel so"]
  B --> C["custom OPP 安装目录"]
  C --> D["GE compiler 读取 custom AICPU 信息"]
  D --> E["OpDesc 属性写入"]
  E --> F["TaskDef / ext_info 构造"]
  F --> G["模型加载绑定 custom kernel"]
  G --> H["GE runtime load custom so"]
  H --> I["GE runtime launch custom AICPU"]
  I --> J["DFX / dump / kernel cache"]
```

## 模块介绍

| 模块 | 主要职责 | 典型问题方向 | 关键定位对象 |
|---|---|---|---|
| ops-* custom package | 提供自定义 AICPU 信息库、kernel so、custom OPP 安装目录结构。 | json 字段缺失、so 缺失、安装目录不符合约定、opType/function/kernelSo 不一致。 | `cust_aicpu_kernel.json`、`aicpu_kernel.json`、`lib*_aicpu_kernels.so`、custom OPP 目录。 |
| GE compiler | 读取 custom AICPU 信息并挂到图编译产物，生成 OpDesc、TaskDef、ext_info 和 kernel type。 | custom 信息未读取、OpDesc 属性缺失、kernel type 错误、TaskDef/ext_info 不完整。 | custom AICPU kernel info、OpDesc、TaskDef、ext_info、kernel type。 |
| GE runtime | 模型加载和执行阶段绑定 custom kernel，load/launch/clear custom so。 | custom kernel 未绑定、custom so 未加载、launch 分支错误、资源清理异常。 | ModelManager、custom kernel store、LoadCustAicpuSo、LaunchCustAicpuSo、CUST_AI_CPU。 |
| DFX / dump / cache | 依赖 runtime launch 标识、dump task key、session/kernel 信息完成 dump 和 cache。 | dump 文件缺失、dump task 找不到、kernel cache 不命中。 | stream_id、task_id、flip_task_id、dump task key、SessionInfo、kernel id。 |

## 关键流程点

### 1. custom 包交付件检查

问题进入 GE 之前，先确认自定义包本身是否完整：

- custom OPP 目录是否存在。
- custom json 是否安装到预期目录。
- json 是否包含运行期需要的字段，例如 `functionName`、`kernelSo`、`opKernelLib`。
- custom kernel so 是否存在，名称是否与 json 或推导规则一致。
- opType、function 名和 so 内符号是否一致。

典型日志/关键词：

- `cust_aicpu_kernel.json`
- `aicpu_kernel.json`
- `functionName`
- `kernelSo`
- `opKernelLib`
- `lib*_aicpu_kernels.so`
- `No aicpu cust obj targets found`

初步判断：

- 如果包内 json/so 缺失，优先回到 ops-* 构建和安装链路。
- 如果包内容完整但 GE 图模式不识别，继续查 GE compiler 信息读取和挂载。

### 2. GE compiler 信息读取与 OpDesc 挂载

GE compiler 需要把 custom AICPU 信息从安装态配置转成图编译产物中的属性。

需要确认：

- 是否读取到 custom AICPU 信息。
- `kernelSo`、`function`、workspace、topic 等是否写入 OpDesc。
- kernel type 是否被识别为 custom AICPU。
- 生成 TaskDef 时是否携带 custom AICPU 所需字段。

典型日志/关键词：

- `AicpuCustKernelInfo`
- `ReadOpInfoFromJsonFile`
- `kernelSo`
- `funcName`
- `opKernelLib`
- `OpDesc`
- `TaskDef`
- `ext_info`
- `kernel type`

初步判断：

- 图编译阶段能看到 op，但 runtime 侧找不到 custom kernel，优先查 OpDesc 到 TaskDef 的字段传递。
- kernel type 异常时，优先查 `opKernelLib`、custom 标记和 compiler 对 custom AICPU 的判断逻辑。

### 3. TaskDef / ext_info / kernel cache

图模式下，TaskDef 和 ext_info 是 compiler 到 runtime 的关键桥梁。

需要确认：

- TaskDef 是否携带 custom AICPU task 参数。
- ext_info 是否写入 shape/type、session/kernel 标识等必要信息。
- kernel cache 场景是否生成稳定的 session id 和 kernel id。
- device 侧读取字段与 compiler 侧写入字段是否一致。

典型日志/关键词：

- `kernel cache`
- `session info`
- `SessionInfo`
- `GenerateUniqueSessionId`
- `GenerateUniqueKernelId`
- `TaskDef`
- `ext_info`

初步判断：

- cache 不命中、重复执行无法复用、session 相关异常，优先查 TaskDef/ext_info。
- 只在图模式出现，单接口不复现时，更偏 GE compiler/runtime 链路。

### 4. 模型加载与 custom kernel 绑定

模型加载阶段需要把 custom kernel 产物绑定到 runtime 可执行结构。

需要确认：

- 模型加载时是否建立 custom kernel 与 op 的映射。
- custom kernel bin 是否绑定到 OpDesc 或等价 runtime 结构。
- custom kernel store 是否能按 key 取到目标 kernel。
- 缓存、加载、清理流程是否一致。

典型日志/关键词：

- `BuildKernelSoToOpNameMap`
- `LoadCustAICPUKernelBinToOpDesc`
- `GetCustAICPUKernel`
- `OP_EXTATTR_CUSTAICPU_KERNEL`
- `custom kernel store`

初步判断：

- compiler 产物看起来完整，但模型加载后执行侧找不到，优先查模型加载和 custom kernel store。

### 5. GE runtime load / launch

runtime 负责实际加载 custom so 并 launch custom AICPU kernel。

需要确认：

- runtime 是否进入 `CUST_AI_CPU` 或 custom AICPU 分支。
- custom so 是否加载成功。
- function 是否绑定成功。
- launch args、IO 地址、stream/task 标识是否正确。
- 执行结束或模型释放时是否清理资源。

典型日志/关键词：

- `LoadCustAicpuSo`
- `LaunchCustAicpuSo`
- `CUST_AI_CPU`
- `RT_KERNEL_CUSTOM_AICPU`
- `rtAicpuKernelLaunch`
- `rtAicpuKernelLaunchExWithArgs`
- `launch aicpu cust kernel`
- `ClearAicpuCustKernel`

初步判断：

- runtime 日志显示 custom so load/launch 异常，优先查 GE runtime。
- 如果问题描述明确是图模式、模型加载或 runtime launch 失败，不应先归因到 aclnn L2 op_api。

### 6. DFX / dump / cache

DFX 侧通常不是算子实现问题，而是任务标识和索引是否一致。

需要确认：

- launch 阶段记录的 `stream_id`、`task_id`、`flip_task_id`。
- dump manager 使用的任务索引 key。
- custom dump 上报的 stream/task 标识。
- dump 配置是否覆盖目标 op。
- kernel cache 所需 session/kernel 信息是否在 TaskDef/ext_info 中完整。

典型日志/关键词：

- `DumpOpInfo`
- `DoCustDatadumpTask`
- `begin cust data dump`
- `task required to dump does not exist`
- `stream_id`
- `task_id`
- `flip_task_id`
- `dump task key`
- `kernel cache`
- `SessionInfo`

初步判断：

- dump 文件缺失但执行已发生，优先查 dump task key 与 custom dump 上报标识是否一致。
- kernel cache 不命中，优先查 TaskDef/ext_info 中的 session/kernel 信息。

## 典型问题分析

| 现象 | 优先定界 | 常见根因模式 | 建议定位 |
|---|---|---|---|
| custom AICPU 安装后 GE 图模式不识别 | custom 包输入 / GE compiler | json 字段缺失、so 名称不一致、custom 信息未被 compiler 读取。 | custom OPP 目录、custom json、kernel so、GE compiler custom info 读取。 |
| 图编译后 runtime 找不到 custom kernel | GE compiler -> GE runtime 传递 | OpDesc、TaskDef 或 ext_info 未携带 custom kernel 信息。 | OpDesc 属性、TaskDef 字段、custom kernel store。 |
| runtime custom so 加载失败 | GE runtime load/launch | custom kernel bin 未绑定、so 路径错误、function 名不一致。 | LoadCustAicpuSo、LaunchCustAicpuSo、CUST_AI_CPU 分支。 |
| kernel cache 不命中 | TaskDef/ext_info session 信息 | 图编译阶段未写入或 runtime 未读取 session/kernel 标识。 | SessionInfo、GenerateUniqueSessionId、GenerateUniqueKernelId、ext_info。 |
| dump 文件不存在 | DFX dump task key | dump manager 使用的 key 与 custom dump 上报 stream/task 标识不一致。 | stream_id、task_id、flip_task_id、dump task key、dump 配置。 |

## 定界优先级

1. 先判断问题是否发生在 GE 图模式、模型加载、runtime launch 或 DFX 阶段。
2. 如果是安装包内容缺失，先回到 custom package 交付件。
3. 如果是图编译字段缺失，查 GE compiler 信息挂载。
4. 如果是执行阶段 load/launch 失败，查 GE runtime。
5. 如果是 dump/cache 问题，查 DFX 标识和 TaskDef/ext_info。
6. 如果问题集中在 aclnn 接口内部 dtype/optional/nullptr/l0op，应转到 aclnn cust AICPU 知识地图。

## 输出模板

```text
领域：GE custom AICPU
子流程：<custom package / GE compiler / TaskDef-ext_info / GE runtime / DFX dump-cache>
责任模块：<ops-* / ge compiler / ge runtime / DFX>
初步结论：<一句话说明最可能卡在哪个流程点>
根因候选：
1. <候选根因，置信度>
2. <候选根因，置信度，可选>
证据：<来自问题描述或日志的证据>
建议定位：<优先查看的产物、配置、函数或日志>
需要补充的信息：<缺少时列出>
```
