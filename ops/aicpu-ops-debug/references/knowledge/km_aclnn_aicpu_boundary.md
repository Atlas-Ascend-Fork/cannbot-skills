# aclnn Cust AICPU 问题定界知识地图

## 使用目标

本文件用于定位 `aclnn cust AICPU` 相关问题。输入是一段问题描述或日志，输出应能初步判断问题落在 aclnn op_api、opbase AICPU task、custom registry、opapi 打包、dtype/SOC/文档契约，还是精度性能归因。

本文件为自包含的问题定位参考资料，可供人工排查或工具辅助定界使用。

## 适用范围

优先使用本文件的场景：

- aclnn 接口功能失败、参数校验失败、workspace 或 executor 构造异常。
- 输入输出 dtype、shape、format、可选输入、可选输出处理异常。
- AICPU task 参数构造、custom registry、custom json 读取、custom so/function 绑定异常。
- 内部调用 l0op/AICPU 后出现空指针、coredump、精度或性能问题。
- 上层框架调用 aclnn 接口时找不到 libopapi 符号。
- 新 SOC、新 dtype、头文件或资料支持边界不清。

不优先使用本文件的场景：

- GE 图模式 custom AICPU 算子无法被图编译发现、加载或 launch。
- GE runtime dump/cache/session info 问题。

## 总体流程

```mermaid
flowchart LR
  A["用户调用 aclnn 接口"] --> B["op_api 参数检查"]
  B --> C["dtype/shape/format 适配"]
  C --> D["可选输入输出处理"]
  D --> E["中间 tensor 构造"]
  E --> F["l0op/AICPU 调用"]
  F --> G["opbase AICPU task 参数构造"]
  G --> H["custom registry / custom so/function"]
  H --> I["执行与输出处理"]
  I --> J["精度、稳定性、性能验证"]
  B --> K["opapi 打包与符号导出"]
  B --> L["SOC / docs / header 契约"]
```

## 模块介绍

| 模块 | 主要职责 | 典型问题方向 | 关键定位对象 |
|---|---|---|---|
| ops-* op_api | 承载 aclnn 接口实现、输入输出检查、dtype/shape/format 适配、中间 tensor 构造和底层调用。 | dtype 未统一、可选输出处理错误、中间 tensor 未校验、底层调用契约不匹配。 | op_api、GetWorkspaceSize、Executor、Cast、Contiguous、ViewCopy、l0op 调用点。 |
| opbase AICPU task | 承载 AICPU task 参数拼接、可选输入占位、args/ext info、custom registry 查询和 function 绑定。 | 可选输入空指针导致参数错位、custom registry 未命中、AICPU task 参数构造异常。 | AppendTensor、ConvertToTensor、args、ext_info、IO 地址、dynamic shape。 |
| custom OPP / registry | 承载 custom json 读取、custom op 信息注册、custom so/function 推导。 | 环境变量未设置、custom json 未读取、vendor 后缀被过滤、so/function 绑定失败。 | ASCEND_CUSTOM_OPP_PATH、cust_aicpu_kernel.json、FillCustOpInfos、custom registry。 |
| opapi packaging | 承载 aclnn 接口进入 libopapi 聚合库或子仓库动态库的构建、打包和符号导出。 | 源码存在但运行期找不到接口、libopapi 缺符号、debug-only 依赖污染。 | op_host CMake、add_modules_sources、ACLNNTYPE aclnn、libopapi*.so、符号表。 |
| docs / header | 承载接口对外契约，包括 dtype/SOC 支持、确定性实现说明、头文件注释和开发资料。 | 支持矩阵缺失、头文件注释不完整、资料与代码支持边界不一致。 | dtype support list、op_api_list、接口头文件、开发资料。 |
| AICPU math/runtime dependency | 承载底层数学库、平台能力、并行策略、复杂数实现和依赖版本。 | 精度差异、平台差异、complex 支持问题、性能劣化。 | Eigen、TensorFlow、LAPACK、SIMD、AICPU 核数、依赖版本。 |

## 关键流程点

### 1. aclnn 接口入口与调用阶段

先判断问题发生在接口入口、workspace/executor 构造，还是执行阶段。

需要确认：

- 问题描述是否包含 aclnn 接口名或上层框架调用。
- 是否发生在 `GetWorkspaceSize`、executor 创建、Run 或输出处理阶段。
- 是否为接口找不到、参数校验失败、执行 coredump、精度性能异常。

典型日志/关键词：

- `aclnn`
- `GetWorkspaceSize`
- `Executor`
- `workspace`
- `Run`
- `input`
- `output`

初步判断：

- 接口压根找不到，优先查 opapi 打包与符号导出。
- 接口进入后参数失败，优先查 L2 op_api 参数和契约处理。
- 执行中 coredump 或精度性能异常，优先查中间 tensor、底层调用和 AICPU 依赖。

### 2. L2 op_api 参数和契约处理

L2 op_api 是 aclnn 问题最常见的定界位置。

需要确认：

- 输入输出 dtype/shape/format 是否满足底层算子契约。
- 输入输出 dtype 不一致时是否做 promote/cast。
- 可选输入为空时是否保持参数位置稳定。
- 可选输出不需要时是否允许 nullable。
- 中间 tensor、tuple/list 输出、Cast/Contiguous/l0op 返回值是否校验。

典型日志/关键词：

- `dtype`
- `input`
- `output`
- `Normal match check params failed`
- `RunCpuKernel`
- `PromoteType`
- `Cast`
- `optional input`
- `optional output`
- `nullable output`
- `CHECK_RET`
- `nullptr`
- `SIGSEGV`
- `coredump`
- `alloc out tensor failed`

初步判断：

- 参数匹配失败且涉及 dtype 组合，优先查 dtype 统一。
- 多可选输入导致结果错乱，优先查输入占位和默认 dtype。
- 多接口共用底层接口但输出需求不同，优先查可选输出保护。
- fuzz、多线程、coredump 落在 L2/l0op 附近，优先查返回值和中间 tensor 生命周期。

### 3. opbase AICPU task 与 custom registry

aclnn cust AICPU 需要 opbase 读取 custom json、维护 registry，并构造稳定的 AICPU task 参数。

需要确认：

- `ASCEND_CUSTOM_OPP_PATH` 是否设置且指向安装后的 custom OPP。
- custom json 是否存在并被读取解析。
- custom OPP vendor 后缀是否被准入策略接受。
- custom registry 是否命中目标 opType。
- nullptr 可选输入是否生成占位。
- args、IO 地址、ext info、动态 shape 信息是否一致。

典型日志/关键词：

- `ASCEND_CUSTOM_OPP_PATH`
- `Custom operator environment variable`
- `CustJsonLoadAndParse`
- `ReadCustOpInfoFromJsonFile`
- `ParseCustOpInfo`
- `FillCustOpInfos`
- `suffix`
- `customer white list`
- `blacklist`
- `skip to insert customer ops info`
- `custom registry`
- `AppendTensor`
- `ConvertToTensor`

初步判断：

- custom 流程没进入，优先查 `ASCEND_CUSTOM_OPP_PATH`、custom json 和目录结构。
- 新 vendor 或非标准 vendor 不生效，优先查 vendor 后缀准入。
- 多可选输入为空导致参数错位，优先查 opbase 参数拼接和占位。

### 4. opapi 打包与符号导出

如果接口调用前就提示找不到 aclnn 接口，通常不是 L2 逻辑问题，而是打包或符号导出问题。

需要确认：

- op_host 构建配置是否声明 aclnn 接口类型。
- 聚合库或子仓动态库是否包含接口符号。
- debug/test-only 依赖是否进入发布包。

典型日志/关键词：

- `not in libopapi.so`
- `libopapi.so not found`
- `GetWorkspaceSize`
- `找不到aclnn接口`
- `add_modules_sources`
- `ACLNNTYPE aclnn`
- `symbol lookup error`
- `undefined symbol`
- `debug包`
- `非debug包正常`
- `test-only`
- `fault injection`

初步判断：

- 源码存在但运行期找不到接口，优先查 op_host CMake 和 libopapi 符号。
- 只有 debug 包异常而 release 包正常，优先查 debug-only 依赖和开源边界。

### 5. SOC、dtype、文档与头文件契约

有些问题不是运行失败，而是能力边界声明不清。

需要确认：

- 新 SOC 或新产品形态是否补齐 dtype 支持。
- dtype support list 是否与接口实际能力一致。
- 头文件注释、开发资料和实现支持矩阵是否同步。
- 问题是否只是资料缺失，而非实现缺陷。

典型日志/关键词：

- `A5`
- `950`
- `not implemented for`
- `dtype support list`
- `GetDtypeSupportListBySocVersion`
- `op_api_list.md`
- `头文件`
- `接口注释`
- `BF16`
- `bf16`
- `支持矩阵`

初步判断：

- 新 SOC 上 dtype 不支持，优先查分 SOC dtype support list。
- 没有运行失败但用户质疑能力声明，优先定界为 docs/header 契约同步。

### 6. 精度、复杂数与性能归因

精度和性能类问题要避免直接判定为代码 bug。

需要确认：

- 对标库、硬件平台、dtype、shape、依赖版本和运行形态。
- 是否只在 ARM/EVB、特定 SOC、complex 类型、特定 shape 下复现。
- 是否涉及 Eigen、TensorFlow、LAPACK、SIMD、向量化、AICPU 核数或依赖版本变化。

典型日志/关键词：

- `complex64`
- `complex128`
- `complex -> int`
- `Eigen`
- `LAPACK`
- `TensorFlow`
- `SIMD`
- `EIGEN_VECTORIZE`
- `overflow`
- `vector`
- `AicpuTaskSpace`
- `性能劣化`
- `A5`
- `A2`
- `910B`
- `broadcast`
- `aicpu核数`
- `并行`

初步判断：

- 特定平台或特定 dtype 才复现，先查平台和数学库差异。
- complex 类型问题要区分底层库行为差异和软件实现缺陷。
- 性能劣化要先拆硬件差异、依赖版本变化和算子实现回归。

## 典型问题分析

| 现象 | 优先定界 | 常见根因模式 | 建议定位 |
|---|---|---|---|
| aclnn 接口输入输出 dtype 不一致，底层算子参数校验失败 | L2 op_api dtype 统一 | L2 调用底层 AICPU/l0op 前未统一参与计算 tensor 的 dtype。 | PromoteType、Cast、底层 l0op/AICPU 调用点。 |
| 多个可选输入为空后结果错乱或精度异常 | opbase AICPU task 参数处理 | nullptr 可选输入未生成稳定占位，导致后续参数位置错乱。 | AppendTensor、ConvertToTensor、args 构造。 |
| fuzz 或多线程 coredump | L2 稳定性与空指针防护 | 中间 tensor、Cast/Contiguous/l0op 返回值未做 ret/nullptr 校验。 | CHECK_RET、tensor 分配、tuple/list 输出逐元素校验。 |
| 上层调用找不到 aclnn 接口 | opapi 打包与符号导出 | op_host CMake 或打包配置未把 aclnn 接口纳入 libopapi 目标。 | add_modules_sources、ACLNNTYPE aclnn、libopapi*.so 符号表。 |
| custom 流程未进入或 registry 未命中 | custom OPP / registry | ASCEND_CUSTOM_OPP_PATH 缺失、目录结构错误、vendor 后缀被过滤。 | 环境变量、cust_aicpu_kernel.json、FillCustOpInfos。 |
| 新 SOC 或 dtype 不支持 | SOC 支持矩阵 | dtype support list 或文档矩阵未随新芯片同步。 | GetDtypeSupportListBySocVersion、docs/header。 |
| complex 精度差异或性能劣化 | 精度/性能归因 | 数学库、SIMD、依赖版本、硬件核数或并行策略差异。 | 对标库、shape、平台、Eigen/TensorFlow/LAPACK、性能日志。 |

## 定界优先级

1. 接口找不到：先查 opapi 打包与符号导出。
2. custom 流程没进入：先查 custom OPP、环境变量、registry。
3. 参数校验失败：先查 L2 dtype/shape/format 和底层调用契约。
4. 可选输入输出异常：先查 opbase task 参数拼接或 L2 nullable 输出处理。
5. coredump：先查 L2 中间 tensor 和返回值空指针防护。
6. dtype/SOC/资料问题：先查支持矩阵、头文件和文档。
7. 精度/性能问题：先做平台、数学库、依赖版本和硬件能力归因。
8. 如果问题发生在 GE 图模式模型加载、TaskDef、runtime launch、dump/cache，应转到 GE custom AICPU 知识地图。

## 输出模板

```text
领域：aclnn cust AICPU
子流程：<op_api / opbase task / custom registry / opapi packaging / docs-header / precision-performance>
责任模块：<ops-* / opbase / opapi packaging / docs-header / AICPU dependency>
初步结论：<一句话说明最可能卡在哪个流程点>
根因候选：
1. <候选根因，置信度>
2. <候选根因，置信度，可选>
证据：<来自问题描述或日志的证据>
建议定位：<优先查看的产物、配置、函数或日志>
需要补充的信息：<缺少时列出>
```
