# CATLASS C++ implementation 路由

工程执行时，仅当 workflow 中当前模板满足 `stage=implementation`，且算子级
`implementation_language=catlass_cpp` 时读取本文件。CATLASS C++ 与其他实现语言共用已冻结的
公开接口、唯一 CPU 标杆、设计文档和六阶段状态机。

仅咨询实现方法时可按已明确的 C++ 语言读取，不据此初始化工程或推进阶段。

## 资料路由

从已确认的知识仓根目录直接读取 `knowledge/ops/catlass/guides/implementation/catlass_cpp/catlass_cpp_implementation_guide.md`，
按其「实现规则分发」加载通用规则与 `target_architecture` 对应芯片规则，再按本段查证 API、示例和源码。

从已确认的知识仓根目录直接读取 `knowledge/ops/catlass/guides/implementation/catlass_cpp/references.json`，
按主开发流程的“开发资料读取”，用当前 Stage 的实现任务和关键词定位具体 API、示例文件与符号。

C++ 实现优先使用目标版本的 TLA 接口、组件和样例；目录中 `api_style=tla` 的匹配参考优先读取。
未标记 `api_style` 时核对实际接口，不把通用指南视为某种实现风格。
初次实现仅在目标版本 TLA 不能满足已确认的功能或实现约束时考虑非 TLA，并说明缺口及选择原因。
调优中，06 已有瓶颈证据并登记正式候选时，可比较同架构、同版本下语义等价的非 TLA 实现；先通过精度验证，再按完整调用判断收益，无收益则按候选规则回退。该选择仅适用于 C++，DSL 不作 TLA/非 TLA 区分。
缺少 TLA 样例时继续核对 API 和源码，不能直接据此回退。

先读取实际采用的 C++ API 条目，核对签名、模板参数、目标芯片、layout、dtype 和调用约束，
再查 API 示例；需要组件组装或启动关系时读取完整样例及同目录 README。
文档、样例未覆盖实际组合，或编译行为与资料不一致时，继续核对同版本源码；目录未命中时按
[官方资料路由](#官方资料路由)定向搜索。

缺少现成样例不表示接口不支持，也不能据此缩小已验收的支持范围；仍不明确的组合按主开发流程的
最小探针规则验证。样例用于查证写法，不能替代当前算子的设计、构建和精度验证。

样例和源码中的代码风格与知识仓的 C++ 规则卡冲突时，以保证实现正确、通过构建与精度验收为前提，
按规则卡执行；样例只用于查证 API 用法、参数组合和调用约束，不作为代码风格依据。

## 官方资料路由

从 [CATLASS 官方文档](https://catlass.readthedocs.io/zh-cn/latest/)按当前实现问题进入，只读取相关条目。
下表维护入口与阅读目的；未列出的组件从[官方 API 索引](https://catlass.readthedocs.io/zh-cn/latest/3_API/)查找，
表格不限定支持范围。链接版本与实际使用版本的核对按主开发流程执行。

| 当前需要解决的问题 | 资料入口 | 重点查证 |
|---|---|---|
| 分层职责与组件组装 | [GEMM API](https://catlass.readthedocs.io/zh-cn/latest/3_API/gemm_api/)、[Host 组装](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/02_host_example_assembly/)、[Kernel 开发](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/03_kernel_development/) | 组件关系、参数传递和调用边界 |
| BlockMmad 与 DispatchPolicy | [Block Mmad 开发](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/04_block_mmad_development/)、[Dispatch 策略](https://catlass.readthedocs.io/zh-cn/latest/2_Design/01_kernel_design/03_dispatch_policies/) | 目标架构对应的策略、特化及约束，再定位实际采用的 API 条目 |
| Copy、布局与 Tile | [Tile 开发](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/06_tile_development/)、[API 索引](https://catlass.readthedocs.io/zh-cn/latest/3_API/) | 按实际搬运方向和组件定位接口，核对布局、类型、对齐与容量要求 |
| Epilogue 组合与扩展 | [EVG API](https://catlass.readthedocs.io/zh-cn/latest/3_API/evg_api/)、[EVG 扩展](https://catlass.readthedocs.io/zh-cn/latest/2_Design/03_evg/02_evg_extension/)、[Epilogue 适配与开发](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/07_epilogue_adaptation/) | 先核对目标版本可复用的组件；按实际采用的 EVG 或 Tile/Block 路径查证扩展层级、接口、资源和生命周期 |
| Vector mask 设置与恢复 | [SetVectorMask](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0096.html)、[SetMaskNorm](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0095.html)、[SetMaskCount](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0094.html)、[ResetMask](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0097.html) | 同一 mask 跨多次 Vector 调用复用的适用条件；模式与掩码值设置、计算 API 的 `isSetMask=false`，以及模式恢复和掩码值恢复的不同要求；结合目标版本的产品支持与示例查证 |
| Swizzle 与 Tiling 优化候选 | [Swizzle 策略](https://catlass.readthedocs.io/zh-cn/latest/2_Design/01_kernel_design/02_swizzle/)、[Matmul 优化指引](https://catlass.readthedocs.io/zh-cn/latest/1_Practice/11_matmul_optimization/) | 候选策略及适用条件；收益仍按当前算子的精度与性能验收确认 |
| CANN / Ascend C 基础 API | [昇腾官方 API 入口](https://www.hiascend.com/document/redirect/CannCommercialAscendCApi) | 选择目标 CANN 版本，核对产品支持、签名和约束 |
| 架构与编译分支 | [npu-arch SKILL.md](../../../../npu-arch/SKILL.md)、[硬件参数](../../../../npu-arch/references/npu-hardware-params.md) | arch-token、`__NPU_ARCH__`、条件编译分支、核数与容量上限 |

涉及 Ascend C 基础 API 时，也可在同一知识仓的 `knowledge/ops/ascendc/apis/` 中按 API 名称查找并完整读取
对应文档，核对目标产品和 CANN 版本的适用约束。

## C++ 专属检查

实现前核对组件与已验收设计一致，按
[上表](#官方资料路由)加载当前问题所需资料：

- 需要自定义 Epilogue 时，读取“Epilogue 组合与扩展”条目，按目标版本和实际采用的组件查证扩展契约。
- 连续 Vector 运算考虑复用同一 mask，或实现中已有手动 mask 设置时，读取“Vector mask 设置与恢复”条目；
  核对具体 API、目标芯片和版本是否适用，不将这套调用方式直接套用到所有 TLA 或 Vector 接口。

扩展要求改变公式、数据布局、缓冲或同步且划分不变时，按主开发流程执行 `design_problem` 返回 03，只重新验收受影响模板设计后再实现。
只有模板集合、范围分配或选择规则变化才执行 `template_repartition_required`，重新验收总入口；不能只更新设计文件就继续开发。
完成语言专属检查后返回主 [04 算子开发](../../../SKILL.md)，执行构建、定向精度与公共
`validate_implementation.py`，接口拼装成功不能代替验收。

## 核内共享缓冲的 Mutex

仅在 `ascend950 + catlass_cpp` 的 04 使用。逐切片确认哪些片上缓冲在同一核内由多条流水访问。为每个槽核对实际 MutexID，各参与流水用这个 ID 成对锁定、访问和释放。AIC/AIV 之间的通知单独核对。组件封装同步时沿调用点查本次构建实例化的组件，调用方可直接复用它。

在现有切片实测 JSON 写入 `a5_sync`，例如：

~~~json
{"sites":["src/kernel.hpp#Run:20-36","src/copy.hpp#Transfer:45-68"],"buffers":{"slotId":{"PIPE_MTE2":"panel","PIPE_V":"panel"}}}
~~~

可唯一定位到映射函数时省略 `sites`。需要指定范围或组件时，第一项定位映射定义，其余沿实际调用链定位同步实现，行号从 1 起计。上述源码随构建记入已有 `files`；有条件编译或宏封装时，可绑定本次构建展开的有效源码并定位其符号。每个 ID 对应各流水实际访问的缓冲符号，别名可分别填写。纯算术或仅核间通知可沿用原切片记录。其它切片经核对确无核内共享缓冲，填 `"buffers":{}`。如范围中另有只传递控制信号的核内事件，在 `control_events` 以“文件:行号”说明该行约束的操作；跨核通知无需逐条登记。第一次复用槽位时按已有流程验证生产、消费与归还。
