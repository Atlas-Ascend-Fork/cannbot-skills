# CATLASS DSL implementation 路由

工程执行时，仅当 workflow 中当前模板满足 `stage=implementation`，且算子级
`implementation_language=catlass_dsl` 时读取本文件。CATLASS DSL 与其他实现语言共用六阶段状态机、
冻结接口、唯一 CPU 标杆和 validation 准出，不进入独立 DSL design、develop 或 bench 工作流。

仅咨询实现方法时可按已明确的 DSL 语言读取，不据此初始化工程或推进阶段。

## 资料路由

从已确认的知识仓根目录直接读取 `knowledge/ops/catlass/guides/implementation/catlass_dsl/references.json`，
按主开发流程的“开发资料读取”，用当前 Stage 的任务、关键词和执行域定位 API 与示例。
DSL 目录不设置 TLA／非 TLA 分类。
该目录帮助定位下面第 1、2 步的资料，保留原有查证顺序。

实现每个独立 API 组合时严格按以下顺序查询；资料只能提供候选写法和已知边界，不能替代当前算子的
构建、设备启动和精度验证。

### 1. 同版本官方 API 文档

首先读取与正式编译、运行环境相同 CATLASS checkout 中的：

```text
<CATLASS_ROOT>/python/tla_dsl/docs/zh/api/index.md
<CATLASS_ROOT>/python/tla_dsl/docs/zh/api/quick_reference.md
```

从 `quick_reference.md` 按当前任务及 Host、Kernel、Cube、Vector、SIMD、SIMT 执行上下文选择 API，
再打开具体 API 条目，完整读取签名、调用上下文、约束、代码片段和源码链接。
[GitCode master API 索引](https://gitcode.com/cann/catlass/blob/master/python/tla_dsl/docs/zh/api/index.md)
只用于发现入口；与目标 checkout 版本不一致时只能作为候选，不能覆盖目标版本的源码和编译器行为。

### 2. 同版本官方 examples

先查 `references.json` 中的 `api_example`，需要完整调用时再看 `operator_example` 和配套 README。
索引未命中，或样例未展示所需功能时，从目标版本的 CATLASS 仓库根目录搜索全仓 README 和源码。
先搜功能词，再用 API 名、布局或参数名补搜。例如查“右矩阵转置”可用 `git grep -il -e ColumnMajor -e --layout-b`。
定位到 DSL 样例的实际调用后，核对执行域、地址空间、layout、dtype 和 rank。
[GitCode master examples](https://gitcode.com/cann/catlass/tree/master/examples/python/tla_dsl) 和 `experimental` 下的代码仅供参考。

### 3. Ascend 950 上板证据

按当前方案的 API 组合、执行域、地址空间、layout、dtype、逻辑 shape、物理容量和同步消费者，核对
同一知识仓的 `knowledge/ops/catlass/guides/implementation/catlass_dsl/ascend950_validated_combinations.md`，
从根目录按此路径直接读取；缺失时先修复依赖，不换用另一工作流的 `knowledge/ops/catlass-dsl/`。
完整读取其中的实现边界与证据；精确命中时复用该组合结论，
不再重复基础探针，但仍须运行当前算子的 focused test。未命中只表示现有上板证据
没有覆盖该组合，不表示当前版本不支持。

### 4. 同版本 API 源码

仅当同版本官方文档、具体 API 条目和 examples 未覆盖所需写法，或编译器行为与资料冲突时，才检查
同版本 API 源码和 docstring。

### 5. 最小探针

只有官方 API 文档、examples、已有上板证据和同版本源码仍未覆盖实际组合，或任一组合条件仍不明确时，
才按主 [04 算子开发](../../../SKILL.md) 的 Stage 内快速开发和最小探针规则建立独立探针。DSL 探针必须
使用与正式方案一致的 CATLASS 版本和关键组合条件，并在 `docs/implementation/<模板ID>/current.md` 记录问题、版本、结论及其
对正式实现的影响；不得在公共 Skill 中新增算子特有探针或结果文件。

## 实现边界

- 纯 DSL kernel 使用 `catlass.tla`；不得使用 `tla.extern`、Ascend C 源码字符串、C/C++ 头文件或
  内联 C/C++。
- 要求纯 DSL 或单 kernel 时，计算语义、cast、选择和排序等 device 逻辑不得下沉到 PyTorch、aclnn、
  host 后处理或额外 kernel。
- 保留已验收设计的任务映射、流水、数据生命周期和同步消费者；串行或不完全重叠路径须符合设计记录的适用条件，不能在实现中擅自替换并行方案。
- 按已读取知识核对循环规模、Tensor/SSA 作用域、物理容量和同步消费者等实现边界；不将条件未命中的历史组合视为已验证。
- IR、`dump_mlir`、fake tensor 编译或缓存命中不能替代真实设备启动与精度证据。
- implementation 准出前覆盖关键 dtype、尾块、边界和代表性大 shape；冻结全量精度仍在 validation 执行。

准出时执行公共 `validate_implementation.py` 并指定当前模板；通过后以该模板执行 `implementation_accepted` 进入
模板级 `validation / null`，不得跳转到独立 DSL bench。
