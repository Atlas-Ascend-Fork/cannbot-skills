# 符号化调用链、源码定位与证据采集

源码根目录：`compiler/graph/optimize/symbolic/`（下称 `symbolic/`）。

## 1. 两个入口

### 1.1 编译期 / Autofuse 路径

`compiler/graph/optimize/autofuse/autofuse_optimize.cc`

```text
AutofuseOptimize::Run
  ├─ PreProcess                     // AutofuseOptimize_Entry dump
  ├─ SymbolicShapeSymbolizer::Symbolize(graph, inputs)
  ├─ SymbolicInfoPreProcessor::Run  // 条件消除、if/case 剪枝、partitioncall 展开
  ├─ AutoFusePass::Run
  │    ├─ PreProcess
  │    ├─ SymbolicShapeInference::Infer
  │    └─ 融合 / lowering
  └─ SymbolicInfoPostProcessor::Run // guard 代码生成，编译 guard_check.so
```

`AutoFusePass::Run` 内 `SymbolicShapeInference::Infer` 是逐节点推导主循环。

### 1.2 JIT 路径

`api/session/jit_execution/utils/jit_infer_utils.cc`

```text
JitInferUtils::InferGraphAndGetInferredNodes
  ├─ SymbolicShapeSymbolizer::Symbolize
  ├─ SymbolicShapeInference::Infer
  ├─ ClassifyNodes          // 按 SymbolicDescAttr 是否存在区分 inferred / uninferred
  ├─ PropagatePullable      // 打印节点被拉入 EP 的原因
  └─ DeleteNodesWithoutParentNode / ClearInferredNodesWithAllDataNodes
```

JIT 侧判断“节点是否推导成功”的唯一依据是：**任一输出描述上有 `SymbolicDescAttr`**（`jit_infer_utils.cc` 的 `IsUnInferredNode`）。输出没有该属性就是 uninferred，会被切到下一张图。

关键日志：

- `[...][...] pulled into current EP, reason: no lowering registered`
- `[...][...] pulled into current EP, reason: no callback registered (no compute and no infer)`
- `[...][...] pulled into current EP, reason: value dependency unsuppliable`
- `[...][...] may be the breakpoint.`

## 2. 逐节点推导顺序

`symbolic/infer_symbolic_shape/symbolic_shape_inference.cc` → `InferOneNode`：

```text
Data / NetOutput         → 跳过
IsSupportInfer 校验       → 失败：Check support infer symbol shape failed (UNSUPPORTED)
ClearOutputSymbol        → 清残留
FindCustomInferSymbolFunc
  ├─ 有自定义 SymbolicInferOp → DoCustomInferAndUpdate
  └─ 否：
      ├─ DoComputeAndUpdate    // SymbolicKernelFactory（值计算）
      │     └─ UNSUPPORTED → DoInferShapeAndUpdate（Shape 推导）
      │                          └─ UNSUPPORTED → UseStaticShapeIfWeCan
      └─ 成功后 PrintSymbolShapeInfo
UpdateSymbolShapeAndDtypeToPeerInputs  // 把输出符号属性同步给对端输入
```

因此：

- 值计算失败是**正常回退**，不代表算子没有符号化能力。
- Shape 推导失败后还有静态兜底；静态兜底也失败（动态 shape）才是“节点无符号”。
- 每个节点头部用 `GuardDfxContext("node name:... node type:...")` 标注，guard 的 `dfx` 字段能反查节点。

### 2.0 阶段快照日志（PrintSymbolShapeInfo）

仅当 GE 模块为 debug（`IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)`）时输出。每行由 `DebugInOutSymbolInfo` 同时打印 `Input symbolic info` 和 `Output symbolic info`，格式：

```text
<stage> op_desc[<node>] Input symbolic info: {IN[0] {origin:origin symbol shape: [s0,3], symbolic value: [s0]}. } Output symbolic info: {OUT[0] {origin:origin symbol shape: [s0,3], symbolic value: None}. }
```

| 阶段 | 调用位置 | 时机 | 阅读要点 |
|---|---|---|---|
| `Before_Infer_Symbol` | `symbolic_shape_inference.cc:666` | 清空输出、恢复 IR 定义后，推导前 | 输出已被 `ClearOutputSymbol`，重点看输入是否带 Value |
| `After_Compute_Symbol` | :441 | 符号值计算成功后 | 输入 + 输出；可确认值是否成功写回 |
| `After_Custom_Infer_Symbol` | :489 | 自定义推导成功后 | 输入 + 输出 |
| `After_Infer_Symbol_Static` | :513 | 静态 Shape 兜底成功后 | 输出通常只有 Shape，没有 Value |
| `After_Infer_Symbol` | :552 | 符号 Shape 推导成功后 | 输入 + 输出；Shape 有值但 `symbolic value: None` 说明值未传播 |

`After_*` 阶段默认还会执行输出 rank 一致性检查，不匹配时紧跟 `Symbol_DimNum_Check` 告警。

使用方式：

1. 取同一节点的 `Before` 输入与最后一个 `After_*` 输出做对比。
2. 若输入有 `symbolic value: [..]`、输出是 `symbolic value: None`，该节点就是把值链断掉的节点。
3. 只看到 `Before` 而没有对应 `After_*`，说明该节点在对应阶段失败或提前返回。
4. 批量汇总：`python3 scripts/stage_log_summary.py <log> [--node <name>] [--break-only]`。

## 2.1 值依赖与值传播

SymbolicValue 的传播是独立于 Shape 的一条链，断链后 Shape 仍可能推导成功：

1. **源头准入**：`SymbolicInferUtil::NeedSymbolizeValueDataNode`（`symbolic_infer_util.cc:104`）决定 Data 是否建立 SymbolicValue。条件是“直连消费者声明值依赖”或“直连消费者注册了值 kernel 且 Data 为整型、静态 Shape”。它只看 Data 的**直接消费者**，因此多级链路要求中间每个算子都有值 kernel。
2. **值计算输入**：`GetInputSymbolTensorHolderCompute` 先取常量，再取输入描述上的 `SymbolicDescAttr`；没有值就放入 `nullptr`。
3. **输出写回**：值计算成功时 `UpdateOpDescOutShape` 写入完整 `SymbolTensor`（Shape + Value）；Shape 推导成功时只写 dims（`SetSymbolDims`），**不写 Value**。
4. **下游消费**：值依赖算子的 Shape 推导通过 `GetInputSymbolTensor` 读值；指针为空或 `!HasValue()` 时返回 `UNSUPPORTED` 或触发 `GE_UNSUPPORTED_IF_NULL`。
5. **断链后果**：`Data -> OpsA -> OpsB -> Reshape` 中若 OpsA 值计算失败，OpsA 输出仍有 Shape 但无 Value；OpsB 值计算随之失败，Reshape 读到无值 shape 输入而推导失败。根因是 **OpsA**，Reshape 是级联受害者。

debug 日志里的值状态格式：

```text
origin symbol shape: [s0,3], symbolic value: None
origin symbol shape: [s0,3], symbolic value: [s0, s1, ...]
```

定位工具：

```bash
# 只传一个目标阶段的 dump（如 AutoFuser_AfterPreprocess），不要传多个阶段文件
python3 scripts/trace_value_chain.py ge_proto_00012_AutoFuser_AfterPreprocess.txt \
  --node Reshape_1 --input 1 --kind both --log ge_compiler.log
```

脚本对 Shape / Value 两个通道分别按“输出缺失且所有有效输入都有该通道 → BREAK”“输出缺失且存在输入缺失 → CASCADE”向上回溯，直接给出第一个断点；`--kind shape|value` 只看单通道。`trace_value_chain.py` 只接受一个 dump 文件；`parse_symbolic_dump.py` 虽支持多文件但会按文件独立输出，不要为了回溯把不同阶段文件合并。

## 3. 数据落在哪里

### 3.1 节点级：`SymbolicDescAttr`

定义：`inc/graph_metadef/graph/attribute_group/attr_group_symbolic_desc.h`

- 挂在 `OpDesc` 的输出 `GeTensorDesc` 的 attr group 上。
- 内容：`symbolic_tensor` 的 `OriginSymbolShape`（每维一个 `Expression`）和可选 `SymbolicValue`（逐元素 `Expression`）。
- 序列化到 dump：`attr_groups { attr_group_def { tensor_attr_group { origin_symbol_shape: "..." symbolic_value: "..." } } }`。

### 3.2 图级：`ShapeEnvAttr`

定义：`inc/graph_metadef/graph/attribute_group/attr_group_shape_env.h`

- 挂在根图上，保存符号表、替换、guard/断言：
  - `symbol_check_infos`：普通 guard
  - `symbol_assert_infos`：强约束
  - 每条包含 `expr`、`file`、`line`、`dfx`（产生 guard 的节点信息）
- 序列化到 dump：`attr_groups { attr_group_def { shape_env_attr_group { ... symbol_check_infos { expr: ... dfx: ... } } } }`。

### 3.3 guard 代码

`symbolic/codegen/guard_codegen.cc`

- 把 `ShapeEnvAttr` 中的表达式生成 C++ 源码并编译为 `libguard_check.so`。
- `GuardCheckFunc` 在运行期由 `api/session/jit_execution/exe_points/guarded_execution_point.cc` 加载调用。
- 失败匹配打印 `GuardMiss reason: <失败表达式>`；JIT 加载前自检失败打印 `Guard self-check failed before loading model`。

## 4. 关键源码锚点

| 关注点 | 文件 |
|---|---|
| 推导主循环 / 回退链 | `symbolic/infer_symbolic_shape/symbolic_shape_inference.cc` |
| 输入 Shape/Value 符号化 | `symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.cc` |
| 预处理（条件消除等） | `symbolic/infer_symbolic_shape/symbolic_info_pre_processor.cc` |
| 后处理（guard 代码生成） | `symbolic/infer_symbolic_shape/symbolic_info_post_processor.cc` |
| 符号 Shape 推导实现 | `symbolic/infer_symbolic_shape/infer/*.cc` |
| 符号值计算实现 | `symbolic/symbolic_kernel/*.cc` |
| kernel 注册表 | `symbolic/symbolic_kernel_factory.{h,cc}` |
| 计算上下文 | `symbolic/symbol_compute_context.h` |
| 工具宏 / 常量 | `symbolic/infer_symbolic_shape/symbolic_infer_util.h` |
| guard 生成 | `symbolic/codegen/guard_codegen.cc` |
| JIT 分类 | `api/session/jit_execution/utils/jit_infer_utils.cc` |
| 运行期 guard 调用 | `api/session/jit_execution/exe_points/guarded_execution_point.cc` |

常用定位命令：

```bash
# 某个算子的符号 Shape 推导
rg -n "IMPL_OP_INFER_SYMBOL_SHAPE_INNER\(<OpType>\)" compiler/graph/optimize/symbolic
rg -n "<OpType>" compiler/graph/optimize/symbolic/infer_symbolic_shape/infer

# 某个算子的符号值计算
rg -n "REGISTER_SYMBOLIC_KERNEL\(<OpType>" compiler/graph/optimize/symbolic
rg -n "<OpType>" compiler/graph/optimize/symbolic/symbolic_kernel

# 注册与调用
rg -n "GetOpImpl\(|SymbolicKernelFactory::GetInstance\(\)" compiler/graph/optimize/symbolic
```

## 5. 采集方法

### 5.1 日志

- atc：`atc --log=debug ...`（需要节点前后符号信息时必须是 debug）。
- plog：`export ASCEND_GLOBAL_LOG_LEVEL=0`（debug）、`export ASCEND_SLOG_PRINT_TO_STDOUT=1`，并在 `$ASCEND_PROCESS_LOG_PATH` 下取 plog。
- `PrintSymbolShapeInfo` 只在 GE 模块 debug 级别输出，关键字：`Before_Infer_Symbol`、`After_Infer_Symbol`、`After_Compute_Symbol`、`After_Infer_Symbol_Static`、`After_Custom_Infer_Symbol`。
- 先按 `references/failure-signatures.md` 检索，再围绕根因节点上下 50 行看完整降级链。

### 5.2 图 dump

```bash
export DUMP_GE_GRAPH=2                 # 1=ALL，2=WITH_OUT_DATA；至少 2 保留完整属性
export DUMP_GRAPH_LEVEL=1              # 必需：避免白名单过滤掉 Autofuser_AfterSymbolicInferPreProcess
export DUMP_GRAPH_PATH=/tmp/ge_dump
```

- 产物：`ge_proto_*.txt`，文件名含阶段后缀，例如 `Autofuser_AfterSymbolicInferPreProcess`、`AutoFuser_AfterPreprocess`、`AutofuseOptimize_Exit`。确认文件内包含 `tensor_attr_group` / `shape_env_attr_group`，否则说明属性被过滤。
- 符号化阶段的 dump 不在默认白名单里，必须显式设置 `DUMP_GRAPH_LEVEL=1` 或按关键字指定。

### 5.3 dump 解析

```bash
python3 scripts/parse_symbolic_dump.py /tmp/ge_dump/ge_proto_*.txt
```

输出每个节点的符号 Shape、SymbolicValue，以及图级 guard 表达式与 `dfx`。若 dump 被存成 `.pbtxt` 或单行文本，先用 protoc 或文本工具格式化再解析。

### 5.4 guard 产物

- 编译日志中的 `To compile guard_check.so, command: ...` 给出生成源码和编译命令。
- 编译失败时按该命令手动重跑，查看编译器错误。
- 运行期只拿到 `libguard_check.so` 时，用 `strings` 或反编译定位 `GuardCheckFunc` 中的表达式；`GuardMiss reason` 已直接给出失败条件。

## 6. 证据与环境核对清单

- [ ] 日志时间戳与本次编译/运行一致，不是旧文件
- [ ] 日志级别足以看到 info 以上；需要前后符号时是 debug
- [ ] dump 中有 `tensor_attr_group`，说明属性没有被结构简化掉
- [ ] 确认走的是 Autofuse/JIT 路径（日志有 `AutofuseOptimize` / `JitInferUtils`）
- [ ] 记录 CANN 版本、仓库 `git log -1`、目标芯片
- [ ] 区分编译期失败与运行期 `GuardMiss`
