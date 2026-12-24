# 符号化失败日志签名与分类

本文件是诊断的**判据表**。日志按代码实际输出原样列出，`%s/%zu/%lld` 是格式化占位符，检索时用稳定子串。

源码根目录：`compiler/graph/optimize/symbolic/`（下称 `symbolic/`），JIT 相关在 `api/session/jit_execution/`。

## A. 流程准入

| ID | 日志关键字 | 代码位置 | 含义 | 下一步 |
|---|---|---|---|---|
| A1 | `slice schedule is not enabled, skip symbolic optimization` | `symbolic/infer_symbolic_shape/symbolic_info_pre_processor.cc:39` | 未开启 slice schedule，整条符号化被跳过 | 检查开关/编译选项，不是算子问题 |
| A2 | `does not support slice schedule, skip symbolic optimization` | `symbolic/infer_symbolic_shape/symbolic_info_pre_processor.cc:48` | 当前图不满足符号化条件 | 记录图级条件，确认是否为预期 |

两者都没命中且没有后续日志时，先确认日志级别与本次编译产物，不要直接分析算子。

## B. 输入符号化（`symbolic_shape_symbolizer.cc`）

| ID | 日志关键字 | 代码位置 | 严重性 | 含义与下一步 |
|---|---|---|---|---|
| B1 | `Node[...] is not symbolizable(placeholder shape or rank mismatch), skip symbolization. Please check ge.inputHintShape configuration.` | :72 | 降级 | Data 声明 rank 与运行期输入 rank 不一致，或仍为 placeholder；该输入跳过，下游退回传统推导。先查 `ge.inputHintShape` 与动态 shape 声明 |
| B2 | `The origin/storage shape are different, does not support symbolize yet, data node ...` | :55 | 降级 | Data 的 origin shape 与 storage shape 不同；暂不支持符号化 |
| B3 | `data node number ... not equal graph_inputs.size() ...` | :369 | 硬报错 | 用户输入 Data 数与 `graph_inputs` 不一致；检查构图/输入个数 |
| B4 | `input origin dim value ... is negative` | :457 | 硬报错 | 未配置 hint 的动态维被当作输入实际值；检查 hint/输入 shape |
| B5 | `Data[...] does not support symbolize, output is aipp` | :335 | 降级 | AIPP 输入不符号化 |
| B6 | `SubGraph[...] DataNode[...] is dynamic shape.` | :408 | 硬报错 | 动态分档子图 Data 仍为动态 shape |
| B7 | `The index ... shape dim num between Data node(...) and input tensor(...) are different` | :444 | 硬报错 | rank 不一致断言（旧版本无 B1 准入时会命中） |
| B8 | `Symbolize value unsupported, reason: tensor placement ... is not host` | :177 | 降级 | 输入不在 host，不建立 SymbolicValue；需要值依赖时看 D2/D5 |
| B9 | `node ... tensor data is invalid, will not symbolize` | :182 | 降级 | 输入数据无效，无 SymbolicValue |
| B10 | `... does not support data type ...` / `symbolize value unsupported data type ...` | :186、:241 | 降级 | 值符号化只支持整型和部分列表 dtype；float 常量会走 UNSUPPORTED |
| B11 | `shape size ... is invalid or exceeds value symbolize limit ...` | :193 | 降级 | 超过 `kMaxSymbolizeValueElemNum`（见 `symbolic_infer_util.h`） |
| B12 | `symbolize elem num ... exceeds shape elem num ...` / `hint elem num ... exceeds shape elem num ...` | :207、:256 | 降级 | 数据/hint 元素数超过 Shape 元素数，防护性跳过 |
| B13 | `symbolize input[...] value of node ... from real host data` / `from hint option` | :283、:289 | 信息 | 值符号化成功来源，用于确认是否有 Value |

B1/B2/B5 是**预期降级**：节点仍可走普通/静态推导。真正失败通常表现为后续 C/D 阶段无符号信息。

## C. 符号 Shape 推导（`symbolic_shape_inference.cc` + `infer/*.cc`）

| ID | 日志关键字 | 代码位置 | 严重性 | 含义与下一步 |
|---|---|---|---|---|
| C1 | `Subgraph is not supported Currently.` | :92 | 降级 | 含子图实例的节点不推导 |
| C2 | `symbolic infer shape unsupported: name ... idx = ..., origin format [...] is not equal to format[...]` | :124 | 降级 | 输入 origin/storage format 不一致且 rank>1；新版本会跳过悬空可选输入与 rank<=1 输入 |
| C3 | `Symbolic infershape callback for node ... is not implemented.` | :561 | 降级 | 算子未注册 `IMPL_OP_INFER_SYMBOL_SHAPE_INNER` |
| C4 | `Symbol infer unsupported, node ...` | :548 | 降级 | 推导函数返回 UNSUPPORTED，随后进入静态兜底 |
| C5 | `unsupported assert failed: ...` | `symbolic_infer_util.h:35/44` | 降级 | `GE_UNSUPPORTED_IF_*` 主动降级，冒号后是原因表达式/消息 |
| C6 | `[Call][InferSymbolShapeFunc] failed, op_desc[...], ret[...]` | :546 | 硬报错 | 推导返回非 SUCCESS/UNSUPPORTED（如 PARAM_INVALID） |
| C7 | `op ... Check support infer symbol shape failed.` | :659 | 降级 | `IsSupportInfer` 前置校验失败（子图/format） |
| C8 | `Symbol_DimNum_Check: [Node:...] Symbol shape dim num:... is not equal to shape dim num:...` | :390 | 告警 | 输出符号 rank 与物理 Shape rank 不一致，常见于推导写错维数 |
| C9 | `Custom infer symbol failed, op_desc[...][...], ret[...]` | :486 | 硬报错 | 自定义 `SymbolicInferOp::InferSymbol` 返回错误；`GRAPH_NOT_CHANGED` 视为降级 |
| C10 | `InferOneNode unsupported, node ...` | :700 | 汇总 | 该节点所有符号化路径均未成功；回到具体阶段日志定位 |

### 历史高发根因（定界索引见 `known-issues.md`；完整修复见 `ge-symbolic-op-development/references/historical-defects.md`）

- 符号维度用 `std::equal`/`==`/`static_cast` 整值比较 → 未定值符号抛异常（C6）。
- 动态 `Expression` 强转 `int64_t` / `GetConstValue` 未检查返回值 → 断言或垃圾值。
- axis/perm/shape 等参数非 const 时返回 PARAM_INVALID，而不是 UNSUPPORTED 降级。
- 负 axis 归一化基准错误（按输入 rank 而非输出 rank）。
- 可选输入用 `GetInputSymbolTensor` 而非 `GetOptionalInputSymbolTensor`。
- 动态输入的 IR 输入定义/实例数错误，或 data dependency 索引错误。
- 空 tensor、scalar（rank-0）、零维、除零未防护 → 崩溃或误报错。

## D. 符号值计算（`symbolic_kernel_factory.cc` + `symbolic_kernel/*.cc`）

代码顺序是**先值计算再 Shape 推导**：`DoComputeAndUpdate` 返回 UNSUPPORTED 后才执行 `DoInferShapeAndUpdate`。

| ID | 日志关键字 | 代码位置 | 严重性 | 含义与下一步 |
|---|---|---|---|---|
| D1 | `Cannot find op type ... to do host symbolic compute.` | `symbolic_kernel_factory.cc:22` | 降级 | 算子无符号值 kernel；若下游需要值，是问题根因 |
| D2 | `Symbol compute unsupported, node ...` | `symbolic_shape_inference.cc:437` | 降级 | kernel 返回 UNSUPPORTED；常见于输入无 SymbolicValue、非 const 参数、越界/空 tensor |
| D3 | `[Call][InferSymbolCompute] failed, op_desc[...], ret[...]` | :435 | 硬报错 | kernel 返回错误码 |
| D4 | `Ops host symbolic kernel ... already exist` | `symbolic_kernel_factory.cc:31` | 告警 | 重复注册，先注册者生效；排查是否漏改/重复编译 |
| D5 | 无值但下游 `Symbol compute unsupported` 链 | — | 降级 | 追 B8–B12，确认上游 Data 是否建立 SymbolicValue |
| D6 | 进程 SIGFPE/SIGSEGV，日志停在某 kernel | `symbolic_kernel/*.cc` | 崩溃 | 查空 tensor 除零、负索引/越界、`(size_t)` 回绕、空 vector `begin()` |
| D7 | 无报错但输出 value/顺序错误 | `symbolic_kernel/*.cc` | 静默错误 | 核对 layout、广播方向、stride、输出元素数 |

D1/D2 单独出现不一定是故障；判断依据是**下游是否必须依赖该值**（如 Reshape 的 shape、Gather 的 indices、Slice 的 begin/end、控制流条件）。

## E. Guard 生成与运行期匹配

| ID | 日志关键字 | 代码位置 | 严重性 | 含义与下一步 |
|---|---|---|---|---|
| E1 | `Failed to compile guard_check.so` | `symbolic/codegen/guard_codegen.cc:309` | 硬报错 | guard 代码编译失败；看前面的 `To compile guard_check.so, command:` 与编译器输出 |
| E2 | `Failed to get environment variable ASCEND_OPP_PATH` | `guard_codegen.cc:222` | 硬报错 | 环境缺少 `ASCEND_OPP_PATH` |
| E3 | `GuardMiss reason: ...` | `api/session/jit_execution/exe_points/guarded_execution_point.cc:54` | 运行期降级/重编译 | guard 与实际输入不匹配；reason 直接给出失败的 guard 表达式 |
| E4 | `Guard self-check failed before loading model, instance id: ...` | `api/session/jit_execution/jit_executor.cc:760` | 运行期硬报错 | 编译产物 guard 连本次编译输入都不满足，通常是 guard 生成/归一化缺陷 |
| E5 | 相同输入反复 `PreRun`/`LoadModelOnline`、GEP 数量增长 | `guard_cache.cc`、`jit_executor.cc` | 性能/稳定性 | 怀疑 guard 归一化变号或 guard 未登记（查 `known-issues.md` 对应类别） |

guard 相关判断必须结合 dump 中的 `shape_env_attr_group`：`symbol_check_infos` / `symbol_assert_infos` 的 `expr` 是 guard 表达式，`dfx` 记录产生它的 `node name / node type`，`file/line` 是登记位置。

## F. 值依赖断链（Shape 成功但 Value 缺失）

典型链路：`Data -> OpsA -> OpsB -> Reshape`，Reshape 的 shape 输入需要值。OpsA 符号计算失败但 Shape 推导成功，OpsA 输出只有 Shape 没有 SymbolicValue，值从 OpsA 断开，OpsB 和 Reshape 级联失败。

| ID | 日志/dump 特征 | 代码位置 | 含义 |
|---|---|---|---|
| F1 | `unsupported assert failed: shape_tensor`（也可能是 `input_tensor`/`axes_tensor` 等） | `infer/*.cc` 的 `GE_UNSUPPORTED_IF_NULL` | 值依赖输入指针为空：上游没有提供 SymbolicValue，Shape 推导主动降级 |
| F2 | `Symbol Infer unsupported, get symbolic value is nullptr or empty, node <Reshape>[Reshape]` | `infer_symbolic_shape/infer/reshape.cc:121` | Reshape 的 shape 输入无值 |
| F3 | `Symbol Infer unsupported, get symbolic value is nullptr, node ...` | 各 `infer/*.cc` | 其他值依赖算子（Concat/Reduce/Gather/Pad/Slice 等）缺值 |
| F4 | 阶段行 `Before_Infer_Symbol` / `After_Compute_Symbol` / `After_Custom_Infer_Symbol` / `After_Infer_Symbol_Static` / `After_Infer_Symbol` 中出现 `origin symbol shape: [...], symbolic value: None` | `symbolic_shape_inference.cc:441/489/513/552/666`，格式见 `symbolic_infer_util.cc:177` | debug 快照显示推导前后信息：`Before` 只有输入，`After_*` 有输入+输出；输出 `None` 即无值。对比同一节点输入与输出可定位值断点 |
| F5 | 上游 `Symbol compute unsupported, node <OpsA>[<Type>]` | `symbolic_shape_inference.cc:437` | 值 kernel 返回 UNSUPPORTED；这是断点的直接证据 |
| F6 | 上游 `Cannot find op type <Type> to do host symbolic compute.` | `symbolic_kernel_factory.cc:22` | 该类型没有值 kernel（D1） |
| F7 | Data 节点无 Value，`symbolize input[...] value ...` 未出现 | `symbolic_shape_symbolizer.cc` / `symbolic_infer_util.cc:104` | 源头未值符号化（B8–B12、未满足 `NeedSymbolizeValueDataNode` 准入，或 `ge.inputHintValue`/hint 未配置） |

阶段快照只在 GE 模块 debug 级别输出，每行同时含输入和输出；`Before` 的输出已被清空，`After_*` 才反映本阶段结果：

| 阶段 | 含义 |
|---|---|
| `Before_Infer_Symbol` | 推导前，检查输入是否带 Value |
| `After_Compute_Symbol` | 值计算后，检查值是否写回输出 |
| `After_Custom_Infer_Symbol` | 自定义推导后 |
| `After_Infer_Symbol_Static` | 静态兜底后（通常只有 Shape） |
| `After_Infer_Symbol` | Shape 推导后 |

同一节点“输入有 Value、输出 `symbolic value: None`”即值断点。批量汇总：`python3 scripts/stage_log_summary.py <log> --break-only`。

断点分类（用 `scripts/trace_value_chain.py` 自动标注）：

| 标记 | 判定 | 结论 |
|---|---|---|
| `DATA-NO-VALUE` | Data 节点输出无 Value | 源头问题，查值符号化准入/hint/输入数据 |
| `BREAK` | 节点输出无 Value，且其所有输入都有 Value | 值在本节点内部断掉：查是否有 kernel、kernel 为何 UNSUPPORTED |
| `CASCADE` | 节点输出无 Value，且存在无 Value 的输入 | 该节点只是下游受害者，继续向上 |
| `OK` | 输出有 Value | 值传播正常，停止 |

回溯方法：

1. 从失败节点日志确定缺值输入（如 Reshape 的 input 1）。
2. 用 dump 的 `op.input`（格式 `producer:output_index`）找生产者，检查其 `tensor_attr_group.symbolic_value`。
3. 只沿无 Value 的输入向上，直到 `BREAK` 或 `DATA-NO-VALUE`。
4. 在 `BREAK` 节点核对 D1/D2/D3/D6 与 kernel 内部日志（含空 tensor、零维、负索引、除零、`size_t` 回绕）；不要把 `CASCADE` 的 Reshape 当根因，必要时给出最小复现。

```bash
# 只传一个目标阶段的 dump 文件（如 AutoFuser_AfterPreprocess），不要传多个阶段文件
python3 scripts/trace_value_chain.py ge_proto_00012_AutoFuser_AfterPreprocess.txt \
  --node Reshape_1 --input 1 --kind value --log ge_compiler.log
# Shape 断链用同一脚本：--kind shape（--kind both 同时看两个通道）
```

注意：`Value` 是否存在的唯一判据是 `SymbolTensor::HasValue()`；dump 中 `symbolic_value` 为空只能近似表示“无值或显式空值”，最终以 debug 日志的 `symbolic value: None` 和代码返回路径为准。dump 会按阶段生成多个文件，脚本只接受一个；禁止合并不同阶段文件，否则会混用更新前后的节点状态。

## 报告模板

````markdown
## 结论
- 失败阶段：<A–E + 分类 ID>
- 根因算子：<name(type)>（如为级联，说明上游根因）
- 值依赖链（如适用）：<失败节点 <- 中间节点(CASCADE) <- 根因节点(BREAK/DATA-NO-VALUE)>
- 严重性：<硬报错 / 静默降级 / 结果错误 / 运行期 GuardMiss>

## 证据
- 日志原样行：
  ```text
  <粘贴命中行>
  ```
- dump 片段（如有）：<节点 tensor_attr_group / guard dfx>

## 代码解释
- <file:line>：<返回分支与触发条件>

## 定界结论与可补齐性
- A/B/C/D 分类：<未实现 / 理论不可推导 / 实现缺陷 / 配置问题>
- 补齐推演：<补齐可解 / 补齐后仍不可解（说明 B 类节点）/ 需修复或改配置>
- 疑似已知问题：<是否命中 `known-issues.md`；修复细节转 `ge-symbolic-op-development`>

## 建议下一步
- 需修复/配置：<实现/注册/数据依赖/guard 登记/配置项>
- 临时规避：<配置或使用约束>
- 验证：<UT/ST 场景、日志应消失的关键字>

## 待确认 / 补采
- <缺失证据与采集方法>
````

## 纪律

- `unsupported assert failed`、`Symbol infer unsupported`、`Symbol compute unsupported` 是**降级信号**，不能直接写成“算子 bug”。
- 只有 `ret` 非 SUCCESS/UNSUPPORTED、`GE_ASSERT_*` 失败、进程崩溃、结果错误、运行期 GuardMiss 才是确认失败。
- 根因算子取**第一个**符号信息缺失/错误/断言的节点；下游同错不算独立根因。
- 命中已知问题类别时，转开发确认修复是否已合入；不要在诊断结论里直接展开 commit 级修复。
