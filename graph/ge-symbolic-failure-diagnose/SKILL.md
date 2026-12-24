---
name: ge-symbolic-failure-diagnose
description: >-
  昇腾 GE 图编译符号推导 / 符号计算失败诊断。触发条件（Use when）：用户提供
  ge_compiler / atc / plog 日志或 dump，反馈符号推导失败、Symbol infer unsupported、
  符号计算失败、Symbol compute unsupported、GuardMiss、JIT 反复编译、autofuse 未融合、
  动态 shape 精度异常，或怀疑某算子符号 Shape / SymbolicValue 推导错误，需要定位
  根因算子、失败阶段和定界结论时使用。覆盖流程准入、输入符号化、Shape 推导、值计算、
  guard 生成与运行期匹配五个阶段；沿拓扑输入回溯 Shape / SymbolicValue 断点，并按
  “未实现 / 理论不可推导 / 实现缺陷 / 配置问题”给出可补齐性推演。
---

# GE 符号推导 / 符号计算失败诊断

诊断目标：在**不臆测**的前提下，用日志和 dump 定位符号化链路的**失败阶段**、**根因算子**和**断符号链路**，再结合源码与已知问题给出**可补齐性推演和定界结论**。

本 skill 面向快速定界，不展开实现细节：符号推导/计算的实现规范、API、历史缺陷修复属于上游知识，需要改代码、补 UT/ST 或确认已知缺陷时加载 `ge-symbolic-op-development`。

## 0. 输入与证据门禁

开始分析前确认材料齐全，缺哪项就明确向用户索要，不得用推测替代：

| 材料 | 用途 | 关键点 |
|---|---|---|
| 编译日志 | 定位阶段与算子 | `ge_compiler.log`、atc 输出、plog；至少 info，定位节点前后符号信息需 debug |
| 图 dump | 查看符号 Shape / 值 / guard | `ge_proto_*.txt`；需包含 `tensor_attr_group` / `shape_env_attr_group` |
| guard dump | 运行期 guard 失败定位 | `libguard_check.so`、生成源码、`GuardMiss reason` 日志 |
| 复现信息 | 区分偶发与稳定 | 模型、输入 shape、CANN 版本、是否 JIT/Autofuse 路径、`git log -1` |

- 没有日志/dump 证据时，只输出**需要采集什么、怎么采集**（见 `references/pipeline-and-code-map.md` 第 5 节），不得断言根因。
- 日志关键字必须原样引用命中行；`grep` 不到就写“未命中”，不得编造日志内容。

## 1. 先判断符号化是否真正执行

```bash
grep -E "slice schedule is not enabled|does not support slice schedule|SliceSchedule is enable|Start symbolize graph" <log>
```

- 命中 `not enabled` / `does not support slice schedule`：流程准入失败，问题在开关/图能力，不在具体算子。
- 命中 `SliceSchedule is enable` / `Start symbolize graph`：继续第 2 步。
- 都没有：确认日志级别、日志文件是否为本次编译、是否为 JIT 路径，再重采。

## 2. 五阶段分类

按代码执行链归类，命中即记录，不要跨阶段混判：

| 阶段 | 触发点 | 典型日志 | 失败含义 |
|---|---|---|---|
| A 流程准入 | `SymbolicInfoPreProcessor` / Autofuse 开关 | `slice schedule is not enabled`, `does not support slice schedule` | 整条符号化未执行，不是算子问题 |
| B 输入符号化 | `SymbolicShapeSymbolizer::Symbolize` | `not symbolizable`, `does not support symbolize`, `data node number ... not equal` | 输入未建立符号，下游拿不到 Shape/Value |
| C 符号 Shape 推导 | `DoInferShapeAndUpdate` → `UseStaticShapeIfWeCan` | `Symbolic infershape callback ... not implemented`, `Symbol infer unsupported`, `origin shape not initialized` | 算子无注册/推导 UNSUPPORTED，静态兜底也失败；可能是上游值缺失导致，需按 3.1 回溯 |
| D 符号值计算 | `DoComputeAndUpdate` → `SymbolicKernelFactory::Create` | `Cannot find op type`, `Symbol compute unsupported` | 值 kernel 缺失或返回 UNSUPPORTED；可能在 Shape 推导成功后仍成为下游的值断点 |
| E guard 生成/运行期 | `GuardCodegen` / `GuardCheckFuncCaller` | `Failed to compile guard_check.so`, `GuardMiss reason` | 编译失败、guard 不完备或运行期不匹配 |

注意：`InferOneNode` 的实际顺序是 **自定义推导 → 符号值计算（D）→ 符号 Shape 推导（C）→ 静态兜底**，即 D 先于 C。因此 `Symbol compute unsupported` 后紧跟 `Symbol infer ...` 属于正常降级链，不能单独判成失败；同理，C 失败后静态兜底成功也不算失败。阶段只说明失败发生位置，根因和 A/B/C/D 分类按 3.2 节沿拓扑回溯。

## 3. 定位根因算子

1. 从日志提取节点三元组：`name`、`type`、`index`，常见前缀有 `node %s[%s]`、`op_desc[%s]`、`op %s[%s]`。
2. 需要看推导前后结果时，打开 debug 日志（GE 模块）检索阶段快照，每行同时包含 `Input symbolic info` 和 `Output symbolic info`：
   - `Before_Infer_Symbol`：推导前，输出刚被 `ClearOutputSymbol`，应只看到输入；
   - `After_Compute_Symbol`：符号值计算后；
   - `After_Custom_Infer_Symbol`：自定义推导后；
   - `After_Infer_Symbol_Static`：静态兜底后；
   - `After_Infer_Symbol`：符号 Shape 推导后。

   对比同一节点 `Before` 的输入与 `After_*` 的输出，即可直接看出 Shape 是否推出、Value 是否保留：`symbolic value: None` 表示该输出没有值。用 `scripts/stage_log_summary.py` 可把整条阶段的输入/输出值状态按节点汇总。
3. dump 中按算子名检索 `tensor_attr_group`，读 `origin_symbol_shape` / `symbolic_value`；图级 `shape_env_attr_group.symbol_check_infos[*].dfx` 记录了产生 guard 的 `node name / node type`。
4. 区分“根因算子”和“级联算子”：根因是**第一个**输出符号信息缺失、维度错误或 guard 断言的节点；下游只是消费失败。

脚本 `scripts/collect_symbolic_evidence.sh` 可一次完成日志分类和节点提取；`scripts/parse_symbolic_dump.py` 可把 dump 还原成“节点 → 符号 Shape / 值 / guard”清单。

### 3.1 值依赖断链（Shape 成功但 Value 缺失）

典型链路：`Data -> OpsA -> OpsB -> Reshape`，Reshape 的 shape 输入需要值。若 OpsA 符号计算失败但 Shape 推导成功，OpsA 输出只有 Shape 没有 SymbolicValue，值会从 OpsA 断开并级联到 Reshape。**根因是 OpsA，不是 Reshape**。

Reshape 只是示例，回溯对象是任意“某个输入需要值”的算子，不绑定算子类型。常见值依赖输入包括：GatherV2 的 indices/axis、Slice/StridedSlice 的 begin/end/axes/strides、ConcatV2D 的 concat_dim、ExpandDims 的 axis、Tile 的 multiples、BroadcastTo 的 shape、Reduce 的 axes、Transpose 的 perm、SplitV 的 size_splits、Fill/Range 的参数等。判断某输入是否值依赖，以算子注册的 `InputsDataDependency` / `SetOpInferDepends` 为准。

判定与定位步骤：

1. 失败节点的日志会指向“缺值”而非“缺 Shape”：
   - `unsupported assert failed: shape_tensor`（`GE_UNSUPPORTED_IF_NULL`，Reshape shape 输入为空）
   - `Symbol Infer unsupported, get symbolic value is nullptr or empty, node <name>[<type>]`
   - debug 日志 `origin symbol shape: [...], symbolic value: None`
2. 用 `--input <idx>` 指定失败算子需要值的那个输入（不限 Reshape，也可以是 Gather/Slice/Concat/ExpandDims/Tile 等），沿缺失 Value 的生产者向上回溯；脚本会把节点标成 `CASCADE`、`BREAK` 或 `DATA-NO-VALUE`。
3. `BREAK` 是**候选断点**：该节点输出无 Value，且其所有输入都有 Value，说明值是在该节点内部断掉的。先确认该算子本应产出值（下游确实值依赖、或已注册值 kernel），再继续区分：
   - `Cannot find op type ...` / 日志 `no callback registered` → 没有值 kernel（D1）
   - `Symbol compute unsupported, node <该节点>` → kernel 返回 UNSUPPORTED（D2）
   - kernel 内部崩溃/非法返回 → D3/D6（空 tensor、零维、负索引、除零、`size_t` 回绕）
4. 若断点是 `DATA-NO-VALUE`，问题在源头未值符号化（B8–B12、`NeedSymbolizeValueDataNode` 准入或 `ge.inputHintValue` / hint 配置），不是中间算子。
5. 值依赖链的注册/前向触发属于上游实现细节，需要修改时加载 `ge-symbolic-op-development`；已知问题类别见 `references/known-issues.md`。

```bash
# 只追踪 Reshape 的第 1 个输入（shape），并带上日志佐证。
# 只传一个目标阶段的 dump 文件；不要用 ge_proto_*.txt 一次传多个阶段文件，
# 也不要把不同阶段的 dump 节点状态合并，否则会把更新前后的符号值混用。
python3 scripts/trace_value_chain.py ge_proto_00012_AutoFuser_AfterPreprocess.txt \
  --node Reshape_1 --input 1 --kind value --log ge_compiler.log

# 没有 dump 时，用阶段快照找“输入有值、输出无值”的断点
python3 scripts/stage_log_summary.py ge_compiler.log --break-only
```

输出示例：`Reshape_1 -> OpsB[CASCADE] -> OpsA[BREAK]`，并在 OpsA 旁给出 `Symbol compute unsupported` 日志行，即根因定位完成。`trace_value_chain.py` 只接受一个 dump 文件，优先选择 `AutoFuser_AfterPreprocess`（`SymbolicShapeInference::Infer` 之后）或 `AutofuseOptimize_Exit`；不要使用 `Autofuser_AfterSymbolicInferPreProcess`（Infer 之前），也不要合并多个阶段文件。

### 3.2 拓扑回溯与 A/B/C/D 根因分类

3.1 只展开 Value 通道；Shape 断链用同一套拓扑回溯。`trace_value_chain.py --kind both` 会分别输出 Shape / Value 两条链，`--kind shape|value` 只看单通道。

回溯规则：

1. 从最先失败的算子开始，沿数据输入（优先值依赖输入）向上；不绑定算子类型，Reshape 只是示例，Gather/Slice/Concat/ExpandDims/Tile 等同样适用。不要从 NetOutput 反向扫全图。
2. 每一跳只看选定通道：dump 的 `tensor_attr_group` 是否有 `origin_symbol_shape` / `symbolic_value`；标量 Shape 的 dims 为空但属性存在，不算缺失。
3. 输出缺失、所有输入都存在 → `BREAK`；输出缺失、存在输入缺失 → `CASCADE`，继续向上；Data 缺失 → `DATA-NO-SHAPE` / `DATA-NO-VALUE`。
4. `BREAK` 是**候选根因**，再按下面四类定界；必须回答“补齐后链路能否打通”。

| 分类 | 判定证据 | 补齐推演 |
|---|---|---|
| A 能力缺失 | 无 `IMPL_OP_INFER_SYMBOL_SHAPE_INNER` / `REGISTER_SYMBOLIC_KERNEL`；日志 `callback ... is not implemented`、`Cannot find op type`、`no callback registered` | 列出断点及下游所需的 Shape/Value/const/hint：都能符号化 → “补齐可解”；某跳仍依赖运行期数据且无 hint → 该跳属于 B |
| B 理论不可推导 | Shape/Value 依赖运行期数据且无 const/hint；控制流/子图、未知 rank、外部输入不确定 | 即使补齐所有实现也无法编译期符号化，只能动态回退或补 hint/改图 |
| C 实现缺陷 | 已注册但返回 UNSUPPORTED/错误；命中符号比较、非 const、负轴、空 tensor、可选输入等模式 | 可修复；结合代码与上游历史缺陷给出修复点 |
| D 输入/配置/环境 | hint 缺失、rank 不一致、format 校验、dump 被过滤、流程准入失败 | 改配置/采集方式后重跑，不是算子能力问题 |

补齐推演的结论必须三选一：

- **补齐可解**：A 类，且链路上所有必需输入都能由 Shape/const/hint 提供；
- **补齐后仍不可解**：A 后面还有 B 类节点，或本身是 B；说明原因，不要建议无意义地补实现；
- **需修复/改配置**：C 或 D；给出验证方式。

注册与代码核对：

- Shape：查 `IMPL_OP_INFER_SYMBOL_SHAPE_INNER(OpType)` 及 `OpImplInferSymbolShapeRegistry`；
- Value：查 `REGISTER_SYMBOLIC_KERNEL(OpType, Func)` 及 `SymbolicKernelFactory`；
- 已注册但仍失败：读对应 `infer/*.cc` / `symbolic_kernel/*.cc` 的返回分支，再查 `known-issues.md` 是否命中历史类别。

## 4. 结合源码与已知问题

对根因算子做 A/B/C/D 定界时，核对：

1. **契约**：ops 仓 `REG_OP`/`OpDef` 与普通 `InferShape`，确认输入输出、可选/动态输入、属性、format。
2. **符号实现**：`infer/*.cc` 的 `IMPL_OP_INFER_SYMBOL_SHAPE_INNER` 或 `symbolic_kernel/*.cc` 的 `REGISTER_SYMBOLIC_KERNEL`，确认是否存在、返回分支是什么。
3. **已知问题**：先查 `references/known-issues.md` 的症状索引；命中后加载 `ge-symbolic-op-development`，查阅其 `references/historical-defects.md` 确认根因和是否已回合。

定界原则：

- 先判断“有没有实现”（A）和“是否理论可推导”（B），再判断“实现是否有误”（C）和“配置/环境”（D）。
- 已知问题只用于辅助定界；报告写“疑似已知问题类别”，不要求在诊断 skill 内展开 commit 级修复。
- 需要给开发交接时，附上断符号链路、证据和可补齐性结论，而不是直接给修复代码。

## 5. 判定失败严重性

| 返回/行为 | 含义 | 是否编译失败 |
|---|---|---|
| `UNSUPPORTED` | 能力边界，正常降级；下游可能退回普通/静态推导 | 否 |
| `PARAM_INVALID` / `GRAPH_FAILED` | 实现判定输入非法 | 是，硬报错 |
| `GE_ASSERT_*` 失败 | 框架/实现断言，进程报错 | 是 |
| 推导“成功”但结果错误 | 无报错，symbol shape/value 与语义不符 | 否，表现为精度/融合/运行期问题 |
| 运行期 `GuardMiss` | 编译期 guard 与实际输入不符 | 编译成功，运行期重编译或回退 |

`GE_UNSUPPORTED_IF_*` 打印的 `unsupported assert failed: ...` 是**降级原因说明**，不是崩溃。

## 6. 报告要求

结论必须包含：

- **失败阶段**（A–E）与**失败分类**（引用 `references/failure-signatures.md` 中的分类名）
- **根因算子**：`name(type)`，必要时给出上下游链路
- **断符号链路**：Shape / Value 分开写，如 `Shape: Reshape <- OpsB(CASCADE) <- OpsA(BREAK)`、`Value: ...`
- **A/B/C/D 定界**：未实现 / 理论不可推导 / 实现缺陷 / 配置问题，并给出判定证据
- **可补齐性推演**：补齐可解 / 补齐后仍不可解（说明 B 类节点）/ 需修复或改配置
- **证据**：原样粘贴命中的日志行或 dump 片段；没有证据的推断单独标注“待确认”
- **代码解释**：`file:line` + 触发的返回路径（UNSUPPORTED / PARAM_INVALID / ASSERT）
- **已知问题**：疑似命中的类别（引用 `known-issues.md`），修复细节转 `ge-symbolic-op-development`
- **补采建议**：证据不足时列出需要的日志级别、dump 配置和复现步骤；能给最小复现（如图/输入）时一并给出

详细输出模板见 `references/failure-signatures.md` 末节。分析只读日志和源码，未经用户明确要求不要修改生产代码。

## 参考资料

- `references/failure-signatures.md`：日志关键字 → 阶段 → 代码位置 → 含义 → 下一步，含报告模板
- `references/pipeline-and-code-map.md`：调用链、关键文件、dump/日志采集方法、源码定位锚点
- `references/known-issues.md`：已知问题症状索引（只做定界；完整根因与修复在 `ge-symbolic-op-development/references/historical-defects.md`）
- `scripts/collect_symbolic_evidence.sh`：日志分类与根因节点提取
- `scripts/parse_symbolic_dump.py`：ge_proto dump 的符号信息解析
- `scripts/trace_value_chain.py`：沿缺失 Shape / SymbolicValue 的输入向上回溯，定位断符号节点并给出 A/C/D 日志线索
- `scripts/stage_log_summary.py`：解析 Before/After 阶段快照，按节点汇总 Shape/Value 变化并标出值断点
