# 符号化历史缺陷目录

归属：本文件由 `ge-symbolic-op-development`（符号算子开发）维护，是符号化历史缺陷的唯一真源。
`ge-symbolic-failure-diagnose` 只引用本文件做定界，不复制完整修复细节。

用途：诊断时先判断是否命中**已知缺陷**。命中时结论写“已知问题 / 是否已合入当前分支”，避免重复设计实现。

数据来源：`ge_symbolic` 仓库 `compiler/graph/optimize/symbolic` 相关提交。commit 使用短哈希，完整信息用 `git show <hash>` 查看。

## 使用方式

```bash
cd <ge仓库>
# 按算子检索
git log --oneline --all -S"<OpType>" -- compiler/graph/optimize/symbolic
# 按失败关键词检索
git log --oneline --all --grep="空tensor\|非const\|rank\|guard\|StridedSlice\|Reshape"
# 看某次修复是否在当前分支
git branch --contains <hash>
git show <hash> -- compiler/graph/optimize/symbolic
```

## 1. 符号维度比较导致断言 / 崩溃

| 项 | 内容 |
|---|---|
| 典型症状 | `InferShape` 阶段报错，`static_cast` 抛异常；日志指向某算子推导返回非 SUCCESS/UNSUPPORTED |
| 根因 | 用 `std::equal` / `operator==` / 隐式整值比较判断符号维度，未定值符号无法转整数 |
| 识别特征 | 算子实现里对 `GetDim(i)` 做相等/整值比较；输入含动态维度时必现，静态维度不复现 |
| 修复 | 逐维改用 `ASSERT_SYMBOL_EQ` 做符号等价判断 |
| 提交 | `30a246788` DynamicStitch infer symbolic shape failed |

## 2. 非整数常量 / 非 const 参数处理错误

| 项 | 内容 |
|---|---|
| 典型症状 | 消费 float 常量或运行时符号参数时打印 ERROR、返回 `PARAM_INVALID`，中断符号推导或 AutoFuse |
| 根因 | 直接 `GetConstValue<int64_t>` 或 `GetConstInt` 不区分“非 const”和“非法常量”；Transpose 忽略 `GetConstValue` 返回值且 `perm_v` 未初始化 |
| 识别特征 | Reshape shape 为 `DT_FLOAT` 常量；axis/perm/concat_dim/num_segments 为运行时符号；日志 `unsupported assert failed` 或 `PARAM_INVALID` |
| 修复 | 新增 `SymbolicInferUtil::TryGetConstInt`：仅接受整数常量，失败返回 UNSUPPORTED；非 const 参数降级走 fallback；Transpose 未初始化修复 |
| 提交 | `e366a3567`、`96c7d34bc`、`54fedb129` |

## 3. 标量 / 空 tensor / 零维健壮性

| 项 | 内容 |
|---|---|
| 典型症状 | SIGFPE/SIGSEGV、循环挂死、E19999 误报；或 scalar 输入被错误跳过 |
| 根因 | 空 tensor 除零、`(size_t)` 回绕、空 vector `begin()`、scalar `GetShapeSize()` 返回 0、bool 语境吞掉错误、rank-0 axis 不支持 |
| 识别特征 | 崩溃栈在 reduce/gatherv2/stridedslice/tile/unpack/expanddims/fill/select/concatv2d；日志停在某 kernel 内 |
| 修复 | 空 tensor 降级、除零/溢出防护、scalar 元素数按 1、负值硬报错、空值向量判空；`GetSymbolizeValueShapeSize` 统一元素数 |
| 提交 | `eebc861d9`、`5355546db`、`be8e117bb` |

## 4. 可选输入 / 动态输入 IR 定义缺失

| 项 | 内容 |
|---|---|
| 典型症状 | 可选输入缺省时推导结果错误或 `UNSUPPORTED`；只传 axes/只传 strides 场景失败 |
| 根因 | 可选输入未按 IR 索引注册（`AppendIrInput` 缺失），或推导用 `GetInputSymbolTensor` 读可选输入 |
| 识别特征 | StridedSliceV3 只传 axes 或只传 strides；输入 index 与 IR index 错位 |
| 修复 | 补全 IR 输入定义；可选输入用 `GetOptionalInputSymbolTensor`，缺省取默认值 |
| 提交 | `5faf731b4`、`a1af19f9c` |

## 5. 负 axis 归一化基准错误

| 项 | 内容 |
|---|---|
| 典型症状 | 带符号值时 ExpandDims 输出形状错误（如 `[1,200]` + `axis=-1` 得到 `[1,1,200]`，应为 `[1,200,1]`） |
| 根因 | 负 axis 按“输入 rank”归一化，而语义要求相对“输出 rank = 输入 rank + 1” |
| 识别特征 | 输入含 SymbolicValue 走 kernel 计算路径；正 axis 和静态路径正常 |
| 修复 | `axis += input_rank + 1`，并移除标量特判 |
| 提交 | `43a703fab` |

## 6. format 校验误伤

| 项 | 内容 |
|---|---|
| 典型症状 | 大量算子 `Check support infer symbol shape failed`，下游因无符号无法融合；典型 Conv2D bias 导致整算子被拒 |
| 根因 | `IsSupportInfer` 要求所有输入 `OriginFormat == Format`，未排除悬空可选输入和 rank<=1 的 bias |
| 识别特征 | 日志 `origin format [...] is not equal to format[...]`；涉及的输入 rank<=1 或未连接 |
| 修复 | 按 peer anchor 跳过悬空输入；rank<=1 跳过校验；rank>=2 已连接输入仍拒绝 |
| 提交 | `e1196c079` |

ExtendConv2D 另有“符号化推出输出 format 错误”的修复：`64f450b4a`、`daaa50a23`、`28ccb45a0`。

## 7. hint 折叠缺 guard / -1 识别失败

| 项 | 内容 |
|---|---|
| 典型症状 | 合法图编译失败；或同类元素量排列在运行期产生错误 Shape |
| 根因 | `BroadcastTo` 的 `-1` 来自值符号化输入时是变量符号，原实现只做常量识别，误入广播兼容检查；hint 折叠未登记 guard |
| 识别特征 | shape 输入来自值符号化；`-1` 维；运行期同元素量但不同维度组合仍命中缓存 |
| 修复 | 常量用 `TryGetConstInt`，非常量按 hint 判定；hint 来源的 `-1` 登记 `Eq(dim, -1)` guard |
| 提交 | `2ac8cc336`；相关约束 `400404334` |

## 8. 计算型 shape 链的值传播断链

| 项 | 内容 |
|---|---|
| 典型症状 | Reshape 拿不到 SymbolicValue，回退传统推导；`data->add->reshape.shape` 链无法点亮源头值符号化 |
| 根因 | 值依赖判断只看直接消费者的声明，隔跳 shape 计算链无法触发源头符号化 |
| 识别特征 | 源头 Data 没有 SymbolicValue（B8–B12 日志）；下游 `Symbol compute unsupported` |
| 修复 | `IsValueDependentDataNode` 前向触发；`IsInputValueDependent` 统一判断；元素数上限前移 |
| 提交 | `400404334` |

### 8.1 中间算子值计算失败导致的链式失败

链路：`Data -> OpsA -> OpsB -> Reshape`，Reshape 的 shape 输入来自该链。

- Data 可能已成功值符号化（`symbolize input[...] value ... from real host data`）。
- OpsA **值计算失败**（无 kernel 或 kernel 返回 UNSUPPORTED），但 **Shape 推导成功**；OpsA 输出有 Shape、无 Value。
- OpsB 读不到输入值，值计算失败；Reshape 的 shape 输入无值，Shape 推导返回 UNSUPPORTED。
- 现象上最后失败的是 Reshape，但**根因是 OpsA**；OpsB、Reshape 都是级联。

识别：

1. 失败节点日志是缺值（`unsupported assert failed: shape_tensor`、`get symbolic value is nullptr`），不是 Shape 缺失。
2. debug 阶段快照显示：`Before_Infer_Symbol` 的输入带 Value，而 `After_Compute_Symbol` / `After_Infer_Symbol` 的输出为 `symbolic value: None`；若只有 `Before` 没有对应 `After_*`，说明该阶段提前失败。
3. 在该节点检索 `Symbol compute unsupported`；没有则查 `Cannot find op type ...`。
4. 用 `scripts/trace_value_chain.py` 从失败节点回溯，`BREAK` 即第一个断点。

修复方向按断点原因区分：补值 kernel / 修 kernel 的 UNSUPPORTED 分支 / 补数据依赖 / 修源头值符号化准入；不要修改下游 Reshape 的消费逻辑来“兜底”。

## 9. 声明 / 运行期 rank 不一致

| 项 | 内容 |
|---|---|
| 典型症状 | 非 AF 路径正常，符号化 / AF 编译硬报错 |
| 根因 | Data 声明 origin shape 与运行期输入 tensor rank 不一致，`SymbolizeShape` 断言 |
| 识别特征 | `rank ... are different`；或 `not symbolizable(placeholder shape or rank mismatch)` |
| 修复 | 准入处统一返回 UNSUPPORTED 降级，跳过该输入且不残留 `SymbolicDescAttr`；仅对已知 rank 校验 |
| 提交 | `a4160d145` |

## 10. 值符号化上限

| 项 | 内容 |
|---|---|
| 典型症状 | 较大 shape 输入不做值符号化，下游断点 |
| 根因 | 值符号化元素数上限过小（200） |
| 识别特征 | `shape size ... exceeds value symbolize limit ...` |
| 修复 | 上限统一为 400（`kMaxSymbolizeValueElemNum`），准入与 hint 路径共用 |
| 提交 | `fb3a97334` |

数值以当前分支 `symbolic_infer_util.h` 的常量为准，不要凭历史值判断。

## 11. 符号 kernel 工厂 per-DSO 单例

| 项 | 内容 |
|---|---|
| 典型症状 | JIT 侧算子被误分类 `no callback registered` / `value dependency unsuppliable`，编译期路径正常 |
| 根因 | 头文件内联 Meyers 单例在 `-fvisibility=hidden` 的 DSO 中各有一份；runner 查到空注册表 |
| 识别特征 | 同一算子在 libge_compiler 侧有 kernel，JIT 侧 `Cannot find op type ...` |
| 修复 | `GetInstance` 下沉 `.cc`，进程唯一单例 |
| 提交 | `2ac8cc336` |

## 12. 自定义算子符号推导

| 项 | 内容 |
|---|---|
| 典型症状 | 自定义算子无符号信息；`Custom infer symbol failed`；`GRAPH_NOT_CHANGED` 后仍执行了 host compute |
| 根因 | 自定义回调优先级、`GRAPH_NOT_CHANGED` 语义、metadef 接口兼容、字段注册与语言无关注册冲突 |
| 识别特征 | 日志 `Custom infer symbol failed`；自定义算子注册了 `SymbolicInferOp` |
| 修复 | 自定义优先；`GRAPH_NOT_CHANGED` 直接降级静态 Shape；复用 metadef 发布接口 |
| 提交 | `f15ca62af`、`994b5a7f4`、`73e7abbe4`、`4df4d8de7` |

## 13. Guard 生成 / 归一化 / 自检

| 项 | 内容 |
|---|---|
| 典型症状 | 相同输入反复 PreRun/LoadModelOnline、GEP 持续创建；或 `Guard self-check failed before loading model` |
| 根因 | Guard 归一化乘法项符号错误，有效 guard 被改成恒不成立；编译产物 guard 与编译输入不一致 |
| 识别特征 | `GuardMiss reason` 反复出现；EP/GEP 数量增长；`Guard self-check failed` |
| 修复 | `DivByFactor` Mul 分支直接使用 `SymEngine::div`；加载前用编译输入做一次 Match 自检 |
| 提交 | `3e966b2ff`、`f20cde82d` |

## 14. 复杂算子语义错误

| 算子 | 症状 | 根因 / 修复 | 提交 |
|---|---|---|---|
| StridedSlice | 零宽 ellipsis 导致 Shape 推导错误 | 修正零宽 ellipsis 处理；同时修复 EP 边界 D2H 时序 | `31d24d8d3` |
| StridedSliceV3 | 符号 begin/end 处理不统一 | 复用 `CalculateBeginValue/EndValue`，带 hint 符号索引按 hint 折叠并登记 guard | `54fedb129` |
| LpNormV2 | 无符号推导，动态维无法传播 | 补 `InferShape4LpNormV2` 注册与实现 | `f5ee94a5d` |
| Reshape | `-1` 维用符号除法产生 Rational 污染 | 改用整除求解 `ResolveIntegralDim` | 见 `symbolic-shape-inference.md` 第 6 章 |
| 动态输入类 | `GetIndex` 前未判空 | 先判空，IR 映射为空时回退实例索引 | `f40dfcf60` |

## 15. 登记方式的经验结论

- 历史缺陷大多不是“没实现”，而是**能力边界处理错误**：应降级却断言、应符号比较却整值比较、应登记 guard 却没登记。
- 修复模式高度集中：`UNSUPPORTED` 优雅降级、`TryGetConstInt`、`ASSERT_SYMBOL_EQ`、可选输入接口、空/标量防护、guard 登记。
- 遇到新算子失败，先在这几类里对照；命中后按 `git branch --contains` 判断当前分支是否已修复。
