# 已知问题快速索引（定界用）

本文件只做**定界**：根据日志/dump 判断是否命中已知问题类别，并给出下一步。
完整根因、代码修复和 commit 记录见开发 skill：
加载 `ge-symbolic-op-development`，查阅其 `references/historical-defects.md`。

| 症状 / 日志特征 | 已知类别 | 定界后动作 |
|---|---|---|
| `ASSERT_SYMBOL_*`、`static_cast` 异常、符号维度比较崩溃 | 符号维度整值比较 | 转开发确认是否改为符号等价比较 |
| 非 const 的 axis/perm/shape 返回 `PARAM_INVALID`；float 常量取值打印 ERROR | 非整数常量 / 非 const 参数 | 预期应降级；转开发确认是否缺少优雅降级 |
| SIGFPE/SIGSEGV、循环挂死，栈在 gather/reduce/slice/tile 等 kernel | 空 tensor / scalar / 零维健壮性 | 记录崩溃栈与空输入 shape，转开发核对防护 |
| 可选输入缺省、StridedSliceV3 只传 axes/strides 时失败 | 可选 / 动态输入 IR 定义 | 转开发核对 IR 索引与可选输入读取 |
| 带符号值时 ExpandDims 等负 axis 输出形状错误 | 负 axis 归一化 | 转开发核对归一化基准 |
| 大量 `origin format ... is not equal to format`，bias/一维输入被拒 | format 校验误伤 | 转开发核对 rank/悬空输入跳过规则 |
| `-1` 维、hint 折叠后运行期同元素量排列仍命中缓存 | hint 缺 guard / -1 识别 | 检查 guard 是否登记 `Eq(dim,-1)` |
| `data->add->reshape.shape` 链下游拿不到值 | 计算型 shape 链值传播 | 按 3.1/3.2 回溯，转开发核对值依赖触发 |
| `not symbolizable(placeholder shape or rank mismatch)` | 声明/运行期 rank 不一致 | 检查 `ge.inputHintShape`、rank 声明 |
| `exceeds value symbolize limit` | 值符号化上限 | 检查输入元素数，确认是否需 hint/降级 |
| JIT 侧 `Cannot find op type`，编译期同算子正常 | kernel 工厂 per-DSO | 转开发确认工厂单例范围 |
| 自定义算子 `Custom infer symbol failed` / `GRAPH_NOT_CHANGED` | 自定义推导优先级/兼容 | 转开发核对自定义回调与降级语义 |
| 相同输入反复 `PreRun`/`LoadModelOnline`，`GuardMiss` 循环 | guard 归一化 / guard 自检 | 检查 guard 表达式与复用情况，转开发 |
| StridedSlice/ExtendConv2D/LpNormV2 等特定算子语义错误 | 复杂算子语义 | 转开发按算子族核对实现 |

使用原则：

- 命中类别只说明“疑似已知问题”，不直接替代根因分析；
- 仍需给出失败阶段、根因算子、证据和 A/B/C/D 分类；
- 需要修复细节或确认是否已回合时，转到 `ge-symbolic-op-development`。
