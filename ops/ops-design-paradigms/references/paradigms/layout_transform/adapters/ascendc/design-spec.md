# 设计约束

> **层级**：AscendC 语言适配层（adapters/ascendc/）。定义本范式设计文档（DESIGN.md）的输入输出、全局产出约束、各设计章节的知识来源映射与一致性检查。范式入口与场景判定见 [../../patterns.md](../../patterns.md)。

## 1 设计任务输入输出

| 阶段 | 输入 | 产出 | 知识来源 |
|------|------|------|---------|
| 技术路径决策 | inShape / outShape / perm / stride / format | 闸门判定结论（DMA / NDDMA） | [../../generic/scene.md](../../generic/scene.md) §2 |
| 模板划分总览 | 闸门结论 | 按闸门枚举 TilingKey（CopyIn 策略 × ubAxis × dtype 覆盖） | [overview.md](overview.md) §3 |
| TilingData 结构体 | 公共字段 + 算子特有字段 | POD 结构体定义 | [overview.md](overview.md) §4 |
| Host 侧 Tiling 方案 | shape / 平台参数 | 端到端 tiling 伪码（含实际命中 CopyMode 分支） | [../../generic/tiling.md](../../generic/tiling.md) 全流程 |
| Kernel 侧计算方案 | ubAxis / ubFactor | Layout 三区模型、CopyIn/CopyOut 方案、同步链 | [kernel-fundamentals.md](kernel-fundamentals.md)；CopyIn 按路径：NDDMA → [nddma.md](nddma.md)，DMA → [datacopy-pad.md](datacopy-pad.md) |
| Kernel 侧计算方案（DMA 分组表） | 是否存在隐藏 reshape | 有 → 逻辑 stride 表 + DMA 分组表 + inputOffset；无 → 仅 DMA 分组表 | [../../generic/logical-axis.md](../../generic/logical-axis.md) |
| API 映射 | 各路径 | CopyIn/CopyOut/清零/同步的 API 调用形式与约束 | [datacopy-pad.md](datacopy-pad.md) / [nddma.md](nddma.md) |
| 数据流设计 | 路径结论 | GM→UB→GM 骨架、CopyIn 引擎、同步链、ping-pong 双缓冲 | [kernel-fundamentals.md](kernel-fundamentals.md) §3 |
| 内存管理 | dtype / bufferSize | UB buffer（双缓冲）、workspace、TilingData、NDDMA Cache | [../../generic/tiling.md](../../generic/tiling.md) §5 |
| UB 容量验证 | bufferSize | ≤ 64KB（公共算法自动保证） | [../../generic/tiling.md](../../generic/tiling.md) §5/§6 |
| Binary 配置 | REG_OP | binary.json（DtypeByte 分组） | [binary-config.md](binary-config.md) |

## 2 全局产出约束（适用于上述所有章节）

设计文档必须是自包含的完整文档，读者无需查阅任何外部文件即可理解全部设计细节：

1. **禁止引用式访问**：生成的章节中不得出现对其他文件或章节的引用式访问（如"按 §X.X"、"详见 xxx.md"、"参考 tiling 文档 §Y.Y"等）。
2. **算法必须完整内联**：阅读参考文档后，必须将其中的算法、伪码、公式用本算子的真实变量名完整展开写入输出。例如"广播合轴"必须写出完整的合轴伪码（isBroadcast 判定 + 循环合并 + mergedShape 产出），不得写"按合轴算法展开"。
3. **伪码必须端到端**：每个算法步骤的伪码必须从输入到输出完整覆盖，不得以"同上"、"同前"、"见前文"等方式省略。
4. **每个 ubAxis 的 DoCopyIn 函数必须自包含**：Kernel 骨架采用 `CalcOffset + if constexpr` 分发模式（[kernel-fundamentals.md](kernel-fundamentals.md) §3.2），每个 `DoCopyIn{K}` 是独立函数，必须包含该 TilingKey 下的完整 padding 有效区间计算 + 零填充 + DMA 调用，禁止抽取"通用 padding 计算"公共节让多个 DoCopyIn 引用。

场景推导的示例说明约束：转置 / 广播 / 切片各场景的映射表与完整循环伪码，必须从本算子自身的参数与 shape 出发推导同等完整内容（推导样例见 [../../generic/transpose.md](../../generic/transpose.md) 等场景文档），禁止以"同示例"或"参见上文"省略。

## 3 一致性检查

- [ ] TilingKey 覆盖全部命中的 CopyIn 策略组合，与闸门判定结论一致（[overview.md](overview.md) §3.2）
- [ ] TilingData 字段与 tiling 伪码填写项一一对应（[overview.md](overview.md) §4.2）
- [ ] 每个 ubAxis 的伪码经 Python 验证（≥5 组参数），(inOffset, outOffset) 与坐标映射一致
- [ ] CopyIn 参数与命中路径的接口约束一致（DMA：[datacopy-pad.md](datacopy-pad.md) §2；NDDMA：[nddma.md](nddma.md) §4）
- [ ] CopyOut 参数与 UB 排列判定一致；DoCopyIn 自包含
- [ ] 能力假设已声明：引用的谓词在 [capability-mapping.md](capability-mapping.md) 有真值，"待验证"项以假设 + 验证义务输出
- [ ] 值依赖输入三处契约齐全（[value-dependency.md](value-dependency.md)）
