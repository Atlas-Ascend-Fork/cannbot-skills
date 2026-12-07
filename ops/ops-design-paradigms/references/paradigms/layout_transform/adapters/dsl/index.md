# LayoutTransform 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL 语言适配层（adapters/dsl/）。语言中立的算法与模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)。
>
> **API 基线**：本文以 CANNBotDSL **0.8.3** 安装包公开导出面核验；逐项签名、行为与源码入口见 [capability-mapping.md](capability-mapping.md) §5。

## 1 定位

本目录承载 LayoutTransform 范式中**强耦合 CANNBotDSL（下文简称 DSL）**的知识：视图构造、显式 NDDMA、尾块有效域、Tiling 落地与工程约束。开发语言为 `dsl` 时，与通用知识层组合消费：

```
通用场景模型与切分算法（generic/）× DSL 视图/搬运实现（本目录）→ DSL 设计与代码产出
```

本范式的 DSL 实现是**纯搬运**：不使用 VF 做逐元素重排，GM→UB 用视图表达坐标映射并通过 `mem_copy` 物化，UB→GM 用普通 DMA 写回。`permute` / `expand` / 切片 / `reshape` 都只改变寻址，**不等于完成搬运**。

## 2 能力映射

本语言对通用层 10 项能力谓词的真值与 DSL 实体见 [capability-mapping.md](capability-mapping.md)。其中：

- 已核验真值：`ALIGN_GRANULARITY`、`TRANSFER_MAX_DIMS`、`CAP_BLOCK_GAP_TRANSFER`、`CAP_MULTIDIM_TRANSFER`、`CAP_ZERO_STRIDE_REREAD`、`MULTIDIM_TRANSFER_DIRECTION`。
- 运行时查询：`ONCHIP_TOTAL_BYTES`。
- 无公开栈位上限（按 `TRANSFER_MAX_DIMS` 保守设计）：`TRANSFER_STACK_LEVELS`。
- 仍待目标平台验证的量：`CACHE_LINE_BYTES`、`TRANSFER_MAX_BLOCK_BYTES`（设计产出须声明假设与验证义务，不得写成已验证事实）。

## 3 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 设计契约与自检 | [design-spec.md](design-spec.md) | 输入/输出、全局自包含约束、按主题读取、一致性检查清单 |
| 路径与 API 选择 | [capability-mapping.md](capability-mapping.md) | 10 项谓词真值、DSL 实体对照、待验证项收敛规则、0.8.3 API 核验表 |
| 场景落地 | [implementation-guide.md](implementation-guide.md) §2~§3 | transpose / broadcast / slice / logical-axis 的视图组合、CopyIn/CopyOut 与尾块有效域 |
| Buffer/RingBuffer、同步、64 位 | [implementation-guide.md](implementation-guide.md) §5~§6 | 槽位选择、同步推导、64 位字对别名 |
| Tiling 落地 | [implementation-guide.md](implementation-guide.md) §4 | 通用 Tiling 结果到 host 标量/编译期结构键的映射 |

## 4 公共知识依赖

- [../../../common/value-depend-process.md](../../../common/value-depend-process.md) — crops / paddings / offsets 等运行期值依赖输入的读取与回退（DSL 在构图期不能读取运行期 GM 值，按该文判定路径）。
- 本仓 `ops/cannbot-dsl-best-practice`：`references/overall-implementation.md`（入口/Host/Kernel 结构）、`references/patterns/layout-tail.md`（逻辑范围与物理地址分离）、`references/patterns/channel-buffer.md`（Buffer/RingBuffer）、`references/patterns/synchronization.md`（同步）。
- 本仓 `ops/cannbot-dsl-best-practice/references/patterns/production-code.md` — 生产代码禁令与命名规范。

## 5 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 通用层**；不加载 AscendC 适配层，不参考其 API 与代码模板。
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
3. 能力谓词以 [capability-mapping.md](capability-mapping.md) 为准；标**待验证**的谓词支撑的结论必须在产出中声明假设并给出验证义务。
4. **视图不是搬运**：任何 `permute` / `expand` / 切片 / `reshape` 之后都必须有对应的 `mem_copy`；默认 `mem_copy` 不会自动选择 NDDMA，转置、广播和跳读切片必须显式 `copy_options(engine="nddma")`。
5. **只使用已核验 API**：[capability-mapping.md](capability-mapping.md) §5 是 API 白名单。0.8.3 未导出的写法（如 `cannbotdsl.permute(...)`、`cannbotdsl.reinterpret(...)`）不得写入产出，按 §5 的替代写法落地。
6. **设计文档生成**：使用 [design-spec.md](design-spec.md) 的产出约束与 [implementation-guide.md](implementation-guide.md) 的 DSL 实现约束；本范式暂无参考实现目录。

## 6 参考实现

本范式暂无 `example/` 目录。接入形态（`<<<>>>` 内核直调 / aclnn 注册 / Torch 注册）由上层工作流技能负责（本仓 `ops/ascendc-direct-invoke-template` / `ops/ascendc-registry-invoke-template`），不在本适配层范围。
