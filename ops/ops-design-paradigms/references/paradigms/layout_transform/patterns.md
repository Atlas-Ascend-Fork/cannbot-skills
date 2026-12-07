# LayoutTransform 范式入口（语言中立）

> 本文件是 LayoutTransform 范式的**统一入口**：场景判定 + 语言路由 + 通用知识层索引 + 消费规则。
>
> - **通用知识层** `generic/` — 语言无关的坐标系与术语、场景模板分类与选择规则、切分与搬运参数推导方法、逻辑轴建模
> - **语言适配层** `adapters/<lang>/` — 强耦合具体语言的搬运接口用法、TilingKey/TilingData 具体形态、工程约定与代码模板
>
> 范式路由（`op.paradigms` 单范式标签 → 本文件）与语言路由（本文件 → 适配层）分离：范式路由由 `op.paradigms` 决定，语言路由由开发语言决定。
>
> **内容原则**：本范式自含创建"UB 内只搬不算"算子所需的**原理、方法与流程**，按本范式即可从零完成切分与 Kernel 设计。

---

## 场景判定

满足以下两条即是 LayoutTransform：

1. **UB 内只搬不计算**——不涉及加减乘除 / 归约 / 激活
2. **纯坐标映射**——每个输出元素的来源由坐标公式决定

> 不确定 → 问一句"UB 里需要做计算吗？"需要则不走本路由。

### 前置判定（最高优先级）

进入实现方案判定前，先校验算子是否属于 LayoutTransform 场景。命中以下**任一**条件即触发人机交互确认，告知用户违反了哪条判定，由用户决定是否继续：

| # | 判定条件 | 违反说明 |
|---|---------|---------|
| 1 | 算子语义含有**计算过程**（加减乘除 / 归约 / 激活 / 比较等） | LayoutTransform 只做搬运，含计算应走其他范式 |
| 2 | 主要输入或输出 tensor **不止 1 个**（不含属性类输入如 axes/shape/crops） | LayoutTransform 是单 tensor 坐标映射，多 tensor 场景不适用 |
| 3 | 算子语义含有 transpose / slice / broadcast / reshape **以外**的其他语义（如 concat / split / gather / scatter / pad / sort 等） | LayoutTransform 仅覆盖以下四种纯坐标变换：① **transpose**（轴顺序重排）② **slice**（按 begin/end/stride 裁剪子区域）③ **broadcast**（shape=1 维度扩展为 shape>1）④ **reshape**（物理连续内存的逻辑维度重组）。超出此范围的语义不属于本范式 |

```
判定流程：
  逐条检查上述 3 条
    ├─ 全部未命中 → 通过
    └─ 命中任意一条 → 弹出人机交互：
         "⚠️ 当前算子可能不属于 LayoutTransform 场景：
          违反判定 #{N}：{违反说明}
          是否仍按 LayoutTransform 路径继续？(yes/no)"
         ├─ yes → 记录用户确认，继续
         └─ no → 终止本路由
```

**典型例子**：Transpose、Permute（转置）；Slice、StridedSlice、Crop（切片）；Broadcast、ExpandDims（广播）；BatchToSpace、SpaceToBatch、SpaceToDepth、DepthToSpace（含隐藏 reshape 的坐标变换）。

**不支持场景**：算子含计算语义（走对应计算范式）、多 tensor 输入输出（concat / split / gather / scatter 等）、四种纯坐标变换以外的语义——回退到 [通用方法论](../general-methodology.md)，不在本范式内强行套用。

---

## 语言路由

按开发语言选择适配层。语言由调用方显式提供，或读取 `spec.yaml` 的 `op.language`；缺失或未知时先报告输入缺口，不选择语言适配层。

| 开发语言 | 加载内容 | 入口 |
|------|------|------|
| `ascendc` | 通用知识层 + AscendC 适配层 | [adapters/ascendc/index.md](adapters/ascendc/index.md) |
| `dsl`（CANNBotDSL） | 通用知识层 + DSL 适配层 | [adapters/dsl/index.md](adapters/dsl/index.md) |

**互斥规则**：一次任务只加载一个命中语言的适配层，例如命中了 ascendc，就不要去加载其他语言的适配层。

---

## 通用知识层索引

语言无关的知识，按任务阶段选取（完整检索表见 [generic/index.md](generic/index.md)）：

| 文档 | 覆盖 | 典型消费时机 |
|------|------|-------------|
| [generic/scene.md](generic/scene.md) | 坐标系与术语、四类场景模板分类与选择规则（含路径闸门）、数据流骨架、通用切分分析框架、能力边界 | 任何设计开始前建立场景模型 |
| [generic/transpose.md](generic/transpose.md) | 转置场景模型：坐标映射公式、完整推导示例、每个 ubAxis 的切分分析（DMA / NDDMA 两路） | 算子含轴顺序重排语义 |
| [generic/broadcast.md](generic/broadcast.md) | 广播场景模型：复制 / 广播坐标映射公式、完整推导示例、每个 ubAxis 的切分分析 | 算子含复制 / shape=1 扩展语义 |
| [generic/slice.md](generic/slice.md) | 切片场景模型：begin/end/stride 坐标映射公式、完整推导示例、每个 ubAxis 的切分分析 | 算子含裁剪 / 跳读语义 |
| [generic/logical-axis.md](generic/logical-axis.md) | 逻辑轴建模（隐藏 reshape）：逻辑轴拆分、坐标映射、切分边界分析、分段与分支降级规则 | 物理轴折叠多个语义维度（BatchToSpace 类） |
| [generic/tiling.md](generic/tiling.md) | 语言中立 Tiling 算法：全流程、合轴三算法、ubAxis/ubFactor 计算、多核切分、TilingData 公共字段 | tiling 设计 |
| [generic/capability-contract.md](generic/capability-contract.md) | 能力谓词契约：栈容量、对齐粒度、多维搬运能力等 | 选择搬运路径、新建语言适配层 |

---

## 消费规则

1. **按需加载**：先读对应语言适配层的 index，再展开当前问题需要的叶子文档；单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。
2. **能力真值**：通用层引用的平台能力（栈容量、对齐粒度、多维搬运能力、容量上限）以命中语言适配层的 `capability-mapping.md` 真值为准；未知能力保留待验证，在产出中声明假设并给出验证义务。
3. **设计产出**：设计文档必须满足命中语言适配层的设计约束——AscendC 见 [adapters/ascendc/design-spec.md](adapters/ascendc/design-spec.md)（自包含、算法完整内联、伪码端到端、DoCopyIn 自包含），DSL 见 [adapters/dsl/design-spec.md](adapters/dsl/design-spec.md)（视图组合可执行、搬运显式、尾块自包含、Tiling 可追溯）；各设计章节的知识来源映射见对应文档。
4. **实现检视**：编码前按命中模板的切分分析核对伪码与参数表逐项落实；本范式暂无参考实现目录，接入形态（`<<<>>>` 内核直调 / aclnn 注册）由上层工作流技能负责（本仓 `ops/ascendc-direct-invoke-template` / `ops/ascendc-registry-invoke-template`），不在本范式范围。
5. **工程与编码约定**：AscendC 下目录命名、REG_OP、TilingData/TilingKey、kernel 侧硬约束见 [工程基础设施与编码约定](adapters/ascendc/interface-conventions.md)，binary 编译配置见 [binary-config.md](adapters/ascendc/binary-config.md)，值依赖输入契约见 [value-dependency.md](adapters/ascendc/value-dependency.md)；DSL 下视图/搬运/尾块/64 位约定见 [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md)，API 白名单见 [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md) §5。
6. **范式优先级**：本范式的专用知识优先于 agent 通用知识；同一设计点结论冲突时，以本范式指向的必读文件为准。
