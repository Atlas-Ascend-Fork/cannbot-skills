# LayoutTransform 范式通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层（`../adapters/<lang>/`）组合消费，语言路由见 [../patterns.md](../patterns.md)；能力量统一以 [capability-contract.md](capability-contract.md) 谓词表达。

## 检索表

| 文档 | purpose | read_when | keywords |
|---|---|---|---|
| [scene.md](scene.md) | 坐标系与术语、四类场景模板分类与选择规则（含路径闸门）、数据流骨架、通用切分分析框架、能力边界 | 任何设计开始前建立场景模型 | ubAxis、DMA、NDDMA、栈位、主块、尾块 |
| [transpose.md](transpose.md) | 转置场景模型：坐标映射公式、DMA/NDDMA 两路完整推导示例、每个 ubAxis 的切分分析 | 算子含轴顺序重排语义 | perm、转置、非尾轴、尾轴 |
| [broadcast.md](broadcast.md) | 广播场景模型：复制/广播坐标映射公式、完整推导示例、每个 ubAxis 的切分分析 | 算子含复制或 shape=1 扩展语义 | 复制、广播、回退重读、R |
| [slice.md](slice.md) | 切片场景模型：begin/end/stride 坐标映射公式、完整推导示例、每个 ubAxis 的切分分析 | 算子含裁剪或跳读语义 | begin、end、stride、裁剪、跳读 |
| [logical-axis.md](logical-axis.md) | 逻辑轴建模（隐藏 reshape）：逻辑轴拆分、坐标映射、切分边界分析、分段与分支降级规则 | 物理轴折叠多个语义维度（BatchToSpace 类） | reshape、bs、block 轴、回绕、分段 |
| [tiling.md](tiling.md) | 语言中立 Tiling 算法：全流程、合轴三算法、ubAxis/ubFactor 计算、多核切分、TilingData 公共字段、模板选择键 | tiling 设计 | 合轴、bufferSize、startAxis、perCoreCount |
| [capability-contract.md](capability-contract.md) | 能力谓词契约：栈容量、对齐粒度、多维搬运能力等谓词定义与使用规则 | 选择搬运路径、新建语言适配层 | 谓词、真值、闸门、能力缺口 |

## 使用规则

1. 路由判断（算子是否属于本范式）只在 [../patterns.md](../patterns.md) §场景判定，本层不承担路由。
2. 能力真值由命中语言的 capability-mapping 提供；本层文档不出现语言 API 与数值，谓词缺失真值时报告能力缺口，不默认换路。
3. 单个子问题最多展开 5 个叶子文档，仍未闭环则拆分为更小的子问题。
