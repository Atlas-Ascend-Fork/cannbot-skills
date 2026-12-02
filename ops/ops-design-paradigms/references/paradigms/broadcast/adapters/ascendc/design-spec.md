# Broadcast 范式 Ascend C 设计约束

## 输入与输出

输入为算子公式、公开接口、形状与类型范围、目标平台事实，以及当前设计问题。输出为适用场景、模板参数、TilingData、资源与同步约束和验证要点；文档文件名与章节组织由调用方指定。

## RegBase 定量校验（设计与评审必经）

当前任务负责具体 Host Tiling / UB 预算时，执行 [设计校验契约](../../../common/regbase-design-validation.md) 的三脚本管线并交付输入输出证据；文档组织由调用方决定，执行责任不顺延到 Kernel 或分支任务。评审须核验真实证据（独立文件或完整内嵌块）、脚本结论与 UB 字节预算，不以文档声明代替执行。纯知识查询不要求运行脚本。Cast 依据 [Cast 转换与物化](../../../common/vf-split-fusion-rules.md#cast-转换与物化) 记录具体实现类别与物化位置，融合和 UB 预算必须使用同一口径。

先核实 C1′ 的实际能力，再判 C8 边界并执行 C10 合并复核；设计与评审均须检查边界成本表。Reduction 合并阶段时保留逻辑阶段到物理流的覆盖映射，单段方案同样交付证据。

## 按主题读取

- 模板与数据结构：[overview](overview.md)。
- 输入与轴处理：[tiling-preprocess](tiling-preprocess.md)。
- 入口与分发：[kernel-entrance](kernel-entrance.md)。
- 逻辑与物理存活节点：[dag-buffers](dag-buffers.md)。
- Host 切分：[tiling](tiling.md)。
- Kernel 搬运与计算：[kernel-template](kernel-template.md)。
- 坐标与广播辅助函数：[kernel-helpers](kernel-helpers.md)。

## 一致性检查

- 分支覆盖与规格范围一致；TilingKey 的取值与 Kernel 模板实例对应。
- TilingData 每个字段的 Host 来源与 Kernel 消费含义一致。
- 未融合基线、配槽映射和物理峰值以三脚本证据为准；固定额外空间单列，实际资源预算与切分参数一致。
- 搬入、计算、搬出各阶段的尾块、布局和同步规则有明确依据。
- API 验证状态查阅 [API 白名单](../../../../knowledge/api/regbase_api_whitelist.md)，未知项输出为待验证。
- 精度验证使用独立参考结果，并覆盖实际分支与边界。
