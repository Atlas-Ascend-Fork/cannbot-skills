# 设计知识读取

03 阶段按目标架构读取芯片规则，按算法家族读取 Operator 卡。本文件维护映射表、筛选条件和缺口处理；
入口与阶段流程见 [SKILL.md](../SKILL.md)。

## 硬件能力

目标 SoC 的片上容量、核数、频率、L2/内存和同步资源上限来自已安装的 `npu-arch` Skill，
不来自 CATLASS 知识仓，也不能凭经验值估算。

1. 先按 `references/npu-hardware-params.md` 的「§0 产品映射表」核对目标产品的 `SocVersion` / `NpuArch`，
   与启动时确认的目标产品及冻结的 `target_architecture` 一致后再继续；记录不一致时先修复可核验的映射，不在设计阶段更换目标产品。
2. 按架构读同文件对应小节，取 L0A/L0B/L0C/L1/UB/BT 容量、Cube/Vector 核数、频率、L2 与内存带宽；
   子型号差异（如 950PR PCIe 与 Server 的核数不同）按「子型号变化参数」确认，不能用同架构其它型号代替。
3. 设计只采用与冻结产品一致的型号参数，并在模板设计第 5 章记录取值及来源小节；开发阶段再按所选语言查证资源查询接口，以运行时查询值核对，不把设计参考值硬编码为运行时依据。
4. 该型号缺参数时列为知识缺口，按目标版本官方文档补证；不套用其他型号，也不把经验值当作实测值。

## 通用设计方法

读取知识仓的 `knowledge/ops/catlass/guides/design/task_pipeline_design.md`，即“任务与流水联合推导方法”，
并结合当前目标芯片规则、硬件能力和算子知识执行。原文已完整加载且版本一致时复用，不重复读取。

本文件只负责定位与加载，不复制推导步骤。当前架构规则和家族知识的读取方式继续沿用下文。

## 芯片规则

通过 `npu-arch` 获取目标 SoC 能力。从已确认的知识仓根目录，按冻结的 `target_architecture`
直接完整读取对应规则；目标记录缺失时先恢复启动时已确认的信息，无法核验则停止并询问，不猜测映射。更换目标产品需重新启动工作流。

| target_architecture | 知识仓内路径 |
|---|---|
| `atlas_a2_a3` | `knowledge/ops/catlass/guides/design/stage_design_atlas_a2_a3.md` |
| `ascend950` | `knowledge/ops/catlass/guides/design/stage_design_ascend950.md` |

核对正文、`platforms`、状态和版本，平台列表须包含目标产品。芯片规则缺失或无法确认时，
先修复知识路径或补齐规则，不跳过规则设计，也不用其他架构兜底。

## 算子家族知识

家族卡位于同一知识仓的 `knowledge/ops/catlass/operators/direct/transformer/attention/`。
按已冻结的标准 `algorithm_family` 使用下表定位 Markdown 文件；不通过简称或别名重新判断家族。

| algorithm_family | 文件名前缀 |
|---|---|
| `linear_attention` | `linear_attention_` |
| `block_sparse_attention` | `sparse_attention_` |
| `sparse_flash_mla` | `sparse_flash_mla_` |
| `block_sparse_attention_grad` | `block_sparse_attention_grad_` |
| `flash_attention_grad` | `flash_attention_grad_` |
| `flash_attention` | `flash_attention_`，排除 `flash_attention_grad_` |

`general` 不读取 Operator 卡。命中多个前缀时归入最长匹配的家族，前向与反向知识不能混用。
对候选文件先核对 frontmatter：`atlas_a2_a3` 对应实际目标产品的 `a2` 或 `a3`，`ascend950` 对应 `950`；
仅选择 `platforms` 明确支持目标产品、状态为 `stable` 或 `draft` 的卡片。平台缺失或不明确时列为知识缺口，
不默认适用。再完整读取计算语义匹配的正文，目录索引、文件名和摘要不能代替正文。
家族卡只提供算子特有知识，不能重复或覆盖通用设计规则。
没有匹配卡片时记录知识缺口，继续依据冻结接口、标杆和完整芯片规则设计，不移除架构条件或换用其他家族。
历史方案须核对适用形状、架构、精度和证据边界，draft 结论不能替代冻结 contract，
也不能直接固定本轮 Tile、缓冲份数或分核方式。
