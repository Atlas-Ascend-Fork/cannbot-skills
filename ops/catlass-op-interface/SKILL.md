---
name: catlass-op-interface
description: CATLASS 算子六阶段开发工作流的 01 接口确认。用于确认公开接口和计算语义，并初始化或恢复 workflow。触发：开始 CATLASS 算子，或 workflow 处于 interface 时。
---

# 01 接口确认

## 阶段说明

| 输入 | 本阶段处理 | 输出 |
|---|---|---|
| 用户需求、接口资料、测试或参考实现、启动时已确认的目标产品、性能目标（用户提供；未提供时由 03 生成）与主 case（用户提供或从标杆提取并确认） | 确认公开接口、支持范围和计算语义 | `docs/api.md`（含主 case 与来源）、已确认的 `algorithm_family` 与 `target_architecture` |

## 全程约束

- 构建产物、日志、缓存和临时文件均限定在允许的工作目录内；环境配置按工作流入口管理。
- 公开文档、Host、TilingData、Kernel 入口和测试的签名保持一致；同一公开接口在不同 SoC 上保持一致。
- 支持范围必须表达参数组合限制；后续模板完整覆盖冻结范围，验证阶段不得自行放宽边界语义。
- 主 case 必须可追溯：来源写「用户提供」或「标杆自测/示例提取并经用户确认」；标杆给出多组形状时取其中完整可运行的一组，取不出时在 `docs/api.md` 写明理由。主 case 用于性能必测；与标杆自测形状不同时两者都登记。02 按[标杆验证范围](../catlass-op-reference/SKILL.md#标杆验证范围)选取 CPU 用例。
- 目标芯片由工作流启动时确认，按 `atlas_a2_a3`（Atlas A2/A3 系列）或 `ascend950`（Ascend 950PR&950DT 系列）写入 `target_architecture`；产品型号保留在接口文档。已登记家族均支持这两类架构，知识卡覆盖不限制接口支持范围；实现语言的架构限制由 04 核对。更换目标产品需重新启动工作流。
- 接口修正保留原任务与返回位置，按影响范围标记下游结论失效；重新确认后交 02 核对标杆与精度策略，按其恢复规则接续，不当作首次开发清空已有进度。

## 进入路由

| 当前状态 | 处理策略 |
|---|---|
| 未初始化，或算子 `interface / null` | 从“执行流程”中的步骤 1 开始执行 |
| 算子 `interface / interface_problem` | 接口变更修正：从“执行流程”中的步骤 1 开始执行 |

## 执行流程

| 顺序 | 执行动作 | 完成标志 |
|---|---|---|
| 1 | 核对入口已确认的目标芯片、环境与写入范围；缺项退回入口集中弹窗询问，补齐后完成只读检查；环境不符先修复激活或路径，仍无法核对则询问；修正任务同时核对变更范围和受影响的已验收结论 | 信息齐备且环境核对通过后才初始化 |
| 2 | 新工程按工作流入口指定的《状态更新接口》“作用域与版本”初始化，已有工程读取状态；校验 `docs/workflow.json`。新旧工程统一使用 `schema_version=2`；已有文档、证据路径和内容指纹保持原样，无需迁移。阶段工作稿与准出快照按《状态更新接口》管理，缺少记录时沿显式证据或任务引用核对，无法定位则报告缺失。初始化或校验失败按入口的失败与重试规则核对已生成文件，仅修复可核验的问题，不覆盖已有内容或猜测阶段 | 状态校验通过 |
| 3 | 按下方[家族判定](#家族判定)确定 `algorithm_family`，按已确认芯片核对 `target_architecture`；本阶段资料冲突统一按“用户明确说明和公开接口 → 测试与示例 → 参考实现 → 其他资料”裁决，语义未定义或仍有争议时向用户确认 | 家族与架构已确认 |
| 4 | 确认接口签名，列出 shape、dtype、layout、属性、可选输入及组合约束；预留参数须明确类型、当前行为、Host 校验及兼容方式；说明空输入、尾块、非法输入及 NaN/正负 Inf 的允许条件和传播、转换或拒绝行为；同时确认主 case 的 shape、dtype、layout、batch/序列组织与来源，未取得用户确认不得进入步骤 5 | 完整合法输入范围及边界语义明确，且主 case 已确认后才冻结 |
| 5 | 写入 `docs/api.md` 的“接口签名”“支持范围”“边界行为”“主 case”四个二级标题，记录家族、目标产品及主 case 的来源和确认结果。用户另有性能目标或约束时，保留原值和适用范围。明确的全局用户 workspace 上限在“支持范围”写为“用户 workspace 上限：N B”；未约定则省略。标杆或对齐样例引用工程相对路径或资料标识；仅在聊天中提供的原件按授权留存 | 仅凭交付件可找回已确认输入；环境设置、私有路径留在本地配置 |
| 6 | 对照本地配置移除文档中的私有环境标识、连接信息和私有路径。运行 `python scripts/validate_interface.py --api <operator>/docs/api.md`，通过后请用户确认接口、支持范围、计算语义和主 case | 未通过则返回步骤 3–5 修正后重验；均通过后进入[准出路由](#准出路由) |

### 家族判定

根据公式、输入输出及稀疏/梯度语义选择 `scripts/validate_workflow.py` 登记的家族，不只按名称或 API 名判断。

| algorithm_family | 判定依据 |
|---|---|
| `linear_attention` | 已确认的线性注意力计算语义 |
| `block_sparse_attention` | 前向注意力，以 Q 块 × KV 块的二值 block mask 选择 KV 块 |
| `block_sparse_attention_grad` | 对应块稀疏反向，含梯度输入输出及块 mask 或反向分核 metadata |
| `sparse_flash_mla` | latent 压缩、共享 KV 的 MLA 语义，按接口核对窗口、压缩、索引及配套 metadata |
| `flash_attention` | dense 前向 `O = softmax(scale·QKᵀ[+mask])·V`，KV 块全选，无块稀疏 mask；包括 MHA/GQA/fused attention，如 `aclnnFlashAttentionScore` 语义 |
| `flash_attention_grad` | dense 反向，含 dO 等反向输入和梯度输出，KV 块全选，无 block mask 或反向 metadata，如 `torch_npu.npu_fusion_attention_grad` 语义 |
| `general` | 不属于上述家族的 CATLASS 直调算子 |

前向与反向、dense 与块稀疏分别判定；公式相似不代表 ABI、调度或验收结论通用。语义不足时先询问。

### 既有工程接入

没有 `docs/workflow.json` 的既有工程进入六阶段前，先做基线登记：

1. 盘点现有接口、标杆、设计、实现、测试与性能证据，记录版本和路径；
2. 与用户确认各阶段沿用的材料和结论，列出未覆盖项；
3. 初始化 v2 状态，把确认后的路径写入对应记录；已有 v2 状态直接校验并继续，保留现有文件及证据引用；
4. 从最早受影响的阶段接入，只补必测证据，不为流程完整重做未受影响的阶段。

用户只要求独立设计、生成代码或调优、不需要状态跟踪时，按各阶段 Skill 的「独立使用」说明执行，不初始化 workflow。

## 准出路由

步骤 6 的校验与用户确认均通过后执行。

| 结果条件 | 处理策略 | 转移事件 | 下一状态 |
|---|---|---|---|
| 接口验收通过，家族与目标产品均已确定 | 写入已确认的 `algorithm_family` 和 `target_architecture` | `interface_accepted` | 算子 `reference / null` |

接口验收通过后写入家族和已确认的架构：

```bash
python scripts/transition_workflow.py \
  --workflow <docs/workflow.json> --event interface_accepted \
  --algorithm-family <algorithm_family> \
  --target-architecture <target_architecture> --request <interface-request.json>
```

请求文件包含 `{"record":"docs/api.md","confirmed":true}`，在用户确认后填写。各阶段共用的作用域、证据和任务参数见工作流入口指定的《状态更新接口》。

状态更新成功后，进入 [02 标杆生成](../catlass-op-reference/SKILL.md)。
