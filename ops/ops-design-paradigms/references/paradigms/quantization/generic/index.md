# Quantization 通用知识层索引

> **层级**：通用知识层（generic/），语言中立。与语言适配层组合消费：先经 [../patterns.md](../patterns.md) 完成场景判定与语言路由，再按下表按需展开。

## 检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [quant-model.md](quant-model.md) | 量化数学模型：仿射量化（四支：scale/zp 输入的 real-quant 与 fake-quant、min/max args 属性驱动的 fake-quant、scale/offset 属性驱动的 real-quant）、反量化四变体与 dtype 推导、MX 量化概念（per-block 共享指数 / E8M0 / P·Q·M·B·K 视图 / scaleAlg 约束）、量化粒度模型（PT/PC/PH/PC_NDDMA）、方向与输出 | 写公式前对齐语义；判定算子方向/粒度/scaleAlg 合法性；理解 MX 记号 |
| [fake-quant-minmax.md](fake-quant-minmax.md) | TF min/max args 变体：适用判定、Nudge 公式、三套舍入/零点子口径、不变量与边界、精度与判别义务、AscendC/DSL 分工 | 属性驱动 per-tensor 假量化；固定舍入与零点写法；设计 must_distinguish 用例 |
| [quant-splitting.md](quant-splitting.md) | 静态量化切分算法模型：7 步总流程、合轴 2D/3D 规则、UB 预算字节模型（行相关/行无关）、四类粒度切核与 UB 切分公式（含 blockUnion）、四类粒度差异速查、可复用切分模式、切分常见错误 | 设计静态量化 Tiling；推导切核/UB 切分参数；核查切分方案 |
| [intake-checklist.md](intake-checklist.md) | 问诊清单：子分类（静态量化·反量化/动态MX/其他动态）、量化粒度、dtype·公式·原型三轮问诊与算子卡片模板 | 路由 Step 0 问诊阶段（仅张量参数场景）；产出算子卡片；确认 scaleAlg/y dtype 约束一致 |
| [capability-contract.md](capability-contract.md) | 能力谓词定义表（vl-fp32 / cacheline / ub-block / ub-capacity / core-num / atomic-dtype / fp8-overflow-ctrl）及使用示例 | 通用层文档遇到能力量谓词时查定义；新增谓词前先查重 |

## 使用规则

1. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题。
2. 通用层不含具体语言 API 的用法细节；文中出现的能力量（VL、cacheLine、ub-block 等）以 [capability-contract.md](capability-contract.md) 谓词表达，真值见命中语言适配层的 capability-mapping。
3. 具体语言的实现（API 用法、TilingKey/TilingData、代码模板、约束、调试）在适配层（`../adapters/<lang>/`），不在本文档族内。
