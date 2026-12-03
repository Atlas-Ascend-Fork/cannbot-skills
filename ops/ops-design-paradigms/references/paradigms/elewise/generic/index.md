# EleWise 通用知识层检索表

| 文档 | purpose | read_when |
|------|---------|-----------|
| [scene.md](scene.md) | EleWise 定义、场景判定流程（Shape 判定 + dtype×运算分支）、通用规则、支持与不支持场景 | 建立场景模型、判定算子是否属于本范式 |
| [tiling.md](tiling.md) | 语言中立 Tiling 算法：多核切分、UB 切分、首/尾 block 切片消费模型、升精度分支 UB 预算 | tiling 设计 |
| [capability-contract.md](capability-contract.md) | 能力谓词定义表（`minCoreSliceBytes` 等）与使用示例 | 解读 tiling 公式中的能力相关量、新建语言适配层时补真值 |
