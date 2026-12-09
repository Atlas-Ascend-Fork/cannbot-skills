# mask 极性分析与逐元素对应注入（AscendC 落地）

> **定位**：AscendC 设计文档中 MaskPredicate 补充能力的注入实现：注入位置、产出形式与数量校验的 AscendC 表达。语言中立的极性与对应契约见 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md)；范式入口（门禁校验 / 基础范式路由）见 [../../patterns.md](../../patterns.md)。

---

## 1 注入位置与产出形式

基础范式设计文档写完后，向其中注入：

- **注入位置**：基础范式设计文档的 **VF 代码之前**，新增 `##### mask 极性分析与逐元素对应` 子节。
- **产出内容**：一段 regbase 代码块，写明本算子 mask 为 0/1 时分别执行的操作，以及 mask 如何驱动后续计算；并显式回答极性契约三问（[../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) §2）。
- **代码标记**：产出代码块标 `regbase`，禁止以伪码替代。

---

## 2 数量校验的 AscendC 表达

逐元素对应契约（[../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) §3）在 AscendC 中的核对点：

1. **切分后数量对应**：每个 tile 内 CopyIn 搬入的 mask 元素数量必须与对应 data 操作数数量严格相等；mask 与 data 非同形（广播场景）时按广播关系折算正确数量。
2. **搬入搬出数量校验**：严格检查 regbase 计算时 mask 与 data 的 CopyIn 搬入数量、StoreAlign 搬出数量是否一一对应，禁止数量错位。
3. **非一一对应的处理**：出现一对多或多对一时，按实际对应关系重新计算各操作数的处理数量，逐一检查对应关系。

---

## 3 集成指引速查

基础范式设计文档各章节，MaskPredicate 的注入点：

| 注入到的基础范式章节 | MaskPredicate 注入内容 |
|------------------------|------------------------|
| VF 代码之前 | `##### mask 极性分析与逐元素对应`：mask 为 0/1 对应的操作分支、mask 与 data 的逐元素对应关系 |

**未列出章节**（Tiling 切分 / 调度 / 同步 / mask 数据搬运与类型转换 / 输出搬运 / 内存管理 / VF 函数签名等骨架章节）→ **完全由基础范式负责，MaskPredicate 不介入**。

---

## 4 消费规则

| # | 规则 |
|---|------|
| 1 | 注入前必须完成 [../../patterns.md](../../patterns.md) §2.3 Pre-flight Checklist（基础范式已确定、设计文档已完整产出） |
| 2 | 极性与对应关系结论以 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) 为准，本文只给 AscendC 表达，不重定义契约 |
| 3 | 本文档不接管基础范式骨架章节；注入内容之外的实现细节（同步、搬运、内存管理）遵循所选基础范式 |
