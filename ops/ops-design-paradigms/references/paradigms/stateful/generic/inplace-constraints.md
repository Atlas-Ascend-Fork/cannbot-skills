# in-place（assign）数据流约束

> 场景 A（单次 launch 内"读取 → 计算 → 回写"，不跨 launch 持久化）的标准约束。场景判定见 [../patterns.md](../patterns.md)；场景 B（GM workspace 持久化）为待补充缺口，不在本文范围。

**判据**：in-place 输入在单次 kernel launch 内完成"读取 → 计算 → 回写"，不需要跨 launch 持久化中间状态。

---

## 1 硬件能力边界（in-place 读改写禁令）

- **片上存储（能力谓词：目标平台的不经 global memory 的编程可见存储，如 UB）不支持同一 buffer 在同一循环内 in-place read-modify-write**。
- 对单次二元操作仍需 `src0 + src1 + dst` 三块独立片上 buffer。
- CopyIn 与 CopyOut 必须使用独立片上 buffer，禁止把 CopyOut 目标 buffer 复用作 CopyIn 源。

> 举证来源：broadcast 范式 Adam apply one assign 参考设计（内部仓 design 文档 §2.2 "RegBase 边界"、§2.6 "RegBase 无法做到同等的 in-place 覆写"；开源仓不随附源文档，约束结论以本节为准）。能力谓词在具体语言的真值（存储层级命名、是否支持 in-place RMW）以该语言适配层为准；DSL 见 [../adapters/dsl/capability-mapping.md](../adapters/dsl/capability-mapping.md)，AscendC 适配层建立前按输入缺口上报，不得默认假设支持。

## 2 CopyOut 顺序约束

- in-place 输入的 CopyOut 必须晚于该 input 所有 CopyIn 完成。
- GM 地址重叠：提前 CopyOut 覆写会污染尚未读取的输入数据。
- 多 tile 场景下，同一 in-place 输入的 CopyIn 与 CopyOut 必须按 tile 顺序串行，禁止乱序回写。

## 3 多核写回顺序约束

- 跨核时 in-place 输入的写回需考虑核间数据归属，禁止跨核覆写他人 tile。
- 多核切分按主范式执行，in-place 不改变切分逻辑，只约束写回时机。

## 4 Buffer 与 UB 预算

- in-place 是 GM 层地址关系，不新增片上 buffer 需求、不改变主范式的 UB 预算。
- CopyIn/CopyOut 的 buffer 物理独立要求见 §1；buffer 命名与布局仍由主范式规划。

## 5 tiling 参数约束

- in-place 是 GM 地址关系，不影响 Tiling 切分逻辑。
- 主范式的 tiling 参数结构原样使用，**不新增 Stateful 专属字段**。
