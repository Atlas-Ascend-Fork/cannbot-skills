# MaskPredicate 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层（adapters/dsl/）。语言中立的 mask 极性与逐元素对应契约见 [../../generic/index.md](../../generic/index.md)；范式入口（门禁校验 / 基础范式路由 / 语言路由）见 [../../patterns.md](../../patterns.md)。
>
> **版本锚**：CANNBotDSL **0.8 系列**（本适配层核对 0.8.4；Ascend 950PR/950DT，arch35）。API 实体与编译行为按该版本口径整理；0.7.x、其他 SoC 或其他 DSL 版本须重新核实，禁止外推。
>
> **范围**：仅覆盖 MaskPredicate 的补充能力——mask 极性对齐与逐元素对应在 DSL 设计文档中的注入。完整设计文档骨架（Host/Launch、切分、搬入搬出、Buffer 规划、同步）由基础范式负责；本适配层不接管。

## 1 定位

本目录承载 MaskPredicate 补充范式中**强耦合 CANNBotDSL** 的知识：mask 作为元素级数据张量如何物化为 DSL 谓词寄存器、极性如何映射到 `vselect`、逐元素数量如何校验，以及设计文档中的注入位置与产出形式。开发语言为 `dsl` 时，与通用知识层组合消费：

```
通用契约（generic/）× 基础范式 DSL 适配层 × DSL mask 注入（本目录）
→ DSL 设计与代码产出
```

**与 AscendC 适配层的差异**：

| 差异 | DSL 形态 | 影响 |
|------|---------|------|
| 注入产物 | `dsl` 代码块（`vf(mode="simd")` 计算段；注入子节写在 VF 代码之前） | 不产出 AscendC regbase 代码，不读取 AscendC API |
| mask 表示 | 输入 mask 是元素级数据张量（bool/uint8/int32 等）；DSL 计算使用谓词寄存器 `Mask`（按 lane 一位） | 必须先显式物化谓词，不能把 mask 张量直接当 `Mask` |
| 物化路径 | 数据载入/展宽 + 比较（`vload` / `vload_unpack` + `vnes` / `veqs`） | `vmask_load` / `vmask_store` 是位掩码存取，不是元素级 mask 张量的默认路径 |
| 选择表达 | `vselect(src_true, src_false, cond_mask=pred)`：谓词为 1 时取 `src_true` | 参数顺序即极性，必须与计算表达式逐项对齐 |
| 数量单位 | 以 VL=256B 的 lane 数计：b8 256 / b16 128 / b32 64 / b64 32 | 切分、尾块与写回按 data 元素位宽核对 |
| 基础范式 | 基础范式已有 DSL 适配层则按该层消费；没有（如当前 Elewise）按 [general-methodology-dsl.md](../../../general-methodology-dsl.md) 产出骨架 | 不回退读取基础范式的 AscendC 适配层 |

## 2 阅读路径

| 任务阶段 | 入口 | 内容 |
|------|------|------|
| 注入前门禁与路由 | [../../patterns.md](../../patterns.md) §1/§2 | 门禁校验、基础范式路由、Pre-flight Checklist |
| 基础范式骨架 | 基础范式 `patterns.md` → 其 `adapters/dsl/index.md`；无 DSL 适配层时用 [general-methodology-dsl.md](../../../general-methodology-dsl.md) | Host/Launch、切分、搬运、Buffer、同步（MaskPredicate 不介入） |
| 极性契约 | [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) | 三问自检、逐元素对应、注入原则（语言中立） |
| 能力真值 | [capability-mapping.md](capability-mapping.md) | mask 物化路径、极性、lane 数、dtype 转换、尾块、写回、待验证项 |
| 注入实现 | [mask-injection.md](mask-injection.md) | 注入位置、`dsl` 代码块骨架、数量校验表达、注入后自检 |

## 3 能力映射

本语言对通用契约要素的 DSL 真值、API 实体与验证义务见 [capability-mapping.md](capability-mapping.md)。通用层中引用的能力项（mask 载入、谓词构造、选择、填充、尾块、写回等）一律以该文件填值为准；标注**待验证**的项不得当作已验证真值使用，须在产出中显式声明假设。

## 4 公共知识依赖

MaskPredicate 自身不引入新的跨范式公共依赖。注入目标章节的搬运、同步、内存管理等实现规范由所选基础范式（及其 DSL 适配层）决定，按该基础范式的公共依赖加载。

- 基础范式已有 DSL 适配层：只读其 `adapters/dsl/`，不加载 `adapters/ascendc/`。
- 基础范式尚无 DSL 适配层：按 [general-methodology-dsl.md](../../../general-methodology-dsl.md) 产出基础设计文档骨架，再由本适配层注入 mask 判定；不得借用 AscendC 适配层的 API、模板或代码。
- 不使用 `common/ascendc/` 下的同步/搬运手册作为 DSL 依据。

## 5 消费规则

| # | 规则 |
|---|------|
| 1 | 语言路由命中本适配层后，只读本适配层 + 通用层 + 基础范式 DSL 层，不加载 AscendC 适配层 |
| 2 | 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题 |
| 3 | 注入产物标 `dsl`；关键调用（mask 载入/展宽、谓词构造、`vselect`、写回）不得以伪码替代 |
| 4 | 未被 [mask-injection.md](mask-injection.md) 集成指引列出的骨架章节完全由基础范式负责，本适配层不介入 |
| 5 | 设备计算归属：mask 构造、选择、填充值转换、尾块处理必须在 kernel 内完成；Host 不得用 torch 小算子补算 |
| 6 | 能力真值以 [capability-mapping.md](capability-mapping.md) 为准；待验证项按“假设 + 验证义务”输出，禁止编造 DSL API 签名/行为 |

## 6 参考实现

本范式暂无专属 DSL 参考实现。需要核对 API 用法时，可参考 CANNBotDSL 0.8 官方文档中的 `vselect`、`veqs` / `vnes`、`vload_unpack`、`update_mask`、`vstore` 示例，以及编程指南“比较与选择”“尾块处理”章节；这些示例只用于核对 API 语义与组织方式，不作为当前算子的模板或参数默认值。
