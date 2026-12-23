# mask 极性分析与逐元素对应注入（DSL 落地）

> **定位**：DSL 设计文档中 MaskPredicate 补充能力的注入实现：注入位置、`dsl` 代码块产出形式与数量校验表达。语言中立的极性与对应契约见 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md)；范式入口（门禁校验 / 基础范式路由）见 [../../patterns.md](../../patterns.md)。
>
> **版本锚**：CANNBotDSL 0.8 系列（本适配层核对 0.8.4；Ascend 950PR/950DT，arch35）。API 实体与约束见 [capability-mapping.md](capability-mapping.md)；其他版本/SoC 须重新核实。

---

## 1 注入位置与产出形式

基础范式设计文档完整写完后，向其中注入：

- **注入位置**：基础范式设计文档的 **Kernel/Compute 章节中、`vf(mode="simd")` 代码块之前**，新增 `##### mask 极性分析与逐元素对应` 子节；子节中的 `dsl` 代码块给出谓词构造与选择逻辑，实际合并到基础范式 VF 计算段时按原有结构落位，不新增或重排基础范式骨架。
- **产出内容**：
  1. 显式回答 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) §2 的三问；
  2. mask 与 data 的逐元素对应表（mask 读入数量 / 谓词 lane 消耗 / data 元素数量）；
  3. 一段 `dsl` 代码块，包含 mask 载入或展宽、谓词构造、`vselect` 选择、尾块与写回；
  4. 广播场景的复用轴与 lane 起点核对结论（如有）。
- **代码标记**：产出代码块标 `dsl`，禁止标 `regbase`，禁止写 AscendC API 或伪码替代关键调用。

注入目标的基础范式可能是 Elementwise 形态、Broadcast 形态或其他 `paradigms` 命中的范式；**不得按 MaskPredicate 重写基础范式骨架**。

---

## 2 极性到 DSL 表达

先由算子计算表达式确定“mask 为 1 / 0 时分别做什么”，再选谓词构造与 `vselect` 参数顺序：

| 规格语义（示例） | 谓词构造 | 选择表达 |
|------|------|------|
| `masked_fill(x, mask, value)`：mask 为 1 填 value，为 0 保留 x | `pred = vnes(mask_reg, 0, mask=exec)`（非零为真；恰好等于 1 为真时用 `veqs(mask_reg, 1, mask=exec)`） | `out = vselect(fill, x, cond_mask=pred)` |
| `where(mask, x, y)`：mask 为 1 取 x，为 0 取 y | 同上 | `out = vselect(x, y, cond_mask=pred)` |
| 规格定义 mask 为 0 时执行填充、为 1 时保留 | `pred = veqs(mask_reg, 0, mask=exec)`；或先按 1 为真构造再 `mask_not` | `out = vselect(fill, x, cond_mask=pred)` |

约束：

1. `vselect(src_true, src_false, cond_mask=pred)` 在谓词位为 1 时取 `src_true`，为 0 时取 `src_false`——**参数顺序就是极性表达**，必须与三问结论逐项对齐。
2. `vnes` 与 `veqs` 的选择由规格定义：mask 是“非零为真”还是“恰好为 1 为真”，不得默认。
3. 填充值 `fill`：标量用 `vdups(value, data_dtype, mask=exec)`；张量先 `vcast` 到 data dtype。`vselect` 两路 dtype 必须一致。
4. 禁止先按习惯写 `vselect(x, fill)` 再反推极性；极性错一个等于输出整体取反。

---

## 3 mask 载入与逐元素对应

以 bool/uint8 元素级 mask、data 为 8/16/32 位为例（bool 在 Host 侧零拷贝视图为 uint8；完整映射见 [capability-mapping.md](capability-mapping.md) §2）：

| data 位宽 | mask 载入/展宽 | 谓词构造 |
|------|------|------|
| 8 位 | `vload(mask_ub, mask_off)` | `pred = vnes(mask_reg, dtypes.uint8(0), mask=exec)` |
| 16 位 | `vload_unpack(mask_ub, mask_off, unpack_mode="b8_to_b16")` | `pred = vnes(mask_reg, dtypes.uint16(0), mask=exec)` |
| 32 位 | `vload_unpack(mask_ub, mask_off, unpack_mode="b8_to_b32")` | `pred = vnes(mask_reg, dtypes.uint32(0), mask=exec)` |

`vload_unpack` 的补零展宽是 **lane 级**：一个 mask 字节对应一个展宽 lane，仍满足“1 个 mask 元素 → 1 个 data 元素”；它不是 bit 级展开。表中 `exec` 用 `create_mask("all", elem_bits=data_bits)` 生成；尾块改用 `update_mask(remaining, elem_bits=data_bits)`。

**代码骨架（data 32 位、mask uint8 示例）**：

```python
with vf(mode="simd"):
    exec = create_mask("all", elem_bits=32)        # 尾块改用 update_mask(remaining, elem_bits=32)
    mask_reg = vload_unpack(mask_ub, mask_off, unpack_mode="b8_to_b32")
    pred = vnes(mask_reg, dtypes.uint32(0), mask=exec)
    x = vload(x_ub, x_off)
    fill = vdups(value, x.dtype, mask=exec)
    out = vselect(fill, x, cond_mask=pred)
    vstore(out_ub, out_off, out, exec)             # 执行掩码，不是 pred
```

同形场景下：mask 元素数 == data 元素数；`pred` 的 `elem_bits` 与 data 元素位宽一致；每个 `pred` 位对应一个 data lane。

广播场景下：

- mask 读入元素数按**未广播的 mask shape** 计；谓词 lane 消耗按**展开后的 data 元素数**计；
- 同一 predicate 寄存器跨广播轴复用时，设计中必须写明“复用哪个轴、复用次数、每次复用的 lane 起点”；
- 跨步、转置或轴顺序变化不得默认复用，须单独验证。

---

## 4 数量校验表达

| 检查点 | DSL 表达 | 通过标准 |
|------|------|------|
| 同形元素对应 | `mask_elems == data_elems`（每个 tile） | 严格相等；无 1 对多 / 多对 1 |
| 谓词位宽 | `pred` 由 data 位宽对应的 `vload` / `vload_unpack` 路径生成 | `pred.elem_bits == data_bits`（8/16/32） |
| 每寄存器 lane 数 | `VL_T = 256 / data_bits` | b8=256 / b16=128 / b32=64 / b64=32 |
| 尾块有效位 | `update_mask(remaining, elem_bits=data_bits)` | 只选前 `remaining` 个 lane；无效 lane 不计算、不写回 |
| mask 读取量 | 8 位：256B；16 位：128B；32 位：64B | mask UB tile 按固定读取量分配/补齐，尾块无效字节置 0；起始地址按 32B 对齐 |
| 写回覆盖 | `vstore(..., exec)` | 覆盖本 tile 全部 data lane；若仅写 true 分支，须有 false 分支已预填的证明 |
| 写回掩码来源 | `exec`（full / tail） | 不得把 `pred` 直接作为 `vstore` 的 mask |
| 广播计数 | mask 读入数按未广播 shape；谓词 lane 按展开后 data 元素数 | 设计写明复用轴与次数，lane 起点核对通过 |

补充：

1. **禁止位级展开**：不得用 `vmask_load` 把元素级 mask 张量按 bit 载入；该路径会把 1 个 mask 元素拆成多个谓词，违反门禁。
2. **mask 缓冲补齐**：`vload_unpack` 按固定长度读取，尾块 mask 缓冲必须可安全读满；补零字节不会影响输出，因为无效 lane 由 `update_mask` 排除。
3. **写回覆盖**：若基础范式选择“先预填 x、再用 pred 掩码写填充值”，必须证明预填覆盖全部输出 lane；默认方案是 `vselect` 生成完整输出后按执行掩码写回。
4. **64 位 data**：b64 路径的谓词物化未在本适配层验证；使用 64 位 data 时须在设计中声明假设、给出验证用例，禁止把 32 位谓词方案直接外推。

---

## 5 集成指引速查

基础范式设计文档各章节，MaskPredicate 的注入点：

| 注入到的基础范式章节 | MaskPredicate 注入内容 |
|------|------|
| Kernel/Compute 章节中、`vf(mode="simd")` 代码块之前 | `##### mask 极性分析与逐元素对应`：三问回答、mask 为 1/0 的操作分支、mask 与 data 的逐元素对应关系 |
| `vf(mode="simd")` 计算段（基础范式原有代码内） | 将子节给出的 mask 载入/展宽、谓词构造、`vselect` 选择与执行掩码写回合并进计算段；填充值用 `vdups` / `vcast`；不改变基础范式骨架 |

**未列出章节**（Host/Launch、Tiling 切分、调度、同步、mask 数据搬运与类型转换的通用部分、输出搬运、内存管理、kernel 入口等骨架章节）→ **完全由基础范式负责，MaskPredicate 不介入**。

---

## 6 消费规则

| # | 规则 |
|---|------|
| 1 | 注入前必须完成 [../../patterns.md](../../patterns.md) §2.3 Pre-flight Checklist（基础范式已确定、设计文档已完整产出） |
| 2 | 极性与对应关系结论以 [../../generic/mask-polarity-contract.md](../../generic/mask-polarity-contract.md) 为准；本文只给 DSL 表达，不重定义契约 |
| 3 | 本文档不接管基础范式骨架章节；注入内容之外的实现细节（切分、搬运、同步、内存管理）遵循所选基础范式 |
| 4 | 语言互斥：只读 DSL 适配层 + 通用层 + 基础范式的 DSL 适配层（基础范式无 DSL 适配层时按 `general-methodology-dsl.md` 兜底）；不加载 AscendC 适配层、不参考其 API 与代码模板 |
| 5 | 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分为更小的子问题 |
| 6 | 设备计算归属：mask 构造、选择、填充值转换、尾块处理必须在 kernel 内完成；Host 不得用 torch 小算子补算 |

---

## 7 注入后自检

- [ ] 三问已显式回答，mask 为 1 / 0 的操作分支与计算表达式一致
- [ ] `vselect` 参数顺序与极性结论一致，并覆盖两个分支的用例
- [ ] mask 载入路径与 data 位宽匹配，`pred.elem_bits == data_bits`
- [ ] 同形场景 `mask_elems == data_elems`；广播场景写明复用轴与 lane 起点
- [ ] mask 缓冲按固定读取量分配/补齐，尾块无效字节置 0
- [ ] 尾块使用 `update_mask`，无效 lane 不计算、不写回
- [ ] `vstore` 使用执行掩码，语义 mask 未被直接用作写回掩码
- [ ] false 分支的值确实写入输出，输出 lane 无遗漏
- [ ] 未使用 `vmask_load` 对元素级 mask 做 bit 级展开
- [ ] 填充值转换的 rounding / saturate 已按规格声明
- [ ] 64 位 data、跨位宽谓词、广播复用等未验证项已声明假设与验证义务
