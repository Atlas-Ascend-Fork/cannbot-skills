# AscendC 硬件级 In-Place 指南：Read-Modify-Write 与地址重叠

硬件级 in-place 分两类：

- **Read-Modify-Write**：dst 同时出现在计算公式右侧（被读）和左侧（被写），硬件执行 read-modify-write 语义，dst 旧值参与运算后结果写回同一地址。
- **地址重叠（aliasing）**：dst 不在公式右侧，但硬件支持 src 与 dst 地址重叠，从而实现 in-place 效果。

---

## 一、Read-Modify-Write 指令

### 1.1 指令完整清单

| 指令 | API 层级 | 计算公式 | dst 角色 | 备注 |
|------|---------|---------|---------|------|
| **MulAddDst** | Vector + Reg | `dst = src0 × src1 + dst` | 被加数 | c_api 等价 `asc_fma` |
| **MulDstAdd** | Reg | `dst = dst × src0 + src1` | 被乘数 | c_api 等价 `asc_madd` |
| **Axpy** | Vector + Reg | `dst = scalar × src + dst` | 被加数 | scalar 在寄存器不占 UB；c_api 等价 `asc_axpy` |
| **FusedMulAdd** | Vector | `dst = src0 × dst + src1` | 被乘数 | c_api 等价 `asc_mul_add` |
| **MulAddRelu** | Vector | `dst = Relu(src0 × dst + src1)` | 被乘数 + Relu | 原 FusedMulAddRelu；c_api 等价 `asc_mul_add_relu` |
| **Unsqueeze** | Reg | 非算术操作 | 同一寄存器作源和目的 | 执行解压缩，读写同一寄存器 |

### 1.2 约束

| 约束 | 说明 |
|------|------|
| **持有分析按写处理** | 原地读写指令的 buffer 在存活节点分析中按"写"处理，占用一个写节点 |

### 1.3 不可 in-place 的指令及原因

| 指令 | 原因 |
|------|------|
| `Quantize`/`Dequantize`/`Antiquantize` | 不支持地址重叠 |

---

## 二、地址重叠实现 In-Place（dst 不在公式右侧）

除上节 read-modify-write 指令外，还有大量基础 API 的 dst 不在计算公式右侧（非 read-modify-write），但硬件支持 **src 与 dst 地址重叠**（aliasing），从而实现 in-place 效果。例如 `Muls(x, x, 1.0)`。

> 按目标芯片、SDK、API 层级和重载核对具体操作数、dtype、重叠范围及迭代条件。缺少直接覆盖本次调用的依据时，使用独立目的槽并重核容量；与冻结设计冲突时交主 Agent 协调。

### 2.1 支持地址重叠的 API 清单

| 类别 | API | 公式 |
|------|-----|------|
| **二元计算** | `Add`、`Sub`、`Mul`、`Div`、`Max`、`Min`、`And`、`Or`、`ShiftLeft`、`ShiftRight` | `dst = src0 op src1` |
| **标量计算** | `Muls`、`Adds`、`Maxs`、`Mins`、`LeakyRelu` | `dst = src op scalar` |
| **一元计算** | `Abs`、`Exp`、`Ln`、`Sqrt`、`Rsqrt`、`Reciprocal`、`Relu`、`Neg`、`Not` | `dst = op(src)` |
| **融合计算** | `AddRelu`、`SubRelu`、`MulCast`、`AddReluCast`、`SubReluCast`、`AbsSub`、`ExpSub` | `dst = fused(src0, src1)` |
| **数据搬运** | `DataCopy`（UBToUB）、`TransDataTo5HD` | `dst = copy(src)` |
| **比较选择** | `Select`、`GatherMask` | `dst = select(...)` |

### 2.2 通用地址重叠约束

来源：`asc-devkit/docs/zh/api/SIMD-API/通用说明和约束.md` L66-78

**单次迭代内**：源操作数与目的操作数必须 **100% 完全重叠**，不支持部分重叠。

**多次迭代间**：一般不支持前序迭代的 dst 与后序迭代的 src 重叠（第 N 次迭代的 dst 可能覆盖第 N+1 次的 src，导致结果错误）。

**例外**（以下 API 在 half/int32_t/float 下支持跨迭代 dst 与 src1 重叠）：

- `Add`、`Sub`、`Mul`、`Max`、`Min`、`AddRelu`、`SubRelu`
- 约束：仅限 dst 与第二个源操作数（src1）重叠，且 `src1RepStride` 或 `dstRepStride` 必须为 0

### 2.3 地址重叠约束补充说明

| 约束 | 说明 |
|------|------|
| **灵活标量接口单点元素** | `Adds_flexible_scalar`、`Muls_flexible_scalar`、`Subs_flexible_scalar`、`Divs_flexible_scalar`、`Maxs_flexible_scalar`、`Mins_flexible_scalar`、`Compares_flexible_scalar`、`Select_flexible_scalar` 在源操作数为 LocalTensor 单点元素时**不支持**地址重叠 |
| **Axpy/MulAddDst/MulAddRelu/FusedMulAdd half→float** | 源操作数为 half、目的操作数为 float 时不支持地址重叠 |
| **明确不支持的 API** | `Interleave`、`DeInterleave`、`MrgSort`、`MrgSort4`、`Quantize`、`Dequantize`、`Antiquantize` 不支持地址重叠 |

### 2.4 Reduce 和 Cast 的操作数约束

| 接口及操作数 | 判定依据 |
|---|---|
| 基础 `ReduceSum` 的 dst 与 sharedTmpBuffer | 接口使用临时区时允许二者重叠，临时区仍须满足该型号和调用方式的空间、对齐要求。dst 与 src 的关系另按该重载的地址重叠约束核对。[基础 ReduceSum](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/reduction_compute/ReduceSum.html) |
| 高阶 `ReduceSum<T, pattern, isReuseSource>` | 文档禁止 src 与 dst 重叠，也禁止显式传入的 sharedTmpBuffer 与 src 或 dst 重叠。[高阶 ReduceSum](https://asc.gitcode.com/api/SIMD-API/adv_api/reduction_operations/ReduceSum_interface/ReduceSum.html) |
| 基础 `Cast` 的 src 与 dst | 按源、目的类型和调用形式核对。所引 CANN 8.3 接口文档对高维切分的要求为单次迭代内完全重叠，禁止前次写覆盖后次待读数据；该接口的 half → float 不支持源、目的重叠。等宽或降精度也须核实对应重载。[Cast 接口约束](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/API/ascendcopapi/atlasascendc_api_07_0073.html) |

其他归约重载和寄存器转换分别查对应接口。寄存器操作数的许可不能直接用于 UB 槽位判定。已获许可的读写在跨迭代复用地址时，还须按实际流水依赖核同步；屏障不能解除接口的重叠禁令。旧值最后一次读取后，将槽位分给下一次独立操作，按生命周期复用规则核验。

### 2.5 单窗口 IR 原型的原地许可

| dtype | 同址操作数 | UB 字节范围 | 允许的逐元素 API |
|---|---|---|---|
| FP32 | dst 与源 | 完全重叠 | `Add`、`Adds`、`Mul`、`Muls`、`Sqrt`、`Neg` |

此表供单窗口提取原型核对 IR 中实际出现的单步同址更新。归约临时区、类型转换和跨迭代重叠均不在此表的许可范围。
