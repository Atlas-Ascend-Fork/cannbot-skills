# Cast 在 VF 中的使用

> **定位**：在 VF 寄存器链中使用 Cast 的两个核心模块：CastTrait 生成 + 搬入搬出。纯 API 参考见 [cast-api.md](cast-api.md)；跨范式 Cast 规则（CastTrait 配置与类型矩阵的公共版）见 [../../../common/cast-rules.md](../../../common/cast-rules.md)。

---

## Pre-flight Checklist (MANDATORY)

⛔ **设计生成器 MUST 先 Read cast-api.md §1-§2，再进入本文档。**

| # | Action | File Path | Confirmed |
|---|--------|-----------|-----------|
| 1 | Read Cast 函数签名 + CastTrait 结构 | `cast-api.md` §1, §2 | [ ] |

> 未读 CastTrait 四字段直接写 VF 内 Cast 代码，会因不了解 RegLayout / SatMode / RoundMode 约束而产生错误设计。Complete Read before Write.

---

## §1 CastTrait 生成

### Step 1：判断 Cast 通路

```bash
# cwd 必须是本目录 adapters/ascendc/（脚本按相对路径取 cast-api.md）
python3 scripts/read_section.py cast-api.md §4
```

从类型矩阵中查找 `src_dtype → dst_dtype` 的最优路径：
- 存在直转 → 单跳
- 不存在直转 → 从矩阵中推导中转路径（如 int8 无直到 fp32，需经 half 中转）

**输出**：有序列表 `[(src₁, dst₁), (src₂, dst₂), ...]`

### Step 2：逐跳生成 CastTrait

```bash
python3 scripts/read_section.py cast-api.md §2
```

对 Step 1 输出的每跳 `(src_i, dst_i)`，生成一个 CastTrait：

```cpp
constexpr CastTrait CT_<SRC>_TO_<DST> = {
    RegLayout::<value>,
    SatMode::<value>,
    MaskMergeMode::ZEROING,
    RoundMode::<value>
};
```

**字段选择规则**：

| 字段 | 选择规则 |
|------|----------|
| **RegLayout** | 查 §4 矩阵该行的 RegLayout 列。优先取 `ZERO`；多寄存器场景按需取 `ONE/TWO/THREE`；标注 `UNKNOWN` 时填 `UNKNOWN` |
| **SatMode** | 查 §4 矩阵该行的 SatMode 列。量化到整数取 `SAT`；扩精度取 `NO_SAT`；标注 `UNKNOWN` 时填 `UNKNOWN` |
| **RoundMode** | 优先取算子 spec 中的 `roundMode` 属性值；若 spec 未指定，默认 `CAST_RINT`；矩阵标注 `UNKNOWN` 时填 `UNKNOWN` |
| **MaskMergeMode** | 固定 `ZEROING` |

---

## §2 涉及 Cast 的搬入搬出

### 核心约束

VF 寄存器物理宽度固定 **256B**。寄存器内元素数由 Cast 链中**最宽类型**决定：

```
元素数 = 256B / sizeof(链中最宽类型)

最宽类型 float(4B) → 64 个元素，每元素占 32bit 槽位
最宽类型 half(2B)  → 128 个元素，每元素占 16bit 槽位
最宽类型 int8(1B)  → 256 个元素，每元素占 8bit 槽位
```

Cast 不改变元素在寄存器中的位置，只转换槽位内的值。因此：
- **搬入**：低精度数据需**解压缩**到槽位宽度（LoadDist），Cast 后数据不挤压
- **搬出**：低精度数据需**压缩**回实际宽度（StoreDist）

LoadDist / StoreDist 是 LoadAlign / StoreAlign 的**模板参数**：

```cpp
LoadAlign<T, LoadDist::DIST_XXX>(dstReg, srcAddr);
StoreAlign<T, StoreDist::DIST_XXX>(dstAddr, srcReg, mask);
```

### Step 1：确定搬入 LoadDist

```
slot_width = sizeof(链中最宽类型)
sizeof(T_in) < slot_width？
├─ YES → 选解压缩模式（UNPACK 的目标宽度 = slot_width）：
│        T_in=1B, slot=2B → DIST_UNPACK_B8（u8→u16）
│        T_in=2B, slot=4B → DIST_UNPACK_B16（u16→u32）
│        T_in=4B, slot=8B → DIST_UNPACK_B32（u32→u64）
│        T_in=1B, slot=4B → DIST_UNPACK4_B8（u8→u32，跨两级）
└─ NO  → DIST_NORM
```

### Step 2：确定搬出 StoreDist

```
slot_width = sizeof(链中最宽类型)
sizeof(T_out) < slot_width？
├─ YES → 选压缩模式（PACK 取低半部分或低 8bit）：
│        T_out=1B, slot=2B → DIST_PACK_B16（取低 8bit）
│        T_out=2B, slot=4B → DIST_PACK_B32（取低 16bit）
│        T_out=4B, slot=8B → DIST_PACK_B64（取低 32bit）
│        T_out=1B, slot=4B → DIST_PACK4_B32（取低 8bit，跨两级）
└─ NO  → DIST_NORM
```

**示例**：half→float→int16→half→int8 链，最宽类型 float(4B)，slot=4B
- 搬入：sizeof(half)=2B < 4B → `DIST_UNPACK_B16`
- 搬出：sizeof(int8)=1B < 4B → `DIST_PACK4_B32`

---

## §3 生成完整 VF 代码

将 §1 生成的 CastTrait 和 §2 确定的 LoadDist / StoreDist 组装为完整 VF 函数。

> **融合前提**：Cast 是 `__simd_callee__` 寄存器级操作，与 Sub/Mul/Add 等 Vector 操作融合地位相同。Cast + 所有 compute 操作共同构成一条 VF 寄存器链。本骨架展示 Cast 机制，compute 段的具体操作数量和顺序由算子 spec 计算公式决定。
>
> ⛔ **反退化约束**：本骨架**必须**实现为 `__simd_vf__` 函数，内部使用 `Reg::` 寄存器级 API。禁止将骨架中的操作改写为 `AscendC::` UB 层 API（如 `AscendC::Add/Sub/Mul/Cast`）。"融合地位相同"意味着 Cast 和算术操作在**同一个 `__simd_vf__` 函数内**融合，不意味着可以省略 VF 函数。

### 骨架模板

```cpp
__simd_vf__ inline void ComputeVF(__ubuf__ T_out* dstAddr, __ubuf__ T_in* srcAddr,
                                   uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    // ── 寄存器声明 ──
    RegTensor<T_in>   src_reg;        // 搬入原始类型
    RegTensor<float>  src_fp32;       // Cast-in 目标（计算精度）
    RegTensor<float>  tmp;            // 链内中间值（寄存器，不占 UB）
    RegTensor<float>  result_fp32;    // compute 输出
    RegTensor<T_out>  result_reg;     // Cast-out 目标
    MaskReg mask;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = UpdateMask<float>(count);

        // ── 搬入（§2 Step 1 确定的 LoadDist）──
        LoadAlign<T_in, LoadDist::DIST_XXX>(src_reg, srcAddr + i * oneRepeatSize);

        // ── VF 链开始：Cast-in + compute + Cast-out 是同一寄存器链 ──
        Cast<float, T_in, CT_IN>(src_fp32, src_reg, mask);           // 链 op 1

        // compute（由算子 spec 计算公式 + 融合分析填充，以下为示意）
        Mul<float, ZEROING>(tmp, src_fp32, scale_reg, mask);         // 链 op 2
        Add<float, ZEROING>(result_fp32, tmp, bias_reg, mask);       // 链 op 3
        // ... 更多操作按融合分析结果追加 ...

        Cast<T_out, float, CT_OUT>(result_reg, result_fp32, mask);   // 链 op N
        // ── VF 链结束 ──

        // ── 搬出（§2 Step 2 确定的 StoreDist）──
        StoreAlign<T_out, StoreDist::DIST_XXX>(dstAddr + i * oneRepeatSize, result_reg, mask);
    }
}
```

### 组装规则

| 占位符 | 来源 |
|--------|------|
| `T_in` / `T_out` | 算子 spec 的 input / output dtype |
| `LoadDist::DIST_XXX` | §2 Step 1 查表结果 |
| `StoreDist::DIST_XXX` | §2 Step 2 查表结果 |
| `CT_IN` | §1 Step 1-2 生成的输入 CastTrait（可能多跳） |
| `CT_OUT` | §1 Step 1-2 生成的输出 CastTrait（可能多跳） |
| compute 段 | 算子 spec 计算公式决定 |

> **注意**：本骨架展示最常见的 Cast-in → compute → Cast-out 模式。实际 VF 函数中 Cast 可出现在链的任意位置（链头、链尾、链中间），具体由融合分析决定。禁止将 Cast 做成独立 VF 函数。
>
> ⛔ **骨架边界**：本骨架**仅**展示 Cast 机制（CastTrait + LoadDist/StoreDist）。实际 VF 函数的操作组成和链划分由范式融合分析决定，禁止以本骨架的布局作为 VF 函数的设计依据。凡经 API 验证确认为 VF-safe 的操作（Sub/Add/Mul/Div/Muls/Adds 等），**必须**融入 VF 链，**禁止**作为独立 UB 层操作留在 VF 之外。
