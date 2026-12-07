# Cast RegBase API 参考

> **来源**：[CANN 9.0 官方 API](https://www.hiascend.com/document/detail/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0398.html)
>
> **关联**：跨范式 Cast 规则（CastTrait 配置与类型矩阵公共版）见 [../../../common/cast-rules.md](../../../common/cast-rules.md)；Cast 在 VF 中的使用见 [cast-vf.md](cast-vf.md)。

---

## §1 函数签名

```cpp
template <typename T = DefaultType,
          typename U = DefaultType,
          const CastTrait& trait = castTrait,
          typename S, typename V>
__simd_callee__ inline void Cast(S& dstReg, V& srcReg, MaskReg& mask)
```

- `T`：目的操作数类型
- `U`：源操作数类型
- `trait`：类型转换模式（编译期常量）
- `S`/`V`：由编译器从 `RegTensor` 自动推导

---

## §2 CastTrait 结构

CastTrait 包含四个字段，控制 Cast 的行为：

| 字段 | 说明 |
|------|------|
| `RegLayout` | 寄存器布局模式：`ZERO` / `ONE` / `TWO` / `THREE` / `UNKNOWN` |
| `SatMode` | 饱和模式：`NO_SAT`（不饱和）/ `SAT`（饱和）/ `UNKNOWN` |
| `MaskMergeMode` | mask 合并模式：`ZEROING` |
| `RoundMode` | 舍入模式：见 §3 |

> `SatMode` 生效需配合 `SetCtrlSpr(ISASI)` 指令设置寄存器。

---

## §3 RoundMode 语义

| RoundMode | 规则 | 示例 |
|-----------|------|------|
| `CAST_RINT` | 就近舍入，距离相等时**向偶数**进位 | 5.5→6, 4.5→4, -3.6→-4 |
| `CAST_ROUND` | 就近舍入，距离相等时**远离 0** 进位 | 5.5→6, -6.5→-7 |
| `CAST_FLOOR` | 向**负无穷**方向舍入 | 3.2→3, -3.1→-4 |
| `CAST_CEIL` | 向**正无穷**方向舍入 | 3.2→4, -3.1→-3 |
| `CAST_TRUNC` | 向 **0** 方向舍入（截断） | 3.9→3, -4.6→-4 |
| `CAST_ODD` | 向**奇数**方向舍入（仅 float→half） | 特定场景 |
| `CAST_HYBRID` | 混合舍入（仅 float/half→hifloat8） | 特定场景 |

**量化推荐**：默认用 `CAST_RINT`（round-half-to-even），与 PyTorch 行为一致。

---

## §4 类型转换支持矩阵

### 4.1 浮点 → 整数

| src | dst | RoundMode | SatMode | RegLayout |
|-----|-----|-----------|---------|-----------|
| half | int4x2_t | RINT, ROUND, FLOOR, CEIL, TRUNC | NO_SAT, SAT | ZERO~THREE |
| half | int8_t, uint8_t | 同上 | NO_SAT, SAT | ZERO, ONE |
| half | int16_t, int32_t | 同上 | UNKNOWN | ZERO, ONE |
| float | int16_t | RINT, ROUND, FLOOR, CEIL, TRUNC | NO_SAT, SAT | ZERO, ONE |
| float | int32_t | 同上 | NO_SAT, SAT | UNKNOWN |
| float | int64_t | 同上 | NO_SAT, SAT | ZERO, ONE |

**饱和 vs 不饱和**：
- 不饱和：超出目标范围时**截断**（如 half 257 → uint8 1），inf → 最值，nan → 0
- 饱和：超出目标范围时**钳位到最值**（如 half 257 → uint8 255），nan → 0

### 4.2 浮点 → 浮点

| src | dst | RoundMode | SatMode | RegLayout |
|-----|-----|-----------|---------|-----------|
| half | float | UNKNOWN | UNKNOWN | ZERO, ONE |
| bfloat16_t | float | UNKNOWN | UNKNOWN | ZERO, ONE |
| hifloat8_t | half, float | UNKNOWN | UNKNOWN | ZERO, ONE |
| fp8_e4m3fn_t | float | UNKNOWN | UNKNOWN | ZERO, ONE |
| fp8_e5m2_t | float | UNKNOWN | UNKNOWN | ZERO, ONE |
| fp8_e8m0_t | bfloat16_t | UNKNOWN | UNKNOWN | ZERO, ONE |
| float | half | RINT, ROUND, FLOOR, CEIL, TRUNC, **ODD** | NO_SAT, SAT | ZERO~THREE |
| float | bfloat16_t | RINT, ROUND, FLOOR, CEIL, TRUNC | NO_SAT, SAT | ZERO~THREE |
| float | hifloat8_t | ROUND, HYBRID | — | ZERO~THREE |
| float | fp8_e5m2_t | RINT | — | ZERO~THREE |
| float | fp8_e4m3fn_t | RINT | — | ZERO~THREE |
| half | hifloat8_t | ROUND, HYBRID | — | ZERO~THREE |
| half | bfloat16_t | RINT, ROUND, FLOOR, CEIL, TRUNC | UNKNOWN | ZERO, ONE |
| bfloat16_t | half | RINT, ROUND, FLOOR, CEIL, TRUNC | NO_SAT, SAT | ZERO, ONE |
| bfloat16_t | fp8_e8m0_t | UNKNOWN | UNKNOWN | ZERO, ONE |
| bfloat16_t | fp4x2_e2m1_t | RINT, ROUND, FLOOR, CEIL, TRUNC | — | UNKNOWN |
| bfloat16_t | fp4x2_e1m2_t | RINT, ROUND, FLOOR, CEIL, TRUNC | — | UNKNOWN |
| fp4x2_e2m1_t | bfloat16_t | UNKNOWN | — | — |
| fp4x2_e1m2_t | bfloat16_t | UNKNOWN | — | — |

**关键约束**：
- float→fp8_e4m3fn_t：fp8_e4m3fn 无 inf 表示，溢出输出 nan
- float→fp8_e5m2_t / fp8_e4m3fn_t：输入 nan 默认输出 0
- bfloat16→fp4x2：以 2 元素为一对读写，mask 有效位以**偶数位**为准
- bfloat16→fp8_e8m0_t：输入 inf 或超范围 → 最大值 0b11111110；输入 nan → 0b11111111
- 输出 float32 时只支持**不饱和模式**

### 4.3 整数 → 浮点

| src | dst | RoundMode | RegLayout |
|-----|-----|-----------|-----------|
| int4x2_t | half, bfloat16_t | UNKNOWN | ZERO~THREE |
| uint8_t, int8_t | half | UNKNOWN | ZERO, ONE |
| int16_t | float | RINT, ROUND, FLOOR, CEIL, TRUNC | ZERO, ONE |
| int16_t | half | UNKNOWN | UNKNOWN |
| int32_t | float | UNKNOWN | ZERO, ONE |
| int64_t | float | RINT, ROUND, FLOOR, CEIL, TRUNC | ZERO, ONE |

### 4.4 整数 → 整数

| src | dst | SatMode | RegLayout |
|-----|-----|---------|-----------|
| uint32_t | uint8_t | NO_SAT, SAT | ZERO~THREE |
| int32_t | uint8_t | NO_SAT, SAT | ZERO~THREE |
| uint16_t, int16_t | uint8_t | NO_SAT, SAT | ZERO, ONE |
| uint32_t | uint16_t, int16_t | NO_SAT, SAT | ZERO, ONE |
| int32_t | uint16_t, int16_t | NO_SAT, SAT | ZERO, ONE |
| uint8_t | uint16_t, int16_t | UNKNOWN | ZERO, ONE |
| uint8_t, int8_t | int16_t | UNKNOWN | ZERO, ONE |
| uint16_t | uint32_t, int32_t | UNKNOWN | ZERO, ONE |
| int16_t | uint32_t, int32_t | UNKNOWN | ZERO, ONE |
| int32_t | int64_t | UNKNOWN | ZERO, ONE |
| uint8_t | uint32_t | NO_SAT, SAT | ZERO~THREE |
| int8_t | int32_t | NO_SAT, SAT | ZERO~THREE |
| int16_t | int4x2_t | NO_SAT, SAT | ZERO, ONE |
| int4x2_t | int16_t | NO_SAT, SAT | ZERO, ONE |
| int64_t | int32_t | NO_SAT, SAT | ZERO, ONE |

**窄→宽约束**：int16_t(2B) → uint32_t(4B) 等窄数据类型转宽数据类型**只支持饱和模式**，输入负数饱和为 0。

---

## §5 量化场景常见 Cast 链

### 5.1 input → fp32（升精度）

| 输入 dtype | Cast 链 | RegLayout |
|------------|---------|-----------|
| fp16 | 一跳：`Cast<float, half, {ZERO, UNKNOWN, ZEROING, UNKNOWN}>` | ZERO |
| bf16 | 一跳：`Cast<float, bf16, {ZERO, UNKNOWN, ZEROING, UNKNOWN}>` | ZERO |
| int8 | 两跳：`int8 → half → float` | ZERO→ZERO |
| uint8 | 两跳：`uint8 → half → float` | ZERO→ZERO |
| int32 | 一跳：`Cast<float, int32, {UNKNOWN, UNKNOWN, ZEROING, UNKNOWN}>` | UNKNOWN |

### 5.2 fp32 → output（降精度）

| 输出 dtype | Cast 链 | RoundMode | SatMode |
|------------|---------|-----------|---------|
| int8 | **三跳**：`fp32 → int16 → half → int8` | RINT | SAT |
| uint8 | **三跳**：`fp32 → int16 → half → uint8` | RINT | SAT |
| int32 | 一跳：`Cast<int32, float>` | RINT | — |
| fp8_e4m3fn | 一跳：`Cast<fp8_e4m3fn, float>` | RINT | — |
| fp8_e5m2 | 一跳：`Cast<fp8_e5m2, float>` | RINT | — |
| hifloat8 | 一跳：`Cast<hifloat8, float>` | ROUND/HYBRID | — |
| fp16 | 一跳：`Cast<half, float>` | RINT | SAT |
| bf16 | 一跳：`Cast<bf16, float>` | RINT | SAT |

> ⛔ **fp32→int8/uint8 禁止一跳直 cast**：溢出且不做 round，必须走 int16/half 中转。

---

## §6 代码示例

```cpp
static constexpr AscendC::Reg::CastTrait castTrait = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::Reg::RoundMode::CAST_RINT
};

AscendC::Reg::RegTensor<float> srcReg;
AscendC::Reg::RegTensor<int16_t> dstReg;
AscendC::Reg::MaskReg mask;

AscendC::Reg::LoadAlign(srcReg, srcAddr + i * srcRepeatSize);
mask = AscendC::Reg::UpdateMask<float>(count);
AscendC::Reg::Cast<int16_t, float, castTrait>(dstReg, srcReg, mask);
AscendC::Reg::StoreAlign(dstAddr + i * dstRepeatSize, dstReg, mask);
```

> `castTrait` 作为类变量时需加 `static constexpr`。

---

## §7 mask 注意事项

- mask 按输入和输出类型中 `sizeof(dtype)` **较大**的来筛选
- bfloat16→fp4x2 类型：以 2 元素为一对读写，mask 有效位以偶数位为准
  - 例：`10 00 00 00 10 10 00 10` 等效于 `11 11 00 00 10 10 00 11`
