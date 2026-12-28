---
doc_type: case_record
case_id: <YYYYMMDD-davXXXX-op-shortslug>
op: <具体算子名>
chip: <KirinX90 | Kirin9030>
npu_arch: <dav3003 | dav3113>
dtype: <fp16 | bf16 | fp32 | int8 | uint8 | int4 | mixed>
shape_pattern: <如 non_aligned_last_dim / small_batch / tall_skinny>
primary_bottleneck: <mte2 | mte3 | fixpipe | vector | cube | scalar | sync | memory-capacity | startup-and-balance>
secondary_bottlenecks: []              # 可选，列次要或转移后的瓶颈
verify_level: <sim_verified | device_verified>
toolchain_version: <CANN 版本>
---

# Case：<算子名> — <一句话概括核心优化与收益>

## 1. 场景与瓶颈现象

- **测试规格**：shape / dtype / layout / attrs / 核数。
- **优化前瓶颈**：主瓶颈流水线、关键耗时/cycles、流水线占比或空档现象，以及设计层根因。

## 2. 优化过程与关键改动

若经历多轮瓶颈转移（如先解 `scalar` 再解 `mte2`），按轮次精简记录每轮改动及核心代码 diff：

```cpp
// 核心前后对比（只保留决定性能的关键片段）
```

## 3. 量化收益与精度验证

（若有影响性能口径的非默认编译选项、宏开关或采样方式，在此简注一行。）

| 用例 | 优化前 (cycles / us) | 优化后 (cycles / us) | 加速比 | 关键流水指标变化 | 精度校验 |
|------|--------------------:|--------------------:|------:|----------------|---------|
| `<case_1>` | `<...>` | `<...>` | `<...x>` | `<...>` | PASS |

## 4. 适用边界与副作用

- **适用范围**：稳定复现收益的 shape / dtype / layout 区间。
- **退化条件**：会变慢或超 UB/L1 预算的边界。
- **额外代价**：workspace、代码分支数或寄存器占用变化。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
