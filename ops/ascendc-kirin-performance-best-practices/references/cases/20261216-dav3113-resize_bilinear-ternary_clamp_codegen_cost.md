---
doc_type: case_record
case_id: 20261216-dav3113-resize_bilinear-ternary_clamp_codegen_cost
op: ResizeBilinear
chip: Kirin9030
npu_arch: dav3113
dtype: uint8
shape_pattern: row_loop_clamp_codegen
primary_bottleneck: scalar
secondary_bottlenecks: [vector]
verify_level: sim_verified
toolchain_version: CANN 9.2.0
---

# Case：ResizeBilinear — 反例：手写三目钳位 ccec 编码比位运算链长 30%，行循环 +14 条 S 指令净回归 +16,261 SU 事件

## 1. 场景与瓶颈现象

- **测试规格**：同 [giant_class_sroa_stack_spill](20261215-dav3113-resize_bilinear-giant_class_sroa_stack_spill.md)；聚焦行循环体的标量域 codegen（垂直 DDA 权重钳位与输出行寻址）。
- **瓶颈现象**：V7r 按「算法直觉」把手写位运算钳位（`~((x)>>31)` 链）替换为语义等价的三目运算符 + 运行指针步进（`outRow += csBytes`）。**功能 9/9 byte-exact，但 case 3/9/13/14/17 全部恶化 +1k~3k cyc，case 7 = 479,929（V6 461,351，+18.6k）**——方向正确的算法改写在机器码层净回归。
- **定位方法论（本条核心贡献）**：两版各编译 aicore ELF 做**逐段指令静态直方图对账**，不靠猜：
  - 向量段完全相同：VLD 28=28、VMUL 38=38、VSHRI 57=57、VLDI 24=24；
  - 差异全在标量域：V7r 多出 SCMP +21、SXOR +21、SMOV +46；
  - 行循环体 `VLOOPV2`：V6 **#45 条** vs V7r **#59 条** = 每行 **+14 条 S 指令** × ~1,080 行 ≈ **+15,120 SU 事件（预测）**，实测 **+16,261**（busy +19,285），严丝合缝——根因一击锁定。注意本硬件 vector-thread 的 S 指令记入 `RVECSU` 事件。

## 2. 优化过程与关键改动

根因是 ccec 的两条 codegen 事实，处置为**外科回退 21 处精确替换**（改造 ②③ 三目钳位+运行指针 → 位运算钳位+索引寻址），CacheO1 函数体与 V6 逐字一致：

1. **钳位 codegen 账**：三目 `(v<lo)?lo:((v>hi)?hi:v)` 被编成 `SCMP+SMIN+SSUB+SAND+SXOR` **5-6 条**/钳位；位运算链 `~((x)>>31)` 被编译器优化成 `SSHRI+SNOT+SAND+SMIN` **4 条**/钳位——「更高级的语言形态」在机器码上更长。
2. **运行指针 codegen 账**：`outRow += csBytes` 步进引入 `SMUL/SMOV` 地址链，比 `base + i*cs` 的归纳变量寻址更贵。

```cpp
// Before（V7r，语义等价但每行 +14 条 S 指令）：
int32_t w0c = (w0 < 0) ? 0 : ((w0 > 1023) ? 1023 : w0);   // SCMP+SMIN+SSUB+SAND+SXOR
outRow += csBytes;                                        // SMUL/SMOV 地址链
// After（V6 形态，编译器局部最优）：
int32_t w0c = w0 & ~((w0 >> 31));                         // SSHRI+SNOT+SAND+SMIN（4 条）
int32_t w0hi = (w0c > 1023) ? 1023 : w0c;                 // SMIN 收尾
uint8_t* dst = base + (uint64_t)row * csBytes;            // 归纳变量寻址
```

## 3. 量化收益与精度验证

> 采集口径：同前；回退后哨兵 9/9 byte-exact。

| 用例 | 基线 | V6 | V7r（三目+运行指针） | V7r2（回退后） | 关键流水指标变化 | 精度校验 |
|---|---:|---:|---:|---:|---|---|
| `case 7` | 379,454 | 461,351 | 479,929 (+18.6k) | **461,538 (+187 ≈噪声)** | SU +16,261 事件 → 回退后与 V6 持平；行体 59→45 条 S 指令 | PASS (byte-exact) |
| `case 13` | 11,396 | 17,653 | 恶化 +1k~3k | 17,671（持平 V6） | 回退后无回归 | PASS (byte-exact) |

- 硬件边界同步实证：Kirin9030 **无 SMAX.s32（仅 u32 形态）**，位运算链 4 条 S 指令已是钳位的编译器局部最优；SU 域（RVECSU）瓶颈需 tap 预表化/向量寻址级方案才可再破，手写语法替换无空间。
- 预测-实测闭环：+15,120（静态直方图预测）vs +16,261（camodel 实测），偏差 7% 内——ELF 直方图对账法可作为标量域回归的常规定位手段。

## 4. 适用边界与副作用

- **适用范围（方法论）**：任何「语义等价重构后性能回归」的标量域疑难；两版 ELF 指令直方图 diff 可在 10 分钟内定位根因，优于反复哨兵试错。
- **退化条件与反例边界**：
  - **反例本身**：三目钳位 + 运行指针在本代 ccec/-O3 下恒劣于位运算链 + 归纳寻址（行循环越深劣化越大，本例 ×1,080 行）。
  - 位运算链**不是万能**：仅当编译器能将其折叠为 SMIN 系 4 条时成立；换语义（浮点/带符号饱和）需重新直方图验证。
- **额外代价**：无（回退为净收益）；保留「预测-实测对账」需多维护一次 ELF 导出。

## 5. 升格记录

- **升格状态**：`未升格`（仅由经验库维护者评审升格后回填链接）。
