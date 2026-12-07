# 静态量化 Kernel 实现总结

> **范围**：外部输入 `scale` / `zero_point` 的量化 kernel（real-quant + fake-quant），按粒度 PT / PC / PC_NDDMA / PH 四类模板。
>
> **前置阅读**：
> - [../../generic/quant-model.md](../../generic/quant-model.md)：量化数学模型（real-quant / fake-quant 公式，即本文 §一 的语言中立定义源）
> - [common-constraints.md](common-constraints.md)：所有 quant 场景的公共约束（VF 编码规则、对齐、多核切分、平台限制）
> - [vf-microapi-patterns.md](vf-microapi-patterns.md)：VF MicroAPI 三段式骨架、LoadDist/StoreDist 选择、Cast 链与 CastTrait
>
> **配套文档**：[static-quant-tiling.md](static-quant-tiling.md)（TilingKey/TilingData/函数拆分等 AscendC 落地；切分公式模型见 [../../generic/quant-splitting.md](../../generic/quant-splitting.md)），按本文档同样的 PT / PC / PC_NDDMA / PH 顺序一一对应。
>
> 本文档不含具体文件名 / 类名 / 算子名——只总结上层 kernel 知识，重点在**各场景的切分偏移参数**（GM 偏移、UB 内偏移、scale/zp 索引）。

---

## 一、数学公式

> 语言中立定义源：[../../generic/quant-model.md](../../generic/quant-model.md) §1 仿射量化模型。
>
> - **Real-quant（输出低 bit）**：`q = round(x / scale) + zero_point`；`y = clamp(q, quant_min, quant_max)` 直接落到低 bit。
> - **Fake-quant（输出仍 float，附 mask）**：`q = round(x / scale) + zero_point`；`mask = (q >= quant_min) AND (q <= quant_max)`（bool / uint8）；`q_clip = clamp(q, quant_min, quant_max)`；`y = (q_clip - zero_point) × scale` 反量化回浮点。
> - PyTorch 兼容算子有 `fake_quant_enabled` 旁路：为 false 时 `out = x`、`mask = ones_like(x, bool)`，新算子建议显式接收该 attr。

---

## 二、Kernel 总框架（任何粒度共用 5 段）

```
Init(GM_ADDR x, scale, offset, y, tilingData)
  ├─ SetFloatOverflowModeForRegbase()       ← float8 输出时关溢出寄存器
  ├─ ParseTilingData                         ← 把 TilingData 复制到 kernel 局部 runTilingData
  ├─ ParseCoreBlocks(blockIdx, blockN_, blockLen_)  ← 由 blockAxis + blockUnion 推出当前核处理 (N, Len)
  ├─ SetGlobalBuffer × 4
  └─ pipe_.InitBuffer × 4                    ← inX / inScale / inOffset / outY，BUFF_NUM=2

Process()
  ├─ if (blockIdx >= numCore) return;        ← 越界核保护
  ├─ CalcOffset()                            ← 由 blockAxis + blockUnion 算 gmXOffset / gmSOffset
  ├─ 主循环（按粒度差异化嵌套）
  │     CopyInScale → CopyInOffset →
  │     for column tile :
  │         for row tile :
  │             CopyInX → Compute (VF) → CopyOutY
  └─ FreeTensor

Compute(nRow, dataCount, sLocal, oLocal)
  └─ 具名 __simd_vf__ VF 三段：load+cast x/scale/zp → compute → cast+store y
     （KERNEL-12：ops-nn 源码的 __VEC_SCOPE__ 块只取指令链，生成时移入具名 VF + asc_vf_call，见 vf-microapi-patterns.md §0）
```

> **核心抽象**：所有粒度都遵循 "**Init → CalcOffset → Process 嵌套 → Compute(VF)**" 四段；差异只在嵌套层数与 `(gmXOffset, gmSOffset, ubInnerOffset)` 三组偏移公式。

---

## 三、UB Queue 分配（4 类模板对照）

| Queue | PT 大小 | PC / PC_NDDMA 大小 | PH 大小 | 说明 |
|---|---|---|---|---|
| `inQueueX_` | `baseLen × sizeof(x)` | `baseN × baseLen × sizeof(x)` | `baseN × baseLen × sizeof(x)` | x 是行相关数据 |
| `inQueueScale_` | **32B** (BLOCK_SIZE) | `baseLen × sizeof(scale)` | `baseLen × sizeof(scale)` | scale 在 PT 是标量 → 32B；PC/PH 是行无关常驻段 → 按 baseLen 加载 |
| `inQueueOffset_` | **32B** | `baseLen × sizeof(zp)` | `baseLen × sizeof(zp)` | zp 同上；`hasZeroPoint=0` 时 0 字节占位（编译期裁掉）|
| `outQueueY_` | `baseLen × sizeof(y)` | `baseN × baseLen × sizeof(y)` | `baseN × baseLen × sizeof(y)` | y 与 x 同形 |
| `outQueueMask_`（仅 fake-quant） | `baseLen × sizeof(uint8)` | `baseN × baseLen × sizeof(uint8)` | `baseN × baseLen × sizeof(uint8)` | mask = bool / uint8，1 byte/elem |

**所有 Queue 都按 BUFF_NUM=2 双缓冲**：`InitBuffer(queue, 2, sizePerBuf)`，CopyIn / Compute / CopyOut 三段流水自动重叠。这就是 [../../patterns.md](../../patterns.md) 规则 5 规定的场景 A 落地形态（IO `TQue` 双缓冲 + 中间区 `TBuf` 单缓冲，A3 裁决；ops-nn `fake_quant_affine_cachemask` / `ascend_quant` 均如此），不是 Broadcast 模板的"全部 TBuf 单缓冲"。中间区 `TBuf` 只被 V 流水访问时不需要同步；若某个 TBuf 要跨 pipe 传递，按 [common-constraints.md](common-constraints.md) PLAT-02 用 Mutex 临界区。

> **关键不变量**：`scaleQueue` 不乘 `baseN`。这是与"把 scale 当 x 一样处理"的最大差异——scale 沿尾段方向加载，跨 baseN 行复用同一份。

**计算临时区（不 DB，按需）**：

- `calcInt32Buf_`：`tileLength × sizeof(int32_t)`，round 后 int32
- `calcFp32Buf_`：`tileLength × sizeof(float)`，Cast 中间
- `maskBuf_`：`tileLength × sizeof(uint8_t)`（fake-quant）
- `qmin / qmax` 常量（fake-quant，1 个 block）

---

## 四、各场景切分偏移参数

### 4.1 PT：`blockAxis=1, ubAxis=1, baseN=1`

| 参数 | 公式 |
|---|---|
| `gmXOffset` | `blockIdx × blockFactor` |
| `gmSOffset` | 0（标量，整核共享）|
| `blockN_` | 1 |
| `blockLen_` | `(blockIdx == numCore - 1) ? blockTailFactor : blockFactor` |
| 主循环偏移 | `gmXOffset + i × baseLen`（i 为列段索引） |
| UB 内 x 偏移 | `xLocalAddr + i × VL`（VF 内 i 为 VL 分块索引） |
| UB 内 scale 偏移 | 0（标量直接 `DIST_BRC_*` 广播加载） |

**循环嵌套（一层）**：

```
CopyInScale()                                       ← Process 开头一次
CopyInOffset()
sLocal = Deque; oLocal = Deque                      ← 整核复用，主循环不再搬 scale
for i in [0, blockLen_ / baseLen):
    CopyInX(baseLen, gmXOffset + i × baseLen)
    Compute(1, baseLen, sLocal, oLocal)
    CopyOutY(baseLen, gmXOffset + i × baseLen)
if (tail) CopyInX/Compute/CopyOutY(tail, ...)
```

### 4.2 PC：`blockAxis ∈ {0, 1}, ubAxis ∈ {0, 1}, baseN ∈ {1, maxN}`

| 参数 | `blockAxis = 0` 切合轴 | `blockAxis = 1` 切尾轴 |
|---|---|---|
| `gmXOffset` | `blockIdx × blockFactor × dim1` | `blockIdx × blockFactor` |
| `gmSOffset` | 0（所有核共享 scale）| `blockIdx × blockFactor`（scale 也按尾轴切）|
| `blockN_` | `blockFactor`（首核与中间核）/ `blockTailFactor`（尾核）| 1 |
| `blockLen_` | `dim1` | `blockFactor` / `blockTailFactor` |

**循环嵌套（外层尾段、内层 baseN）**：

```
for i in [0, blockLen_ / baseLen):                   ← 外层尾段循环
    CopyInScale(baseLen, gmSOffset + i × baseLen)    ← 重新搬 scale 段
    CopyInOffset(baseLen, gmSOffset + i × baseLen)
    sLocal/oLocal = Deque
    for nIdx in [0, blockN_ / baseN):                 ← 内层 baseN 行循环（复用 scale）
        xOffset = gmXOffset + i × baseLen + nIdx × baseN × dim1
        CopyInX(baseN, baseLen, xOffset)
        Compute(baseN, baseLen, sLocal, oLocal)
        CopyOutY(baseN, baseLen, xOffset)
    if (n tail): ...
if (col tail): ...
```

| UB 内偏移 | 公式 |
|---|---|
| x 行内偏移 | `xLocalAddr + i × VL + j × baseLen`（j 为 baseN 行索引）|
| scale 行内偏移 | `scaleLocalAddr + i × VL`（**不乘 j**，所有行共享）|

### 4.3 PC_NDDMA：尾轴 < 32B 退化路径

**所有偏移公式与 PC 完全相同**；唯一差异在搬运 API：

| 项 | PC 普通 | PC_NDDMA |
|---|---|---|
| CopyInX / CopyInScale 等 | `DataCopyPad`（带跨距）| NDDMA 多维搬运 `DataCopy<T, dim, config>` + `MultiCopyParams<T, dim>`（多 loop 一次搬整块）（CANN 9.3.0 `kernel_operator_data_copy_intf.h`：`template <typename T, uint8_t dim, const MultiCopyConfig& config> DataCopy(dst, src, const MultiCopyParams<T, dim>&)`；参数别名 `NdDmaParams`） |
| UB 切分对齐 | 必须对齐到 cacheLineElems | 不要求 cacheLineElems 对齐（NDDMA 自带跨距处理）|
| Init Queue 大小 | `baseN × baseLen × sizeof(T)` | `ceilAlign(baseN × baseLen × sizeof(T), 32)` |

**触发**：尾轴 < 32B 时普通 `DataCopyPad` 跨距搬运效率差（每次只搬几个字节但要对齐到 32B），改 NDDMA 多 loop 显著提速。

### 4.4 PH：`blockAxis ∈ {0, 1, 2}, ubAxis ∈ {0, 1, 2}, baseN ∈ {1, dim1, maxN}`

#### 偏移公式（按 blockAxis 三选一）

| 参数 | `blockAxis = 0` 切前合轴 | `blockAxis = 1` 切量化轴 | `blockAxis = 2` 切后合轴 |
|---|---|---|---|
| `blockS_`（外层 dim0 切片数） | `blockFactor` 或 `blockTailFactor` | 1 | 1 |
| `blockN_`（dim1 维处理量） | `dim1` | `blockFactor` 或 `blockTailFactor` | 1 |
| `blockLen_`（dim2 维处理量） | `dim2` | `dim2` | `blockFactor` 或 `blockTailFactor` |
| `gmXOffset` | `blockIdx × blockFactor × dim1 × dim2` | `(blockIdx / blockUnion) × dim1 × dim2`<br> `+ (blockIdx % blockUnion) × blockFactor × dim2` | `(blockIdx / blockUnion) × dim2`<br> `+ (blockIdx % blockUnion) × blockFactor` |
| `gmSOffset` | 0（同 dim0 切片共享 scale；scale 索引只看 dim1）| `(blockIdx % blockUnion) × blockFactor`（落到 dim1 索引）| `(blockIdx / blockUnion)`（落到 dim1 索引）|

> **`blockUnion` 用法**：用线性 `blockIdx` 编码多维位置。`blockIdx / blockUnion` 取外层维度，`blockIdx % blockUnion` 取被切的内层维度。详见 [tiling §5.3](static-quant-tiling.md)。

#### 循环嵌套（三层）

```
ProcessLoop:                                          ← 外层 dim0 切片循环
    for s in [0, blockS_):
        ProcessParamLoop()
        gmXOffset += dim1 × dim2

ProcessParamLoop:                                     ← dim1 维 baseN 批次循环
    for i in [0, blockN_ / baseN):
        ProcessParamOneLoop(baseN, sOffset, xOffset)
        xOffset += baseN × dim2
        sOffset += baseN
    if (n tail): ProcessParamOneLoop(tail, ...)

ProcessParamOneLoop(nLoopLen, sOffset, xOffset):      ← 一个 baseN 批次内
    CopyInScale(scale, sOffset % dim1)               ← scale 索引按 dim1 取模
    CopyInOffset(offset, sOffset % dim1)
    ProcessInputLoop(nLoopLen, xOffset, sLocal, oLocal)

ProcessInputLoop(nLoopLen, xOffset, ...):             ← dim2 维 baseLen 段循环（必须存在！）
    for i in [0, blockLen_ / baseLen):
        CopyInX(nLoopLen, baseLen, xOffset)
        Compute(nLoopLen, baseLen, sLocal, oLocal)
        CopyOutY(nLoopLen, baseLen, xOffset)
        xOffset += baseLen
    if (len tail): CopyInX/Compute/CopyOutY(nLoopLen, tail, ...)
```

| UB 内偏移 | 公式 |
|---|---|
| x 行内偏移 | `xLocalAddr + i × VL + j × baseLen`（i=VL 分块，j=baseN 行）|
| scale 行内偏移 | `scaleLocalAddr + i × VL`（不乘 j） |

> **重要踩坑**：`ProcessInputLoop` 的内层 baseLen 循环不能漏。`ubAxis=2`（dim2 很大）路径下漏了内层循环 → 静默丢失除首列段外的所有输出。

---

## 五、VF 化最优实践

> **VF 相关内容已迁移至独立文档**：[vf-microapi-patterns.md](vf-microapi-patterns.md)
>
> 涵盖以下内容：
> - §1 三段式 Compute 骨架（原 §5.1）
> - §2 LoadDist / StoreDist 选择（原 §5.2）
> - §3 Cast 链与 CastTrait 集中定义（原 §5.3 + §5.4）
> - §8 标量 API → VF MicroAPI 迁移对照（原 §6）
> - §9 标量 host 端预算（原 §5.5）
>
> 设计生成器请 Read 上述文件获取完整 VF 写法细节。

## 六、VF 写法 vs 标量写法对照

> 已迁移至 [vf-microapi-patterns.md](vf-microapi-patterns.md) §8。

---

## 七、tileLength 动态化（VF 友好）

VF 化要求 tileLength（即 baseLen）按平台 UB 动态求出，不能 magic number：

| ❌ 旧写法 | ✅ 新写法 |
|---|---|
| `constexpr TILE_LENGTH = 2048;` | host 端按活节点表算：`baseLen = floor_to_VL((ubSize - fixedBytes - reservedUB) / bytesPerElem)` |
| `bytesPerElem` 凭印象写 | 用 `UBLiveNodeProfile[]` 结构化活节点：每节点贡献 `bytesPerElem × dbFactor + fixedBytes` |
| RegTensor 计入 UB 预算 | RegTensor 在寄存器，**不算 UB**；UB 只算 Queue + Workspace |
| UB tile `baseLen` 只按 cacheLine 对齐（fp32 为 32 元素） | 按 `max(cacheLineElems, VL=64)` 对齐，保证 VF 整寄存器 256B 加载不越出 tile；每核 `blockFactor` 仍按 cacheLineElems 对齐 |
| 没小数据兜底 | `numel ≤ 4096` 走经验值 `baseLen = 512` |

---

## 八、各场景 Compute 关键写法差异速查

| 项 | PT | PC | PC_NDDMA | PH |
|---|---|---|---|---|
| 外层循环数（Process 层）| 1（列段）| 2（列段 × 行批）| 2 | 3（dim0 × dim1 批 × dim2 段）|
| Compute 内 `nRow`（j 循环上界）| 1 | baseN | baseN | baseN |
| Compute 内 `dataCount` | baseLen | baseLen | baseLen | baseLen |
| scale LoadDist | `DIST_BRC_*` | `DIST_NORM` / `DIST_UNPACK_B16` | 同 PC | 同 PC |
| scale UB 偏移 | 0（标量） | `i × VL`（**不乘 j**） | 同 PC | 同 PC |
| x UB 偏移 | `i × VL` | `i × VL + j × baseLen` | 同 PC | 同 PC |
| y UB 偏移 | `i × VL` | `i × VL + j × baseLen` | 同 PC | 同 PC |
| scale GM 偏移（CalcOffset）| 0 | `0` 或 `blockIdx × blockFactor` | 同 PC | `0` / `(blockIdx % blockUnion) × blockFactor` / `blockIdx / blockUnion` |
| scale 重复加载频次 | 整核 1 次 | 每列段 1 次（baseN 行复用）| 同 PC | 每 baseN 批次 1 次 |

---

**int4 输出（ops-nn `ascend_quant` 口径）**：`y` 以 `uint8` 视图写出（`U = int4b_t` 时 `yCopyDtype = uint8_t`，两个 int4 占 1 字节）；寄存器链为 fp32 → int16 → half → `Cast<int4x2_t, half, CAST_TRAIT_F16_TO_I8>`，再按 `uint8` 搬出。`cast-api.md` 的类型矩阵里只有 `half → int4x2_t` 一条到 int4 的通路，不能从 fp32 直接转 int4。

## 九、fake-quant 专项（scale/zp 输入 + mask 变体，场景 A）

> **适用范围**：本节只覆盖 §一 中 **§1.2 fake-quant（scale / zero_point 为输入张量 + mask 输出）** 的场景 A 实现（对应 ops-nn `fake_quant_affine_cachemask`）。**属性驱动 per-tensor 变体（TF min/max args，Step 0）不走本节**：它没有 scale/zp 输入、没有 mask、没有除法，指令链与 TilingData 以 [example/fake_quant_with_min_max_args_package](example/fake_quant_with_min_max_args_package/README.md) 为准，适用条款见 [index.md](index.md) §2.1。

### 9.1 语义对齐 PyTorch

PyTorch：`_fake_quantize_per_tensor_affine_cachemask_tensor_qparams(self, scale, zero_point, quant_min, quant_max) -> (out, mask)`

- `scale`、`zero_point` 都是 **scalar tensor**（shape `[1]`）
- `mask = (round(x/scale)+zp) ∈ [quant_min, quant_max]`，dtype = `bool`
- `out = (clamp(round(x/scale)+zp) - zp) × scale`，dtype 同 x

### 9.2 mask 输出落盘（ops-nn `fake_quant_affine_cachemask` 口径）

- mask 在寄存器中以 **fp32 无分支算术法**算出（见 §9.3），结果 ∈ {0, 1}，用 `DataCopy<float, DIST_NORM_B32>` 写入 UB 的 fp32 中间区（`m1Fp32Buf_`）。
- 一个 tile 计算结束后，在 **UB 层两跳**转成 1 字节：`AscendC::Cast<half, float>(hBuf, m1Buf, CAST_NONE, dataCount)` → `AscendC::Cast<uint8_t, half>(mLocal, hBuf, CAST_NONE, dataCount)`（`FinalizeCompute`），再 `outQueueMask_.EnQue<uint8_t>(mLocal)`；DataCopy 到 GM 前不再 Cast。
- ge proto 声明 `DT_BOOL`，但二进制存储就是 1 byte（0 / 1），可以直通。
- `halfMaskBuf_`（half）是两跳的中间缓冲，计入 UB 预算（§9.5 的中间区 26 B 含它的 2 B）；mask queue 大小与 tile 对齐，尾块单独处理。

### 9.3 fake-quant VF 段（在具名 `__simd_vf__` 的三段式骨架上扩展；指令顺序对照 ops-nn cachemask）

```
// 取整次序按 zero_point dtype 分支（对齐 ATen 实测语义）：
//   int32 zp：两步式 q = rint(x / scale) + zp
//   浮点 zp：一步式 q = rint(x / scale + zp)      // 半整数商配奇数 zp 时两者相差一个量化级
ForceNonFiniteToSentinel(vregTmp, mask);                 // 非有限值先替换为哨兵，避免 rint 结果未定义
Div(vregTmp, vregX, vregS);                              // x / scale（scale 是张量，PT/PC/PH 一律 Div，VF-07）
Cast<int32, fp32, {RINT, SAT}>(vregInt32, vregTmp, mask);
Cast<fp32, int32, RINT>(vregQ, vregInt32, mask);
if constexpr (HAS_ZP && is_same_v<ZpT, int32_t>) Add(vregQ, vregQ, vregZp, mask);   // int32 zp：两步式

// mask：无分支算术法，结果 ∈ {0, 1}
Adds(vregM1, vregQ, -(qmin - 1), mask);  Mins(vregM1, vregM1, 1.0f, mask);  Maxs(vregM1, vregM1, 0.0f, mask);
Muls(vregM2, vregQ, -1.0f, mask);  Adds(vregM2, vregM2, qmax + 1, mask);
Mins(vregM2, vregM2, 1.0f, mask);  Maxs(vregM2, vregM2, 0.0f, mask);
Mul(vregM1, vregM1, vregM2, mask);                       // maskF32 = m1 × m2
DataCopy<fp32, DIST_NORM_B32>(m1Ptr + i * VL, vregM1, mask);   // 写 UB fp32 中间区；落盘两跳见 §9.2

// clamp + 反量化
Maxs(vregTmp, vregQ, qmin, mask);  Mins(vregTmp, vregTmp, qmax, mask);   // q_clip
if constexpr (HAS_ZP) Sub(vregTmp, vregTmp, vregZp, mask);
Mul(vregTmp, vregTmp, vregS, mask);                       // y = (q_clip - zp) × scale
Cast<T, fp32, {RINT, SAT}>(vregY, vregTmp, mask);         // fp32 直接 DIST_NORM_B32，fp16/bf16 走 DIST_PACK_B32
DataCopy<T, StoreDist>(yPtr + i * VL, vregY, mask);
```

`qmin / qmax / qmin - 1 / qmax + 1` 均以 fp32 标量（`qMinF / qMaxF / qMinMinus1F / qMaxPlus1F`）传入 VF 参与 `Maxs / Mins / Adds`，不要用 `int` 直接参与浮点运算。

### 9.4 数值陷阱速查

| 陷阱 | 规避 |
|---|---|
| `round(x/scale)` fp16 精度不足，造成 mask 错位 | 内部一律 Cast 到 fp32 算，最后 Cast 回 yType |
| `scale` 为 0 / 极小 | aclnn 层校验 `scale > 0`，kernel 不再容错 |
| `quant_min/max` 类型 | 进 kernel 时存 fp32 标量；不要用 int 直接 Compare fp |
| `zero_point` 是 int32，但要参与 fp 运算 | Cast 成 fp32 再 Adds |
| mask 输出 dtype | aclnn 必须确认 out tensor dtype = `DT_BOOL`，shape = `x.shape` |
| 微指令用 `MicroAPI::Reciprocal` | **该 API 不存在**；本变体 scale 是输入张量，PT/PC/PH 一律 `Div<float>` 直接除（ops-nn cachemask 三模板同）；只有 scale 为属性/host 计算值时才用标量 `Muls` |

### 9.5 UB 预算（fake-quant scale/zp+mask 变体的字节模型）

字节模型的定义源是 [../../generic/quant-splitting.md](../../generic/quant-splitting.md) §3.1；本变体的 ops-nn 源实现（`fake_quant_affine_cachemask_tiling_arch35.cpp`）取值为：

| 项 | 源实现常量 | 每元素字节 |
|---|---|---|
| 行相关（x + y + mask，双缓冲） | `BYTES_X = (xBytes + xBytes + 1) × BUFF_NUM(2)` | fp32 18 B；fp16/bf16 10 B |
| 中间区（6 个 fp32 TBuf + halfMask，**不双缓冲**） | `BYTES_INTERMEDIATE = 4 × 6 + 2` | 26 B |
| 行无关 scale/zp（仅 PC/PH，按 baseLen 段，×1） | `BYTES_SCALE_ZP_FP32 = 8` | 8 B |
| 固定预留 | `RESERVED_UB = 4096` | — |
| **合计** | `maxBase = (ubSize − RESERVED_UB) / bytesPerElem` | fp32 ≈ 44~52 B；fp16/bf16 ≈ 36~44 B |

- 对比 real-quant（仅 x + y 双缓冲：fp32 16 B、fp16 8 B），本变体约为其 3~5 倍（fp32 ≈2.75~3.25×，fp16/bf16 ≈4.5~5.5×）。
- **所有 buffer 字节都要算进 `bytesPerElem`**（中间区 ×1、行相关 ×2、行无关 ×1），否则 UB 越界；旧版的更大字节经验值无法由该模型推出，已废弃。

---

## 十、SocVersion 条件分支

### 10.1 平台开关

`OpDef` 内，以 arch35 为例：

```cpp
OpAICoreConfig cfg950;
cfg950.DynamicCompileStaticFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .ExtendCfgInfo("opFile.value", "xxx_apt");
this->AICore().AddConfig("ascend950", cfg950);   // arch35 内部对应 ascend950
```

### 10.2 浮点溢出模式（仅 float8 / hifloat8 输出）

```cpp
#if (__NPU_ARCH__ == 3510) // arch35 系列特殊处理
    int64_t ori = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0);     // float8 输出需要禁用 saturate
    // ... compute ...
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(ori);
#endif
```

普通 fp16/fp32 → int8/int32 不需要。

### 10.3 Tiling 端 SocVersion 分支

```cpp
auto soc = context->GetPlatformInfo()->GetSocVersion();
if (soc == SocVersion::ASCEND910) {
    // 旧平台 UB 预算
} else {
    // arch35 多预留（如 dynamic_quant SELECT_MODE_GE_ZERO_TMP_UB 多 8000B）
}
```

---

## 十一、aclnn 接口要点

### 11.1 必做的 Check

| Check | 内容 |
|---|---|
| `CheckNotNull` | 必填指针 |
| `CheckDtypeValid` | x ∈ {fp16, fp32, bf16}；scale ∈ {fp32, bf16}；zp ∈ {int32, int8, uint8, bf16}；out 由 dtype Attr 决定；mask = `bool`。ops-nn `fake_quant_affine_cachemask` 的实际口径：x / scale / y 同 dtype ∈ {fp32, fp16, bf16}（`D_T_X`），zp ∈ {int32, fp32, fp16, bf16}（`ZP_DT`），且 `|zp| < 2^24` |
| `CheckShape` | PT: scale/zp 必须 scalar (`numel==1`)；PC: `numel == x.dim(axis)`；out.shape = x.shape；mask.shape = x.shape |
| `CheckFormat` | ND（通过 `AutoContiguous` 处理非连续） |
| `CheckMathType` | `quantMin < quantMax` |
| `CheckEmptyTensor` | `numel == 0` 直接返回，不走 kernel |

### 11.2 Workspace

- **静态量化 / 反量化 / fake-quant（scale/zp + mask）/ 属性驱动 fake-quant（Step 0）：workspace = 0**。这些都是逐核独立、无核间同步的逐元素算子；ops-nn `ascend_quant`（`SYNC_WORKSPACE_SIZE = 0`）、`fake_quant_affine_cachemask`（`WS_SYS_SIZE = 0U`）与 example（`SYNC_WORKSPACE_SIZE = 0`）一致。旧版的 MB 级 workspace 取值无实现依据，已废弃。
- dynamic-quant（场景 C）：视 reduce 中间结果与是否走 workspace 固定顺序归约而定，见 [multi-core-atomic-reduce.md](multi-core-atomic-reduce.md) §6；MX 见 [mx-quant-tiling.md](mx-quant-tiling.md) §4。

---

## 十二、静态量化独有反模式速查

> 公共反模式见 [common-constraints.md](common-constraints.md) §五。

| ❌ 反模式 | ✅ 正确做法 |
|---|---|
| Compute 写标量级 API（Muls/Adds/Cast/Compare），事后重构 VF | 一开始就按 `__simd_vf__` 具名函数 + `asc_vf_call` 写 MicroAPI（见 [vf-microapi-patterns.md](vf-microapi-patterns.md) §0）|
| OpDef dtype 矩阵新增一行但 `ASCENDC_TPL_SEL` 不增 | 行数严格对齐，未实现的用 `if constexpr` stub |
| scale / zp 为**输入张量**时把标量值写进 TilingData | 让 kernel 从 GM 经 `inQueueScale_` 取（PT 走 `DIST_BRC_*`；PC/PH 走 `DIST_NORM`）。scale/zp 来自属性或 host 计算值时（AscendQuant、Step 0 fake-quant）相反：写入 TilingData 并以标量 `Muls/Adds` |
| kernel `*_regbase.h` 不 include `*_tiling_key.h` | codegen 解析不到 `ASCENDC_TPL_ARGS_DECL` → "couldn't infer D_T_X"；每份 kernel 头都 include |
| fp16 路径在 fp16 上直接 round | 升 fp32 → `CAST_RINT` → 反 cast 回 fp16 |
| 在寄存器里把 `MaskReg` 直接 `Cast<uint8>`，或 UB 层 `fp32 → uint8` 一跳写 mask | mask 先以 fp32 无分支算术法算出（∈ {0, 1}）并写入 UB，再在 UB 层两跳 `Cast<half, float>` → `Cast<uint8_t, half>`（ops-nn cachemask `FinalizeCompute`，见 §9.2）；`cast-api.md` 类型矩阵中没有 MaskReg → uint8 的寄存器 Cast |
| `Compare` 不做 256B padding 论证 | VL=64 对齐 → 256B 自动满足 |
| 没小数据兜底 | `numel ≤ 4096` 走经验值 512 |
| PC/PH 把 scale 当 x 一样按 `baseN × baseLen` 加载 | scale 只占 `baseLen × sizeof(scale)`，跨 baseN 行复用 |
| 跨 baseN 行重复加载 scale/zp | scale/zp 在 lenBlk 层加载一次，内层 baseN 子行共用 |
| PH `ProcessParamOneLoop` 没有内层 baseLen 循环 | `ProcessInputLoop` 必须有 `blockLen / baseLen` 内层循环；漏掉时 `ubAxis=2` 路径静默丢输出 |
| fake-quant 标量 `quantMin / quantMax` 以 `int` 直接参与浮点运算 | 以 fp32 标量 `qMinF / qMaxF / qMinMinus1F / qMaxPlus1F` 传入 VF，参与 `Maxs / Mins / Adds`（§9.3） |

---

## 十三、测试与验收关注点

| 维度 | 必测项 |
|---|---|
| **dtype** | x ∈ {fp16, fp32, bf16}；out 覆盖所有声明输出 dtype；mask = `bool` |
| **粒度** | PT + PC + PH 各至少 1 条；尾轴按字节 `< 32B`（fp32 即尾轴 < 8 元素）时显式触发 PC_NDDMA |
| **对称/非对称** | 各覆盖 1 次（zp 全 0 / 非 0） |
| **shape** | 1D / 2D / 高维；含非对齐尾块；含空张量 |
| **数值边界** | x 含 ≥ qmax、≤ qmin 的元素以触发 clamp + mask=0；含 NaN/Inf（如允许） |
| **scale** | PT: 普通正数 / 极大 / 极小；PC: 每通道不同 scale |
| **精度** | fake-quant: fp32 rtol/atol ~ 1e-6；fp16 ~ 1e-3 |
| **mask 正确性** | 至少一条 100% 在范围内（mask 全 1）+ 至少一条全溢出（mask 全 0） |
| **dynamic 形状** | `DynamicShapeSupportFlag=true`，跑 dynamic shape ST |
| **多核** | `numel` 大到能用满 platformCores；`numel` 小到只用 1 个核 |

---

## 十四、与 mx 量化 kernel 的边界

| 项 | 静态量化（本文档）| 动态 MX 量化（[mx-quant-kernel.md](mx-quant-kernel.md)）|
|---|---|---|
| Compute 段数 | 1 段（Cast x → 算式 → Cast y） | 3 段（MaxExp / Scale / Data，模板 C 显式分段）|
| scale 来源 | GM 输入（外部传入）| kernel 内动态算（提共享指数 / E8M0 编码）|
| scale dtype | fp32 / bf16 | E8M0 (uint8) |
| scale UB 形态 | PT 32B 标量 / PC·PH 按 baseLen 段 | mx group 每 B 元素 1 个 E8M0，紧凑写出 |
| Cast 链 | 主路径单跳；y 端最多三跳 | 含 fp32 ↔ E8M0 编解码 + fp32 ↔ T 回程 |
| VF 体数量 | 1 个（整条 Compute 链一个 VF 体）| 通常 3 个（每段一个 VF 体：MaxExp / Scale / Data）|

> **共性**：VF 体内三段写法（load+cast → 算 → cast+store）、CastTrait 集中、tileLength 动态化、VL=64 对齐、`UpdateMask` 尾段裁剪——这些 VF 化最优实践静态与动态共用。
