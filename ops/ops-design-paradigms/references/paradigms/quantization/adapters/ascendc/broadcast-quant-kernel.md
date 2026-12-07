# Broadcast 反量化 Kernel 设计参考

> **范围**：外部输入 scale（weight_scale / activate_scale）将 INT32 量化数据反量化为 fp16/bf16 浮点格式，支持可选 bias（多种 dtype）。核心差异在于 broadcast 语义（列广播 ReplicateRows + 行广播 ReplicateCols）和多 dtype bias 编译期分派。
>
> **前置阅读**：
> - [common-constraints.md](common-constraints.md)：所有 quant 场景的公共约束（VF 编码规则、对齐、多核切分、平台限制）
> - [vf-microapi-patterns.md](vf-microapi-patterns.md)：VF MicroAPI 三段式骨架、LoadDist/StoreDist 选择、Cast 链与 CastTrait
>
> **公共层关联**：MultiCopy/NDDMA 搬运规则见 [../../../common/nddma-rules.md](../../../common/nddma-rules.md)；DataCopyPad/stride 单位见 [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md)。

---

## Broadcast 场景独有约束

以下约束是 broadcast 反量化**独有**的，公共约束见 [common-constraints.md](common-constraints.md)。

| 编号 | 约束项 | 说明 | 违反后果 |
|------|--------|------|---------|
| BC-01 | **ReplicateRows gap 零填充** | 行广播（ws/bias）的 MultiCopy 必须设置 `loopRpSize[0] = Align16(paramLen) - paramLen` 填充 gap，禁止依赖 UB 初始值 | gap 位置垃圾值参与 VF 计算，产生错误结果 |
| BC-02 | **Multi-batch 行偏移** | `baseN < blockFactor` 多 batch 循环时，CopyInX 和 CopyOutY 必须传入 `batch` 行偏移参数；禁止固定为 0 | 第二 batch 覆盖第一 batch 的正确结果，精度 FAIL |
| BC-03 | **多 dtype bias 编译期分发** | bias 的 dtype（fp32/fp16/bf16/int32）必须通过 TPL 模板参数编译期选择，禁止使用预处理器宏 DTYPE_BIAS | 框架二进制匹配选错 kernel 变体 |
| BC-04 | **ws=fp32 免 Cast<float,float>** | ws=fp32 路径必须用 `if constexpr (std::is_same_v<DTYPE_WS, float>)` 跳过 Cast<float,float> | Cast<float,float> 引入运行时异常 |
| BC-05 | **TPL 宏命名禁止类型后缀** | `TPL_BIAS_FP32/FP16/BF16/INT32` 会被框架解析为类型大小导致 `"duplicated number"` 错误；应使用 `_FLOAT/_HALF/_BFLOAT/_INT` | 编译失败 |
| BC-06 | **TPL 宏定义在 tiling_key.h** | 不能依赖 `tiling_data.h` 的 include，TPL 预处理时 `tiling_key.h` 与框架头直接编译 | 宏未定义 |

---

## 一、数学公式

> 语言中立定义源：[../../generic/quant-model.md](../../generic/quant-model.md) §2 反量化模型（四变体与 dtype 推导）。

DequantBias 根据输入组合提供四类数学变体，所有变体内部统一使用 float32 中间精度：

**变体 1: 无 bias（仅有 weight_scale）**
```
y[m, n] = CAST_RINT(x[m, n] × weight_scale[n])        // fp32 计算
```

**变体 2: weight_scale + activate_scale**
```
y[m, n] = CAST_RINT(x[m, n] × weight_scale[n] × activate_scale[m])
```

**变体 3: int32 bias（先加后乘）**
```
y[m, n] = CAST_RINT((x[m, n] + bias[n]) × weight_scale[n] × activate_scale[m])
```

**变体 4: float bias（先乘后加）**
```
y[m, n] = CAST_RINT(x[m, n] × weight_scale[n] × activate_scale[m] + bias[n])
```

**dtype 推导**：
| 输入 | dtype | shape | 说明 |
|------|-------|-------|------|
| x | int32 | [M, N] | 量化后 INT32 数据 |
| weight_scale | bf16 / fp32 | [N] | per-channel 量化系数，沿 N 广播 |
| activate_scale | fp32（可选） | [M] | per-row 量化系数，沿 M 广播 |
| bias | bf16/fp16/fp32/int32（可选） | [N] | 偏置项，沿 N 广播 |
| y | fp16 / bf16 | [M, N] | ws=fp32→fp16, ws=bf16→bf16 |

---

## 二、Kernel 总框架（VF MicroAPI 路线）

```
Init(GM_ADDR x, ws, as, bias, y, tilingAddr)
  ├─ GET_TILING_DATA → tiling_
  ├─ blockIdx_, curRows_, gmRowOff_   ← 核间行切分
  ├─ SetGlobalBuffer × 5             ← xGm_/wsGm_/asGm_/biasGm_/yGm_
  └─ pipe_.InitBuffer(Queue, BUFF_NUM, tb×sizeof)  ← tb = baseN × Align16(baseLen)

Process()
  ├─ if (curRows_ <= 0) return
  ├─ for batch in [0, curRows_, baseN):              ← 行方向多 batch
  │    for ti in [0, tileNum):                        ← 列方向多 tile
  │        CopyInX(cb, batch, co, cl)                ← 注意 batch 行偏移！
  │        CopyInWS(co, cl)                          ← ReplicateRows
  │        (CopyInAS(gr, cb) if HAS_ACTIVATE)        ← ReplicateCols
  │        (CopyInBias(co, cl) if HAS_BIAS)           ← ReplicateRows
  │        Compute(cb, cl)                            ← VF MicroAPI
  │        CopyOutY(cb, batch, co, cl)                ← 注意 batch 行偏移！
  └─ FreeTensor

Compute(nRows, curLen)  ← 使用 VF MicroAPI（详见 vf-microapi-patterns.md）
  └─ 具名 __simd_vf__ VF { Load → Cast → Compute → Cast → Store }，Compute 内一次 asc_vf_call
     （KERNEL-12；禁止 __VEC_SCOPE__，见 vf-microapi-patterns.md §0）
```

> **VF 三段式骨架、LoadDist 选择、CastTrait 定义**：详见 [vf-microapi-patterns.md](vf-microapi-patterns.md) §1-3。

---

## 三、NDMA 搬运策略

### 3.1 四种搬运模式

| 搬运对象 | DTYPE | 方式 | API | 说明 |
|---------|-------|------|-----|------|
| X（int32, GM→UB） | int32 | DataCopyPad count-form | `DataCopyPad<int32>(dst, src, copyParams, padParams)` | nRows × curLen，行间跨距，32B 对齐 |
| WS / Bias（GM→UB broadcast） | bf16/fp32/… | MultiCopy ReplicateRows | `DataCopy<DTYPE, 2, copyConfig>`（`DataCopy<T, dim, config>` + `MultiCopyParams<T, 2>`）+ ReplicateRows | 源端读 paramLen 元素，UB 端写 baseN × Align16(paramLen) |
| AS（GM→UB broadcast） | float | MultiCopy ReplicateCols | `DataCopy<float, 2, copyConfig>`（`DataCopy<T, dim, config>` + `MultiCopyParams<T, 2>`）+ ReplicateCols | 源端读 M 个单值，UB 端写 baseN × Align16(baseLen) |
| Y（UB→GM） | fp16/bf16 | DataCopyPad count-form | `DataCopyPad<DTYPE_Y>(dst, src, copyParams, padParams)` | 与 CopyInX 反向 |

### 3.2 CopyInX（DataCopyPad count-form）

```cpp
LocalTensor<int32_t> xLocal = inQueueX_.AllocTensor<int32_t>();
DataCopyExtParams copyParams;
copyParams.blockCount = nRows;
copyParams.blockLen = curLen * sizeof(int32_t);
// dstStride: local tensor → 32B 单位
int64_t padXBytes = ((curLen * sizeof(int32_t) + 31) / 32) * 32;
copyParams.dstStride = (Align16(curLen) * sizeof(int32_t) - padXBytes) / 32;
copyParams.srcStride = (tiling_.dim1 - curLen) * sizeof(int32_t);  // GM → byte
copyParams.rsv = 0;
DataCopyPadExtParams<int32_t> padParams = {false, 0, 0, 0};
DataCopyPad<int32_t>(xLocal, xGm_[rowOff × dim1 + colOff], copyParams, padParams);
inQueueX_.EnQue(xLocal);
```

**关键点**：
- `blockLen` 按字节，`dstStride`（local）按 32B，`srcStride`（GM）按 byte
- GM 偏移必须包含 `rowOff × dim1`（对应 Process 循环的 `batch`）
- Align16 确保每行在 UB 中占 16 对齐跨距

### 3.3 ReplicateRows（WS / Bias 行广播）

将 1D 向量 `[N]` 广播到 2D UB `[baseN × Align16(N)]`：

```cpp
MultiCopyLoopInfo<2> mc;
mc.loopSrcStride[0] = 1;    // dim0: 连续读
mc.loopSrcStride[1] = 0;    // dim1: 重复同一段
mc.loopDstStride[0] = 1;
mc.loopDstStride[1] = Align16(paramLen);
mc.loopSize[0] = paramLen;
mc.loopRpSize[0] = Align16(paramLen) - paramLen;   // gap 填 0
mc.loopSize[1] = tiling_.baseN;
dtypeCopyIn constValue = 0;
MultiCopyParams<dtypeCopyIn, 2> params = {mc, constValue};
DataCopy<dtypeCopyIn, 2, copyConfig>(paramLocal, inGm[paramOffset], params);
```

**关键点**：
- `loopSize[0] = paramLen`（有效元素数），`loopRpSize[0]` 补到 16 对齐
- `loopSrcStride[1] = 0` 实现源端重复（广播语义）
- `constValue = 0` 用于 gap 零填充

### 3.4 ReplicateCols（AS 行广播）

将 1D 向量 `[M]` 按行广播到 2D UB：

```cpp
MultiCopyLoopInfo<2> mc;
mc.loopSrcStride[0] = 0;    // dim0: 重复读同一元素
mc.loopSrcStride[1] = 1;    // dim1: 行间推进
mc.loopDstStride[0] = 1;
mc.loopDstStride[1] = Align16(paramLen);
mc.loopSize[0] = Align16(paramLen);
mc.loopSize[1] = tiling_.baseN;
DataCopy<dtypeCopyIn, 2, copyConfig>(paramLocal, inGm[paramOffset], params);
```

**关键点**：
- `loopSize[0] = Align16(paramLen)`（列方向填满对齐长度），`loopSrcStride[0] = 0` 重复同一元素
- paramLen 传给 `CopyInAS` 时应为 `Align16(tiling_.baseLen)`，确保 ReplicateCols 内 loopSize[0] 与 DstStride 一致

### 3.5 CopyOutY（反向 DataCopyPad）

```cpp
LocalTensor<DTYPE_Y> yLocal = outQueueY_.DeQue<DTYPE_Y>();
DataCopyExtParams copyParams;
copyParams.blockCount = nRows;
copyParams.blockLen = curLen * sizeof(DTYPE_Y);
copyParams.dstStride = (tiling_.dim1 - curLen) * sizeof(DTYPE_Y);  // GM → byte
int64_t outPadBytes = ((curLen * sizeof(DTYPE_Y) + 31) / 32) * 32;
copyParams.srcStride = (Align16(curLen) * sizeof(DTYPE_Y) - outPadBytes) / 32;  // local → 32B
copyParams.rsv = 0;
DataCopyPad<DTYPE_Y>(yGm_[rowOff × dim1 + colOff], yLocal, copyParams);
outQueueY_.FreeTensor(yLocal);
```

---

## 四、Tiling 策略

### 4.1 三级循环

```
M 行 → 每核 blockFactor 行 → 分 batch（baseN 行/batch）→ 分 tile（baseLen 列/tile）

核间（硬件多核并行）：
  blockFactor = CeilDiv(M, coreNum)    ← 免 32 对齐

核内 batch（UB 容量限制）：
  bytesPerElem = 4(x) + 4(ws,升fp32) + 4(calc中间) + 2(y) + [4(as)] + [4/2(bias)]
  maxElemsPerRow = Align16(baseLen) × bytesPerElem     ← 注意 Align16！
  baseN = min(availableUB / maxElemsPerRow, blockFactor)

核内 tile（列方向 N 分片）：
  baseLen = floor(N, VL, DC_ALIGN)
  tileNum = ceil(N / baseLen)
```

### 4.2 关键参数

| 参数 | 含义 | 计算 |
|------|------|------|
| `blockFactor` | 每核行数 | `CeilDiv(M, coreNum)`，禁止 32 对齐 |
| `numCore` | 实际核数 | `CeilDiv(M, blockFactor)` |
| `baseLen` | 每 tile 列数 | `FloorAlign(availableUB / bytesPerElem, VL, DC_ALIGN)` |
| `baseLenTail` | 末 tile 列数 | `N - baseLen × (tileNum - 1)` |
| `baseN` | 每 batch 行数 | `min(availableUB / maxElemsPerRow, blockFactor)` |
| `AlignedLen` | UB 行跨距 | `Align16(baseLen)` — Kernel 中实际每行占用的元素数 |

### 4.3 Init buffer 分配

所有 queue 按 `Align16(baseLen)` 分配：

```cpp
int64_t alignLen = Align16(tiling_.baseLen);
int64_t tb = tiling_.baseN × alignLen;
pipe_.InitBuffer(inQueueX_,  BUFFER_NUM, tb × sizeof(int32_t));
pipe_.InitBuffer(inQueueWS_, BUFFER_NUM, tb × sizeof(DTYPE_WS));
pipe_.InitBuffer(inQueueAS_, BUFFER_NUM, tb × sizeof(float));   // if HAS_ACTIVATE
pipe_.InitBuffer(inQueueBias_, BUFFER_NUM, tb × sizeof(DTYPE_B)); // if HAS_BIAS
pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tb × sizeof(DTYPE_Y));
```

> ⚠️ `BUFFER_NUM = 1`（单缓冲），因 dequant 为元素级运算，访问模式是 CopyIn→Compute→CopyOut 严格串行，流水线收益有限。不使用双缓冲。

---

## 五、TilingKey + dtype 编译期分派

### 5.1 TilingKey 体系（以 ops-nn `quant/dequant_bias` arch35 源码为准）

TPL 参数（`dequant_bias_tiling_key_arch35.h`）：

| 参数 | 类型 | 取值 |
|---|---|---|
| `hasBias` | UINT 1 bit | `TPL_NO_BIAS(0)` / `TPL_HAS_BIAS(1)` |
| `hasActivate` | UINT 1 bit | `TPL_NO_ACTIVATE(0)` / `TPL_HAS_ACTIVATE(1)` |
| `dtypeBias` | UINT 2 bit | `TPL_BIAS_FLOAT(0)` / `TPL_BIAS_HALF(1)` / `TPL_BIAS_BFLOAT(2)` / `TPL_BIAS_INT(3)`；无 bias 时 host 固定传 `TPL_BIAS_FLOAT`（`GetBiasDtypeId`） |

host 以 `ASCENDC_TPL_SEL_PARAM(context, hasBias, hasActivate, dtypeBiasId)` 选择实例；kernel 入口 `dequant_bias.cpp` 按下列字面 key 分派到 `DequantBiasImpl<..., BiasT, ..., HasActivate>`：

| 入口分派 key | 模板实参 | 含义 |
|---|---|---|
| `TILING_KEY_IS(10100)` | `BiasT = DTYPE_BIAS`，`HasActivate = false` | 仅 x + weight_scale |
| `TILING_KEY_IS(10110)` | `BiasT = int32_t`，`HasActivate = true` | x + ws + activate_scale（bias 位为占位） |
| `TILING_KEY_IS(10111)` | `BiasT = float`，`HasActivate = true` | + fp32 bias |
| `TILING_KEY_IS(10112)` | `BiasT = half`，`HasActivate = true` | + fp16 bias |
| `TILING_KEY_IS(10113)` | `BiasT = bfloat16_t`，`HasActivate = true` | + bf16 bias |

> - 字面 key 与 `(hasBias, hasActivate, dtypeBias)` 的数值对应关系由 TPL 编码决定，本目录不再给出换算表；需要时以构建生成的 tiling key 头为准。
> - **`N ≤ 8192` 与否不是 TilingKey 维度**：入口在同一 key 内按 `tilingData.N <= 8192` 选择 `DequantBiasImpl`（整行）或 `DequantBiasMultiImpl`（分 tile），旧文档中"按 N>8192 另设一段 key"的行不存在。
> - 入口用 `TILING_KEY_IS` 字面分派属上游旧写法（dev-rules §5.5.4 要求 `ASCENDC_TPL_ARGS_DECL` 模板编程）；生成新代码时只保留 TPL 参数化方式。
> - workspace：`ws[0] = ascendcPlatform.GetLibApiWorkSpaceSize()`（无额外同步区）。

### 5.2 bias dtype 编译期分发

禁止使用预处理器宏。通过 TPL 模板参数 + `BiasTypeSelector` 特质：

```cpp
// TPL 声明（tiling_key.h）
ASCENDC_TPL_ARGS_DECL(DequantBias,
    ASCENDC_TPL_UINT_DECL(hasBias, 1, LIST, TPL_NO_BIAS, TPL_HAS_BIAS),
    ASCENDC_TPL_UINT_DECL(hasActivate, 1, LIST, TPL_NO_ACTIVATE, TPL_HAS_ACTIVATE),
    ASCENDC_TPL_UINT_DECL(dtypeBias, 2, LIST, TPL_BIAS_FLOAT, TPL_BIAS_HALF, TPL_BIAS_BFLOAT, TPL_BIAS_INT));

// Entry 映射
template <uint64_t ID>
struct BiasTypeSelector {};
template <> struct BiasTypeSelector<TPL_BIAS_FLOAT> { using type = float; };
template <> struct BiasTypeSelector<TPL_BIAS_HALF> { using type = half; };
template <> struct BiasTypeSelector<TPL_BIAS_BFLOAT> { using type = bfloat16_t; };
template <> struct BiasTypeSelector<TPL_BIAS_INT> { using type = int32_t; };
using DTYPE_B = typename BiasTypeSelector<DTYPE_BIAS_ID>::type;
```

> ⚠️ `TPL_BIAS_FP32/FP16/BF16/INT32` 命名中 NAME 后缀被框架解析为类型大小，会导致 `"duplicated number" [32,16,16,32]` 错误。应使用 `TPL_BIAS_FLOAT/HALF/BFLOAT/INT`。

### 5.3 TPL 宏定义位置

`TPL_BIAS_*` 宏必须在 `tiling_key.h` 文件中定义（不能依赖 `tiling_data.h` 的 include），因为 TPL 预处理时 `tiling_key.h` 是与框架头直接编译的。

---

## 六、Broadcast 独有反模式速查

> 公共反模式见 [common-constraints.md](common-constraints.md) §五。

| ❌ 反模式 | ✅ 正确做法 | 涉及约束 |
|-----------|-------------|---------|
| CopyInX 固定读 `xGm_[0]` | 传 `batch × dim1` 行偏移 | BC-02 |
| ReplicateRows 不设 loopRpSize | 设 `loopRpSize[0] = Align16(len) - len` | BC-01 |
| DTYPE_BIAS 用预处理器宏 | 用 TPL 模板参数 + BiasTypeSelector | BC-03 |
| `Cast<float, float>` 多此一举 | 用 `if constexpr` 跳过 ws=fp32 路径 | BC-04 |
| Activate/AS 的 CopyInAS 传 `baseLen` | 传 `Align16(baseLen)`（与 loopDstStride 一致） | MEM-01 |
| TPL 宏 `_FP32/_FP16/_BF16/_INT32` 后缀 | `_FLOAT/_HALF/_BFLOAT/_INT` | BC-05 |
