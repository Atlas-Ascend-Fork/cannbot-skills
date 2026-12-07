# 静态量化 Tiling 切分（AscendC 落地）

> **范围**：外部输入 `scale` / `zero_point` 的量化（real-quant + fake-quant）在 AscendC 上的 Tiling 落地知识：TilingResult 函数拆分模式、TilingKey 编码、TilingData 字段、完整计算流伪代码与实现反模式。
>
> **语言中立的切分算法模型**（切分总流程、粒度选择、合轴、UB 预算字节模型、四类粒度切核/UB 切分公式）见 [../../generic/quant-splitting.md](../../generic/quant-splitting.md)，粒度模型见 [../../generic/quant-model.md](../../generic/quant-model.md)；本文不重复其公式，只写 AscendC 实体。
>
> **前置阅读**：[common-constraints.md](common-constraints.md)（所有 quant 场景的公共约束）。
>
> **配套文档**：[static-quant-kernel.md](static-quant-kernel.md)（kernel 侧偏移参数 + 主循环嵌套，按同样的 PT / PC / PC_NDDMA / PH 顺序一一对应）。

---

## 一、TilingResult 函数拆分模式（强烈推荐）

> 单函数 Tiling 入口随 PT/PC/PH × dtype × hasZp 多模式扩展可膨胀到 400+ 行，难以单独测各分支。推荐：**纯函数 + TilingResult 中间结构体**。

### 1.1 TilingResult 中间结构体

```cpp
struct TilingResult {
    // 核切分
    int64_t blockFactor     = 0;
    int64_t blockTailFactor = 0;
    int64_t blockAxis       = 0;
    int64_t blockUnion      = 1;
    int64_t numCore         = 0;
    // UB 切分
    int64_t ubAxis          = 0;
    int64_t baseN           = 1;
    int64_t baseLen         = 0;
    int64_t tileLength      = 0;   // PT 兼容旧 kernel
    // 合轴后形状
    int64_t dim0 = 1, dim1 = 0, dim2 = 0;
};
```

### 1.2 函数拆分结构

```
XxxQuantTilingFunc()       // ~90 行，只做串联
  │
  ├── SelectMode()         //  6 行：scale.numel/axisVal → mode
  ├── CalcPTTiling()       // ~40 行：PT 分核 + UB → TilingResult
  ├── CalcPCTiling()       // ~90 行：PC 双轴 + UB → TilingResult（含 PC ⇄ PC_NDDMA 降级）
  ├── CalcPHTiling()       // ~120 行：PH 三轴 + UB → TilingResult
  └── WriteTilingData()    // ~25 行：TilingResult → TilingData struct
```

**原则**：

- 每个 `CalcXXTiling` 只输入**值参数**（shape 数值、dtype、coreNum、ubSize），输出 `TilingResult`，**无副作用**
- `WriteTilingData` 是**唯一**写 `tiling->` 的地方，集中保证字段不遗漏
- 入口职责：读 context → SelectMode → dispatch → WriteTilingData → SetTilingKey

### 1.3 PH 合轴传参注意

`gert::StorageShape` 没有 `GetDim`，`GetDim` 在其内部的 `gert::Shape` 上。正确传 `gert::StorageShape*` 然后在内部 `->GetStorageShape().GetDim(d)`：

```cpp
// ✅ 正确
static ge::graphStatus CalcPHTiling(
    gert::TilingContext* context,
    const gert::StorageShape* xShapeArg,
    int64_t xRank, int64_t axisVal, ...)
{
    dim0 *= xShapeArg->GetStorageShape().GetDim(d);
    ...
}

// ❌ 错误：const gert::StorageShape& 无法从 GetStorageShape() 的返回值初始化
static ge::graphStatus CalcPHTiling(const gert::StorageShape& xShape, ...) { ... }
```

---

## 二、TilingKey 编码原则（以 ops-nn 两个源实现的 TPL 声明为准）

TilingKey 一律用 `ASCENDC_TPL_ARGS_DECL` 模板参数 + `GET_TPL_TILING_KEY(...)` / `ASCENDC_TPL_SEL` 表达（dev-rules §5.5.4）。参数分两类：

| 参数类型 | 写法 | dtype 能否出现 |
|---|---|---|
| `ASCENDC_TPL_UINT_DECL(name, bits, LIST, 取值…)` | 手工枚举的编译期分支（mode / roundMode / hasZp …） | ❌ 不要把 dtype 手工编成 UINT 位 |
| `ASCENDC_TPL_DATATYPE_DECL(name, C_DT_xxx…, ASCENDC_TPL_INPUT(i))` | 由框架按第 i 个输入的 dtype 自动选择的实例化参数 | ✅ 这是 dtype 实例化的正规通道之一（另一通道是 binary 宏 `DTYPE_X / DTYPE_Y`），不属于"手工编码 dtype" |

**ops-nn 两个源实现**：

| 算子 | TPL 参数 | host 选择 | 说明 |
|---|---|---|---|
| `fake_quant_affine_cachemask`（scale/zp 张量 + mask） | `D_T_X`（DATATYPE，绑定输入 0：FLOAT / FLOAT16 / BF16）、`ZP_DT`（DATATYPE，绑定输入 2：INT32 / FLOAT / FLOAT16 / BF16）、`MODE`（UINT 8 bit：0=PT / 1=PC / 2=PC_NDDMA / 3=PH）、`HAS_ZP`（UINT 8 bit：0=symmetric / 1=asymmetric） | `ASCENDC_TPL_SEL_PARAM(context, xDtype, zpDtype, mode, hasZp)` | 理论 3×4×4×2 = 96 组合，`ASCENDC_TPL_SEL` 只列出支持的子集；kernel 在 `if constexpr` 分支选 Cast 链 |
| `ascend_quant`（scale/offset 属性，见 [index.md](index.md) §2.2） | `roundMode`（UINT 3 bit：ROUND / FLOOR / CEIL / TRUNC / RINT / HYBRID）、`extraBit`（UINT 1 bit）、`offsetZero`（UINT 1 bit） | `GET_TPL_TILING_KEY(roundModeKey, TPL_EXTRA_BIT_ONE, offsetZeroKey)` | dtype 走 binary 宏；`sqrt_mode` 在 host 折算为 `scale ← scale × scale`，**不进 key** |

**设计新算子时的维度清单**：

| 维度 | 进 TilingKey？ | 说明 |
|------|--------------|------|
| `mode` | ✅ UINT | PT / PC / PH / PC_NDDMA（PC_NDDMA 也可只改搬运方式而共用 kernel） |
| zp 相关 | ✅ | zp dtype 用 DATATYPE 参数（绑定 zp 输入）；对称 / 非对称用 `HAS_ZP` UINT 参数 |
| `roundMode` | ✅ UINT | CastTrait.RoundMode 不同；取值集合按 dst 类型收窄（见 [index.md](index.md) §2.2） |
| `sqrtMode` | ❌ | host 侧折算进 scale，kernel 不感知 |
| `divMode`（DIV / MUL） | 仅同一算子同时支持"属性 scale（乘法）"与"张量 scale（除法）"时才需要 | 两个源实现都不需要：ascend_quant 固定乘法，cachemask 固定 `Div` |
| 是否 fake-quant（mask 输出链路） | 仅同一算子同时支持 real / fake 输出时才需要 | 两个源实现是两个独立算子 |
| x / y / scale / zp dtype | ✅ 但只能经 DATATYPE 参数或 binary 宏 | 禁止手工编成 UINT 位（dev-rules §5.5.4） |
| `axis` / `shape` / `coreNum` / `tileLength` | ❌ | 运行时从 TilingData / GM 读 |

**编码套路**：`GET_TPL_TILING_KEY(field1, field2, ...)` 按声明顺序取各参数的选中值。

---

## 三、TilingData 字段（15 项，PT/PC/PH/PC_NDDMA 共享）

| 字段 | 含义 | 不同模式下的取值 |
|------|------|-----------------|
| `numCore` | 实际开核数 | `actCore`；kernel `if (blockIdx >= numCore) return;` |
| `blockAxis` | 切核轴 | PT=1；PC ∈ {0,1}；PH ∈ {0,1,2} |
| `ubAxis` | UB 切分轴 | PT=1；PC ∈ {0,1}；PH ∈ {0,1,2} |
| `dim0 / dim1 / dim2` | 合轴后维度 | PT=(1, N, 1)；PC=(M, N, 1)；PH=(B, M, N) |
| `blockUnion` | 线性 blockIdx 拆分基数 | PT/PC = 1；PH = 1 / `actCore/dim0` / `actCore/(dim0×dim1)` |
| `blockFactor` | 每核处理量（首核与中间核） | 公式见 [../../generic/quant-splitting.md](../../generic/quant-splitting.md) §四 |
| `blockTailFactor` | 最后一核处理量 | shape - blockFactor × (核数 - 1)；保证非 0 |
| `baseN` | UB tile 行数 | PT=1；PC ∈ {1, maxN}；PH ∈ {1, dim1, maxN} |
| `baseLen` | UB tile 列数 | min(blockBase, maxBase) 或对齐版本 |
| `hasZeroPoint` | 0/1 | 决定 kernel 是否走 `Adds(zp)` 段 |
| `axis` | 用户原始 axis | 仅 logging/checking，kernel 不读 |
| `roundMode` | 0 / 1..6 | 当前实现多为 0（NONE，由 dst dtype 决定）|
| `sqrtMode` | 0 / 1 | 0 普通，1 取 sqrt |

**约定**：

- **scale / zp 为输入张量时**（场景 A 的 FakeQuantAffineCachemask 形态）：标量值不进 TilingData，kernel 从 GM 输入队列取（PT 也用 GM 路径，per-channel 平滑扩展；ops-nn `fake_quant_affine_cachemask` 的 TilingData 无 scale/zp 字段）
- **scale / zp / Nudge 常量来自属性或 host 计算时**（AscendQuant 的 `scale`/`offset` 属性；属性驱动 fake-quant 的 5 个 Nudge 标量，见 [index.md](index.md) §2.1）：值写入 TilingData，kernel 读成局部标量后 `Muls`/`Adds`（ops-nn `ascend_quant`：`tilingData_->scale/offset`；example：`nudgedMin/nudgedMax/scale/scaleInv/quantZero`）
- 未使用字段置 0/1 占位，多 mode 复用同一结构体
- `axis` 即使 PT 不用也保留 → 多 TilingKey 共享同一结构体

---

## 四、完整 Tiling 计算流（伪代码）

```
DoTiling():
  1. GetCompileInfo()                → coreNum, ubSize, cacheLine=128
  2. GetOpParam()                    → xShape, scalesShape, axis (规整到 [0, xRank))
  3. CheckDtype/Attrs/Shape()        → 合法性 + axis 负数归一化
  4. SelectMode()                    → {PER_TENSOR, PER_CHANNEL, PER_HEAD}
  5. MergeInputShape()               → 2D 或 3D
  6. CalcTiling():                   // 切分公式见 generic/quant-splitting.md §四
       per-tensor:
         cacheLineNum = ceilDiv(N, cacheLine/sizeof(x))
         actCore      = GetCoreNum(cacheLineNum, coreNum)
         blockAxis=1, blockFactor=..., blockTailFactor=...
         ubAxis=1, baseN=1, baseLen=min(blockFactor_aligned, maxBase)
       per-channel:
         比较 actCore0 vs actCore1 → blockAxis ∈ {0,1}
         CalcPCBlockFactor → blockFactor / blockTail
          (dim1 * sizeof(x) < 32 /*字节*/ && blockAxis==0) → mode = PER_CHANNEL_NDDMA
         CalcPC[Nddma]UBFactor → ubAxis / baseN / baseLen
       per-head:
         比较 core0 vs core1 vs core2 → blockAxis ∈ {0,1,2}
         CalcPHBlockFactor → blockFactor / blockTail / blockUnion
         CalcPHUBFactor    → ubAxis / baseN / baseLen
  7. CalTilingKey()                  → cachemask：key = f(D_T_X, ZP_DT, MODE, HAS_ZP)；ascend_quant：f(roundMode, extraBit, offsetZero)
  8. WriteTilingData()               → 填充 15 字段 TilingData
  9. SetWorkspace(0)                 → 逐元素量化无核间同步，ops-nn ascend_quant /
                                       fake_quant_affine_cachemask 的 SYNC_WORKSPACE_SIZE / WS_SYS_SIZE 均为 0
```

---

## 五、实现反模式速查（切分阶段开发踩坑）

| ❌ 反模式 | ✅ 正确做法 |
|----------|------------|
| 静态量化 Tiling 入口单函数 400+ 行 | 链式拆分：`Calc*BlockFactor` + `Calc*UBFactor` + `CalTilingKey` + `WriteTilingData`；规模更大引入 TilingResult 中间结构体 |
| PT 写 `blockAxis=0, ubAxis=0` | PT 必须 `blockAxis=1, ubAxis=1`（切拉平后的 N 轴）。PT kernel 不读这两字段不报错，但与规范不符，kernel 演进若开始读会误判 |
| PC 把 `[tailDim]` scale 一次性整段装 UB + 硬限 `tailDim ≤ tileLength` | `baseN × baseLen` 二维 tile，scale/zp 按 baseLen 段加载，跨 baseN 行复用 |
| 行无关字节（scale/zp）按 `× baseN` 计入 UB 预算 → `maxN` 算错 | scale/zp 单独计入"行无关常驻"段，不乘 baseN |
| 跨 baseN 行重复加载 scale/zp | scale/zp 在 lenBlk 层加载一次，内层 baseN 子行共用 |
| `baseLen` / `baseN` 写死 magic | 字节模型 + 二路决策（多行 / 单行）动态求 |
| PC 与 PC_NDDMA 混在一个模板里 if 分支 | 拆 `mode`：`PER_CHANNEL` vs `PER_CHANNEL_NDDMA` 各一份模板 + 各自 TilingKey；降级判据按**字节**：`dim1 × sizeof(x) < 32B && blockAxis == 0`（ops-nn `DemoteToPCNddma`） |
| PH 中 dim2 ≤ 32B 也切 dim2 | `if (core2 > actCore && dim2 × sizeof(x) > 32B)` 才允许切 dim2（ops-nn `SelectPHBlockAxis`） |
| `numCore` 不写入 TilingData | kernel 必须读 `numCore` 判断 `if (blockIdx >= numCore) return;`，否则越界核读垃圾偏移 |
| scale / zp 为**输入张量**时把标量值写进 TilingData | 让 kernel 从 GM 经 `inQueueScale_` 取（PT 走 `DIST_BRC_*`；PC/PH 走 `DIST_NORM`）。注意：scale/zp 来自**属性**或 host 计算值时（AscendQuant、属性驱动 fake-quant）相反——必须写入 TilingData，见 §三 约定 |
| 把 dtype 手工编成 TilingKey 的 UINT 位 | dtype 用 `ASCENDC_TPL_DATATYPE_DECL(..., ASCENDC_TPL_INPUT(i))`（cachemask `D_T_X / ZP_DT`）或 binary `DTYPE_X / DTYPE_Y` 宏（ascend_quant） |
| `blockTailFactor = 0`（最后一核刚好整除） | 兜底 `blockTail = (blockTail == 0) ? blockFactor : blockTail`，保证非 0 |
| `tileLength = 2048` 硬编码 | 按字节模型 + 平台 UB 动态求；小数据兜底 `numel ≤ 4096` 走 512 |
| UB tile `baseLen` 只按 cacheLine 对齐（fp32 为 32 元素） | `baseLen` 按 `max(cacheLineElems, VL=64)` 对齐（VF 整寄存器 256B 加载不越界）；每核 `blockFactor` 仍按 cacheLineElems 对齐 |
| 多头各放 `#ifndef FOO\nconstexpr ...` 防护 | constexpr 是变量不是宏，宏防护无效，改单点定义 |
| fake-quant 沿用 `headNum` 切核 → 小 headNum 欠并行 | 按拉平后 `numel` 切（per-tensor），充分利用核数 |
