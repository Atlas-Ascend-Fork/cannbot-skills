# 静态量化切分算法模型（语言中立）

> **定位**：外部输入 `scale` / `zero_point` 的量化（real-quant + fake-quant）在 Host 侧的**语言中立切分算法模型**：切分总流程、粒度选择、合轴、UB 预算字节模型、四类粒度（PT / PC / PC_NDDMA / PH）的切核与 UB 切分公式。数学模型与粒度定义见 [quant-model.md](quant-model.md)；AscendC 落地（TilingKey/TilingData/函数拆分/实现反模式）见 [../adapters/ascendc/static-quant-tiling.md](../adapters/ascendc/static-quant-tiling.md)。
>
> 文中 `cacheLine` / `VL` / `ub-block` / `ubSize` / `coreNum` 均为平台能力量，谓词定义见 [capability-contract.md](capability-contract.md)，真值以命中语言适配层的 capability-mapping 为准。

---

## 一、切分总流程

任何粒度共用 7 步：

```
1. 获取平台信息            → coreNum / ubSize / cacheLine（能力谓词）
2. 获取算子参数            → x/scale/zp 的 shape + dtype + attr(dtype, axis)
3. 准入校验                → scale 在量化轴上 == x 或 1，其他轴必须 1；dtype/attr/shape 合法性
4. 粒度选择（SelectMode）  → 由 scale.numel + axis 决定 PT / PC / PH（见 quant-model.md §4）
5. 合轴                    → N 维输入合轴成 2D（PT/PC）或 3D（PH）
6. 切分计算                → 按粒度走"切核 + UB 切分"（见 §五）
7. 写盘                    → 路由 key / 切分结果字段写盘；分配 workspace（同步用）
```

**函数拆分模式**：切核计算与 UB 切分计算解耦——前者吃 shape + coreNum，输出（切核轴、实际核数、每核处理量、尾核处理量）；后者吃（每核处理量、ubSize、dtypeBytes），输出（UB 切分轴、tile 行数、tile 列数）。规模再大时建议引入切分结果中间结构体——具体语言的落地见适配层。

---

## 二、合轴规则（统一 2D / 3D 视图）

| Mode | 合轴后 shape | 含义 |
|------|-------------|------|
| **PT** | `(dim0=1, dim1=∏xShape)` | 全部元素拉平为一维；dim0 占位 |
| **PC** | `(dim0=∏前 n-1 轴, dim1=x[-1])` | 0 轴 = 合轴，1 轴 = 量化轴（尾轴） |
| **PH** | `(dim0=∏前 axis 轴, dim1=x[axis], dim2=∏后 axis 轴)` | 0 轴 = 前合轴，1 轴 = 量化轴，2 轴 = 后合轴 |

**目的**：把任意 rank 压成 2D / 3D，三类切核函数只需面向定长维度编写，不写循环展开。

---

## 三、UB 预算字节模型（共用）

### 3.1 单行最长元素数 `maxBase`

```
bytesPerElem = 行相关 + 行无关 + 中间区
maxBase      = (ubSize - reservedUB) / bytesPerElem
```

| 段 | 字节 | 是否 ×BUFF_NUM(=2) | 说明 |
|------|-------------|:---:|------|
| 行相关 | `(sizeof(x) + sizeof(y) + sizeof(uint8 mask?)) × BUFF_NUM` | ✅ | x/y（fake-quant 另加 mask）三类 Queue 都双缓冲 |
| 行无关（仅 PC / PH） | `sizeof(scale) + sizeof(zp)` | ❌ | scale/zp 是行无关常驻段（按 tile 列宽加载、跨行复用） |
| PT 的 scale/zp | 0（另分配固定 32B×N 的小 buf） | — | scale/zp 是标量，不计入单行 |
| 中间区（仅 fake-quant scale/zp+mask 变体） | `4 × 6 + 2 = 26` | ❌ | 6 个 fp32 TBuf（fp32_tmp / qFp32 / maskFp32×2 / scaleFp32 / zpFp32）+ halfMask(2B)，单缓冲 |
| 固定开销 | `reservedUB` | — | scale/zp+mask fake-quant 源实现取 4KB；real-quant / MX 经验值 2KB |

> **fake-quant 字节预算典型值**（ops-nn `fake_quant_affine_cachemask_tiling_arch35.cpp`，`BYTES_X / BYTES_INTERMEDIATE / BYTES_SCALE_ZP_FP32`）：fp32 x ≈ 44 B（PT）~ 52 B（PC/PH）；fp16/bf16 x ≈ 36 B ~ 44 B。以 real-quant 仅 x+y 双缓冲（fp32 16 B、fp16 8 B）计，fake-quant 约为其 **3~5 倍**。旧版字节经验值（大于上述数值）无法由本模型推出，不再使用。**所有 buffer 字节都要算进 `bytesPerElem`**（中间区 ×1、行相关 ×2、行无关 ×1），否则 UB 越界。

### 3.2 给定一行宽度 base，最多放几行 `maxN`（仅 PC/PH 需要）

```
bytesPerNRow = base × (sizeof(x) + sizeof(y) + sizeof(uint8 mask?)) × BUFF_NUM   # 行相关
bytesScaleSeg = base × (sizeof(scale) + sizeof(zp))                               # 行无关，×1
bytesIntermed = base × 中间区字节                                                   # 中间区，×1（fake-quant）
maxN         = (ubSize - reservedUB - bytesScaleSeg - bytesIntermed) / bytesPerNRow   # 最小取 1
```

### 3.3 字节模型必须分"行相关 / 行无关"两段（PC/PH）

| 段 | 字节 | 备注 |
|----|------|------|
| 行相关 (per 行数 × 列宽) | `(sizeof(x) + sizeof(y) + sizeof(uint8 mask?)) × DB` | 与行数成正比 |
| 行无关 (per 列宽) | `(sizeof(scale) + sizeof(zp)) × DB` + 中间区（fake-quant，×1） | 与行数**无关** |
| 固定开销 | `reservedUB`（stack/event/SPR） | 2~4 KB |

---

## 四、四类粒度切分模板

### 4.1 PT 模板：一维拉平 + cacheLine 块切核

| 阶段 | 公式 |
|------|------|
| 切核 | `cacheLineNum = ceilDiv(N, cacheLine / sizeof(x))`<br>`actCore = ceilDiv(cacheLineNum, ceilDiv(cacheLineNum, coreNum))`<br>`blockAxis = 1`（永远切拉平后的 N 轴）<br>`blockFactor = ceilDiv(cacheLineNum, actCore) × cacheLine / sizeof(x)`<br>`blockTailFactor = N - blockFactor × (actCore - 1)` |
| UB 切分 | `tileAlign   = max(cachelineElems, vl-fp32)`<br>`maxBase     = floorAlign(CalcMaxBaseLen, tileAlign)`（`tileAlign` 保证 VF 整寄存器按 256B 加载不越出 tile）<br>`blockBase   = ceilAlign(blockFactor, cachelineElems)`<br>`ubAxis = 1`（永远切拉平后的 N 轴）<br>`baseN  = 1`（永远 1 行）<br>`baseLen = min(blockBase, maxBase)` |

**UB 形态**：`1 × baseLen`（一维退化）。

### 4.2 PC 模板：二路竞争 + 二选一 UB

#### 切核

```
cacheLineNum = ceilDiv(dim1, cacheLine / sizeof(x))
actCore0     = ceilDiv(dim0,         ceilDiv(dim0,         coreNum))   // 切 dim0 (合轴/行)
actCore1     = ceilDiv(cacheLineNum, ceilDiv(cacheLineNum, coreNum))   // 切 dim1 (尾轴/量化轴/列)

blockAxis    = (actCore0 >= actCore1) ? 0 : 1                         // 取胜者
actCore      = max(actCore0, actCore1)
blockFactor  = (blockAxis == 0) ? ceilDiv(dim0, actCore)              // 切行
                                : ceilDiv(cacheLineNum, actCore)
                                  × cacheLine / sizeof(x)              // 切列（cacheLine 块）
blockTail    = totalSize - blockFactor × (actCore - 1)                // 尾核兜底
```

#### UB 切分（二选一）

```
tileAlign = max(cachelineElems, vl-fp32)
maxBase   = floorAlign(CalcMaxBaseLen, tileAlign)
blockBase = (blockAxis == 0) ? dim1 : blockFactor
blockBase = ceilAlign(blockBase, cachelineElems)

if (blockBase <= maxBase / 2 && blockBase > 0):                # 多行模式
    maxN          = CalcMaxN(availableUb, blockBase)
    blockInner    = (blockAxis == 0) ? blockFactor : dim0
    ubAxis = 0;  baseN = min(maxN, blockInner);  baseLen = blockBase
else:                                                       # 单行退化
    ubAxis = 1;  baseN = 1;  baseLen = min(blockBase, maxBase)
```

| UB 形态 | 触发 | 含义 |
|---------|------|------|
| `baseN × baseLen`（二维多行） | `blockBase ≤ maxBase / 2` | 整行驻留 UB，跨行复用 scale/zp（每列段加载一次 scale） |
| `1 × baseLen`（一维退化） | `blockBase > maxBase / 2` | 尾轴太宽，按列段扫，每列段重新加载 scale 段 |

#### PC → PC_NDDMA 降级

```
if (dim1 * sizeof(x) < ub-block /* 字节：fp32 即 dim1 < 8，fp16 dim1 < 16，int8 dim1 < 32 */ && blockAxis == 0):
    mode = PER_CHANNEL_NDDMA
    走 NDDMA UB 切分（与 PC 同决策树，但 maxBase / baseLen 不做 cacheline 对齐，仍对齐 vl-fp32）
```

**触发原因**：量化轴 < 1 个 ub-block（按**字节**计，源实现 `DemoteToPCNddma`：`dim1 * xBytes < 32`）时普通跨距搬运效率差（每次只搬几个字节但要对齐到 ub-block），改 NDDMA 多 loop 一次性整块搬运。

### 4.3 PH 模板：三路竞争 + 三级退化 UB

#### 切核（三路竞争）

```
cacheLineNum = ceilDiv(dim2, cacheLine / sizeof(x))
core0 = GetCoreNum(dim0,                          coreNum)   // 仅切 dim0
core1 = GetCoreNumDoubleCut(dim0, dim1,           coreNum)   // 切 dim0 + dim1
core2 = GetCoreNumDoubleCut(dim0 × dim1, cacheLineNum, coreNum)  // 切 dim0+dim1+dim2

blockAxis = 0; actCore = core0
if core1 > actCore:                              blockAxis = 1; actCore = core1
if core2 > actCore && dim2 * sizeof(x) > ub-block /*字节*/:   blockAxis = 2; actCore = core2
```

**`GetCoreNumDoubleCut(outerDim, innerDim, totalCore)` 双切公式**：

```
yCore = totalCore / outerDim
return (yCore == 0) ? 0 : outerDim × ceilDiv(innerDim, ceilDiv(innerDim, yCore))
```

外层 `outerDim` 已吃满核 → 内层无空间；否则内层用 `yCore` 切，最终 `outerDim × inner_actCore` 个核。

**`dim2 > ub-block` 限制**：dim2 ≤ 1 个 ub-block 强制不切 dim2，宁可欠并行也不引入跨距搬运。

#### `blockUnion`（PH 专用，线性核号多维拆分基数）

| 切核轴 | blockUnion 含义 | 核号拆分 |
|--------|----------------|----------|
| `blockAxis = 0` | `blockUnion = 1` | 单层：核号 → dim0 切片 |
| `blockAxis = 1` | `blockUnion = actCore / dim0` | 双层：外层 `核号 / blockUnion → dim0`；内层 `核号 % blockUnion → dim1` |
| `blockAxis = 2` | `blockUnion = actCore / (dim0 × dim1)` | 双层：外层 `核号 / blockUnion → (dim0×dim1) 拉平索引`；内层 `核号 % blockUnion → dim2` |

> PT / PC 中 `blockUnion = 1`，占位保留即可。

#### 切核 factor

```
if (blockAxis == 0):  blockFactor = ceilDiv(dim0, actCore);                       blockTail = dim0 - bf × (actCore - 1)
if (blockAxis == 1):  blockFactor = ceilDiv(dim1, blockUnion);                    blockTail = dim1 - bf × (blockUnion - 1)
if (blockAxis == 2):  blockFactor = ceilDiv(cacheLineNum, blockUnion)
                                   × cacheLine / sizeof(x);                       blockTail = dim2 - bf × (blockUnion - 1)
```

#### UB 切分（三级退化）

```
tileAlign  = max(cachelineElems, vl-fp32)
shape2     = ceilAlign(dim2, cachelineElems)
maxBase    = floorAlign(CalcMaxBaseLen, tileAlign)
blockSize  = ceilAlign(blockFactor, cachelineElems)

if (blockAxis == 0):                                             # 切 dim0
    if (dim1 × shape2 <= maxBase):     ubAxis=0; baseN=dim1;            baseLen=shape2    # 整 [dim1×dim2] 块
    elif (shape2 <= maxBase):          ubAxis=1; baseN=maxBase/shape2;  baseLen=shape2    # 整行批
    else:                              ubAxis=2; baseN=1;               baseLen=maxBase   # 部分列
elif (blockAxis == 1):                                           # 切 dim1
    if (shape2 <= maxBase):            ubAxis=1; baseN=min(blockFactor, maxBase/shape2); baseLen=shape2
    else:                              ubAxis=2; baseN=1;               baseLen=maxBase
else:                                                            # blockAxis == 2
                                       ubAxis=2; baseN=1;               baseLen=min(blockSize, maxBase)
```

| ubAxis | UB 形态 | 含义 |
|--------|---------|------|
| 0 | `dim1 × shape2`（整块） | 整个 [量化轴, 后合轴] 块驻留 UB |
| 1 | `baseN × shape2`（整行批） | 单次处理 baseN 行 × 整尾段 |
| 2 | `1 × baseLen`（部分列） | 单次只搬部分列 |

---

## 五、四类粒度本质差异速查

| 维度 | PT | PC | PC_NDDMA | PH |
|------|----|----|----------|----|
| **合轴后维数** | 2D `(1, N)` | 2D `(M, N)` | 2D `(M, N)`（同 PC） | 3D `(B, M, N)` |
| **scale 访问** | 标量 | 向量，按列宽段加载 | 同 PC | 向量，按行索引 `scale[m]` |
| **切核轴** | 固定拉平轴 | dim0 / dim1 二选一 | 同 PC | dim0 / dim1 / dim2 三路竞争 |
| **blockUnion** | 1 | 1 | 1 | ≥1，多核联合负责同一 dim0 / dim0×dim1 单元 |
| **UB tile 形状** | `1 × baseLen` 一维 | `baseN × baseLen` 二选一 | 同 PC（无 cacheline 对齐） | 三级退化（整块 / 整行 / 部分列） |
| **触发条件** | `scale.numel==1` | axis = 尾轴，`dim1 × sizeof(x) ≥ 32B` | axis = 尾轴，`dim1 × sizeof(x) < 32B` 且切 dim0 | axis ∈ 中间维 |
| **特殊限制** | 无 | 尾轴 cacheline 对齐 | 不要求 cacheline 对齐（NDDMA 自带跨距） | dim2 ≤ 1 个 ub-block 时不参与切核竞争 |

---

## 六、可复用切分模式总结（接入静态 quant 算子时直接套用）

1. **合轴**：N 维 → 2D（PT/PC）或 3D（PH），统一切核函数面向定长维度
2. **cacheLine 块切核**：切尾轴时每核处理量永远是 `cacheLine / sizeof(x)` 元素的整数倍（PT 与 PC 切尾轴时强制；PC 切合轴 / PH 切 dim0 dim1 不强制）
3. **UB 二选一（PC）**：`baseN × baseLen` vs `1 × baseLen`，阈值 `blockBase ≤ maxBase / 2`
4. **UB 三选一（PH）**：整块 / 整行 / 部分列，阈值 `dim1 × shape2 ≤ maxBase` → `shape2 ≤ maxBase` → 兜底
5. **PC → PC_NDDMA 降级**：量化轴按字节计 < 1 个 ub-block（`dim1 × sizeof(x) < 32B`）且切合轴时走 NDDMA 多 loop
6. **PH 三路竞争**：`core0` vs `core1` vs `core2` 取最大者，且 `dim2 × sizeof(x) ≤ 32B` 不允许切 dim2
7. **blockUnion 拆核号**：用线性核号编码多维位置，kernel 侧用 `核号 / blockUnion` + `核号 % blockUnion` 拆出多维（偏移公式见 [../adapters/ascendc/static-quant-kernel.md](../adapters/ascendc/static-quant-kernel.md)「各场景切分偏移参数」）
8. **scale/zp 行无关常驻**：UB 字节预算 = `行数 × (x+y) + 1 × (scale+zp)`，**scale/zp 不乘行数**
9. **dtype 不进运行时路由 key**：x/scale/y dtype 由具体语言的编译期机制区分；路由 key 只编码模板维度（粒度 / zp 类型 / 除法模式 / 舍入模式 / 开方模式）
10. **切分实现函数拆分**：单函数入口超过 ~150 行立即拆（粒度选择 / 各粒度切核 / 各粒度 UB 切分 / key 编码 / 结果写盘），便于单测各分支

---

## 七、切分原则与常见错误（语言中立子集）

| 常见错误 | 正确做法 |
|----------|---------|
| 切分入口单函数数百行 | 按 §六.10 拆分；规模更大引入中间结果结构体 |
| PT 切合轴而非拉平轴 | PT 必须切拉平后的 N 轴；即使当前实现不读该字段也须与模型一致，防后续演进误判 |
| scale 整段一次性装 UB + 硬限量化轴长度 | 用二维 tile，scale/zp 按列宽段加载，跨行复用 |
| 行无关字节（scale/zp）按 × 行数计入 UB 预算 → 行数高估 | scale/zp 单独计入"行无关常驻"段，不乘行数 |
| 跨行重复加载 scale/zp | scale/zp 在列段层加载一次，内层各行共用 |
| `baseLen` / `baseN` 写死 magic | 字节模型 + 二路决策（多行 / 单行）动态求 |
| 混合粒度走同一模板 if 分支 | 拆成独立模板 + 各自路由 key |
| dim2 ≤ 1 个 ub-block（按字节）也切 dim2 | `dim2 × sizeof(x) > ub-block` 才允许切 dim2 |
| 尾核处理量算成 0（刚好整除） | 兜底 `尾核处理量 = 0 时取每核处理量`，保证非 0 |
| tile 宽度硬编码 | 按字节模型 + 平台 UB 动态求；小数据兜底经验值 |
| UB tile `baseLen` 只按 cacheline 对齐（fp32 为 32 元素） | `baseLen` 按 `max(cachelineElems, vl-fp32)` 对齐（VF 整寄存器 256B 加载不越界）；每核 `blockFactor` 仍按 cachelineElems 对齐 |
| fake-quant 沿用按头数切核 → 小头数欠并行 | 按拉平后元素总数切（per-tensor），充分利用核数 |
| 实际开核数不写入切分结果 | kernel 必须能读到核数做越界核保护 |
| 把尾核约定换成"前若干核各多 1 个 tile"的均衡式 | 本目录统一尾核式：前 `numCore − 1` 核等量 `blockFactor`，尾核 `blockTailFactor`（> 0）；见适配层 CORE-05 |

> AscendC 特有表达（TilingData 字段名、TilingKey 编码、ASCENDC_TPL_SEL、编译宏等）的实现级反模式见 [../adapters/ascendc/static-quant-tiling.md](../adapters/ascendc/static-quant-tiling.md)「实现反模式速查」。
