# conv2d — Conv2D 推理算子 AscendC 性能实现（tiling + kernel）

> 定位：Convolution 范式的 2D 前向性能落地。数据流与 `../../conv2d/` 相同，差异全部在
> **tiling 决策方式**与**核内流水深度**；后者是教学实现里刻意简化的部分。
> 排序/选优依据见 `../../../generic/tiling.md` §1.4/§2.3/§3.1–§3.7，
> 驻留与迭代序见 `../../../generic/compute-flow.md` §6.7/§6.8。

## 支持的规格范围

| 维度 | 范围 | 实现位置 |
|------|------|---------|
| 空间维 | **2D**（1D 由调用方升维 H=1 处理；3D 见 `../conv3d/`） | tiling 入参无 D 轴 |
| dtype | fp16 / fp32 / bf16（原生 Cube 计算，fp32 累加） | `conv2d_kernel.cpp` 模板 `<Tin>` |
| stride | 1~63（Load3D 6bit 上限），0 判非法 | `ShapeFieldLimit` |
| dilation | 1~255 | 同上 |
| pad | 非对称，每向 ≤255 | 同上 |
| 卷积核 | `Kh·Kw ≤ 65535` | 同上 |
| groups | =1（不含分组逻辑） | — |
| 多核 | `batch × mDim × nDim`（M 模式）/ `batch × nDim × hoDim × woDim`（HW 模式） | `calc_conv2d_tiling` |
| 能力拒绝 | `unsupported / unsupportedReason`：1=L1 装不下、2=L0 装不下、3=指令字段超位宽、4=输出几何非法 | 调用方据此拒绝拉起 |

## 文件结构

```
perf/conv2d/
└── op_kernel/
    ├── conv2d_tiling_data.h   TilingData POD + 共享常量（分形尺寸、L0C 半槽/全槽容量）
    ├── conv2d_tiling.h        Host tiling：预检 → 候选枚举（M / HW）→ footprint 校验 → 选优
    └── conv2d_kernel.cpp      Cube kernel：ProcessM / ProcessHW / ProcessHWGrouped
```

三个文件与 `../../conv2d/op_kernel/` 一一对应，便于逐文件对照。

## Tiling 决策流程（`calc_conv2d_tiling`）

```
输入规格
   │
   ▼
⓪ 指令域预检 ── stride>63 / filter·dilation·pad>255 / Kh·Kw>65535 ──► unsupported=3
   │             stride==0 或输出几何非正 ──────────────────────────► unsupported=4
   ▼
① 输出与 MNK ── M = Ho·Wo、N = Co^align、K = Ci^align·Kh·Kw
   │
   ▼
② 候选枚举
   │   M 模式：mDim ∈ [1, min(核数, mTiles)]，nDim | n1Total，batch·mDim·nDim ≤ 核数
   │            cb ∈ {c0..Ci^align}，kL0 | (Kh·Kw·cb)，hoL0 由 L0A/L0C 反推
   │   HW 模式：woDim ∈ {1,2,3,4,6,8,12,16}，hoDim 使 blocks ≥ 3/4 核，
   │            Kh·Kw>1 时 cb 固定为 c0（窗口小才放得下大 tile）
   ▼
③ 真实 footprint 校验（FootprintCheck）
   │   L1 = fmap 窗 × l1Depth + weight 板 × (1 或 l1Depth) + bias 暂存 + BT
   │   L0A = l0aDepth × posAlign × kL0；L0B = l0bDepth × kL0 × sCo
   │   L0C = posAlign × sCo ≤ 32768（两半槽）或 ≤ 65536（单全槽）
   │   指令位宽：Load2D mStep/kStep 8bit、Load3D mExtension/kExtension 16bit 等
   ▼
④ 选优
   │   M 模式：流量优先 → 迭代数×缓冲权重 → 核利用率 → 缓冲深度 → cb/hoL0/kL0
   │   HW 模式：时间模型优先；与流量最优解差距 <10% 时回落到流量最优
   ▼
⑤ 模式裁决
   │   HW 需 ≥3/4 核且流量/时间优势达标；1×1 核要求 ≥25% 时间优势
   ▼
TilingData（blockDim 由 batch·nDim·hoDim(·woDim) 推出）
```

与教学实现的差别：教学版是「贪心绑核 → 单路径收缩」，本实现是「枚举 → 校验 → 选优」，
因此同一条 shape 会落到不同（通常更省搬运）的 (mDim, nDim, cb, hoL0, kL0, 缓冲深度) 组合。

## Kernel 迭代骨架

```
ProcessM（M 模式）                          ProcessHW（HW 模式）
for mBlk in 本核 M                          for hoOff → for woOff（2D chunk）
  for ccb in K 通道块                          for ccb
    for ki in kL0 步                            for ki
      LOAD3D(al1 → al0)                          LOAD3D(al1 → al0)
      LOAD2D(bl1/wFull → bl0)                    LOAD2D(bl1/wFull → bl0)
      MMAD(al0 × bl0 → cL0)                      MMAD → cL0
  Fixpipe(cL0 → GM)                          Fixpipe(cL0 → GM)
```

三条流水路径（由 tiling 的 fullW / groupG 选定）：

| 路径 | 触发条件 | 关键差异 |
|------|---------|---------|
| `ProcessM` | M 模式 | 展平 M 顺序切块；`rowSafeM` 时按行对齐修正块起点 |
| `ProcessHW` | HW 模式、非分组 | 2D chunk；列尾块回退重叠以保持 16 对齐（幂等重算） |
| `ProcessHWGrouped` | HW 模式且 `groupG=2` | 循环序改为「组 → ccb → 块 → kL0」，权重 MTE2 每 ccb 只付一次 |

## 优化点清单（与 `../README.md` §2 对应）

| 编号 | 本文件落点 |
|------|-----------|
| T1/T2 因子绑核与 N 轴切分 | `conv2d_tiling.h` `enumerateM` / `tryHw` 的 mDim/nDim 枚举与因子过滤 |
| T3/T4 双模式与门限 | `calc_conv2d_tiling` 末段 `hwWin` 判定 |
| T5/T7 代价模型 | `betterThan`（M 模式多级比较）、`estTimeNs`（HW 模式时间模型，速率取自 `ConvCostModel`） |
| T6 footprint 校验 | `FootprintCheck` + `ShapeFieldLimit` |
| T8 行安全 | `rowSafeM` 置位与 `ProcessM` 中的块起点修正 |
| K5 `fullW` | `Init()` 的 `bufWFull_` 分支 + `PrepareBiasAndWeight` 的一次性装载 |
| K6 `groupG` | `ProcessHWGrouped` |
| K7–K9/K11 缓冲与事件 | `Init()` 的 `l1Depth/l0aDepth/l0bDepth`、`AllocEvents`、`qCL0_` 两槽 |
| K10 全槽大 tile | `L0C_FULL_FLOATS` + `Init()` 的 `singleL0cSlot_` 分支 |

## 关键正确性约束（移植时勿回退）

| 约束 | 位置 | 说明 |
|------|------|------|
| 空尾核判界 | `Init()` M 模式 | `mIdxStart_ ≥ totalM_` 的空核必须先判界；无符号减法下溢会绕过判断导致越界 |
| 行推理下边界钳制 | `ProcessM` | `curHiLoad` 不得超过 `[hiIdx, Hi)`；越界行属底部 pad，由 FMatrix 填零 |
| 16bit 字段 | `FootprintCheck` | fmap 窗积、`khkw·sCo`、Load2D 的 mStep/kStep 等逐项校验，不可只按容量判断 |
| L0C 槽切换 | `Init()` | `posAlign × sCo > 32768` 时切单槽；此时 `groupG` 必须为 1（grouped 需要两个累加器） |
| HW 尾块对齐 | `ProcessHW` | 末列 chunk 回退到 `actualWo − woL0` 起步，保证非满宽 chunk 16 对齐 |
| Fixpipe 的 dn/strides | `CopyOut` / `CopyOutHW` | 满宽走单 Dn；分列走逐行多 Dn，`dstDnMatrixStride` 取全局 `Wout` |
| 末步 unitFlag | `Process*` | K 归约最后一步 `unitFlag=3`，判定须与三层循环界一致 |
