# conv3d — Conv3D 推理算子 AscendC 性能实现（tiling + kernel）

> 定位：在 `../conv2d/` 的同一套数据流与流水结构上扩展 D 轴。3D 不是另一套算法，
> 只多了两处：**Do 是独立的绑核 / 外层迭代维（不并入 M）**，**Kd 是 K 的额外因子**
> （每个 D 切片按普通 2D H/W 窗口做 im2col，沿 K 堆叠）。
> 维度差异见 `../../../generic/tiling.md` §5；切片寻址见 `../../../generic/compute-flow.md` §2.2。

## 支持的规格范围

| 维度 | 范围 | 实现位置 |
|------|------|---------|
| 空间维 | **1D / 2D / 3D**：`kd==1 && din==1` 退化为 2D；1D 由调用方升维 H=1 | tiling 入参含 `din/kd/sd/dd/pdh/pdt` |
| dtype | fp16 / fp32 / bf16（原生 Cube 计算，fp32 累加） | `conv3d_kernel.cpp` 模板 `<Tin>` |
| stride | Sd/Sh/Sw 各 1~63 | `calc_conv3d_tiling` 预检 |
| dilation | Dd/Dh/Dw 各 1~255 | 同上 |
| pad | 非对称，六向（D 头尾 / H 上下 / W 左右）各 ≤255 | 同上 |
| groups | =1 | — |
| 多核 | `batch × doDim × nDim × hoDim(× woDim)` | `doDim` 为 3D 额外维 |
| K 轴 | `Ci^align × Kd × Kh × Kw`，按 (kd, kChunk, kL0) 三层归约 | `ProcessM` / `ProcessHW` 的 `kIt / ki` 双层 |
| 能力拒绝 | `unsupported / unsupportedReason`（同 2D 的 1~4 号原因） | 调用方据此拒绝拉起 |

## 文件结构

```
perf/conv3d/
└── op_kernel/
    ├── conv3d_tiling_data.h   TilingData POD + 共享常量
    ├── conv3d_tiling.h        Host tiling：预检 → 候选枚举（M / HW）→ 校验 → 选优
    └── conv3d_kernel.cpp      Cube kernel：ProcessM / ProcessHW（含 kd 切片与 earlyL1）
```

字段与 2D 的对应关系：`doDim / singleCoreDo`、`kd / kdKhKw / pdh / pdt / sd / dd` 为 3D 新增，
其余（`mBlk→hoL0`、`nBlk→cb`、`kL0`、`fullW`、`l0aDepth/l0bDepth/l1Depth`、`hwMode/woDim/woL0`）
语义与 2D 相同。

## Tiling 决策流程（`calc_conv3d_tiling`）

```
输入规格
   │
   ▼
⓪ 预检 ── stride/dilation/pad/kernel 超指令域 ─────────────────► unsupported=3
   │       用 int64 计算 Do/Ho/Wo（uint32 下 pad/dilation 大时会回绕）
   │       输出几何非正或超出字段宽度 ────────────────────────► unsupported=4
   ▼
① MNK ── M = Ho·Wo（Do 不并入）、N = Co^align、K = Ci^align·Kd·Kh·Kw
   ▼
② 候选枚举
   │   M 模式：doDim × hoDim（展平 M）× nDim 因子切分
   │   HW 模式：再加 woDim 切列；chunk 为 2D (hoL0 × woL0)
   │   cb ∈ {c0..Ci^align}，kL0 | (Kh·Kw·cb)，l0a/l0b/l1 深度取 1 或 2
   ▼
③ footprint 校验 ── L1 预算按 A 侧行带 + weight 板 + D 向填零开销计算
   ▼
④ 选优 ── 时间模型（MTE1 / GM→L1 / Cube / 每 MMAD 固定开销）与流量双向比较
   │       同时算出 earlyL1 建议值
   ▼
⑤ 模式裁决 ── HW 需 ≥3/4 核；1×1×1 要求 ≥25% 时间优势
   ▼
TilingData
```

## Kernel 迭代骨架

```
for doOut in 本核 Do 区间            ← 3D 独有：D 向外层
  for M 块（M 模式展平 M / HW 模式 ho×wo chunk）
    for kIt in (kd × c1)             ← Kd×Ci 组合成 K 外层
      [earlyL1: 若开启，此处发起下一 K 块的 GM→L1]
      for ki in kL0 步
        LOAD3D(al1 → al0)            ← 单个 D 切片的 H/W 窗口
        LOAD2D(bl1/wFull → bl0)      ← 单个 Kd 切片的权重
        MMAD → cL0
    Fixpipe(cL0 → GM)
```

**D 向 pad**：落在 `[0, Din)` 之外的切片在 L1 内由 `InitConstValue` 软件填零，
同时把 FMatrix 设为全 pad；H/W 方向 pad 仍由 Load3D 的 FMatrix 处理（与 2D 一致）。

## 优化点清单（与 `../README.md` §2 对应）

| 编号 | 本文件落点 |
|------|-----------|
| T1/T2 | `conv3d_tiling.h` 候选枚举中的 `doDim / hoDim / nDim` 因子过滤 |
| T3/T4 | 末段 `hwWin` 裁决（`kdKhKw<=1` 走 75% 门限，其余 95%） |
| T5/T7 | 时间模型函数（返回 `{时间, earlyL1}`，速率取自 `Conv3DCostModel`）与 `tryHw` 的比较逻辑 |
| T6 | 候选入队前的 footprint / 字段宽度校验 |
| D1 `doDim` 绑核 | `Init()` 的 `doIdx_ / doStart_ / doEnd_` 与 `ProcessM` 的 Do 外层 |
| D2 kd 切片归约 | `kIters_ = kd_ * c1_`；`kIt` 同时解码 (kd 切片, 通道块) |
| D3 `earlyL1` | `Process*` 中 `if (earlyL1_ && l1Depth_ > 1 && kIt + 1 < kIters_)` 的前置预取分支 |
| K5 `fullW` | `PrepareBiasAndWeight` 的整份权重装载（3D 下为 `[Kd][Kh][Kw]` 全量） |
| K7–K9/K11 | 与 2D 同构：`l1Depth_ / l0aDepth_ / l0bDepth_`、`AllocEvents`、`qCL0_` 两槽 |

## 关键正确性约束（移植时勿回退）

| 约束 | 位置 | 说明 |
|------|------|------|
| **kd 片跨通道步进 = Kd·Kh·Kw** | weight 的 Dn2Nz `srcDValue` 与切片基址 | 写成 `Kh·Kw` 时 2D 全对、3D 几乎全错（`verification.md` §7.2 高频根因） |
| D 切片越界填零 | `Process*` 的 `padD` 分支 | 越界切片不得从 GM 读入；须整片填零并置全 pad 的 FMatrix |
| 输出几何用 int64 | `calc_conv3d_tiling` | pad/dilation 较大时 uint32 表达式回绕，会得到错误维度 |
| 空尾核判界 | `Init()` | 同 2D：先判界再算余量 |
| L0C 槽与 groupG | `Init()` / tiling | 3D 当前 `groupG` 固定为 1；若后续启用分组共享，需先接入双累加器 |
| `earlyL1` 与 l1Depth 联动 | `Process*` | 仅在 `l1Depth_ > 1` 时预取；单槽下提前装载会覆盖正在使用的那一份 |
| 末步 unitFlag | `Process*` | 条件是 `(kIt 到末) && (ki 到末)`，Kd 切片展开后不可只看 ki |
