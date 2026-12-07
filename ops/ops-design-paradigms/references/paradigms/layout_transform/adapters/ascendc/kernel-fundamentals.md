# Kernel 基础与骨架

> **层级**：AscendC 语言适配层（adapters/ascendc/），全场景共享的 kernel 侧知识：Layout 三区模型、坐标结构体、统一骨架与同步链。各场景的指令参数落地见 [templates/](templates/) 对应模板；接口约束见 [datacopy-pad.md](datacopy-pad.md) / [nddma.md](nddma.md)；硬约束见 [interface-conventions.md](interface-conventions.md)。
>
> 进入前自检：Tiling 给出的切分信息必须清晰——`ubAxis`、`ubFactor`（末块 `min(ubFactor, dimSize − start)`）、每 block 外层轴坐标来源（`blockIdx × perCoreCount` 反推 / 固定 0 / 读 TilingData）。不满足 → 回 [../../generic/tiling.md](../../generic/tiling.md) 确认。

## 1 CopyIn 接口与场景路由

CopyIn 接口按路径选择，CopyOut 统一走 DataCopyPad：

| 路径 | 接口 | 适用场景 | 文档 |
|------|------|---------|------|
| DMA | DataCopyPad + SetLoopModePara | 连续读取、stride 规整 | [datacopy-pad.md](datacopy-pad.md) |
| NDDMA | DataCopy\<T, dim\> | Broadcast / 尾轴跳读 / 尾轴转置 | [nddma.md](nddma.md) |

场景路由与路径闸门由通用层完成（[../../generic/scene.md](../../generic/scene.md) §2）：转置见 [templates/transpose/kernel.md](templates/transpose/kernel.md)、广播见 [templates/broadcast/kernel.md](templates/broadcast/kernel.md)、切片见 [templates/slice/kernel.md](templates/slice/kernel.md)、隐藏 reshape 见 [../../generic/logical-axis.md](../../generic/logical-axis.md)。同一算子可能命中多场景，按场景组合独立推导参数后合并。

## 2 Kernel 侧数据结构

以下结构是 kernel 类成员变量，辅助填写接口参数，避免 CopyIn/CopyOut 中现场重算。

### 2.1 Layout 三区模型（DMA / NDDMA 路径）

按 `ubAxis` 将输出轴分为三层，解决**每个 block 读哪些数据、GM 地址在哪**：

```
[0 .. ubAxis-1]    ubAxis    [ubAxis+1 .. AXIS_COUNT-1]
   外层轴 (定值)    切分轴 (动态)      内层轴 (full shape)
```

| 区域 | outStart | length | 用途 |
|------|----------|--------|------|
| 外层 | 由 `blockIdx × perCoreCount` 反推 | 1 | 仅参与 GM Offset，不进 DMA |
| 切分轴 | 由 `blockIdx × perCoreCount` 反推 | ubFactor（末块更小） | 提供 Offset **且** 参与 DMA |
| 内层 | 0 | outShape[axis] | 参与 DMA |

### 2.2 AxisLayout — 单轴描述

```cpp
struct AxisLayout {
    int64_t outStart;      // 本 block 输出起始坐标
    int64_t length;        // 搬运长度（本 block 沿该轴搬运多少元素）
    int64_t inStride;      // 输入 GM stride（Init 一次性计算，固定）
    int64_t outStride;     // 输出 GM stride（同上）
    int64_t ubDstStride;   // CopyIn UB dstStride（无逻辑轴变换时用）
    int64_t ubSrcStride;   // CopyOut UB srcStride（无逻辑轴变换时用）
};
```

- `inStride` / `outStride`：Init 中计算，`inStride[axis] = Π(inShape[i] for i > axis)`，用于填 CopyIn 的 srcStride 类参数
- `outStart` / `length`：每 block 覆写；外层与 ubAxis 从 `blockIdx × perCoreCount` 反推，内层始终 `outStart=0, length=outShape[axis]`
- `inOffset` / `outOffset`：每 block 由 `outStart` 经算子坐标映射公式**直接算出**，不设中间变量 `inStart`——transpose 场景下输入坐标不能按轴独立映射（`inStart[ax] = f(outStart[ax])` 不成立），强行定义会误导
- `ubDstStride` / `ubSrcStride`：UB 内排布 stride。无逻辑轴变换时由物理 stride 决定，Init 一次算完；有逻辑轴变换时留空 0，CopyIn/CopyOut 手动计算

### 2.3 Layout — 汇总

```cpp
struct Layout {
    AxisLayout axes[AXIS_COUNT];
    int64_t inOffset;     // 由 outStart 经算子坐标映射公式直接算出
    int64_t outOffset;    // = Σ(outStart[axis] × outStride[axis])
};
```

**每 block 流程**：`blockIdx` → 各轴 `outStart` → 坐标映射得 `inOffset` → 算 `outOffset` → CopyIn/CopyOut 直接读取 `layout_.axes[ax].*` 填参数。

### 2.4 使用约束

| # | 要求 |
|---|------|
| 1 | Layout 为**成员变量**，`inStride`/`outStride` 在 Init **一次性**算完，禁止 CopyIn/CopyOut 中重算 |
| 2 | TilingData 通过 `const TilingData*` 指针访问，禁止逐字段拷贝 |
| 3 | UB 地址用 buffer 内相对偏移，禁止全局坐标 |

## 3 Kernel 骨架

统一 **TBuf + Ping-Pong 双缓冲**：`InitBuffer(ubBuffer, bufferSize * 2)`，`bufOffset = (idx % 2) * (bufferSize / sizeof(T))`。

### 3.1 Init（通用）

```cpp
__aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingData* td, TPipe* pipe) {
    td_ = td;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe->InitBuffer(ubBuffer_, td_->bufferSize * 2);
    NdDmaDci();                         // NDDMA 必须
    InitLayout();
}
```

### 3.2 Process — DMA / NDDMA

```cpp
void Process() {
    for (uint64_t i = start; i < end; i++) {
        uint64_t off = (i % 2) * (td_->bufferSize / sizeof(T));
        CalcOffset(i);
        if constexpr (KEY == 1) {
            DoCopyIn1(off);
        } else if constexpr (KEY == 2) {
            DoCopyIn2(off);
        } else if constexpr (KEY == 3) {
            DoCopyIn3(off);
        } else if constexpr (KEY == 4) {
            DoCopyIn4(off);
        }
        InsertSync(HardEvent::MTE2_MTE3);
        DoCopyOut(off);
        InsertSync(HardEvent::MTE3_MTE2);
    }
}
```

> CopyIn 走 MTE2，CopyOut 走 MTE3，两个引擎操作同一块 UB → 必须互相同步，成对使用。

> **自包含约束**：每个 `DoCopyIn{K}` 是独立函数，必须包含该 TilingKey 下的完整逻辑（padding 有效区间计算 + 零填充 + DMA 调用），禁止抽取公共节让多个 DoCopyIn 引用；设计文档中每个 ubAxis 的伪码也必须端到端自包含（[design-spec.md](design-spec.md)）。

**带越界填充**（Pad 等）：CopyIn 前按需清零，当前块覆盖 padding 区域时才 Duplicate：

```cpp
if (hasPadding) {
    Duplicate(ubLocal[off], (T)0, td_->bufferSize / sizeof(T));
    SetEvent<HardEvent::V_MTE2>(HardEvent::V_MTE2);
}
```

### 3.3 入口函数（`*_apt.cpp`）

```cpp
template <int KEY>
__global__ __aicore__ void op_snake(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    SetSysWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA_WITH_STRUCT(TilingData, td, tiling);
    KernelXxx<DTYPE_X, KEY> op; op.Init(x, y, &td); op.Process();
}
```

## 4 自查清单

- [ ] 场景路由已完成：按 [../../generic/scene.md](../../generic/scene.md) §2 确定命中场景与路径
- [ ] 每个 ubAxis 场景都做了伪码分析并通过 Python 验证（≥5 组参数），禁止跳过直接填参数
- [ ] 每个 DoCopyIn{K} 函数自包含：padding 计算 + DMA 调用完整内联
- [ ] srcStride 从输入视角推导（逻辑轴 +1 → 输入 GM 地址变化）；dstStride 从输出视角推导（逻辑轴 +1 → outBlocks → UB 排列）
- [ ] CopyOut 分析已完成：UB 排列 vs 输出顺序，一致→单次写出，不一致→多次 CopyOut
- [ ] 隐藏 reshape 算子已按 [../../generic/logical-axis.md](../../generic/logical-axis.md) 推导栈参数
- [ ] Layout 成员变量，stride Init 一次性算完；UB 地址用 buffer 内相对偏移
- [ ] 同步链完整（MTE2/MTE3 成对 InsertSync）；接口约束已按 [datacopy-pad.md](datacopy-pad.md) §2 / [nddma.md](nddma.md) §4 核对
