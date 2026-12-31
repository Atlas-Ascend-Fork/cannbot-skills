<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 Ascend C kernel 骨架（混合 SIMT VF + SIMD regbase）

> 给出可编译骨架，以及五种 mode 分支、SIMT 逐元素与 SIMD 分 tile 两形态的 Ascend C 落地。
> 两形态由 host tiling 按 [../../generic/template-selection.md](../../generic/template-selection.md) 边界条件分派：SIMT 逐元素（小 shape/高维/负 padding）与 SIMD 分 tile（大 shape）。
> API 真值见 [capability-mapping.md](capability-mapping.md)。

## 1 头文件与常量

```cpp
#include "kernel_operator.h"                     // DataCopyPad / Duplicate / Reg / SetFlag / WaitFlag
#include "simt_api/asc_simt.h"                   // Simt::UintDiv
#include "simt_api/common_functions.h"           // asc_vf_call / dim3

#ifndef __DAV_FPGA__
constexpr int32_t THREAD_DIM = 2048;             // SIMT 每 block 线程数（非 FPGA）
#else
constexpr int32_t THREAD_DIM = 512;
#endif
```

SIMT 逐元素内核只含 `simt_api/` 头文件；SIMD 分 tile 归并段用 `kernel_operator.h` 的 `DataCopyPad`/`Duplicate`/`Reg`。

## 2 五种 mode 的源索引映射（SIMT 内，`__simt_vf__`）

> 对应 [../../generic/index-mapping.md](../../generic/index-mapping.md)。输出坐标 `o_d` 平移 `t = o_d - leftPad[d]` 后按 mode 映射源坐标 `i_d`。

```cpp
// constant：越界填常量，界内拷贝（逐维判界）
int32_t t = o - leftPad;                         // 单维示例
if (t >= 0 && t < inShape) { outputGM[idx] = inputGM[t]; }
else                        { outputGM[idx] = fillValue; }

// edge：钳制
i = min(max(t, 0), int32_t(inShape - 1));

// reflect（镜像不含边界）
i = abs(t) - abs(t - (int32_t(inShape) - 1)) - t + int32_t(inShape) - 1;

// symmetric（镜像含边界）
i = (abs(t * 2 + 1) - abs((t - (int32_t(inShape) - 1)) * 2 - 1)) / 2 - t + int32_t(inShape) - 1;

// circular（循环绕回，负 pad 裁剪需按有效尺寸 + 偏移表达）
if (t < 0) { t += inShape; } else if (t >= inShape) { t -= inShape; }
i = t;
```

与 [../../generic/index-mapping.md](../../generic/index-mapping.md) §2~§5 一一对应：constant 越界填常量、edge 钳制、reflect/symmetric abs 无分支镜像、circular 单圈取模。

## 3 SIMT 逐元素模板（`__simt_vf__`）

> 输出驱动 grid-stride 遍历输出元素，逐维快除解码 + mode 映射 + GM 直拷。每维有特化（DimOne~DimEight），`Process` 按 `dimNum` 分派 `asc_vf_call`。

```cpp
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM)
void SimtComputeDimOne(__gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue,
                       uint32_t outputSize, uint32_t blockIdxArg, uint32_t blockNum,
                       uint32_t inShape0, int32_t left0)
{
    for (uint32_t idx = blockIdxArg * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        int32_t inIndex = idx - left0;
        if (inIndex >= 0 && inIndex < inShape0) {
            outputGM[idx] = inputGM[inIndex];          // GM 直拷（constant 判界 + 拷贝）
        } else {
            outputGM[idx] = fillValue;                 // constant：填常量
        }
    }
}
```

- **SIMT 形参命名约束**：`__simt_vf__` 函数形参不得与 SIMT 内置变量同名（`blockIdx`/`threadIdx`/`blockDim`/`gridDim`）——同名形参在函数体内遮蔽内置变量语义。本骨架形参用 `blockIdxArg`，函数体内内置变量（`blockDim.x` 等）照常使用。
- **SIMT 形参预算**：`__simt_vf__` 入口函数参数总 size ≤ 28×32bit（112B）——`__gm__` 指针 8B、`uint64_t`/`int64_t` 8B、`uint32_t`/`int32_t` 4B、标量 `T` 1~4B 逐参数累加。逐维特化（DimSix~DimEight）按维传 `inShape`/`leftPad`/`m`/`s` 极易超限。管理手段：① 能用模板参数传递的（`DIM`/`IS_REFLECT` 等）改模板参数；② shape/stride 等从 tiling GM 指针读取而非入参；③ 剩余参数存 UB buffer，以 `__ubuf__` 指针作入参。
- **形参预算修正须保持 GM 写回完整**：按手段②③重构 SIMT 函数（GM 读取 / UB buffer）时，不得丢失输出写回语句（`outputGM[idx] = ...`）。

多维写法：flat index 用 `` `Simt::UintDiv` `` 逐维解码为输出坐标，再逐维套用 §2 的 mode 公式，最后线性组合源偏移：

```cpp
// DimThree 示例（edge）
uint32_t idx2 = yIdx - Simt::UintDiv(yIdx, m2, s2) * outShape2;
yIdx = Simt::UintDiv(yIdx, m2, s2);
uint32_t idx1 = yIdx - Simt::UintDiv(yIdx, m1, s1) * outShape1;
uint32_t idx0 = Simt::UintDiv(yIdx, m1, s1);
// 逐维减 leftPad → 套 mode 公式（edge: clamp）→ 线性组合 inputOffset
```

- **输出 GM 必须 `volatile`**（`__gm__ volatile T* outputGM`）——`` `GM_DIRECT_COPY` `` 的 DCache 写一致性（见 [capability-mapping.md](capability-mapping.md) §2 与 [../../../common/simt-hardware-model.md](../../../common/simt-hardware-model.md) §3）。
- **dtype improve**：尾维无 pad 时按 `improveDtypeSize` 重解释位宽，常量字节按 `originDtypeSize` 循环复制（见 [../../generic/pad-model.md](../../generic/pad-model.md) §4）。

## 4 SIMD 分 tile 模板（`__aicore__`）

> 输出沿切分轴 `ubAxis` 切 tile，每 tile `Duplicate` 填常量 → `DataCopyPad` 搬界内输入 → 边界列 Reg mask 补齐 → `DataCopyPad` 写回。四子模板由 [../../generic/template-selection.md](../../generic/template-selection.md) §3 分派。

### 4.1 huge-width（切尾轴）

> 切分轴 = 尾维，每 tile 一行。首/尾 pad 列非 32B 对齐时用 `PadBothSide`（Reg mask 双边补齐）。

```cpp
// Process 逐 tile：解码 outIndex/inIndex → 算 inCopyLen[ubAxis] → 三阶段
for (uint32_t idx = startIdx; idx < endIdx; idx++) {
    DecodeTile(idx, ...);                        // outIndex/inIndex 逐维解码 + isAllPadding 判定
    inCopyLen[ubAxis] = CalcInCopyLen(...);      // 左 pad 点/跨右 pad/右 pad 三分类
    CopyIn(srcLocal, padParam, hasMTE2, idx);    // DataCopyPad + 边界列移位
    PadOneLine(srcLocal, padParam, ...);         // PadBothSide（Reg mask 双边补齐）
    CopyOut(srcLocal, padParam, ...);            // DataCopyPad 写回
}
```

### 4.2 normal-width（big-last-dim）

> 切分轴在尾维之上（`ubAxis` 非尾维），每 tile 多行；尾维非 32B 对齐时 `PadRightSide`（Reg mask 右边界补齐，Loop 模式搬运多行）。

```cpp
// DataCopyPad 多轴搬运用 Loop 模式（Ascend 950 及以上）
SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
DataCopyPad(src[additionOffset + ubInOffset], input_[inAddr], copyInParams, padParams);
ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
```

### 4.3 gather / scatter（small-last-dim）

> 尾维 ≤ VL/2，用预生成 index tensor + `Reg::Gather`（收集）或 `Reg::Scatter`（展开）。

```cpp
// gather：先 Arange 生成 index tensor，再按 stride 收集到 outLocal
Reg::Arange(regIdx, 0);
Reg::Gather((Reg::RegTensor<CastType>&)regData, inAddr, (Reg::RegTensor<IdxType>&)regNewIdx, maskIdx);
Reg::StoreUnAlign(outAddrTmp, regData, uReg, maskValue);

// scatter：先 Duplicate 填常量，再按 index tensor 展开
Duplicate(outLocal, constValue_, dupLen);
Reg::Scatter(outAddr, regData, (Reg::RegTensor<IdxType>&)regIdxBK, maskMain);
```

## 5 镜像 / 循环 / 裁剪落地

- **镜像（reflect/symmetric）SIMD**：与 constant 对应结构，差异只在「正向/反向 DataCopyPad 分段搬入 + 反向段镜像 index」（`outIdxCnt[]` 静态展开最多 5 维）。
- **循环（circular）SIMD**：W/H/D 维绕回偏移（绕回即 `` `UintDiv` `` 取模）。
- **负 padding（裁剪，circular 子键 `10400`）SIMT**：行×列块 2D 任务过采样 + W 维三区交集拷贝（中心区直拷 + 两侧绕回），支持多圈绕回。

## 6 工程框架（optiling + tilingKey 模板分派）

> 采用 AscendC optiling 工程框架：tiling 数据定义在 `*_tiling_data.h`，tiling key 用 `*_tiling_key.h` 的 `` `ASCENDC_TPL_*` `` 模板参数声明，kernel 入口用 `template <uint32_t tilingKey>` + `if constexpr` 分派（**不用 `TILING_KEY_IS` 宏**）。框架参考 [capability-mapping.md](capability-mapping.md) §1/§2；完整 tilingKey 编码（mode 基号 + 子模板 + 维度偏移）见 [../../generic/template-selection.md](../../generic/template-selection.md) §4。

### 6.1 tiling 数据（`*_tiling_data.h`）

```cpp
struct PadTilingData {
    uint8_t dimNum;
    uint8_t ubAxis;
    uint8_t improveDtypeSize;
    uint8_t originDtypeSize;
    uint32_t needCoreNum;
    uint32_t ubFactor;
    uint32_t ubPerCount;
    uint32_t ubTotalCount;
    uint32_t outTileSize;
    uint32_t additionTileSize;
    uint64_t inShape[8];
    uint64_t outShape[8];
    uint64_t inStride[8];
    uint64_t outStride[8];
    int64_t leftPad[8];
};
```

### 6.2 tiling key（`*_tiling_key.h`）

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

// 模板分派 key（简化示例：padMode 仅示意 mode 维度，非完整值域）
#define PAD_KEY_CONSTANT_SIMT 0
#define PAD_KEY_EDGE_SIMT 1
#define PAD_KEY_REFLECT_SIMT 2
#define PAD_KEY_SYMMETRIC_SIMT 3
#define PAD_KEY_CIRCULAR_SIMT 4
#define PAD_KEY_SIMD_TILE 5    // huge-width / normal-width / gather / scatter 由 tiling 字段内部区分

ASCENDC_TPL_ARGS_DECL(Pad,
                      ASCENDC_TPL_UINT_DECL(padMode, 3, ASCENDC_TPL_UI_LIST, PAD_KEY_CONSTANT_SIMT, PAD_KEY_EDGE_SIMT,
                                            PAD_KEY_REFLECT_SIMT, PAD_KEY_SYMMETRIC_SIMT, PAD_KEY_CIRCULAR_SIMT,
                                            PAD_KEY_SIMD_TILE));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(padMode, ASCENDC_TPL_UI_LIST, PAD_KEY_CONSTANT_SIMT,
                                                          PAD_KEY_EDGE_SIMT, PAD_KEY_REFLECT_SIMT, PAD_KEY_SYMMETRIC_SIMT,
                                                          PAD_KEY_CIRCULAR_SIMT, PAD_KEY_SIMD_TILE)));
```

> **简化说明**：上例 `padMode`（0-5）仅示意 mode 维度、便于说明 ASCENDC_TPL 写法，**不是完整值域**。完整 `ASCENDC_TPL` DECL/SEL 须按 [../../generic/template-selection.md](../../generic/template-selection.md) §4 的三段式编码（mode 基号 + 家族数字 + 维度偏移）覆盖 **57 个合法 tilingKey**，程序化核对 57/57、遗漏值 = bug，不得只声明 6 个 padMode。

### 6.3 kernel 入口（`*_apt.cpp`，template 分派）

```cpp
#include "arch35/pad.h"
#include "arch35/pad_tiling_key.h"

template <uint32_t padMode>
__global__ __aicore__ void pad(GM_ADDR x, GM_ADDR paddings, GM_ADDR constValues, GM_ADDR y,
                               GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PadTilingData);
    GET_TILING_DATA_WITH_STRUCT(PadTilingData, tilingData, tiling);
    if constexpr (padMode == PAD_KEY_CONSTANT_SIMT) {
        NsPad::LaunchPadSimt<DTYPE_X>(x, paddings, y, tiling, constValues);
    } else if constexpr (padMode == PAD_KEY_EDGE_SIMT) {
        NsPad::LaunchPadEdgeSimt<DTYPE_X>(x, paddings, y, tiling);
    } else if constexpr (padMode == PAD_KEY_SIMD_TILE) {
        NsPad::LaunchPadSimd<DTYPE_X>(x, paddings, y, tiling, constValues);   // 按 tiling 字段内部分派子模板
    }
    // ... 其余 padMode 分支
}
```

### 6.4 op_host TilingFunc（`*_tiling.cpp`）

```cpp
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/pad_tiling_data.h"
#include "../../op_kernel/arch35/pad_tiling_key.h"

static ge::graphStatus PadTilingFunc(gert::TilingContext* context) {
    // 1. 校验输入 + 取平台信息（coreNum/ubSize）→ 2. 计算 tiling（切分轴/因子/容量）→ 3. 定 padMode
    PadTilingData* tiling = context->GetTilingData<PadTilingData>();
    // ...
    context->SetBlockDim(tiling->needCoreNum);            // `` `GRID_DIM` ``
    context->SetLocalMemorySize(ubSize - DCACHE_SIZE);    // `` `UB_CAPACITY` ``（DCache 预留）
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(padMode)));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Pad).Tiling(PadTilingFunc).TilingParse<PadCompileInfo>(TilingParseForPad);
```

- **双缓冲硬事件**：`CopyIn`/`CopyOut` 用 `WaitFlag(V_MTE2)`/`SetFlag(V_MTE2)`/`SetEvent(MTE2_V)`/`SetEvent(V_MTE3)`/`SetFlag(MTE3_V)` + 两套 event id（`` `EVENT_ID0` ``/`` `EVENT_ID1` ``）实现 MTE2/V/MTE3 三级流水重叠，见 [../../generic/sync-model.md](../../generic/sync-model.md) §2。
- **核内同步原语选型（KERNEL-9/11）**：arch35（950PR/950DT）核内多流水同步优先 `AscendC::Mutex::Lock/Unlock`（TPipe-TQue 框架须经 `AllocMutexID`/`ReleaseMutexID` 申请释放；静态 Tensor 范式可自行管理 0-27；Lock/Unlock 严格成对、相同 id 不得嵌套），`SetFlag/WaitFlag` 为存量形态可保留；**禁止 `PipeBarrier<PIPE_ALL>`**（阻塞全部流水线，性能影响）——V→MTE3 跨流水依赖用 `SetFlag/WaitFlag<HardEvent::V_MTE3>` 或队列机制（EnQue/DeQue）表达。

### 6.5 ASCENDC_TPL 模板分派：gotchas

- **gotchas**：`ASCENDC_TPL_*` DECL 头不可入 `.asc`（会触发 printf error path；直调需 `-DASCENDC_TPL_KERNEL`，仓构建链路无此问题）；57 值编码须程序化核对（遗漏值 = bug，见 [../../generic/template-selection.md](../../generic/template-selection.md) §4）；**SEL 实例化列表必须覆盖 def.cpp dtype 矩阵的全部 value dtype**——否则 `tpl_tilingkey_native_extract` 按 op_info input dtype 过滤后该二进制退回 `TILING_KEY=0` → wrapper 模板实参推空 → 编译报 `no matching function for call to '<op>_<n>_tilingkey'`。

## 7 关键落地约束

- **界内 tile 直拷快速路径（首要优化）**：仅**边界 tile**（含首/尾 pad 列或跨越 pad 点）需 `Duplicate` 填常量 + `DataCopyPad` 搬入 + 边界列 Reg mask 补齐；**interior tile**（整 tile 落在输入界内、尾维/行宽 32B 对齐）应走 `CopyIn`→`CopyOut` 纯搬运旁路（`MTE2→MTE3`），跳过向量补齐阶段，避免把补齐指令施加到全部 tile（见 [../../generic/optimization.md](../../generic/optimization.md) §1）。
- **输出无需 host 预清零**：Padding 输出由模板自身填满（constant 用 `Duplicate` 填常量、其余 mode 用 `DataCopyPad` 搬入 + 边界列 Reg mask 补齐），不存在需要预清零的输出。
- **`volatile` 仅用于 SIMT 输出 GM**：跨核无收敛需求，SIMT 逐元素输出为单线程写单元素，`volatile` 只为 DCache 写一致性；SIMD 分 tile 走 MTE 引擎不经 DCache，无需 volatile。
- **DataCopyPad 的 padding 陷阱**：`isPad=true` 且 `rightPadding==0` 时 dummy 填首元素值，边界列补齐要填 `paddingValue` 须 `rightPadding` 非 0（见 [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) §3）。
- **切分轴超 4 维**：`dimNum - ubAxis > 4` 时 clamp 到末 4 维内，mirror/circular 切尾轴 index 数组最多 5 维静态展开（超 5 维走 SIMT，Ascend 950 及以上）。
- **dtype improve 常量反解**：SIMT 从 GM 读常量字节按 `originDtypeSize` 循环复制；fp8/fp4 跳过 improve、fp4 常量低位复制。
