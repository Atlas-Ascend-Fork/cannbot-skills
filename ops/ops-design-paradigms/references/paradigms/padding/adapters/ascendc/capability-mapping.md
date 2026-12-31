<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 范式 Ascend C 能力映射（混合 SIMT VF + SIMD regbase）

> 本文件把 [../../generic/capability-contract.md](../../generic/capability-contract.md) 的能力谓词映射为 Ascend C 的真值与 API 实体。
> API 存在性以 CANN 头文件（`simt_api/`、`basic_api/kernel_operator_*.h`、`include/register/`）与 [../../../common](../../../common/) 公共规则为准；未能溯源者标「待验证」。

## 1 能力谓词真值

| 谓词 | 真值 | API 实体 | 依据 |
|------|------|----------|------|
| `SIMT_THREAD_COUNT` | ✔ 2048（非 FPGA）/ 512（FPGA） | `constexpr int32_t THREAD_DIM = 2048` + `LAUNCH_BOUND(THREAD_DIM)` + `asc_vf_call(dim3(THREAD_DIM))` | `simt_api/common_functions.h`；`LAUNCH_BOUND` 编译器关键字 |
| `GRID_DIM` | 运行时（= core 数） | `GetBlockNum()` + `SetBlockDim(needCoreNum)` | `include/exe_graph/runtime/tiling_context.h`；SIMT 内建 `gridDim.x` |
| `GRID_STRIDE_LOOP` | ✔ | `for (idx = blockIdx*blockDim + threadIdx; idx < outputSize; idx += blockNum*blockDim)` | SIMT 内建 `blockIdx/blockDim/threadIdx/gridDim` |
| `UINT_DIV_FAST` | ✔ | scalar `AscendC::GetUintDivMagicAndShift<T>(m, s, divisor)` + VF `AscendC::Simt::UintDiv<T>(n, m, s)` | [../../../common/uintdiv-rules.md](../../../common/uintdiv-rules.md) |
| `MODE_INDEX_MAP` | ✔（纯标量整数/取整，无专用 API） | abs/分支写法的 C++ 整数表达式，见 [kernel-skeleton.md](kernel-skeleton.md) §2 | 语言中立（见 [../../generic/index-mapping.md](../../generic/index-mapping.md)） |
| `GM_DIRECT_COPY` | ✔（SIMT ldg/stg 直拷） | `outputGM[idx] = inputGM[src]`（`__gm__ T*` / `__gm__ volatile T*`） | [../../../common/simt-hardware-model.md](../../../common/simt-hardware-model.md) §3 |
| `VECTOR_LOAD_WIDTH` | 256 字节（VL） | `Ops::Base::GetVRegSize()`（= 256） | 平台接口 `platform_util.h` |
| `UB_CAPACITY` | `ubSize − DCACHE_SIZE`（DCache ≥ 32KB） | `SetLocalMemorySize(ubSize − DCACHE_SIZE)`；bufferSize 由 `ubSize` 分块推导 | `include/exe_graph/runtime/tiling_context.h`；[../../../common/simt-hardware-model.md](../../../common/simt-hardware-model.md) §4 |
| `ALIGN_GRANULARITY` | 32 字节（UB block） | `Ops::Base::GetUbBlockSize()`（返回 32）；`BLK_ELEMS = UB_BLOCK / sizeof(T)` | 平台接口 `platform_util.h`；[../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) §2 |
| `DATA_COPY_PAD` | ✔ | `DataCopyPad(dstLocal, srcGlobal, DataCopyExtParams, DataCopyPadExtParams<T>)`（MTE2）/ `DataCopyPad(dstGlobal, srcLocal, DataCopyExtParams)`（MTE3） | `basic_api/kernel_operator_data_copy_intf.h`；[../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) |
| `DUPLICATE_FILL` | ✔ | `Duplicate(local, value, len)` | `basic_api/kernel_operator_vec_duplicate_intf.h` |
| `REG_MASK_PAD` | ✔ | `AscendC::Reg::UpdateMask`/`Not`/`Move`/`StoreAlign`/`StoreUnAlign` + `Duplicate`（MaskMergeMode::ZEROING） | `kernel_operator.h`（`AscendC::Reg` 命名空间） |
| `REG_GATHER` | ✔ | `AscendC::Reg::Gather(dstReg, srcAddr, idxReg, mask)` | `kernel_operator.h`（`AscendC::Reg` 命名空间） |
| `REG_SCATTER` | ✔ | `AscendC::Reg::Scatter(dstAddr, srcReg, idxReg, mask)` | `kernel_operator.h`（`AscendC::Reg` 命名空间） |
| `HARD_EVENT_SYNC` | ✔ | `SetFlag<HardEvent::EVT>` / `WaitFlag<HardEvent::EVT>` / `SetEvent<HardEvent::EVT>` + `FetchEventID`（`V_MTE2`/`MTE3_V`/`MTE2_V`/`V_MTE3`/`MTE2_MTE3`） | `basic_api/kernel_operator_block_sync_intf.h`、`basic_api/kernel_tpipe.h` |
| `DOUBLE_BUFFER` | ✔ | `TBuf<TPosition::VECCALC>` / `TQue<TPosition::VECIN,1>` + `BUFFER_NUM=2` | `basic_api/kernel_tpipe.h`（TBuf/TQue） |
| `LOOP_MODE` | ✔（Ascend 950 专项） | `SetLoopModePara(LoopModeParams, DataCopyMVType::OUT_TO_UB)` + `ResetLoopModePara` | [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md) §Loop |
| `DTYPE_IMPROVE` | ✔（SIMT 尾维无 pad + 字节宽整除） | `improveDtypeSize_`/`originDtypeSize_` tiling 字段 + kernel 常量字节反解 | 语言中立（见 [../../generic/pad-model.md](../../generic/pad-model.md) §4） |
| `FP4_PACK` | ✔（host tiling packed 视图归一） | `IsFp4PackType<U>()` 判定 + `DT_INT8` 重解释 + 尾轴 //2 + pad 偶数校验（全模式 host tiling 路径均调用） | 语言中立（见 [../../generic/pad-model.md](../../generic/pad-model.md) §4） |

## 2 SIMT 内核 API 实体（可溯源）

- `asc_vf_call<F>(dim3(N), args...)`：SIMT VF 启动（`simt_api/common_functions.h`），`__NPU_ARCH__==3510` 混合路径可用。
- `__simt_vf__ __aicore__ LAUNCH_BOUND(N)`：SIMT VF 函数标记 + 每 block 线程数锁定。
- `__gm__ T*` / `__gm__ volatile T*`：地址空间限定；输出 GM 用 `volatile` 处理 DCache 写一致性。
- `blockIdx.x`/`blockDim.x`/`threadIdx.x`/`gridDim.x`：SIMT 线程内建（CUDA 风格）。
- `AscendC::GetUintDivMagicAndShift<T>()`（scalar 端）与 `AscendC::Simt::UintDiv<T>()`（VF 端）：magic/shift 快除，见 [../../../common/uintdiv-rules.md](../../../common/uintdiv-rules.md)。

## 3 SIMD regbase API 实体（可溯源）

- `TPipe pipe; pipe.InitBuffer(tbuf, depth, size)`：初始化双缓冲 buffer。
- `DataCopyPad`：GM→UB（MTE2，带 `DataCopyPadExtParams<T>`）与 UB→GM（MTE3，无 padParams），stride/对齐规则见 [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md)。
- `Duplicate`：片上批量填充常量。
- `AscendC::Reg::RegTensor<T, Trait>` + `UpdateMask`/`Not`/`Move`/`StoreAlign`/`StoreUnAlign`/`LoadAlign`/`Duplicate`（MaskMergeMode）：边界列 Reg mask 补齐。
- `AscendC::Reg::Gather` / `AscendC::Reg::Scatter` + `AscendC::Reg::Arange`/`Adds`：小尾维 index tensor 收集/展开。
- `SetFlag`/`WaitFlag`/`SetEvent` + `FetchEventID`：硬事件同步（`` `HARD_EVENT_SYNC` ``）。
- `SetLoopModePara`/`ResetLoopModePara`：Ascend 950 Loop 模式（`` `LOOP_MODE` ``）。

## 4 待验证项与验证义务

| 待验证项 | 状态 |
|---------|------|
| 负 padding 裁剪的 slice 合成路径 | ✅ 已验证 |
| dtype improve 对 fp8/fp4 的跳过条件 | ✅ 已验证 |
