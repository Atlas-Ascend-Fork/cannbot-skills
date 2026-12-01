/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_tiling_data.h
 * \brief Conv2D TilingData（POD，Host 与 Kernel 共享）与共享常量
 *
 * 教学版对应文件见 ../../conv2d/op_kernel/conv2d_tiling_data.h。
 *
 * 本目录为性能版实现：Tiling 由主机侧候选枚举 + 代价模型选出，Pod 为两侧唯一契约。
 * 常量（分形尺寸、L0C 槽容量）放在此处，host tiling 与 kernel 共同引用。
 */

#ifndef CONV2D_TILING_DATA_H
#define CONV2D_TILING_DATA_H

#include <cstdint>

constexpr uint32_t M0 = 16;
constexpr uint32_t N0 = 16;
// L0C 256KB = 65536 fp32。两个半槽让 chunk i 的 Fixpipe 与 i+1 的 Mmad 重叠，
// 单 chunk 因此上限 m*n <= 32768；超过时改用全 L0C 单槽，换更大的 tile。
constexpr uint32_t L0C_SLOT_FLOATS = 32768;
constexpr uint32_t L0C_FULL_FLOATS = 65536;

/*!
 * \brief Host tiling 的每核速率标定（代价模型参数）
 *
 * 候选 tiling 之间靠"估算耗时"排序，而带宽与算力属于**速率类真值**：
 * 没有可查的头文件常量（PlatformAscendCManager 只提供容量，不提供带宽与 MAC 吞吐），
 * 只能实测标定。标定方法与默认值的量纲换算见
 * adapters/ascendc/buffer-and-types.md §3.2；与 tiling.md §3.7 的 B/cycle
 * 指令峰值不是同一口径，不要混用。
 *
 * 换平台时按 §3.2 重新标定，再通过 conv2d_calc_tiling_cm() 传入覆盖值，无需改代码。
 *
 * 全部速率都是**每核**口径；时间单位统一为 ns。
 */
struct ConvCostModel {
    double loadRateBperNs;    // GM → L1（MTE2）有效带宽，B/ns/core ≥ 0
    double mte1RateBperNs;    // L1 → L0（MTE1）带宽，B/ns/core ≥ 0
    double cubeRate16PerNs;   // 16bit Cube 吞吐，MAC/ns/core ≥ 0
    double cubeRateFp32PerNs; // 原生 fp32 Cube 吞吐，MAC/ns/core ≥ 0
    double mmadFixedNs;       // 每次 MMAD 的固定下发/排空开销，ns ≥ 0
};

/// 默认标定值：Ascend950DT / dav-3510 / CANN 9.1.0。
/// 工具链版本未留档；换平台或升级工具链后按 buffer-and-types.md §3.2 重新标定，
/// 并用 conv2d_calc_tiling_cm() 覆盖。
constexpr ConvCostModel kConv2DCostModelDefault = {
    64.0,    // loadRateBperNs
    320.0,   // mte1RateBperNs
    6300.0,  // cubeRate16PerNs
    440.0,   // cubeRateFp32PerNs  (~1/15 of the 16-bit rate)
    60.0,    // mmadFixedNs
};

struct Conv2DTiling {
    uint32_t batch;
    uint32_t cin;
    uint32_t hin;
    uint32_t win;
    uint32_t cout;
    uint32_t hout;
    uint32_t wout;

    uint32_t kh;
    uint32_t kw;
    uint32_t sh;
    uint32_t sw;
    uint32_t dh;
    uint32_t dw;
    uint32_t pt;
    uint32_t pb;
    uint32_t pl;
    uint32_t pr;

    uint32_t c0;          // 32 / sizeof(fp32) = 8
    uint32_t cinAlign;    // AlignUp(cin, c0)
    uint32_t coutAlign;   // AlignUp(cout, 16)
    uint32_t khkw;        // kh * kw
    uint32_t kTotal;      // cinAlign * kh * kw

    uint32_t nDim;        // splits of N(=Co)
    uint32_t hoDim;       // M-mode: splits of flattened M; HW-mode: splits of Ho
    uint32_t singleCoreCo;
    uint32_t singleCoreHo;
    uint32_t singleCoreM; // per-core M count (aligned 16)
    uint32_t hoL0;        // M-mode: M chunk positions; HW-mode: Ho rows per chunk
    uint32_t cb;          // channel chunk length (multiple of c0)
    uint32_t fullW;       // 1 = whole weight resident in L1 (loaded once, reused over M)
    uint32_t rowSafeM;    // 1 = force every row-crossing M chunk to start at column 0
    uint32_t l0aDepth;    // L0A slots (1 or 2)
    uint32_t l0bDepth;    // L0B slots (1 or 2)
    uint32_t l1Depth;     // L1 fmap/weight slots (1 or 2)
    // HW-mode (OutputOrder = HW): per-core Ho x Wo rectangle, 2D chunks.
    uint32_t hwMode;      // 1 = HW-mode (blockDim = batch*nDim*hoDim*woDim)
    uint32_t woDim;       // splits of Wo (HW-mode only)
    uint32_t singleCoreWo; // per-core Wo columns
    uint32_t woL0;        // Wo columns per L0 chunk (multiple of 16, <= singleCoreWo)
    // K elements per Mmad (multiple of c0, divides khkw*cb).
    // 0 = do not split (kL0 == khkw*cb); non-0 also applies to M-mode, which is
    // what lets a single K chunk (and therefore Kh*Kw) exceed the L0A capacity.
    uint32_t kL0;
    uint32_t groupG;      // HW-mode: chunks per weight-residency pass (1 or 2)
    uint32_t kIters;      // diagnostic: khkw*cb/kL0 (1 when kL0 == 0)
    // 1 = no capacity-valid tiling for this shape; the plugin must reject the
    // call instead of launching a kernel whose L0A/L0B buffers would overflow.
    uint32_t unsupported;
    // Why `unsupported` was raised (0 = supported).  Diagnostic only; the plugin
    // prints it, the kernel ignores it.
    //   1 = L1 does not hold the per-core fmap/weight slabs
    //   2 = L0A/L0B/L0C does not hold one Mmad tile
    //   3 = the shape needs a Load3D/Dn2Nz instruction field wider than the
    //       hardware register (stride 6b, filter/dilation 8b, pads 8b, ...)
    //   4 = invalid output geometry (stride 0, non-positive Hout/Wout)
    uint32_t unsupportedReason;
};

#endif // CONV2D_TILING_DATA_H
