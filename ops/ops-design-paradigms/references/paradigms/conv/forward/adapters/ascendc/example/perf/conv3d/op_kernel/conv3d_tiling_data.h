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
 * \file conv3d_tiling_data.h
 * \brief Conv3D TilingData（POD，Host 与 Kernel 共享）与共享常量
 *
 * 2D 教学版对应文件见 ../../conv2d/op_kernel/conv2d_tiling_data.h。
 *
 * 3D 与 2D 的差别只在两处：
 *   - Do 是外层循环 / 绑核维度，不并入 M；
 *   - Kd 是 K 的额外因子：每个 D 切片按普通 2D H/W 窗口做 im2col，沿 K 堆叠。
 * 常量（分形尺寸、L0C 槽容量）放在此处，host tiling 与 kernel 共同引用。
 */

#ifndef CONV3D_TILING_DATA_H
#define CONV3D_TILING_DATA_H

#include <cstdint>

constexpr uint32_t M0 = 16;
constexpr uint32_t N0 = 16;
// L0C 半槽容量（fp32 元素）：两块交替，使 Fixpipe 与下一次 Mmad 重叠。
constexpr uint32_t L0C_SLOT_FLOATS = 32768;

/*!
 * \brief Host tiling 的每核速率标定（代价模型参数）
 *
 * 候选 tiling 之间靠"估算耗时"排序，而带宽与算力属于**速率类真值**：
 * 没有可查的头文件常量（PlatformAscendCManager 只提供容量，不提供带宽与 MAC 吞吐），
 * 只能实测标定。标定方法与默认值的量纲换算见
 * adapters/ascendc/buffer-and-types.md §3.2；与 tiling.md §3.7 的 B/cycle
 * 指令峰值不是同一口径，不要混用。
 *
 * 换平台时按 §3.2 重新标定，再通过 conv3d_calc_tiling_cm() 传入覆盖值，无需改代码。
 *
 * 全部速率都是**每核**口径；时间单位统一为 ns。
 */
struct Conv3DCostModel {
    // GM → L1（MTE2）的**有效**带宽。3D 下 weight 是 Kd·Kh·Kw 小片聚集、
    // fmap 是逐通道行聚集，持续速率明显低于 HBM 峰值，故单独标定。
    double loadRateBperNs;
    double mte1RateBperNs;     // L1 → L0（MTE1）带宽，B/ns/core
    double cubeRate16PerNs;    // 16bit Cube 吞吐，MAC/ns/core
    double cubeRateFp32PerNs;  // 原生 fp32 Cube 吞吐，MAC/ns/core
    double mmadFixedNs;        // 每次 MMAD 的固定下发/排空开销，ns
    // earlyL1 判据：单块搬运耗时 ≥ 计算耗时 × 该比例时才提前预取。
    // 计算受限时提前预取只增加 L1 争用，故取 0.5（即搬运达计算一半才开）。
    double earlyL1CopyRatio;
};

/// 默认标定值：Ascend950DT / dav-3510 / CANN 9.1.0。
/// 工具链版本未留档；换平台或升级工具链后按 buffer-and-types.md §3.2 重新标定，
/// 并用 conv3d_calc_tiling_cm() 覆盖。
constexpr Conv3DCostModel kConv3DCostModelDefault = {
    34.0,    // loadRateBperNs（3D 聚集形态的有效带宽，低于 2D 的整行拷贝）
    320.0,   // mte1RateBperNs
    6300.0,  // cubeRate16PerNs
    440.0,   // cubeRateFp32PerNs  (~1/15 of the 16-bit rate)
    100.0,   // mmadFixedNs
    0.5,     // earlyL1CopyRatio
};

struct Conv3DTiling {
    uint32_t batch;
    uint32_t cin;
    uint32_t din;
    uint32_t hin;
    uint32_t win;
    uint32_t cout;
    uint32_t dout;
    uint32_t hout;
    uint32_t wout;

    uint32_t kd;
    uint32_t kh;
    uint32_t kw;
    uint32_t sd;
    uint32_t sh;
    uint32_t sw;
    uint32_t dd;
    uint32_t dh;
    uint32_t dw;
    uint32_t pdh;   // pad head (D)
    uint32_t pdt;   // pad tail (D)
    uint32_t pt;    // pad top (H)
    uint32_t pb;    // pad bottom (H)
    uint32_t pl;    // pad left (W)
    uint32_t pr;    // pad right (W)

    uint32_t c0;          // 32 / sizeof(dtype)
    uint32_t cinAlign;
    uint32_t coutAlign;
    uint32_t khkw;        // kh * kw
    uint32_t kdKhKw;      // kd * kh * kw
    uint32_t kTotal;      // cinAlign * kd * kh * kw

    uint32_t doDim;       // splits of Do
    uint32_t nDim;        // splits of N(=Co)
    uint32_t hoDim;       // splits of Ho (M-mode: flattened M split)
    uint32_t singleCoreDo;
    uint32_t singleCoreCo;
    uint32_t singleCoreHo;
    uint32_t singleCoreM; // per-core M count (aligned 16)
    uint32_t hoL0;        // M chunk (M-mode) / Ho rows per chunk (HW-mode)
    uint32_t kL0;         // K sub-tile inside one (kd, cb) chunk
    uint32_t cb;          // channel chunk length (multiple of c0)
    uint32_t fullW;       // 1 = whole per-core weight resident in L1
    uint32_t rowSafeM;    // 1 = force row-crossing M chunks to start at column 0
    uint32_t l0aDepth;    // L0A slots (1 or 2)
    uint32_t l0bDepth;    // L0B slots (1 or 2)
    uint32_t l1Depth;     // L1 fmap/weight slots (1 or 2)
    // 1 = start the next K chunk's GM->L1 copy at the beginning of the current
    // chunk so it overlaps the whole chunk's Load3D/Mmad work.  Only worth it
    // when the copy is a large share of the per-chunk time (the host sets it
    // from the cost model); on compute-bound tilings the overlap adds L1
    // contention without hiding a stall.
    uint32_t earlyL1;

    // HW-mode (OutputOrder = HW): per-core Ho x Wo rectangle, 2D chunks.
    uint32_t hwMode;      // 1 = HW-mode (blockDim = batch*nDim*doDim*hoDim*woDim)
    uint32_t woDim;       // splits of Wo (HW-mode only)
    uint32_t singleCoreWo; // per-core Wo columns
    uint32_t woL0;        // Wo columns per L0 chunk (multiple of 16, <= singleCoreWo)
    uint32_t groupG;      // reserved: chunks per weight-residency pass (1 for now)

    // 1 = neither mode has a capacity-valid tiling for this shape; the plugin
    // must reject the call instead of launching a kernel whose buffers would
    // overflow.
    uint32_t unsupported;
    // Why `unsupported` was raised (0 = supported).  Diagnostic only.
    //   1 = L1 does not hold the per-core fmap/weight slabs
    //   2 = L0A/L0B/L0C does not hold one Mmad tile
    //   3 = the shape needs a Load3D/Dn2Nz instruction field wider than the
    //       hardware register (stride 6b, filter/dilation 8b, pads 8b, ...)
    //   4 = invalid output geometry (stride 0, non-positive Do/Ho/Wo)
    uint32_t unsupportedReason;
    uint64_t minL1Bytes;  // diagnostic: per-core L1 footprint of the chosen tiling
};

#endif // CONV3D_TILING_DATA_H
