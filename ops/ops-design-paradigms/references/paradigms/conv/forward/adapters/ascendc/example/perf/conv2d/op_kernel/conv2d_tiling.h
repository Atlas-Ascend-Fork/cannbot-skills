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
 * \file conv2d_tiling.h
 * \brief Conv2D Host 侧 Tiling 计算（性能版）
 *
 * 教学版（贪心绑核 + 单路径 L1 收缩）见 ../../conv2d/op_kernel/conv2d_tiling.h。
 *
 * 推导顺序：
 *   ⓪ 指令域预检 → ① 输出/MNK → ② 候选枚举（M 模式 / HW 模式）
 *   → ③ 真实 footprint 校验（L1/L0/字段位宽）→ ④ 代价模型选优
 *
 * 与 example/conv2d（教学版）的区别：不做单一路径的贪心推导，而是枚举核间切分、
 * 通道块、tile、缓冲深度与权重驻留的组合，按 MTE2 流量 + 每 Mmad 固定开销建模排序。
 * 本文件与 conv2d_kernel.cpp 同属一个编译单元（host 侧）。
 */

#ifndef CONV2D_TILING_H
#define CONV2D_TILING_H

#include <algorithm>
#include <vector>

#include "conv2d_tiling_data.h"
#include "platform/platform_ascendc.h"

// ---------------------------------------------------------------------------
// Host tiling
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// On-chip feasibility of one candidate, computed with the SAME formulas the
// kernel uses in Init().  Keeping this in one place is what stops the host
// accounting from drifting away from the real L1/L0 allocation again: the
// kernel sizes its L1 fmap buffer as `cb * AlignUp(rows*cols, 16)` and its L1
// weight buffer as `(cb/c0) * khkw * sCo` elements, which is `kIters` times the
// L0B slice whenever K is split.
// ---------------------------------------------------------------------------
// AlignUp usable from host code (CAup is __aicore__-only).
static inline uint64_t HAup(uint64_t a, uint64_t b) { return (a + b - 1) / b * b; }

enum : uint32_t {
    FP_OK = 0,
    FP_L1 = 1,
    FP_L0 = 2,
    FP_FIELD = 3,   // a Load3D/Dn2Nz/SetFMatrix field cannot represent the value
};

static uint32_t FootprintCheck(uint32_t cb, uint32_t sCo, uint32_t cinAlign, uint32_t khkw,
                               uint32_t win, uint32_t wout, uint32_t sh, uint32_t sw,
                               uint32_t dh, uint32_t dw, uint32_t kh, uint32_t kw, bool hwMode,
                               uint32_t hoL0, uint32_t woL0, uint32_t kL0, bool fullW,
                               uint32_t l1Depth, uint32_t l0aDepth, uint32_t l0bDepth,
                               uint32_t esize, uint32_t c0, bool checkL0c,
                               uint64_t l0asize, uint64_t l0bsize, uint64_t l1size)
{
    if (cb == 0 || sCo == 0 || kL0 == 0 || hoL0 == 0 || (sCo % M0) != 0) return FP_FIELD;
    const uint32_t n1 = sCo / M0;
    if (n1 > 255u) return FP_FIELD;            // Load2D mStep is 8 bit
    if (kL0 / c0 > 255u) return FP_FIELD;      // Load2D kStep is 8 bit
    if (cb > 0xFFFFu) return FP_FIELD;         // Dn2Nz dValue is uint16
    if (khkw > 0xFFFFu) return FP_FIELD;       // weight Dn2Nz nValue is uint16
    if ((uint64_t)khkw * sCo > 0xFFFFu) return FP_FIELD;  // weight dstNzC0Stride is uint16

    // L1 fmap window (kernel Init(): the same rows/cols arithmetic).
    uint64_t fmapCols;
    if (hwMode) {
        uint32_t maxRows = (hoL0 - 1) * sh + dh * (kh - 1) + 1;
        uint32_t maxCols = ((woL0 ? woL0 : 1) - 1) * sw + dw * (kw - 1) + 1;
        fmapCols = (uint64_t)(maxRows + 1) * maxCols + M0;
    } else {
        uint32_t rRows = (hoL0 + wout - 1) / wout;
        uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * sh + dh * (kh - 1) + 2;
        if (rows < 2) rows = 2;
        fmapCols = (uint64_t)rows * win;
    }
    // Dn2Nz nValue / dstNzC0Stride of the fmap copy are uint16.
    if (fmapCols > 0xFFFFu) return FP_FIELD;
    uint64_t fmapElems = (uint64_t)cb * HAup((uint32_t)fmapCols, M0);
    if (fmapElems < 256) fmapElems = 256;
    uint64_t wElems = (uint64_t)(cb / c0) * khkw * n1 * N0 * c0;
    if (wElems < 256) wElems = 256;

    const uint32_t posAlign = HAup(hwMode ? (hoL0 * (woL0 ? woL0 : 1)) : hoL0, M0);
    if (posAlign > 0xFFFFu) return FP_FIELD;   // Load3D mExtension is 16 bit
    if (kL0 > 0xFFFFu) return FP_FIELD;        // Load3D kExtension is 16 bit
    if ((uint64_t)khkw * cb > 0xFFFFu) return FP_FIELD;  // Load3D kStartPt (split K) is 16 bit

    const uint64_t l1Bytes = (uint64_t)l1Depth * fmapElems * esize
                             + (fullW ? (uint64_t)(cinAlign / cb) * wElems : (uint64_t)l1Depth * wElems) * esize
                             + HAup((sCo + 16) * esize, 32)              // bias L1 staging
                             + HAup((sCo + 16) * 4, 64);                 // C2 bias table
    const uint64_t l0aBytes = (uint64_t)l0aDepth * posAlign * kL0 * esize;
    const uint64_t l0bBytes = (uint64_t)l0bDepth * kL0 * sCo * esize;
    if (l0aBytes > l0asize || l0bBytes > l0bsize) return FP_L0;
    // The kernel shrinks a too-large chunk to one L0C slot; only the last-resort
    // path has no shrink step, so only that one must be checked exactly.
    if (checkL0c && (uint64_t)posAlign * sCo > L0C_SLOT_FLOATS) return FP_L0;
    if (l1Bytes > l1size) return FP_L1;
    return FP_OK;
}

// Shape-level instruction limits: these are properties of the request, so they
// are checked once, before the search, instead of per candidate.
static uint32_t ShapeFieldLimit(uint32_t sh, uint32_t sw, uint32_t kh, uint32_t kw,
                                uint32_t dh, uint32_t dw, uint32_t pt, uint32_t pb,
                                uint32_t pl, uint32_t pr, uint32_t win)
{
    if (sh == 0 || sw == 0) return 4;                                  // divide by zero
    if (sh > 63 || sw > 63) return 3;                                  // Load3D strideW/H: 6 bit
    if (kh > 255 || kw > 255) return 3;                                // filterW/H: 8 bit
    if (dh > 255 || dw > 255) return 3;                                // dilationFilterW/H: 8 bit
    if (pt > 255 || pb > 255 || pl > 255 || pr > 255) return 3;        // padList: uint8[4]
    if (win > 0xFFFFu) return 3;                                       // Dn2Nz nValue / srcDnMatrixStride
    if ((uint64_t)kh * kw > 0xFFFFu) return 3;                         // weight Dn2Nz nValue
    return 0;
}


static Conv2DTiling UnsupportedTiling(Conv2DTiling t, uint32_t reason)
{
    // Harmless placeholder so the struct never carries uninitialised values.
    t.nDim = 1;
    t.hoDim = 1;
    t.singleCoreCo = t.coutAlign;
    t.singleCoreHo = t.hout;
    t.singleCoreM = 0;
    t.cb = t.c0;
    t.hoL0 = M0;
    t.woL0 = t.wout;
    t.kL0 = 0;
    t.kIters = 1;
    t.fullW = 0;
    t.l0aDepth = 1;
    t.l0bDepth = 1;
    t.l1Depth = 1;
    t.hwMode = 0;
    t.woDim = 1;
    t.singleCoreWo = t.wout;
    t.groupG = 1;
    t.rowSafeM = 0;
    t.unsupported = 1;
    t.unsupportedReason = reason;
    return t;
}

static Conv2DTiling calc_conv2d_tiling(uint32_t batch, uint32_t cin, uint32_t hin, uint32_t win,
                                       uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                                       uint32_t dh, uint32_t dw, uint32_t pt, uint32_t pb, uint32_t pl,
                                       uint32_t pr, uint32_t dtypeCode,
                                       const ConvCostModel &cm = kConv2DCostModelDefault)
{
    Conv2DTiling t;
    t.batch = batch;
    t.cin = cin;
    t.hin = hin;
    t.win = win;
    t.cout = cout;
    t.kh = kh;
    t.kw = kw;
    t.sh = sh;
    t.sw = sw;
    t.dh = dh;
    t.dw = dw;
    t.pt = pt;
    t.pb = pb;
    t.pl = pl;
    t.pr = pr;
    // Cube now computes in the native input dtype: C0 = 32B / sizeof(T).
    const uint32_t esize = (dtypeCode == 1) ? 4u : 2u;  // 1 = float
    t.c0 = 32u / esize;  // float -> 8, half/bf16 -> 16
    t.cinAlign = (cin + t.c0 - 1) / t.c0 * t.c0;
    t.unsupported = 0;
    t.unsupportedReason = 0;
    // Reject a shape the Load3D / Dn2Nz instruction fields cannot express before
    // it can silently wrap into a kernel that computes the wrong thing.
    {
        uint32_t reason = ShapeFieldLimit(sh, sw, kh, kw, dh, dw, pt, pb, pl, pr, win);
        if (reason != 0) return UnsupportedTiling(t, reason);
    }
    {
        const int64_t houtL = ((int64_t)hin + pt + pb - (int64_t)dh * ((int64_t)kh - 1) - 1) / sh + 1;
        const int64_t woutL = ((int64_t)win + pl + pr - (int64_t)dw * ((int64_t)kw - 1) - 1) / sw + 1;
        if (houtL < 1 || woutL < 1) return UnsupportedTiling(t, 4);
        t.hout = (uint32_t)houtL;
        t.wout = (uint32_t)woutL;
        // Load3D mStartPt / Load2D mStartPosition are 16 bit.
        if (t.wout > 0xFFFFu) return UnsupportedTiling(t, 3);
    }
    // With stride > 1 and Wout not 16-aligned, Load3D mis-decodes an M chunk
    // that starts mid-row and crosses rows.  Force row-aligned chunk starts.
    t.rowSafeM = ((sh > 1 || sw > 1) && (t.wout % 16 != 0)) ? 1u : 0u;
    t.coutAlign = (cout + 15) / 16 * 16;
    t.khkw = kh * kw;
    t.kTotal = t.cinAlign * t.khkw;
    t.hwMode = 0;
    t.woDim = 1;
    t.singleCoreWo = t.wout;
    t.woL0 = t.wout;
    t.kL0 = 0;
    t.groupG = 1;
    t.kIters = 1;

    const uint64_t totalM64 = (uint64_t)t.hout * t.wout;
    if (totalM64 > 0xFFFFFF00u) return UnsupportedTiling(t, 4);
    uint32_t totalM = (uint32_t)totalM64;
    auto plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = plat->GetCoreNumAic();
    if (coreNum == 0) coreNum = 1;

    uint32_t n1Total = t.coutAlign / 16;

    uint64_t l1size = 0;
    uint64_t l0asize = 0;
    uint64_t l0bsize = 0;
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1size);
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0asize);
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bsize);
    if (l1size == 0) l1size = 512u * 1024u;
    if (l0asize == 0) l0asize = 64u * 1024u;
    if (l0bsize == 0) l0bsize = 64u * 1024u;
    const uint64_t l1budget = l1size * 3u / 4u;
    // HW-mode uses the remaining L1 headroom for a fully resident weight: the
    // kernel keeps only one extra fmap window in flight when the weight is
    // resident, so 15/16 of L1 is a safe budget.
    const uint64_t l1budgetHw = l1size * 15u / 16u;

    // Factor-based core split (aligned with the reference NumBlocksDecisionMsplitMode):
    //   blockDim = batch * mDim * nDim,  HARD constraint blockDim <= coreNum (no waves)
    //   mDim | mTiles  (mTiles = ceil(M/M0))  -> even M split, minimal M tail waste
    //   nDim | n1Total (= coutAlign/N0)
    // Objective: minimize per-core MTE2 traffic (fmap + weight) — with
    // blockDim <= coreNum this equals minimizing runtime — tie-broken by more blocks
    // (better core utilization), then larger cb / hoL0. Weight residency (fullW) is
    // offered as an alternative weight-loading scheme on the same split.
    uint32_t mTiles = (totalM + M0 - 1) / M0;

    struct Candidate {
        uint32_t nDim, hoDim, cb, hoL0, fullW, blocks, l0aDepth, l0bDepth, l1Depth;
        uint32_t kL0;   // K elements per Mmad; == khkw*cb means "no split"
        uint64_t bytes, iters;
    };
    std::vector<Candidate> cands;
    cands.reserve(4096);

    // Two passes:
    //   pass 0 -- only kL0 == kChunk ("no K split").  This is exactly the
    //             historical search, so every shape that fits today keeps its
    //             tiling and its single-Mmad-per-channel-block instruction stream.
    //   pass 1 -- additionally split K inside the channel block.  A smaller kL0
    //             shrinks the L0A tile to posAlign*kL0 elements, which is what
    //             lets a K chunk bigger than L0A (Kh*Kw > 128) run at all.  It is
    //             only worth the extra Mmads when pass 0 produced nothing.
    auto enumerateM = [&](bool allowSplit) {
        cands.clear();
        for (uint32_t mDim = 1; mDim <= coreNum && mDim <= mTiles; ++mDim) {
            if ((uint64_t)batch * mDim > coreNum) continue;
            // M split need not divide mTiles: allow any mDim, singleCoreM stays M0-aligned
            // and the trailing cores are handled by the kernel's actualM tail clamp.
            uint32_t scm = ((totalM + mDim - 1) / mDim + (M0 - 1)) / M0 * M0;   // singleCoreM
            for (uint32_t nDim = 1; nDim <= n1Total; ++nDim) {
                if (n1Total % nDim != 0) continue;
                uint32_t blocks = batch * mDim * nDim;
                if (blocks > coreNum) continue;
                uint32_t sCo = t.coutAlign / nDim;
                uint64_t wholeWB = (uint64_t)t.cinAlign * t.khkw * sCo * esize;
                // One L0C accumulator slot = 128KB of fp32 => M*N <= 32768;
                // a full-L0C tile (M*N <= 65536) is allowed when it wins.
                uint32_t capFp = L0C_FULL_FLOATS / sCo;
                capFp = capFp / 16 * 16;
                if (capFp < 16) capFp = 16;

                for (uint32_t cb = t.cinAlign; cb >= t.c0; cb -= t.c0) {
                    if (t.cinAlign % cb != 0) continue;
                    uint32_t kChunk = t.khkw * cb;
                    // Weight slab of this channel block as staged in L1 (all taps).
                    uint64_t wB = (uint64_t)kChunk * sCo * esize;

                    for (uint32_t kL0 = kChunk; kL0 >= t.c0; kL0 -= t.c0) {
                        if (!allowSplit && kL0 != kChunk) break;
                        if ((kChunk % kL0) != 0 || (kL0 % t.c0) != 0) continue;
                        uint64_t bB = (uint64_t)kL0 * sCo * esize;   // L0B slice of one Mmad
                        if (bB > l0bsize) continue;
                        uint32_t l0bDepth = (2 * bB <= l0bsize) ? 2u : 1u;
                        uint32_t maxHo1 = (uint32_t)(l0asize / ((uint64_t)kL0 * esize));
                        maxHo1 = maxHo1 / 16 * 16;
                        uint32_t maxHo2 = (uint32_t)((l0asize / 2) / ((uint64_t)kL0 * esize));
                        maxHo2 = maxHo2 / 16 * 16;
                        if (maxHo1 < 16) continue;
                        uint64_t kIters = kChunk / kL0;

                        for (uint32_t l0aDepth = 1; l0aDepth <= 2; ++l0aDepth) {
                            uint32_t maxHo = (l0aDepth == 1) ? maxHo1 : maxHo2;
                            if (maxHo < 16) continue;
                            uint32_t hoL0 = scm < capFp ? scm : capFp;
                            if (hoL0 > maxHo) hoL0 = maxHo;
                            hoL0 = hoL0 / 16 * 16;
                            if (hoL0 < 16) hoL0 = 16;
                            if (t.rowSafeM) {
                                // Prefer a whole output row per chunk when capacity allows;
                                // the kernel still safely handles hoL0 < wout by splitting rows.
                                uint32_t req = (hoL0 > t.wout ? hoL0 : t.wout);
                                req = (req + M0 - 1) / M0 * M0;
                                if (req <= capFp && req <= maxHo) hoL0 = req;
                            }
                            uint32_t rRows = (hoL0 + t.wout - 1) / t.wout;
                            uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * t.sh + t.dh * (t.kh - 1) + 2;
                            uint64_t fmapB = (uint64_t)cb * rows * t.win * esize;
                            uint64_t mk = (scm + hoL0 - 1) / hoL0;
                            uint64_t kk = t.cinAlign / cb;
                            uint64_t fmapTot = mk * kk * fmapB;
                            uint64_t iters = mk * kk * kIters;
                            // A single-buffered L0B puts its L1->L0 load on the critical
                            // path of every iteration.  Charge a fraction of it as extra
                            // traffic: enough to prefer a buffered B when traffic is
                            // otherwise close, without paying any price to get there.
                            uint64_t stall = iters * (l0bDepth == 1 ? (bB >> 3) : 0);

                            for (uint32_t l1Depth = 1; l1Depth <= 2; ++l1Depth) {
                                // Feasibility is judged by the kernel's real
                                // allocation (fmap window + whole weight slab),
                                // not by the L0B slice of one Mmad.
                                const uint32_t fpRes = FootprintCheck(
                                    cb, sCo, t.cinAlign, t.khkw, t.win, t.wout, sh, sw, dh, dw,
                                    kh, kw, false, hoL0, t.wout, kL0, true, l1Depth, l0aDepth,
                                    l0bDepth, esize, t.c0, false, l0asize, l0bsize, l1budget);
                                if (fpRes == FP_OK) {
                                    // Resident candidate: weight loaded ONCE, reused across M chunks.
                                    cands.push_back({nDim, mDim, cb, hoL0, 1u, blocks,
                                                     l0aDepth, l0bDepth, l1Depth, kL0,
                                                     fmapTot + wholeWB + stall, iters});
                                } else if (fpRes == FP_FIELD) {
                                    // A field limit does not improve with a bigger
                                    // L1 budget: no other l1Depth can help either.
                                    break;
                                }
                                // Chunked candidate: weight reloaded per M chunk.
                                if (FootprintCheck(cb, sCo, t.cinAlign, t.khkw, t.win, t.wout,
                                                   sh, sw, dh, dw, kh, kw, false, hoL0, t.wout,
                                                   kL0, false, l1Depth, l0aDepth, l0bDepth,
                                                   esize, t.c0, false, l0asize, l0bsize,
                                                   l1budget) == FP_OK) {
                                    cands.push_back({nDim, mDim, cb, hoL0, 0u, blocks,
                                                     l0aDepth, l0bDepth, l1Depth, kL0,
                                                     fmapTot + mk * kk * wB + stall, iters});
                                }
                            }  // l1Depth
                        }      // l0aDepth
                    }          // kL0
                }              // cb
            }                  // nDim
        }                      // mDim
    };
    enumerateM(false);
    if (cands.empty()) {
        enumerateM(true);
    }

    Candidate best{};
    bool found = false;
    auto betterThan = [](const Candidate& a, const Candidate& b) {
        auto w = [](const Candidate& c) {
            uint32_t w = 10u;
            if (c.l0aDepth == 2) w -= 2u;
            if (c.l0bDepth == 2) w -= 2u;
            if (c.l1Depth == 2) w -= 2u;
            return w < 4u ? 4u : w;
        };
        // Traffic first: it is the dominant term on every size regime.  A
        // config with fewer MxK iterations but double the per-iteration
        // traffic (e.g. reloading the weight per chunk) is not cheaper.
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        uint64_t ac = a.iters * w(a);
        uint64_t bc = b.iters * w(b);
        if (ac != bc) return ac < bc;
        if (a.iters != b.iters) return a.iters < b.iters;
        if (a.blocks != b.blocks) return a.blocks > b.blocks;
        if (a.fullW != b.fullW) return a.fullW > b.fullW;
        if (a.l0aDepth != b.l0aDepth) return a.l0aDepth > b.l0aDepth;
        if (a.l0bDepth != b.l0bDepth) return a.l0bDepth > b.l0bDepth;
        if (a.l1Depth != b.l1Depth) return a.l1Depth > b.l1Depth;
        if (a.cb != b.cb) return a.cb > b.cb;
        if (a.hoL0 != b.hoL0) return a.hoL0 > b.hoL0;
        // Among equals prefer the widest K step: fewer Mmads, and kL0 == kChunk
        // keeps the historical single-Mmad-per-channel-block instruction stream.
        return a.kL0 > b.kL0;
    };
    if (!cands.empty()) {
        uint64_t minBytes = cands[0].bytes;
        for (const auto& c : cands) {
            if (c.bytes < minBytes) minBytes = c.bytes;
        }
        // Latency-aware selection: among configs whose MTE2 volume stays within
        // 25% of the minimum, prefer the fewest MxK chunks (each chunk pays a
        // fixed pipeline/sync latency). Traffic, then core utilization, break ties.
        uint64_t limit = minBytes + (minBytes >> 2) + 1;
        for (const auto& c : cands) {
            if (c.bytes > limit) continue;
            if (!found || betterThan(c, best)) {
                best = c;
                found = true;
            }
        }
        if (!found) {
            for (const auto& c : cands) {
                if (!found || c.bytes < best.bytes) {
                    best = c;
                    found = true;
                }
            }
        }
    }

    // Last-resort M configuration when the search above produced nothing: one C0
    // channel block, M0 positions per chunk.  It is only usable when its real
    // footprint fits the HARD capacities -- the 3/4 budget belongs to the search,
    // not to the feasibility of this fallback.  The K step is the widest one that
    // still fits, so a shape that used to run with a single Mmad per channel
    // block keeps doing so.
    bool mFound = found;
    uint32_t mReason = FP_L0;
    if (!found) {
        best = Candidate{};
        best.nDim = n1Total;
        best.hoDim = 1;
        best.cb = t.c0;
        best.hoL0 = M0;
        best.fullW = 0;
        best.blocks = batch * n1Total;
        best.l0aDepth = 1;
        best.l0bDepth = 1;
        best.l1Depth = 1;

        const uint32_t sCoFb = t.coutAlign / n1Total;
        const uint32_t kChunkFb = t.khkw * t.c0;
        uint32_t kL0Fb = t.c0;
        for (uint32_t k = kChunkFb; k >= t.c0; k -= t.c0) {
            if ((kChunkFb % k) != 0 || (k % t.c0) != 0) continue;
            if ((uint64_t)M0 * k * esize > l0asize) continue;
            if ((uint64_t)k * sCoFb * esize > l0bsize) continue;
            kL0Fb = k;
            break;
        }
        best.kL0 = kL0Fb;

        // Judge the fallback by the kernel's real allocation: the L1 weight slab
        // is the whole (c0 x khkw x sCo) block, not the L0B slice of one Mmad.
        // checkL0c is on here: this path has no "shrink to fit L0C" step.
        mReason = FootprintCheck(t.c0, sCoFb, t.cinAlign, t.khkw, t.win, t.wout, sh, sw, dh, dw,
                                 kh, kw, false, M0, t.wout, kL0Fb, false, 1, 1, 1, esize, t.c0,
                                 true, l0asize, l0bsize, l1size);
        mFound = (mReason == FP_OK);
        if (!mFound) {
            best = Candidate{};
            if (mReason == FP_OK) mReason = FP_L0;
        }
    }
    // `best.bytes` is 0 when nothing was found; letting that reach the HW gate
    // below would make every traffic comparison trivially false and lock out
    // the only remaining route.
    const uint64_t mPerCoreBytes = mFound ? best.bytes : ~static_cast<uint64_t>(0);

    // ------------------------------------------------------------------
    // HW-mode candidates: per-core Ho x Wo rectangle, 2D chunks.
    // ------------------------------------------------------------------
    struct HwCandidate {
        uint32_t nDim, hoDim, woDim, hoL0, woL0, cb, fullW, blocks, l0aDepth, l0bDepth, l1Depth;
        uint32_t kL0;
        uint32_t groupG;
        uint64_t bytes, iters, timeEst;
    };
    // Rough per-core time model.  All rates come from ConvCostModel (see
    // conv2d_tiling_data.h): they cannot be queried from the platform, so they
    // are calibration constants that the caller may override per target.
    auto estTimeNs = [&cm](uint32_t posAlign, uint32_t sCo, uint32_t kChunk, uint32_t kL0,
                           uint32_t l0aDepth, uint32_t l0bDepth, uint64_t chunks, uint64_t kk,
                           uint64_t fmapBytes, uint64_t weightBytes, uint32_t esz,
                           bool singleSlot = false) -> uint64_t {
        if (kL0 == 0) return 0;
        double cubeRate = (esz == 4) ? cm.cubeRateFp32PerNs : cm.cubeRate16PerNs;
        uint32_t kIters = kChunk / kL0;
        double mmads = (double)chunks * (double)kk * (double)kIters;
        double aBytes = mmads * (double)posAlign * kL0 * esz;
        double bBytes = mmads * (double)kL0 * sCo * esz;
        double macs = mmads * (double)posAlign * kL0 * sCo;
        double mte1Ns = (aBytes + bBytes) / cm.mte1RateBperNs;
        double cubeNs = macs / cubeRate;
        double computeNs = ((!singleSlot && l0aDepth == 2 && l0bDepth == 2)
                                ? (mte1Ns > cubeNs ? mte1Ns : cubeNs)
                                : (mte1Ns + cubeNs));
        // Per-Mmad issue/drain cost: a very small k (e.g. 1 tap) is not free.
        computeNs += mmads * cm.mmadFixedNs;
        double hbmNs = (double)(fmapBytes + weightBytes) / cm.loadRateBperNs;
        double t = computeNs > hbmNs ? computeNs : hbmNs;
        return (uint64_t)t;
    };

    HwCandidate hwBest{};    // best modelled time
    HwCandidate hwByte{};    // best MTE2 bytes (empirically tuned ranking)
    bool hwFound = false;
    bool hwByteFound = false;

    auto tryHw = [&](uint32_t nDim, uint32_t hoDim, uint32_t woDim, uint32_t cb,
                     uint32_t hoL0, uint32_t woL0, uint32_t kL0, uint32_t fullW) {
        uint32_t sCo = t.coutAlign / nDim;
        uint32_t actualHo = (t.hout + hoDim - 1) / hoDim;
        uint32_t actualWo = (t.wout + woDim - 1) / woDim;
        uint32_t kChunk = t.khkw * cb;
        if (hoL0 == 0 || woL0 == 0 || kL0 == 0) return;
        if (hoL0 > actualHo || woL0 > actualWo) return;
        if ((kChunk % kL0) != 0 || (kL0 % t.c0) != 0) return;
        // Multi-Dn copy-out addresses each row as an aligned m tile; require
        // 16-aligned chunk widths and enough width on the last Wo core.
        if (woDim > 1 || woL0 != t.wout) {
            if ((woL0 % 16) != 0) return;
            uint32_t lastWo = t.wout - (woDim - 1) * actualWo;
            if (lastWo < woL0) return;
        }
        uint32_t blocks = batch * nDim * hoDim * woDim;
        uint32_t tilePosAlign = ((hoL0 * woL0 + M0 - 1) / M0) * M0;
        // Up to one full L0C accumulator; above half of L0C the kernel keeps a
        // single slot, so Fixpipe no longer overlaps the next Mmad.
        if ((uint64_t)tilePosAlign * sCo > L0C_FULL_FLOATS) return;
        const bool singleSlot = (uint64_t)tilePosAlign * sCo > L0C_SLOT_FLOATS;
        uint64_t aB = (uint64_t)tilePosAlign * kL0 * esize;
        uint64_t bB = (uint64_t)kL0 * sCo * esize;
        if (aB > l0asize || bB > l0bsize) return;
        uint32_t l0aDepth = (2 * aB <= l0asize) ? 2u : 1u;
        uint32_t l0bDepth = (2 * bB <= l0bsize) ? 2u : 1u;
        uint32_t maxRows = (hoL0 - 1) * t.sh + t.dh * (t.kh - 1) + 1;
        uint32_t maxCols = (woL0 - 1) * t.sw + t.dw * (t.kw - 1) + 1;
        uint64_t fmapElems = (uint64_t)cb * ((((uint64_t)(maxRows + 1) * maxCols + 16) + M0 - 1) / M0 * M0);
        uint64_t wholeWB = (uint64_t)t.cinAlign * t.khkw * sCo * esize;
        uint32_t l1Depth = 2;
        // The kernel stages the WHOLE weight block of the channel chunk in L1
        // ((cb/c0)*khkw*sCo elements), which is `kIters` times the L0B slice bB.
        // Charging bB here under-counted L1 and let an over-sized tiling launch.
        if (FootprintCheck(cb, sCo, t.cinAlign, t.khkw, t.win, t.wout, t.sh, t.sw, t.dh, t.dw,
                           t.kh, t.kw, true, hoL0, woL0, kL0, fullW != 0, 2, l0aDepth, l0bDepth,
                           esize, t.c0, false, l0asize, l0bsize, l1budgetHw) != FP_OK) {
            l1Depth = 1;
            if (FootprintCheck(cb, sCo, t.cinAlign, t.khkw, t.win, t.wout, t.sh, t.sw, t.dh, t.dw,
                               t.kh, t.kw, true, hoL0, woL0, kL0, fullW != 0, 1, l0aDepth,
                               l0bDepth, esize, t.c0, false, l0asize, l0bsize, l1budgetHw) != FP_OK) {
                return;
            }
        }
        // Two chunks can share one resident L1 weight slice when both L0C
        // accumulator slots are usable and no chunk can be entirely padding.
        uint32_t groupG = 1;
        if (!singleSlot && fullW == 0 && l1Depth == 2 &&
            (uint64_t)tilePosAlign * sCo * 2 <= 65536 &&
            !(t.dh * (t.kh - 1) < t.pt) &&
            !((uint64_t)(t.hout - 1) * t.sh > (uint64_t)t.pt + t.hin - 1)) {
            groupG = 2;
        }
        uint64_t chunks = (uint64_t)((actualHo + hoL0 - 1) / hoL0) * ((actualWo + woL0 - 1) / woL0);
        uint64_t kk = t.cinAlign / cb;
        uint64_t iters = chunks * kk * (kChunk / kL0);
        // Per-chunk fmap window (32B-sector charge for narrow W windows).
        uint64_t rowBytes = (uint64_t)maxCols * esize;
        uint64_t sectors = (rowBytes + 31) / 32;
        uint64_t fmapTot = chunks * kk * cb * maxRows * sectors * 32;
        uint64_t wChunkL1 = (uint64_t)cb * t.khkw * sCo * esize;
        uint64_t nGroups = (chunks + groupG - 1) / groupG;
        uint64_t wTot = fullW ? wholeWB : nGroups * kk * wChunkL1;
        uint64_t bytes = fmapTot + wTot;
        uint64_t tEst = estTimeNs(tilePosAlign, sCo, kChunk, kL0, l0aDepth, l0bDepth,
                                  chunks, kk, fmapTot, wTot, esize, singleSlot);
        bool better = !hwFound || tEst < hwBest.timeEst;
        if (!better && tEst == hwBest.timeEst && bytes < hwBest.bytes) {
            better = true;
        }
        if (!better && tEst == hwBest.timeEst && bytes == hwBest.bytes) {
            if (blocks != hwBest.blocks) {
                better = blocks > hwBest.blocks;
            } else if ((l0bDepth == 2) != (hwBest.l0bDepth == 2)) {
                better = l0bDepth == 2;
            } else if ((l0aDepth == 2) != (hwBest.l0aDepth == 2)) {
                better = l0aDepth == 2;
            } else if (iters != hwBest.iters) {
                better = iters < hwBest.iters;
            }
        }
        if (better) {
            hwBest = {nDim, hoDim, woDim, hoL0, woL0, cb, fullW, blocks,
                      l0aDepth, l0bDepth, l1Depth, kL0, groupG, bytes, iters, tEst};
            hwFound = true;
        }
        bool betterB = !hwByteFound || bytes < hwByte.bytes;
        if (!betterB && bytes == hwByte.bytes) {
            if (blocks != hwByte.blocks) {
                betterB = blocks > hwByte.blocks;
            } else if ((l0bDepth == 2) != (hwByte.l0bDepth == 2)) {
                betterB = l0bDepth == 2;
            } else if ((l0aDepth == 2) != (hwByte.l0aDepth == 2)) {
                betterB = l0aDepth == 2;
            } else if (iters != hwByte.iters) {
                betterB = iters < hwByte.iters;
            }
        }
        if (betterB) {
            hwByte = {nDim, hoDim, woDim, hoL0, woL0, cb, fullW, blocks,
                      l0aDepth, l0bDepth, l1Depth, kL0, groupG, bytes, iters, tEst};
            hwByteFound = true;
        }
    };

    auto divisorsOf = [](uint32_t n, uint32_t *out, uint32_t cap) {
        uint32_t cnt = 0;
        for (uint32_t d = 1; d <= n && cnt < cap; ++d) {
            if (n % d == 0) out[cnt++] = d;
        }
        return cnt;
    };

    uint32_t ndList[64];
    uint32_t ndCnt = divisorsOf(n1Total, ndList, 64);
    uint32_t woList[8] = {1, 2, 3, 4, 6, 8, 12, 16};
    // Require a reasonably full device: HW candidates with too few blocks lose
    // the parallelism that motivates the mode in the first place.
    uint32_t minBlocks = coreNum >= 4 ? (coreNum * 3 / 4) : 1;
    for (uint32_t wi = 0; wi < 8; ++wi) {
        uint32_t woDim = woList[wi];
        if ((uint64_t)batch * woDim > coreNum) continue;
        uint32_t actualWo = (t.wout + woDim - 1) / woDim;
        for (uint32_t ni = 0; ni < ndCnt; ++ni) {
            uint32_t nDim = ndList[ni];
            uint32_t sCo = t.coutAlign / nDim;
            if (sCo < 16 || sCo % 16 != 0) continue;
            for (uint32_t hoDim = 1; hoDim <= coreNum; ++hoDim) {
                uint32_t blocks = batch * nDim * hoDim * woDim;
                if (blocks > coreNum) break;
                if (blocks < minBlocks) continue;
                uint32_t actualHo = (t.hout + hoDim - 1) / hoDim;
                for (uint32_t cb = t.cinAlign; cb >= t.c0; cb -= t.c0) {
                    if (t.cinAlign % cb != 0) continue;
                    // For im2col shapes a single-C0-channel window is what lets
                    // the position tile (and therefore L1->L0A reuse) grow: the
                    // M window is bounded by L0A/(kL0), and with khkw>1 a wider
                    // channel block multiplies K and shrinks that window.
                    if (t.khkw > 1 && cb != t.c0) continue;
                    uint32_t kChunk = t.khkw * cb;
                    // All (kL0, hoL0) pairs: the position tile and K step trade
                    // off against L0A, so they must be searched jointly.
                    uint32_t kCands[64];
                    uint32_t kCnt = 0;
                    for (uint32_t k = t.c0; k <= kChunk && kCnt < 64; k += t.c0) {
                        if (kChunk % k != 0) continue;
                        if ((uint64_t)k * sCo * esize > l0bsize) continue;
                        kCands[kCnt++] = k;
                    }
                    if (kCnt == 0) continue;
                    uint32_t woCands[8];
                    uint32_t woCnt = 0;
                    const uint32_t wSteps[6] = {16, 32, 48, 64, 96, 128};
                    for (uint32_t st = 0; st < 6; ++st) {
                        if (wSteps[st] > actualWo) break;
                        woCands[woCnt++] = wSteps[st];
                    }
                    woCands[woCnt++] = actualWo;
                    for (uint32_t wj = 0; wj < woCnt; ++wj) {
                        uint32_t woL0 = woCands[wj];
                        if (woL0 == 0 || woL0 > actualWo) continue;
                        if (woL0 < actualWo && (woL0 % 16) != 0) continue;
                        if (wj > 0 && woL0 == woCands[wj - 1]) continue;
                        uint32_t capHoL0C = (uint32_t)((L0C_FULL_FLOATS / sCo) / woL0);
                        if (capHoL0C == 0) continue;
                        if (capHoL0C > actualHo) capHoL0C = actualHo;
                        for (uint32_t kj = 0; kj < kCnt; ++kj) {
                            uint32_t kL0 = kCands[kj];
                            uint32_t maxPosA = (uint32_t)(l0asize / ((uint64_t)kL0 * esize));
                            uint32_t capHo = maxPosA / woL0;
                            if (capHo > capHoL0C) capHo = capHoL0C;
                            if (capHo == 0) continue;
                            uint32_t hoCands[2] = {capHo, capHo / 2};
                            for (uint32_t hj = 0; hj < 2; ++hj) {
                                uint32_t hoL0 = hoCands[hj];
                                if (hoL0 == 0) continue;
                                if (hj > 0 && hoL0 == hoCands[0]) continue;
                                for (uint32_t fullW = 0; fullW < 2; ++fullW) {
                                    tryHw(nDim, hoDim, woDim, cb, hoL0, woL0, kL0, fullW);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // A double-buffered L0A hides the L1->L0A load behind Mmad; when such a
    // candidate stays close in traffic and does not explode the chunk count,
    // prefer it over a bigger single-buffered chunk.
    // (the time model already accounts for single- vs double-buffered L0A/L0B,
    //  so no separate "prefer depth 2" override is needed)
    // HW mode must win clearly: our M-mode chunks are already wide 2D strips,
    // and narrow W windows pay a per-row copy penalty, so only a decisive
    // per-core traffic reduction (or a double-buffered A on close traffic)
    // pays for the extra chunking overhead.
    // M-mode time estimate (for the 1x1 decision only; the generic HW-vs-M
    // gate stays traffic-based, which was tuned on this benchmark).
    uint64_t mTimeEst = 0;
    if (mFound) {
        uint32_t mDim = best.hoDim;
        uint32_t scm = ((totalM + mDim - 1) / mDim + (M0 - 1)) / M0 * M0;
        uint64_t mChunks = (scm + best.hoL0 - 1) / best.hoL0;
        uint64_t mKk = t.cinAlign / best.cb;
        uint32_t rRows = (best.hoL0 + t.wout - 1) / t.wout;
        uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * t.sh + t.dh * (t.kh - 1) + 2;
        uint64_t mFmap = mChunks * mKk * (uint64_t)best.cb * rows * t.win * esize;
        uint64_t mW = best.fullW ? (uint64_t)t.cinAlign * t.khkw * (t.coutAlign / best.nDim) * esize
                                 : mChunks * mKk * (uint64_t)best.cb * t.khkw * (t.coutAlign / best.nDim) * esize;
        uint32_t mPos = ((best.hoL0 + M0 - 1) / M0) * M0;
        mTimeEst = estTimeNs(mPos, t.coutAlign / best.nDim, t.khkw * best.cb, best.kL0,
                             best.l0aDepth, best.l0bDepth, mChunks, mKk, mFmap, mW, esize,
                             (uint64_t)mPos * (t.coutAlign / best.nDim) > L0C_SLOT_FLOATS);
    }
    // The time model is good at finding structurally different winners (e.g.
    // large-sCo k5x5 tiles) but its 5-10% precision is worse than the tuned
    // traffic ranking.  Only deviate from the traffic-best candidate when the
    // model predicts a decisive (>10%) win.
    if (hwFound && hwByteFound && hwBest.timeEst * 100u >= hwByte.timeEst * 90u) {
        hwBest = hwByte;
    }
    bool kSplit = hwFound && hwBest.kL0 != (t.khkw * hwBest.cb);
    uint64_t hwLimitPct = kSplit ? 110u : ((hwBest.l0aDepth == 2) ? 65u : 55u);
    bool hwWin;
    if (!mFound) {
        // M mode has no capacity-valid tiling for this shape, so HW mode (the
        // only other route) must be taken whenever the search produced one.
        hwWin = hwFound;
    } else {
        hwWin = hwFound && hwBest.blocks >= minBlocks &&
                hwBest.bytes * 100u <= mPerCoreBytes * hwLimitPct;
        if (t.khkw <= 1) {
            // 1x1 has no im2col halo to save; use HW only when clearly faster.
            hwWin = hwFound && hwBest.blocks >= minBlocks && mTimeEst > 0 &&
                    hwBest.timeEst * 100u <= mTimeEst * 75u;
        }
    }
    if (hwWin) {
        t.hwMode = 1;
        t.nDim = hwBest.nDim;
        t.singleCoreCo = t.coutAlign / hwBest.nDim;
        t.cb = hwBest.cb;
        t.hoDim = hwBest.hoDim;
        t.woDim = hwBest.woDim;
        t.singleCoreHo = (t.hout + hwBest.hoDim - 1) / hwBest.hoDim;
        t.singleCoreWo = (t.wout + hwBest.woDim - 1) / hwBest.woDim;
        t.singleCoreM = t.singleCoreHo * t.singleCoreWo;
        t.hoL0 = hwBest.hoL0;
        t.woL0 = hwBest.woL0;
        t.fullW = hwBest.fullW;
        t.l0aDepth = hwBest.l0aDepth;
        t.l0bDepth = hwBest.l0bDepth;
        t.l1Depth = hwBest.l1Depth;
        t.kL0 = (hwBest.kL0 == (t.khkw * t.cb)) ? 0u : hwBest.kL0;
        t.kIters = (uint32_t)((t.khkw * t.cb) / hwBest.kL0);
        t.groupG = hwBest.fullW ? 1u : hwBest.groupG;
        t.rowSafeM = 0;
        return t;
    }

    if (!mFound) {
        // Neither mode has a capacity-valid tiling (e.g. one output row's L1
        // window alone exceeds L1).  Report the shape as unsupported instead of
        // launching a kernel with out-of-range buffers; the plugin turns this
        // into a TORCH_CHECK error.  The remaining fields are filled with a
        // harmless placeholder so the struct never carries uninitialised values.
        t.nDim = 1;
        t.hoDim = 1;
        t.singleCoreCo = t.coutAlign;
        t.singleCoreHo = t.hout;
        t.singleCoreM = totalM;
        t.cb = t.c0;
        t.hoL0 = M0;
        t.kL0 = 0;
        t.kIters = 1;
        t.fullW = 0;
        t.l0aDepth = 1;
        t.l0bDepth = 1;
        t.l1Depth = 1;
        t.unsupported = 1;
        t.unsupportedReason = (mReason == FP_OK) ? FP_L0 : mReason;
        return t;
    }

    t.fullW = best.fullW;
    t.l0aDepth = best.l0aDepth;
    t.l0bDepth = best.l0bDepth;
    t.l1Depth = best.l1Depth;
    t.nDim = best.nDim;
    t.singleCoreCo = t.coutAlign / best.nDim;
    t.cb = best.cb;
    t.hoDim = best.hoDim;
    t.singleCoreHo = (t.hout + best.hoDim - 1) / best.hoDim;
    t.singleCoreM = ((totalM + best.hoDim - 1) / best.hoDim + (M0 - 1)) / M0 * M0;
    t.hoL0 = best.hoL0;
    if (t.hoL0 > t.singleCoreM) t.hoL0 = t.singleCoreM;
    if (t.hoL0 < 16) t.hoL0 = 16;
    t.woDim = 1;
    t.singleCoreWo = t.wout;
    t.woL0 = t.wout;
    t.kL0 = (best.kL0 == (t.khkw * t.cb)) ? 0u : best.kL0;
    t.kIters = (uint32_t)((t.khkw * t.cb) / best.kL0);

    return t;
}

#endif // CONV2D_TILING_H
