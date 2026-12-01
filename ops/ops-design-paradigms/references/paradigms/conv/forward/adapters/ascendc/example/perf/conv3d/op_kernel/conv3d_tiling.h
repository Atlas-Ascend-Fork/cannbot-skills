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
 * \file conv3d_tiling.h
 * \brief Conv3D Host 侧 Tiling 计算
 *
 * 2D 教学版（贪心绑核 + 单路径 L1 收缩）见 ../../conv2d/op_kernel/conv2d_tiling.h。
 *
 * 推导顺序：指令域预检 → 输出/MNK → 候选枚举（M 模式 / HW 模式）→ footprint 校验 → 选优。
 * 绑核维度为 batch × doDim × hoDim(× woDim)，Do 固定为外层迭代维。
 * 本文件与 conv3d_kernel.cpp 同属一个编译单元（host 侧）。
 */

#ifndef CONV3D_TILING_H
#define CONV3D_TILING_H

#include <algorithm>
#include <vector>

#include "conv3d_tiling_data.h"
#include "platform/platform_ascendc.h"

// ---------------------------------------------------------------------------
// Host tiling (M-mode and HW-mode)
// ---------------------------------------------------------------------------
static Conv3DTiling calc_conv3d_tiling(uint32_t batch, uint32_t cin, uint32_t din, uint32_t hin, uint32_t win,
                                       uint32_t cout, uint32_t kd, uint32_t kh, uint32_t kw, uint32_t sd,
                                       uint32_t sh, uint32_t sw, uint32_t dd, uint32_t dh, uint32_t dw,
                                       uint32_t pdh, uint32_t pdt, uint32_t pt, uint32_t pb, uint32_t pl,
                                       uint32_t pr, uint32_t dtypeCode,
                                       const Conv3DCostModel &cm = kConv3DCostModelDefault)
{
    Conv3DTiling t{};
    t.batch = batch;
    t.cin = cin;
    t.din = din;
    t.hin = hin;
    t.win = win;
    t.cout = cout;
    t.kd = kd;
    t.kh = kh;
    t.kw = kw;
    t.sd = sd;
    t.sh = sh;
    t.sw = sw;
    t.dd = dd;
    t.dh = dh;
    t.dw = dw;
    t.pdh = pdh;
    t.pdt = pdt;
    t.pt = pt;
    t.pb = pb;
    t.pl = pl;
    t.pr = pr;
    // Output geometry in int64: a uint32 evaluation of these expressions wraps
    // for large pads/dilations and would hand the kernel bogus dimensions.
    if (sd == 0 || sh == 0 || sw == 0) {
        t.unsupported = 1u;
        t.unsupportedReason = 4u;
        return t;
    }
    const int64_t doutL = ((int64_t)din + pdh + pdt - (int64_t)dd * ((int64_t)kd - 1) - 1) / (int64_t)sd + 1;
    const int64_t houtL = ((int64_t)hin + pt + pb - (int64_t)dh * ((int64_t)kh - 1) - 1) / (int64_t)sh + 1;
    const int64_t woutL = ((int64_t)win + pl + pr - (int64_t)dw * ((int64_t)kw - 1) - 1) / (int64_t)sw + 1;
    if (doutL < 1 || houtL < 1 || woutL < 1 ||
        doutL > 0xFFFFll || houtL > 0x7FFFFFFFll || woutL > 0x7FFFFFFFll ||
        (int64_t)houtL * (int64_t)woutL > 0xFFFFFF00ll) {
        t.unsupported = 1u;
        t.unsupportedReason = 4u;
        return t;
    }
    t.dout = (uint32_t)doutL;
    t.hout = (uint32_t)houtL;
    t.wout = (uint32_t)woutL;
    t.rowSafeM = ((sh > 1 || sw > 1) && (t.wout % 16 != 0)) ? 1u : 0u;

    const uint32_t esize = (dtypeCode == 1) ? 4u : 2u;
    t.c0 = 32u / esize;
    t.cinAlign = (cin + t.c0 - 1) / t.c0 * t.c0;
    t.coutAlign = (cout + 15) / 16 * 16;
    t.khkw = kh * kw;
    t.kdKhKw = kd * t.khkw;
    t.kTotal = t.cinAlign * t.kdKhKw;

    // Fields shared by every tiling of this shape.  Load3D config1 packs
    // sw:6 | sh:6 | kw:8 | kh:8 | dw:8 | dh:8 | cb:16, FMatrix takes 8-bit pads,
    // and the Dn2Nz counters / strides are 16-bit.
    if (sh > 63 || sw > 63 || kd > 255 || kh > 255 || kw > 255 || dd > 255 || dh > 255 || dw > 255 ||
        pdh > 255 || pdt > 255 || pt > 255 || pb > 255 || pl > 255 || pr > 255 ||
        win > 32767u || t.wout > 0xFFFFu) {
        t.unsupported = 1u;
        t.unsupportedReason = 3u;
        return t;
    }

    const uint32_t totalM = t.hout * t.wout;
    auto plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = plat->GetCoreNumAic();
    if (coreNum == 0) coreNum = 1;

    uint64_t l1size = 0;
    uint64_t l0asize = 0;
    uint64_t l0bsize = 0;
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1size);
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0asize);
    plat->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bsize);
    if (l1size == 0) l1size = 512u * 1024u;
    if (l0asize == 0) l0asize = 64u * 1024u;
    if (l0bsize == 0) l0bsize = 64u * 1024u;

    // M-mode minimum footprint (diagnostic + "does any 2D window fit at all").
    // It does not contain Kd or Do: each K chunk is one (D slice, K0) block.
    uint32_t hoAL1min = std::min((uint32_t)(16u / (t.wout ? t.wout : 1u) + 2u), t.hout);
    if (hoAL1min == 0) hoAL1min = 1;
    uint64_t hiAL1min = (uint64_t)(hoAL1min - 1) * t.sh + (uint64_t)t.dh * (t.kh - 1) + 1;
    uint64_t fmapMin = (hiAL1min * t.win * t.c0 * esize + 31) / 32 * 32;
    uint64_t wMin = ((uint64_t)t.khkw * t.c0 * 16 * esize + 31) / 32 * 32;
    uint64_t biasMin = (16ull * esize + 31) / 32 * 32 + 64;
    t.minL1Bytes = fmapMin + wMin + biasMin;

    // Address checks for the kernel's instruction parameters (Fixpipe dstStride
    // is 32-bit, and the Dn2Nz base offsets must not wrap).
    if ((uint64_t)t.cin * t.kdKhKw > 0xFFFFFFFFull ||
        (uint64_t)t.din * t.hin * t.win > 0xFFFFFFFFull ||
        (uint64_t)t.dout * t.hout * t.wout > 0xFFFFFFFFull) {
        t.unsupported = 1u;
        t.unsupportedReason = 3u;
        return t;
    }

    uint32_t n1Total = t.coutAlign / 16;

    struct Candidate {
        uint32_t doDim, nDim, hoDim, cb, hoL0, kL0, fullW, blocks, l0aDepth, l0bDepth, l1Depth;
        uint64_t bytes, iters, timeEst;
        uint32_t earlyL1;
    };
    std::vector<Candidate> cands;
    cands.reserve(65536);

    const uint64_t l1budgetC = l1size * 15u / 16u;

    // Per-core time model.  The GM->L1 term uses an effective copy rate, not
    // the raw HBM peak: the weight slice of one K chunk is a gather of
    // Kh*Kw-element pieces and the fmap window is a per-channel row gather, so
    // the sustained rate is well below peak (~34 B/ns/core).  Charging the peak
    // value biases the search toward small position tiles that re-read the
    // whole weight once per tile.  Kd multiplies the Mmad count and both
    // traffic terms, because every D slice is its own K chunk.
    struct TimeEst {
        uint64_t ns;
        // 1 = the per-chunk GM->L1 copy is at least half of the per-chunk
        // compute, so issuing it a chunk early hides a stall.  On compute-bound
        // tilings the early issue only adds L1 contention, so keep it off there.
        uint32_t earlyL1;
    };
    auto estTimeNs = [&cm](uint32_t posAlign, uint32_t sCo, uint32_t kL0,
                           uint32_t l0aDepth, uint32_t l0bDepth, uint32_t l1Depth, uint64_t mmads,
                           uint64_t iters, uint64_t streamBytes, uint64_t fmapBytes, uint64_t weightBytes,
                           uint32_t esz) -> TimeEst {
        if (mmads == 0 || kL0 == 0) return {0, 0};
        double cubeRate = (esz == 4) ? cm.cubeRateFp32PerNs : cm.cubeRate16PerNs;
        double aBytes = (double)mmads * (double)posAlign * kL0 * esz;
        double bBytes = (double)mmads * (double)kL0 * sCo * esz;
        double macs = (double)mmads * (double)posAlign * kL0 * sCo;
        double mte1Ns = (aBytes + bBytes) / cm.mte1RateBperNs;
        double cubeNs = macs / cubeRate;
        double computeNs = ((l0aDepth == 2 && l0bDepth == 2)
                                ? (mte1Ns > cubeNs ? mte1Ns : cubeNs)
                                : (mte1Ns + cubeNs));
        computeNs += (double)mmads * cm.mmadFixedNs;
        double hbmNs = (double)(fmapBytes + weightBytes) / cm.loadRateBperNs;
        // With a single L1 slot the next chunk's GM->L1 copy cannot start until
        // the last Load3D of the current chunk, so the copy serialises with the
        // compute instead of overlapping it.  Charge that additively; otherwise
        // the search would keep picking depth-1 rings for their smaller
        // footprint and silently lose the overlap.
        double v = (l1Depth >= 2) ? (computeNs > hbmNs ? computeNs : hbmNs)
                                  : (computeNs + hbmNs);
        const double nIters = (double)(iters ? iters : 1);
        const double perIterCopyNs = (double)streamBytes / cm.loadRateBperNs / nIters;
        const double perIterComputeNs = computeNs / nIters;
        const uint32_t earlyL1 =
            (perIterCopyNs >= perIterComputeNs * cm.earlyL1CopyRatio) ? 1u : 0u;
        return {(uint64_t)v, earlyL1};
    };

    std::vector<uint32_t> cbDivs;
    std::vector<uint32_t> kL0Divs;
    auto divisors = [](uint32_t n, std::vector<uint32_t> &out) {
        out.clear();
        for (uint32_t d = 1; (uint64_t)d * d <= (uint64_t)n; ++d) {
            if (n % d == 0) {
                out.push_back(d);
                if (d != n / d) out.push_back(n / d);
            }
        }
        std::sort(out.begin(), out.end());
    };

    for (uint32_t doDim = 1; doDim <= t.dout && doDim <= coreNum; ++doDim) {
        if ((uint64_t)batch * doDim > coreNum) continue;
        uint32_t doPerCore = (t.dout + doDim - 1) / doDim;
        for (uint32_t hoDim = 1; hoDim <= coreNum; ++hoDim) {
            if ((uint64_t)batch * doDim * hoDim > coreNum) continue;
            uint32_t scm = ((totalM + hoDim - 1) / hoDim + (M0 - 1)) / M0 * M0;
            for (uint32_t nDim = 1; nDim <= n1Total; ++nDim) {
                if (n1Total % nDim != 0) continue;
                uint64_t blocks = (uint64_t)batch * doDim * hoDim * nDim;
                if (blocks > coreNum) continue;
                uint32_t sCo = t.coutAlign / nDim;
                uint64_t wholeWB = (uint64_t)t.cinAlign * t.kdKhKw * sCo * esize;
                uint32_t capFp = L0C_SLOT_FLOATS / sCo;
                capFp = capFp / M0 * M0;
                if (capFp < M0) continue;

                divisors(t.cinAlign, cbDivs);
                for (uint32_t cbi = 0; cbi < cbDivs.size(); ++cbi) {
                    uint32_t cb = cbDivs[cbi];
                    if (cb < t.c0 || (cb % t.c0) != 0) continue;
                    uint64_t wB = (uint64_t)cb * t.khkw * sCo * esize;
                    if (wB > l0bsize) continue;
                    const uint32_t kChunk = t.khkw * cb;
                    divisors(kChunk, kL0Divs);
                    for (uint32_t kli = 0; kli < kL0Divs.size(); ++kli) {
                        uint32_t kL0 = kL0Divs[kli];
                        if (kL0 < t.c0 || (kL0 % t.c0) != 0) continue;
                        uint64_t bB = (uint64_t)kL0 * sCo * esize;
                        if (bB > l0bsize) continue;
                        uint32_t l0bD = (2 * bB <= l0bsize) ? 2u : 1u;
                        uint32_t maxHo1 = (uint32_t)(l0asize / ((uint64_t)kL0 * esize));
                        maxHo1 = maxHo1 / M0 * M0;
                        if (maxHo1 < M0) continue;
                        uint32_t maxHo2 = (uint32_t)((l0asize / 2) / ((uint64_t)kL0 * esize));
                        maxHo2 = maxHo2 / M0 * M0;

                        for (uint32_t l0aDepth = 1; l0aDepth <= 2; ++l0aDepth) {
                            uint32_t maxHo = (l0aDepth == 1) ? maxHo1 : maxHo2;
                            if (maxHo < M0) continue;
                            uint32_t hoL0 = scm < capFp ? scm : capFp;
                            if (hoL0 > maxHo) hoL0 = maxHo;
                            hoL0 = hoL0 / M0 * M0;
                            if (hoL0 < M0) hoL0 = M0;
                            if (t.rowSafeM) {
                                uint32_t req = (hoL0 > t.wout ? hoL0 : t.wout);
                                req = (req + M0 - 1) / M0 * M0;
                                if (req <= capFp && req <= maxHo) hoL0 = req;
                            }
                            // The full tile maximises weight amortisation; the
                            // half tile can flip the L0 double buffer on and
                            // shortens the fmap window, so keep both.
                            for (uint32_t hs = 0; hs < 2; ++hs) {
                                uint32_t h = (hs == 0) ? hoL0 : (hoL0 / 2 / M0 * M0);
                                if (h < M0) continue;
                                uint32_t rRows = (h + t.wout - 1) / t.wout;
                                uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * t.sh + t.dh * (t.kh - 1) + 2;
                                if ((uint64_t)rows * t.win > 65535ull) continue;
                                uint64_t rowBytes = (uint64_t)rows * t.win * esize;
                                uint64_t sectors = (rowBytes + 31) / 32;
                                uint64_t fmapB = (uint64_t)cb * sectors * 32;
                                uint64_t mk = (scm + h - 1) / h;
                                // K is split by (kd, channel block): the dcur
                                // loop above already multiplies doPerCore, but
                                // each of its slices still streams all Kd
                                // weight slices and im2col windows.
                                uint64_t kk = (uint64_t)(t.cinAlign / cb) * t.kd;
                                uint64_t kItersK = kChunk / kL0;
                                uint64_t mmads = (uint64_t)doPerCore * mk * kk * kItersK;
                                uint64_t iters = (uint64_t)doPerCore * mk * kk;
                                uint64_t fmapTot = iters * fmapB;
                                uint64_t wTot = 0;
                                uint32_t fullW = 0;
                                uint32_t l1Depth = 0;
                                if (wholeWB + fmapB <= l1budgetC) {
                                    fullW = 1;
                                    wTot = wholeWB;
                                    l1Depth = (wholeWB + 2 * fmapB <= l1budgetC) ? 2u : 1u;
                                } else if (2 * (fmapB + wB) <= l1budgetC) {
                                    fullW = 0;
                                    wTot = iters * wB;
                                    l1Depth = 2;
                                } else if (fmapB + wB <= l1budgetC) {
                                    fullW = 0;
                                    wTot = iters * wB;
                                    l1Depth = 1;
                                } else {
                                    continue;
                                }
                                uint32_t posAlign = (h + M0 - 1) / M0 * M0;
                                // Bytes that actually stream per chunk: a
                                // resident (fullW) weight is loaded once, not
                                // once per chunk.
                                const uint64_t streamB = fullW ? fmapTot : (fmapTot + wTot);
                                const TimeEst te = estTimeNs(posAlign, sCo, kL0, l0aDepth, l0bD, l1Depth,
                                                             mmads, iters, streamB, fmapTot, wTot, esize);
                                cands.push_back({doDim, nDim, hoDim, cb, h, kL0, fullW,
                                                 (uint32_t)blocks, l0aDepth, l0bD, l1Depth,
                                                 fmapTot + wTot, iters, te.ns, te.earlyL1});
                            }
                        }
                    }
                }
            }
        }
    }

    Candidate best{};
    bool found = false;
    auto betterThan = [](const Candidate& a, const Candidate& b) {
        if (a.timeEst != b.timeEst) return a.timeEst < b.timeEst;
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        if (a.blocks != b.blocks) return a.blocks > b.blocks;
        if (a.fullW != b.fullW) return a.fullW > b.fullW;
        if (a.l0aDepth != b.l0aDepth) return a.l0aDepth > b.l0aDepth;
        if (a.l0bDepth != b.l0bDepth) return a.l0bDepth > b.l0bDepth;
        if (a.l1Depth != b.l1Depth) return a.l1Depth > b.l1Depth;
        if (a.kL0 != b.kL0) return a.kL0 > b.kL0;
        if (a.cb != b.cb) return a.cb > b.cb;
        return a.hoL0 > b.hoL0;
    };
    for (const auto& c : cands) {
        if (!found || betterThan(c, best)) {
            best = c;
            found = true;
        }
    }
    // The model cannot tell candidates within a couple of percent apart (its
    // rates are calibrated constants), so inside that band prefer the
    // configuration that keeps more of the cube cores busy.
    if (found) {
        const uint64_t band = best.timeEst + best.timeEst / 50;  // +2%
        for (const auto& c : cands) {
            if (c.timeEst > band) continue;
            if (c.blocks != best.blocks) {
                if (c.blocks > best.blocks) best = c;
            } else if (betterThan(c, best)) {
                best = c;
            }
        }
    }
    const uint64_t mTimeEst = found ? best.timeEst : 0;

    // ------------------------------------------------------------------
    // HW-mode candidates: per-core Ho x Wo rectangle on every Do slice.
    // The position tile is hoL0*woL0, so a chunk costs one fmap window plus one
    // full K sweep of the weight -- exactly like an M-mode chunk, but the
    // window is a 2D rectangle instead of flattened full rows.  That is what
    // lets a tile stay compact when Wo is much wider than the L0 tile.
    // ------------------------------------------------------------------
    struct HwCandidate {
        uint32_t doDim, nDim, hoDim, woDim, hoL0, woL0, cb, kL0, fullW;
        uint32_t l0aDepth, l0bDepth, l1Depth, blocks;
        uint64_t bytes, iters, timeEst;
        uint32_t earlyL1;
    };
    HwCandidate hwBest{};
    HwCandidate hwByte{};
    bool hwFound = false;
    bool hwByteFound = false;

    auto tryHw = [&](uint32_t doDim, uint32_t hoDim, uint32_t woDim, uint32_t nDim, uint32_t cb,
                     uint32_t hoL0, uint32_t woL0, uint32_t kL0, uint32_t fullW) {
        const uint32_t sCo = t.coutAlign / nDim;
        const uint32_t actualHo = (t.hout + hoDim - 1) / hoDim;
        const uint32_t actualWo = (t.wout + woDim - 1) / woDim;
        const uint32_t doPerCore = (t.dout + doDim - 1) / doDim;
        const uint32_t kChunk = t.khkw * cb;
        if (hoL0 == 0 || woL0 == 0 || kL0 == 0) return;
        if (hoL0 > actualHo || woL0 > actualWo) return;
        if ((kChunk % kL0) != 0 || (kL0 % t.c0) != 0) return;
        // Multi-Dn copy-out addresses each row as an aligned m tile: require
        // 16-aligned chunk widths and enough width on the last Wo core.
        if (woDim > 1 || woL0 != t.wout) {
            if ((woL0 % 16) != 0) return;
            uint32_t lastWo = t.wout - (woDim - 1) * actualWo;
            if (lastWo < woL0) return;
        }
        const uint64_t blocks = (uint64_t)batch * doDim * hoDim * woDim * nDim;
        const uint32_t tilePosAlign = ((hoL0 * woL0 + M0 - 1) / M0) * M0;
        if ((uint64_t)tilePosAlign * sCo > L0C_SLOT_FLOATS) return;
        const uint64_t aB = (uint64_t)tilePosAlign * kL0 * esize;
        const uint64_t bB = (uint64_t)kL0 * sCo * esize;
        if (aB > l0asize || bB > l0bsize) return;
        const uint32_t l0aDepth = (2 * aB <= l0asize) ? 2u : 1u;
        const uint32_t l0bDepth = (2 * bB <= l0bsize) ? 2u : 1u;

        // Largest 2D input window of a chunk (the kernel clips it further for
        // padding).  Every Dn2Nz / FMatrix field of the copy must fit.
        const uint32_t maxRows = (hoL0 - 1) * t.sh + t.dh * (t.kh - 1) + 1;
        const uint32_t maxCols = (woL0 - 1) * t.sw + t.dw * (t.kw - 1) + 1;
        if ((uint64_t)maxRows * maxCols > 65535ull) return;
        const uint64_t fmapElems =
            (uint64_t)cb * ((((uint64_t)(maxRows + 1) * maxCols + 16) + M0 - 1) / M0 * M0);
        // L1: kernel allocation, one fmap ring slot per depth and either the
        // resident whole weight or a weight ring of the same depth, plus bias.
        const uint64_t fmapSlotB = fmapElems * esize;
        const uint64_t wChunkB = (uint64_t)cb * t.khkw * sCo * esize;
        const uint64_t wholeWB = (uint64_t)t.cinAlign * t.kdKhKw * sCo * esize;
        const uint64_t biasB = ((uint64_t)(sCo + 16) * esize + 31) / 32 * 32 +
                               ((uint64_t)(sCo + 16) * 4 + 63) / 64 * 64;
        auto l1Fits = [&](uint32_t depth) {
            uint64_t wBytes = fullW ? wholeWB : (uint64_t)depth * wChunkB;
            return (uint64_t)depth * fmapSlotB + wBytes + biasB <= l1budgetC;
        };
        uint32_t l1Depth = 2;
        if (!l1Fits(2)) {
            l1Depth = 1;
            if (!l1Fits(1)) return;
        }

        const uint64_t chunks = (uint64_t)((actualHo + hoL0 - 1) / hoL0) *
                                ((actualWo + woL0 - 1) / woL0);
        const uint64_t kk = (uint64_t)(t.cinAlign / cb) * t.kd;
        const uint64_t iters = (uint64_t)doPerCore * chunks * kk;
        const uint64_t kItersK = kChunk / kL0;
        const uint64_t mmads = iters * kItersK;
        // 32B-sector charge for the per-row window copies (narrow W pays the
        // same number of sectors as a full 32B row).
        const uint64_t rowBytes = (uint64_t)maxCols * esize;
        const uint64_t sectors = (rowBytes + 31) / 32;
        const uint64_t fmapTot = (uint64_t)doPerCore * chunks * kk * cb * maxRows * sectors * 32;
        const uint64_t wTot = fullW ? wholeWB : iters * wChunkB;
        const uint64_t bytes = fmapTot + wTot;
        const uint64_t streamB = fullW ? fmapTot : (fmapTot + wTot);
        const TimeEst te = estTimeNs(tilePosAlign, sCo, kL0, l0aDepth, l0bDepth, l1Depth,
                                     mmads, iters, streamB, fmapTot, wTot, esize);
        const uint64_t tEst = te.ns;

        bool better = !hwFound || tEst < hwBest.timeEst;
        // Same 2% band as the M search: prefer more busy cores on near ties.
        if (hwFound && blocks > hwBest.blocks &&
            tEst <= hwBest.timeEst + hwBest.timeEst / 50) {
            better = true;
        }
        if (!better && tEst == hwBest.timeEst && bytes < hwBest.bytes) better = true;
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
            hwBest = {doDim, nDim, hoDim, woDim, hoL0, woL0, cb, kL0, fullW,
                      l0aDepth, l0bDepth, l1Depth, (uint32_t)blocks, bytes, iters, tEst, te.earlyL1};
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
            hwByte = {doDim, nDim, hoDim, woDim, hoL0, woL0, cb, kL0, fullW,
                      l0aDepth, l0bDepth, l1Depth, (uint32_t)blocks, bytes, iters, tEst, te.earlyL1};
            hwByteFound = true;
        }
    };

    {
        const uint32_t woDims[8] = {1, 2, 3, 4, 6, 8, 12, 16};
        const uint32_t woL0Steps[6] = {16, 32, 48, 64, 96, 128};
        divisors(t.cinAlign, cbDivs);
        for (uint32_t doDim = 1; doDim <= t.dout && (uint64_t)batch * doDim <= coreNum; ++doDim) {
            for (uint32_t hoDim = 1; (uint64_t)batch * doDim * hoDim <= coreNum; ++hoDim) {
                const uint32_t actualHo = (t.hout + hoDim - 1) / hoDim;
                for (uint32_t wi = 0; wi < 8; ++wi) {
                    const uint32_t woDim = woDims[wi];
                    if ((uint64_t)batch * doDim * hoDim * woDim > coreNum) break;
                    const uint32_t actualWo = (t.wout + woDim - 1) / woDim;
                    for (uint32_t nDim = 1; nDim <= n1Total; ++nDim) {
                        if (n1Total % nDim != 0) continue;
                        // Every block re-does its own share; a block count above
                        // the cube core count only wastes cores.
                        if ((uint64_t)batch * doDim * hoDim * woDim * nDim > coreNum) break;
                        const uint32_t sCo = t.coutAlign / nDim;
                        if (sCo < 16 || (sCo % 16) != 0) continue;
                        for (uint32_t cbi = 0; cbi < cbDivs.size(); ++cbi) {
                            const uint32_t cb = cbDivs[cbi];
                            if (cb < t.c0 || (cb % t.c0) != 0) continue;
                            const uint32_t kChunk = t.khkw * cb;
                            divisors(kChunk, kL0Divs);
                            for (uint32_t kli = 0; kli < kL0Divs.size(); ++kli) {
                                const uint32_t kL0 = kL0Divs[kli];
                                if (kL0 < t.c0 || (kL0 % t.c0) != 0) continue;
                                if ((uint64_t)kL0 * sCo * esize > l0bsize) continue;
                                // Position tile cap: one L0A tile and one L0C slot.
                                uint32_t capPos = (uint32_t)(l0asize / ((uint64_t)kL0 * esize));
                                uint32_t capPosC = (uint32_t)((uint64_t)L0C_SLOT_FLOATS / sCo);
                                if (capPosC < capPos) capPos = capPosC;
                                if (capPos < M0) continue;
                                uint32_t woCands[8];
                                uint32_t woCnt = 0;
                                for (uint32_t st = 0; st < 6; ++st) {
                                    if (woL0Steps[st] > actualWo) break;
                                    woCands[woCnt++] = woL0Steps[st];
                                }
                                woCands[woCnt++] = actualWo;
                                for (uint32_t wj = 0; wj < woCnt; ++wj) {
                                    const uint32_t woL0 = woCands[wj];
                                    if (woL0 == 0 || woL0 > actualWo) continue;
                                    if (woL0 < actualWo && (woL0 % 16) != 0) continue;
                                    if (wj > 0 && woL0 == woCands[wj - 1]) continue;
                                    uint32_t hoCap = capPos / woL0;
                                    if (hoCap == 0) continue;
                                    if (hoCap > actualHo) hoCap = actualHo;
                                    // L1 also caps how many input rows one
                                    // window may span: a very wide window
                                    // (large dilation) only fits with a short
                                    // tile.  Clamp the row count before the
                                    // candidate list is built, otherwise every
                                    // candidate above the cap is rejected and a
                                    // shape that HW could run is reported
                                    // unsupported.
                                    {
                                        const uint64_t maxColsFor =
                                            (uint64_t)(woL0 - 1) * t.sw + (uint64_t)t.dw * (t.kw - 1) + 1;
                                        const uint64_t budgetElems = (l1budgetC / esize) / cb;
                                        if (maxColsFor > 0 && budgetElems > 16) {
                                            uint32_t maxRowsL1 = (uint32_t)((budgetElems - 16) / maxColsFor);
                                            if (maxRowsL1 < 2) {
                                                maxRowsL1 = 1;
                                            } else {
                                                maxRowsL1 -= 1;  // the +1 slack row
                                            }
                                            const uint32_t haloRows = t.dh * (t.kh - 1) + 1;
                                            uint32_t hoL0L1 = 1;
                                            if (maxRowsL1 > haloRows) {
                                                hoL0L1 = (maxRowsL1 - haloRows) / t.sh + 1;
                                            }
                                            if (hoCap > hoL0L1) hoCap = hoL0L1;
                                        }
                                    }
                                    const uint32_t hoCands[2] = {hoCap, hoCap / 2};
                                    for (uint32_t hj = 0; hj < 2; ++hj) {
                                        const uint32_t hoL0 = hoCands[hj];
                                        if (hoL0 == 0) continue;
                                        if (hj > 0 && hoL0 == hoCands[0]) continue;
                                        for (uint32_t fullW = 0; fullW < 2; ++fullW) {
                                            tryHw(doDim, hoDim, woDim, nDim, cb, hoL0, woL0, kL0, fullW);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // The time model is better at finding structurally different winners than
    // at ranking near-ties, so use the traffic winner unless the time winner is
    // decisively (>10%) better.
    if (hwFound && hwByteFound && hwBest.timeEst * 100ull >= hwByte.timeEst * 90ull) {
        hwBest = hwByte;
    }

    // ------------------------------------------------------------------
    // M-mode vs HW-mode.  Both candidate sets are scored by the same per-core
    // time model, so the switch is: take HW only when it is faster on paper,
    // it fills the device, and the win is bigger than the model's noise.
    //   * HW needs >= 3/4 of the cube cores, otherwise its extra chunking is
    //     paid on a half-empty device;
    //   * 1x1x1 kernels have no im2col halo for HW to save, so demand 25%;
    //   * otherwise a 5% win is enough;
    //   * when M-mode has no capacity-valid tiling, HW is mandatory.
    // ------------------------------------------------------------------
    const uint32_t minBlocks = coreNum >= 4 ? (coreNum * 3 / 4) : 1;
    bool hwWin;
    if (!found) {
        hwWin = hwFound;
    } else if (t.kdKhKw <= 1) {
        hwWin = hwFound && hwBest.blocks >= minBlocks && mTimeEst > 0 &&
                hwBest.timeEst * 100ull <= mTimeEst * 75ull;
    } else {
        hwWin = hwFound && hwBest.blocks >= minBlocks &&
                hwBest.timeEst * 100ull <= mTimeEst * 95ull;
    }

    if (hwWin) {
        t.hwMode = 1;
        t.doDim = hwBest.doDim;
        t.nDim = hwBest.nDim;
        t.hoDim = hwBest.hoDim;
        t.woDim = hwBest.woDim;
        t.singleCoreDo = (t.dout + hwBest.doDim - 1) / hwBest.doDim;
        t.singleCoreCo = t.coutAlign / hwBest.nDim;
        t.singleCoreHo = (t.hout + hwBest.hoDim - 1) / hwBest.hoDim;
        t.singleCoreWo = (t.wout + hwBest.woDim - 1) / hwBest.woDim;
        t.singleCoreM = (uint32_t)((uint64_t)t.singleCoreHo * t.singleCoreWo);
        t.hoL0 = hwBest.hoL0;
        t.woL0 = hwBest.woL0;
        t.cb = hwBest.cb;
        t.kL0 = (hwBest.kL0 == (t.khkw * hwBest.cb)) ? 0u : hwBest.kL0;
        t.fullW = hwBest.fullW;
        t.l0aDepth = hwBest.l0aDepth;
        t.l0bDepth = hwBest.l0bDepth;
        t.l1Depth = hwBest.l1Depth;
        t.earlyL1 = hwBest.earlyL1;
        t.groupG = 1;
        t.rowSafeM = 0;
        t.minL1Bytes = fmapMin + wMin + biasMin;
        return t;
    }

    if (!found) {
        // Neither mode has a capacity-valid tiling.  Report the shape as
        // unsupported instead of launching a kernel with out-of-range buffers;
        // the plugin turns this into a TORCH_CHECK error.  The remaining fields
        // are filled with a harmless placeholder so the struct never carries
        // uninitialised values.
        t.nDim = 1;
        t.hoDim = 1;
        t.singleCoreCo = t.coutAlign;
        t.singleCoreHo = t.hout;
        t.singleCoreM = totalM;
        t.cb = t.c0;
        t.hoL0 = M0;
        t.kL0 = 0;
        t.fullW = 0;
        t.l0aDepth = 1;
        t.l0bDepth = 1;
        t.l1Depth = 1;
        t.hwMode = 0;
        t.woDim = 1;
        t.singleCoreWo = t.wout;
        t.woL0 = t.wout;
        t.groupG = 1;
        t.unsupported = 1u;
        t.unsupportedReason = (t.minL1Bytes > l1size) ? 1u : 2u;
        return t;
    }

    t.hwMode = 0;
    t.woDim = 1;
    t.singleCoreWo = t.wout;
    t.woL0 = t.wout;
    t.groupG = 1;
    t.fullW = best.fullW;
    t.l0aDepth = best.l0aDepth;
    t.l0bDepth = best.l0bDepth;
    t.l1Depth = best.l1Depth;
    t.earlyL1 = best.earlyL1;
    t.doDim = best.doDim;
    t.nDim = best.nDim;
    t.singleCoreDo = (t.dout + best.doDim - 1) / best.doDim;
    t.singleCoreCo = t.coutAlign / best.nDim;
    t.cb = best.cb;
    t.kL0 = best.kL0;
    t.hoDim = best.hoDim;
    t.singleCoreHo = (t.hout + best.hoDim - 1) / best.hoDim;
    t.singleCoreM = ((totalM + best.hoDim - 1) / best.hoDim + (M0 - 1)) / M0 * M0;
    t.hoL0 = best.hoL0;
    if (t.hoL0 > t.singleCoreM) t.hoL0 = t.singleCoreM;
    if (t.hoL0 < 16) t.hoL0 = 16;
    return t;
}

#endif // CONV3D_TILING_H
