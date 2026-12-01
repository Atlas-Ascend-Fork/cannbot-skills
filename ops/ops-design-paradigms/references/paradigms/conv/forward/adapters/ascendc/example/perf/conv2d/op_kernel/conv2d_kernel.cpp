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
 * \file conv2d_kernel.cpp
 * \brief Conv2D Cube kernel（性能版）
 *
 * 教学版（单缓冲 / 单一路径 tiling，逐条对应范式章节）见 ../../conv2d/op_kernel/conv2d_kernel.cpp。
 *
 * 数据流主线：
 *   GM --DataCopy(Dn2Nz)--> L1(NZ) --LoadData(Load3D, Im2Col)--> L0A
 *   weight --DataCopy(Dn2Nz)--> L1(NZ) --LoadData(Load2D)--> L0B
 *   L0A x L0B --Mmad(fp32 accum)--> L0C --Fixpipe(COLUMN_MAJOR)--> GM
 *   bias 由首个 Mmad 从 C2 BiasTable 置初值，y 由 Fixpipe 带 dtype 转换直接写出。
 *
 * 两种核间切分模式（由 host tiling 的代价模型选择）：
 *   M-mode ：blockDim = batch*nDim*hoDim，每核连续展平 M；
 *   HW-mode：blockDim = batch*nDim*hoDim*woDim，每核 Ho x Wo 矩形，
 *            chunk 为 2D（hoL0 x woL0）、fmap 按行取窗，消除展平 M 的跨行问题。
 *
 * 流水：L1 双槽（fmap/weight）、L0A/L0B 双缓冲、L0C 两半槽 ping-pong
 * （大 tile 时退化为单全槽）、权重全量驻留（fullW）/ 两 chunk 共享权重（groupG）。
 */

#include <algorithm>
#include <vector>
#include "kernel_operator.h"
#include "conv2d_tiling_data.h"
#include "conv2d_tiling.h"

using namespace AscendC;

namespace {
__aicore__ inline uint32_t CAup(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
}  // namespace

// ---------------------------------------------------------------------------
// Cube kernel (fp32 compute, Tout output)
// ---------------------------------------------------------------------------
template <typename Tin>
class Conv2DKernel {
public:
    __aicore__ inline Conv2DKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y, const Conv2DTiling &tiling)
    {
        tiling_ = &tiling;
        // fp32 stays on the native (non-HF32) cube path: HF32 rounds L0A/L0B to
        // a 10-bit mantissa and measurably breaks the fp32 accuracy gate
        // (MERE ~2e-3 vs the 1.2e-4 limit) on 4 of the 7 fp32 bench cases, so
        // the 2-6x speed it buys is not usable.
        uint32_t blockIdx = GetBlockIdx();
        c0_ = 32 / sizeof(Tin);
        cb_ = tiling_->cb;
        hwMode_ = tiling_->hwMode != 0;
        coreActive_ = true;
        // Defensive: the plugin rejects unsupported shapes before launch.  If a
        // tiling flagged unsupported ever reaches the device, every buffer size
        // below would be derived from a configuration that does not fit L0.
        if (tiling_->unsupported != 0) {
            coreActive_ = false;
            return;
        }

        if (hwMode_) {
            uint32_t nxhxw = tiling_->nDim * tiling_->hoDim * tiling_->woDim;
            if (nxhxw == 0 || blockIdx >= nxhxw * tiling_->batch) {
                coreActive_ = false;
                return;
            }
            batchIdx_ = blockIdx / nxhxw;
            uint32_t rem = blockIdx % nxhxw;
            nIdx_ = rem / (tiling_->hoDim * tiling_->woDim);
            rem = rem % (tiling_->hoDim * tiling_->woDim);
            hoIdx_ = rem / tiling_->woDim;
            woIdx_ = rem % tiling_->woDim;

            singleCoreCo_ = tiling_->singleCoreCo;
            nStart_ = nIdx_ * singleCoreCo_;
            hoIdxStart_ = hoIdx_ * tiling_->singleCoreHo;
            if (hoIdxStart_ >= tiling_->hout) {
                coreActive_ = false;
                return;
            }
            actualHo_ = tiling_->singleCoreHo;
            if (hoIdxStart_ + actualHo_ > tiling_->hout) {
                actualHo_ = tiling_->hout - hoIdxStart_;
            }
            woIdxStart_ = woIdx_ * tiling_->singleCoreWo;
            if (woIdxStart_ >= tiling_->wout) {
                coreActive_ = false;
                return;
            }
            actualWo_ = tiling_->singleCoreWo;
            if (woIdxStart_ + actualWo_ > tiling_->wout) {
                actualWo_ = tiling_->wout - woIdxStart_;
            }
            totalM_ = actualHo_ * actualWo_;
            actualM_ = totalM_;
            hoL0_ = tiling_->hoL0 ? tiling_->hoL0 : actualHo_;
            if (hoL0_ > actualHo_) hoL0_ = actualHo_;
            woL0_ = tiling_->woL0 ? tiling_->woL0 : actualWo_;
            if (woL0_ > actualWo_) woL0_ = actualWo_;
        } else {
            uint32_t nxm = tiling_->nDim * tiling_->hoDim;
            batchIdx_ = blockIdx / nxm;
            rem_ = blockIdx % nxm;
            nIdx_ = rem_ / tiling_->hoDim;
            mIdx_ = rem_ % tiling_->hoDim;

            singleCoreCo_ = tiling_->singleCoreCo;
            nStart_ = nIdx_ * singleCoreCo_;
            totalM_ = tiling_->hout * tiling_->wout;
            mIdxStart_ = mIdx_ * tiling_->singleCoreM;
            if (mIdxStart_ >= totalM_) {
                coreActive_ = false;
                return;
            }
            actualM_ = tiling_->singleCoreM;
            if (mIdxStart_ + actualM_ > totalM_) actualM_ = totalM_ - mIdxStart_;

            hoL0_ = tiling_->hoL0;
            if (hoL0_ > actualM_) hoL0_ = actualM_;
        }
        if (singleCoreCo_ == 0 || cb_ == 0) {
            coreActive_ = false;
            return;
        }
        // N tail: the last N core may own fewer real output channels than the
        // aligned per-core slice.  Use the real count for GM reads/writes; the
        // aligned tail of L0B/L0C is ignored by Fixpipe.nSize.
        actualCo_ = singleCoreCo_;
        if (nStart_ + actualCo_ > tiling_->cout) {
            actualCo_ = (nStart_ < tiling_->cout) ? (tiling_->cout - nStart_) : 0;
        }
        if (actualCo_ == 0) {
            coreActive_ = false;
            return;
        }
        // Accumulator tile sizing.  Two half-L0C slots (each <= 32768 fp32) let
        // Fixpipe of chunk i overlap Mmad of i+1.  A chunk that needs more than
        // half of L0C instead uses ONE full-L0C slot (<= 65536 fp32): bigger
        // MxN raises the L1->L0 arithmetic intensity, which is what drags
        // compute-bound 3x3/5x5 shapes down when MTE1 cannot be hidden.
        {
            uint32_t tilePos = hwMode_ ? (hoL0_ * woL0_) : hoL0_;
            uint32_t l0cFloats = ((uint64_t)CAup(tilePos, M0) * singleCoreCo_ > L0C_SLOT_FLOATS)
                                     ? L0C_FULL_FLOATS
                                     : L0C_SLOT_FLOATS;
            singleL0cSlot_ = (l0cFloats == L0C_FULL_FLOATS);
            uint32_t maxHoFp = (singleCoreCo_ ? (l0cFloats / singleCoreCo_) : M0);
            maxHoFp = maxHoFp / M0 * M0;
            if (maxHoFp < M0) maxHoFp = M0;
            if (tilePos > maxHoFp) {
                // Shrink the chunk to fit one L0C slot.
                if (hwMode_) {
                    hoL0_ = maxHoFp / woL0_;
                    if (hoL0_ == 0) hoL0_ = 1;
                } else {
                    hoL0_ = maxHoFp;
                }
            }
        }
        rowSafeM_ = tiling_->rowSafeM;
        l1Depth_ = tiling_->l1Depth ? tiling_->l1Depth : 1;

        xGm_.SetGlobalBuffer((__gm__ Tin *)x);
        wGm_.SetGlobalBuffer((__gm__ Tin *)w);
        fGm_.SetGlobalBuffer((__gm__ Tin *)y);
        // Bias is supplied fp32 (zero-padded to coutAlign by the host); this core
        // reads its singleCoreCo slice and feeds it to the C2 BiasTable.
        biasGm_.SetGlobalBuffer((__gm__ Tin *)bias + nStart_);

        // L1 fmap buffer size (bytes) for the largest chunk of this core.
        uint32_t fmapElems;
        if (hwMode_) {
            // Largest 2D input window of a chunk (padding clipping only shrinks it).
            uint32_t maxRows = (hoL0_ - 1) * tiling_->sh + tiling_->dh * (tiling_->kh - 1) + 1;
            uint32_t maxCols = (woL0_ - 1) * tiling_->sw + tiling_->dw * (tiling_->kw - 1) + 1;
            // +1 row / +16 positions of slack: Load3D aligns mExtension to 16.
            fmapElems = cb_ * CAup((maxRows + 1) * maxCols + 16, M0);
        } else {
            uint32_t rRows = (hoL0_ + tiling_->wout - 1) / tiling_->wout;  // output rows spanned
            uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * tiling_->sh
                            + tiling_->dh * (tiling_->kh - 1) + 1 + 1;      // +1 safety
            if (rows < 2) rows = 2;
            fmapElems = cb_ * CAup(rows * tiling_->win, M0);
        }
        uint32_t n1PerCore = singleCoreCo_ / N0;
        uint32_t wElems = (cb_ / c0_) * tiling_->khkw * n1PerCore * N0 * c0_;
        if (fmapElems < 256) fmapElems = 256;
        if (wElems < 256) wElems = 256;

        fmapElems_ = fmapElems;
        wElems_ = wElems;
        fmapBytes_ = fmapElems * sizeof(Tin);
        wBytes_ = wElems * sizeof(Tin);
        if (fmapBytes_ < 32) fmapBytes_ = 32;
        if (wBytes_ < 32) wBytes_ = 32;
        pipe_.InitBuffer(bufAL1_, l1Depth_ * fmapElems * sizeof(Tin));
        al1_ = bufAL1_.Get<Tin>();
        if (tiling_->fullW) {
            // Whole per-core weight resident in L1: c1 slabs of wElems each.
            slabElems_ = wElems;
            uint32_t wResElems = (tiling_->cinAlign / cb_) * wElems;
            pipe_.InitBuffer(bufWFull_, wResElems * sizeof(Tin));
            wFull_ = bufWFull_.Get<Tin>();
        } else {
            pipe_.InitBuffer(bufBL1_, l1Depth_ * wElems * sizeof(Tin));
            bl1_ = bufBL1_.Get<Tin>();
        }

        l0aDepth_ = tiling_->l0aDepth ? tiling_->l0aDepth : 1;
        l0bDepth_ = tiling_->l0bDepth ? tiling_->l0bDepth : 1;
        // K per Mmad: the full (channel-block x taps) K unless the tiling splits it.
        uint32_t kChunk = tiling_->khkw * cb_;
        kL0_ = tiling_->kL0 ? tiling_->kL0 : kChunk;
        if (kL0_ > kChunk) kL0_ = kChunk;
        if ((kL0_ % c0_) != 0 || (kChunk % kL0_) != 0) kL0_ = kChunk;
        // curMAlign can exceed the nominal chunk for a tail chunk; size each L0A
        // slot by the aligned chunk footprint.
        uint32_t tilePosAlign = CAup(hwMode_ ? (hoL0_ * woL0_) : hoL0_, M0);
        l0aElems_ = tilePosAlign * kL0_;
        l0bElems_ = kL0_ * n1PerCore * N0;
        pipe_.InitBuffer(bufAL0_, l0aDepth_ * l0aElems_ * sizeof(Tin));
        pipe_.InitBuffer(bufBL0_, l0bDepth_ * l0bElems_ * sizeof(Tin));
        al0All_ = bufAL0_.Get<Tin>();
        bl0All_ = bufBL0_.Get<Tin>();
        // Two L0C accumulators, each sized to this kernel's chunk x N slice, so
        // Fixpipe of chunk i overlaps Mmad of i+1 (tiling keeps m*n <= 32768).
        {
            uint32_t slotElems = tilePosAlign * singleCoreCo_;
            uint32_t slots = 2;
            if (singleL0cSlot_) {
                slots = 1;
                if (slotElems > L0C_FULL_FLOATS) slotElems = L0C_FULL_FLOATS;
            } else if (slotElems > L0C_SLOT_FLOATS) {
                slotElems = L0C_SLOT_FLOATS;
            }
            if (slotElems < 1024) slotElems = 1024;
            pipe_.InitBuffer(qCL0_, slots, slotElems * sizeof(float));
        }
        pipe_.InitBuffer(qBiasL1_, 1, CAup((singleCoreCo_ + 16) * sizeof(Tin), 32));
        pipe_.InitBuffer(qBiasBT_, 1, CAup((singleCoreCo_ + 16) * sizeof(float), 64));
    }

    // Issue the GM->L1 copies for one K chunk (M-mode).  Kept as a member
    // function (not a lambda) because the device compiler does not support
    // capturing lambdas that build Dn2NzParams / index GlobalTensors.
    __aicore__ inline void LoadL1Chunk(uint32_t ccb, uint32_t l1Slot, uint32_t curHiLoad,
                                       uint32_t hiLoadStart, bool fullyPadded, uint32_t n1PerCore)
    {
        uint32_t validCh = tiling_->cin - ccb * cb_;
        if (validCh > cb_) validCh = cb_;
        if (!fullyPadded) {
            Dn2NzParams p;
            p.dnNum = 1;
            p.nValue = (uint16_t)(curHiLoad * tiling_->win);
            p.dValue = (uint16_t)validCh;
            p.srcDnMatrixStride = 0;
            p.srcDValue = tiling_->hin * tiling_->win;
            p.dstNzC0Stride = (uint16_t)(curHiLoad * tiling_->win);
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 0;
            uint64_t base = (uint64_t)batchIdx_ * tiling_->cin * tiling_->hin * tiling_->win
                            + (uint64_t)ccb * cb_ * tiling_->hin * tiling_->win
                            + (uint64_t)hiLoadStart * tiling_->win;
            DataCopy(al1_[l1Slot * fmapElems_], xGm_[base], p);
        }
        if (!tiling_->fullW) {
            LoadWeightChunk(ccb, l1Slot, validCh, n1PerCore);
        }
    }

    // HW-mode fmap window: rows [hiLoadStart, +curHiLoad) x cols
    // [wiLoadStart, +curWi).  When the window is a full input row a single Dn
    // suffices; otherwise each H row is one Dn (GM row stride = win).
    __aicore__ inline void LoadFmapWindow(uint32_t ccb, uint32_t l1Slot, uint32_t curHiLoad,
                                          uint32_t hiLoadStart, uint32_t curWi, uint32_t wiLoadStart,
                                          bool fullyPadded)
    {
        uint32_t validCh = tiling_->cin - ccb * cb_;
        if (validCh > cb_) validCh = cb_;
        if (fullyPadded) return;
        Dn2NzParams p;
        p.dValue = (uint16_t)validCh;
        p.srcDValue = tiling_->hin * tiling_->win;
        p.dstNzC0Stride = (uint16_t)(curHiLoad * curWi);
        p.dstNzNStride = 1;
        if (curWi == tiling_->win) {
            p.dnNum = 1;
            p.nValue = (uint16_t)(curHiLoad * curWi);
            p.srcDnMatrixStride = 0;
            p.dstNzMatrixStride = 0;
        } else {
            p.dnNum = (uint16_t)curHiLoad;
            p.nValue = (uint16_t)curWi;
            p.srcDnMatrixStride = (uint16_t)tiling_->win;
            p.dstNzMatrixStride = curWi * c0_;
        }
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cin * tiling_->hin * tiling_->win
                        + (uint64_t)ccb * cb_ * tiling_->hin * tiling_->win
                        + (uint64_t)hiLoadStart * tiling_->win + wiLoadStart;
        DataCopy(al1_[l1Slot * fmapElems_], xGm_[base], p);
    }

    // Per-core N slice weight chunk: [cb][Kh*Kw] -> NZ matching Load3D's (kpos,ic) K order.
    __aicore__ inline void LoadWeightChunk(uint32_t ccb, uint32_t l1Slot, uint32_t validCh, uint32_t n1PerCore)
    {
        Dn2NzParams p;
        p.dnNum = (uint16_t)actualCo_;
        p.nValue = (uint16_t)tiling_->khkw;
        p.dValue = (uint16_t)validCh;
        p.srcDnMatrixStride = tiling_->cin * tiling_->khkw;
        p.srcDValue = tiling_->khkw;
        p.dstNzC0Stride = (uint16_t)(tiling_->khkw * n1PerCore * N0);
        p.dstNzNStride = (uint16_t)(n1PerCore * N0);
        p.dstNzMatrixStride = c0_;
        uint64_t base = (uint64_t)nStart_ * tiling_->cin * tiling_->khkw
                        + (uint64_t)ccb * cb_ * tiling_->khkw;
        DataCopy(bl1_[l1Slot * wElems_], wGm_[base], p);
    }

    __aicore__ inline void Process()
    {
        if (!coreActive_ || actualM_ == 0) {
            return;
        }
        if (hwMode_) {
            if (tiling_->groupG == 2 && tiling_->fullW == 0) {
                ProcessHWGrouped();
            } else {
                ProcessHW();
            }
        } else {
            ProcessM();
        }
    }

    __aicore__ inline void ProcessM()
    {
        uint32_t c1 = tiling_->cinAlign / cb_;
        uint32_t n1PerCore = singleCoreCo_ / N0;
        uint32_t kChunk = tiling_->khkw * cb_;
        uint32_t kStep = kChunk / c0_;
        uint32_t kIters = kChunk / kL0_;   // kL0_ == kChunk when the tiling does not split K

        PrepareBiasAndWeight(c1, n1PerCore);

        // Reserve event IDs through TPipe so they cannot collide with the IDs
        // TQue (qBiasL1_/qBiasBT_/qCL0_) allocates for its own EnQue/DeQue.
        event_t evL1Ready[2];
        event_t evL1Free[2];
        event_t evAM[2];
        event_t evBM[2];
        event_t evMA[2];
        event_t evMB[2];
        AllocEvents(evL1Ready, evL1Free, evAM, evBM, evMA, evMB);

        // Ring of L1 slots carried across M chunks; c1 chunks per M chunk.
        uint32_t l1Phase = 0;

        uint32_t mOff = 0;
        while (mOff < actualM_) {
            uint32_t mStart = mIdxStart_ + mOff;
            uint32_t curM = hoL0_;
            if (mOff + curM > actualM_) curM = actualM_ - mOff;

            // Row-safe M mode: with stride > 1 and Wout not a multiple of 16,
            // a chunk that starts mid-row and crosses rows is mis-decoded by
            // Load3D (mStartPt + stride + repeat).  Make every row-crossing
            // chunk start at column 0; a shorter first chunk only finishes the
            // current row.  This is a shape-property rule, not a shape special case.
            if (rowSafeM_ != 0) {
                uint32_t col = mStart % tiling_->wout;
                if (col != 0) {
                    uint32_t rowRemain = tiling_->wout - col;
                    if (curM > rowRemain) curM = rowRemain;
                } else {
                    uint32_t rows = curM / tiling_->wout;
                    curM = (rows > 0) ? rows * tiling_->wout
                                      : (curM > tiling_->wout ? tiling_->wout : curM);
                }
                if (curM == 0) curM = 1;
            }
            uint32_t curMAlign = CAup(curM, M0);

            uint32_t ro = mStart / tiling_->wout;
            uint32_t ro2 = (mStart + curM - 1) / tiling_->wout;
            uint32_t hiS = ro * tiling_->sh;
            uint32_t hiE = ro2 * tiling_->sh + tiling_->dh * (tiling_->kh - 1);
            uint32_t realLast = tiling_->pt + tiling_->hin - 1;
            uint32_t padTopL1 = (hiS < tiling_->pt) ? (tiling_->pt - hiS) : 0;
            uint32_t realFirst = (hiS < tiling_->pt) ? tiling_->pt : hiS;
            uint32_t realEnd = (hiE < realLast) ? hiE : realLast;

            bool fullyPadded = (realEnd < realFirst);
            uint32_t curHiLoad = fullyPadded ? 1u : (realEnd - realFirst + 1);
            uint32_t hiLoadStart = fullyPadded ? 0u : (realFirst - tiling_->pt);
            uint32_t curPadTop = fullyPadded ? 0u : padTopL1;

            uint32_t loadMExt = (rowSafeM_ != 0) ? curM : curMAlign;
            uint64_t xmTmp = ((uint64_t)loadMExt << 16) |
                             ((uint64_t)(mStart % tiling_->wout) << 48);

            uint64_t xm = (uint64_t)kChunk | ((uint64_t)0 << 32) | xmTmp;
            uint64_t xt = (uint64_t)tiling_->sw | ((uint64_t)tiling_->sh << 6) |
                          ((uint64_t)tiling_->kw << 12) | ((uint64_t)tiling_->kh << 20) |
                          ((uint64_t)tiling_->dw << 28) | ((uint64_t)tiling_->dh << 36) |
                          ((uint64_t)cb_ << 48);
            Load3DBitModeParam param3d;
            param3d.SetConfig0(xm);
            param3d.SetConfig1(xt);
            Load2DBitModeParam param2d;
            param2d.SetMStartPosition(0);
            param2d.SetKStartPosition(0);
            param2d.SetMStep((uint16_t)n1PerCore);
            param2d.SetKStep((uint16_t)kStep);
            param2d.SetSrcStride((int32_t)n1PerCore);
            param2d.SetDstStride((uint16_t)n1PerCore);
            param2d.SetIfTranspose(false);

            uint32_t l1Slot0 = l1Phase % l1Depth_;
            // Only a fully-padded M chunk needs a zero A tile.  Dn2Nz zero-fills
            // the partial C0 tail of a normal chunk, and Load3D never reads past
            // the rows actually loaded into L1.  Zero all L1 fmap slots here.
            if (fullyPadded) {
                PipeBarrier<PIPE_ALL>();
                InitConstValueParams<Tin> ivpF(1, (uint16_t)(l1Depth_ * fmapBytes_ / 32), 0, (Tin)0);
                InitConstValue<Tin>(al1_, ivpF);
                PipeBarrier<PIPE_ALL>();
            }
            WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot0]);
            uint8_t padList[4] = {(uint8_t)tiling_->pl, (uint8_t)tiling_->pr,
                                  (uint8_t)curPadTop, (uint8_t)255};
            Load3DSetFMatrixCal(curHiLoad, tiling_->win, padList);
            Load3DSetPaddingCal((float)0);
            LoadDataRepeatParamWithStride rp(0, 1, 0, (uint16_t)(curMAlign / M0));
            SetLoadDataRepeatWithStride(rp);

            LoadL1Chunk(0, l1Slot0, curHiLoad, hiLoadStart, fullyPadded, n1PerCore);
            SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot0]);

            LocalTensor<float> cL0 = qCL0_.AllocTensor<float>();

            // K inside one channel block is fed to Mmad in kL0-sized steps.  With
            // kIters == 1 (kL0 == kChunk) this degenerates to the original
            // single-Mmad-per-block pipeline; kIters > 1 is what makes shapes
            // with a large Kh*Kw (a K chunk bigger than L0A/L0B can hold) runnable.
            for (uint32_t ccb = 0; ccb < c1; ++ccb) {
                uint32_t l1Slot = (l1Phase + ccb) % l1Depth_;
                WaitFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot]);

                for (uint32_t ki = 0; ki < kIters; ++ki) {
                    uint32_t kStart = ki * kL0_;
                    // L0A/L0B ping-pong advances per Mmad, not per channel block.
                    uint32_t phase = ccb * kIters + ki;
                    uint32_t slotA = phase % l0aDepth_;
                    uint32_t slotB = phase % l0bDepth_;
                    event_t evA = evAM[slotA];
                    event_t evB = evBM[slotB];
                    event_t evMAId = evMA[slotA];
                    event_t evMBId = evMB[slotB];
                    LocalTensor<Tin> a = al0All_[slotA * l0aElems_];
                    LocalTensor<Tin> b = bl0All_[slotB * l0bElems_];

                    // Partial-K: advance both the im2col start point (L0A) and the
                    // weight K start (L0B).  Skipped when kIters == 1 so the
                    // instruction parameters stay bit-identical to the old path.
                    Load3DBitModeParam p3 = param3d;
                    Load2DBitModeParam p2 = param2d;
                    if (kIters > 1) {
                        p3.SetConfig0((uint64_t)kL0_ | ((uint64_t)kStart << 32) | xmTmp);
                        p2.SetKStartPosition((uint32_t)(kStart / c0_));
                        p2.SetKStep((uint16_t)(kL0_ / c0_));
                    }

                    WaitFlag<HardEvent::M_MTE1>(evMAId);
                    WaitFlag<HardEvent::M_MTE1>(evMBId);
                    LoadData<TPosition::A2, TPosition::A1, Tin>(a, al1_[l1Slot * fmapElems_], p3);
                    if (tiling_->fullW) {
                        LoadData<TPosition::B2, TPosition::B1, Tin>(b, wFull_[ccb * slabElems_], p2);
                    } else {
                        LoadData<TPosition::B2, TPosition::B1, Tin>(b, bl1_[l1Slot * wElems_], p2);
                    }
                    // The L1 slot may only be recycled once the LAST K step of this
                    // channel block has been issued to MTE1.
                    if (ki + 1 == kIters) {
                        SetFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot]);
                        if (ccb + 1 < c1) {
                            uint32_t nextL1 = (l1Phase + ccb + 1) % l1Depth_;
                            WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                            LoadL1Chunk(ccb + 1, nextL1, curHiLoad, hiLoadStart, fullyPadded, n1PerCore);
                            SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                        }
                    }
                    SetFlag<HardEvent::MTE1_M>(evA);
                    SetFlag<HardEvent::MTE1_M>(evB);

                    WaitFlag<HardEvent::MTE1_M>(evA);
                    WaitFlag<HardEvent::MTE1_M>(evB);
                    MmadParams mp;
                    mp.m = curMAlign;
                    mp.n = singleCoreCo_;
                    mp.k = kL0_;
                    mp.unitFlag = (ccb == c1 - 1 && ki + 1 == kIters) ? 3 : 2;
                    mp.cmatrixInitVal = false;
                    mp.cmatrixSource = (ccb == 0 && ki == 0);
                    Mmad(cL0, a, b, mp);
                    SetFlag<HardEvent::M_MTE1>(evMAId);
                    SetFlag<HardEvent::M_MTE1>(evMBId);
                }
            }
            l1Phase = (l1Phase + c1) % l1Depth_;
            qCL0_.EnQue(cL0);
            CopyOut(curM, curMAlign, mStart);
            mOff += curM;
        }
    }

    // HW-mode: per-core Ho x Wo rectangle, 2D chunks (hoL0 x woL0).  The fmap
    // window of each chunk is loaded independently (per-row Dn when the window
    // is narrower than a full input row); padding is clipped so the hardware's
    // derived Wo equals the chunk width exactly.
    __aicore__ inline void ProcessHW()
    {
        uint32_t c1 = tiling_->cinAlign / cb_;
        uint32_t n1PerCore = singleCoreCo_ / N0;
        uint32_t kChunk = tiling_->khkw * cb_;
        uint32_t kStep = kChunk / c0_;

        PrepareBiasAndWeight(c1, n1PerCore);

        event_t evL1Ready[2];
        event_t evL1Free[2];
        event_t evAM[2];
        event_t evBM[2];
        event_t evMA[2];
        event_t evMB[2];
        AllocEvents(evL1Ready, evL1Free, evAM, evBM, evMA, evMB);

        uint32_t l1Phase = 0;
        l0Phase_ = 0;

        for (uint32_t hoOff = 0; hoOff < actualHo_; hoOff += hoL0_) {
            uint32_t curHo = hoL0_;
            if (hoOff + curHo > actualHo_) curHo = actualHo_ - hoOff;
            uint32_t hoStart = hoIdxStart_ + hoOff;
            uint32_t hoEnd = hoStart + curHo - 1;
            uint32_t hiS = hoStart * tiling_->sh;
            uint32_t hiE = hoEnd * tiling_->sh + tiling_->dh * (tiling_->kh - 1);
            uint32_t realLast = tiling_->pt + tiling_->hin - 1;
            uint32_t padTopL1 = (hiS < tiling_->pt) ? (tiling_->pt - hiS) : 0;
            uint32_t realFirst = (hiS < tiling_->pt) ? tiling_->pt : hiS;
            uint32_t realEnd = (hiE < realLast) ? hiE : realLast;
            bool fullyPaddedH = (realEnd < realFirst);
            uint32_t curHiLoad = fullyPaddedH ? 1u : (realEnd - realFirst + 1);
            uint32_t hiLoadStart = fullyPaddedH ? 0u : (realFirst - tiling_->pt);
            uint32_t curPadTop = fullyPaddedH ? 0u : padTopL1;

            for (uint32_t woOff = 0; woOff < actualWo_;) {
                // Keep every non-full-width chunk 16-aligned: when the tail is
                // shorter than woL0, start it woL0 before the end so it overlaps
                // the previous chunk by a few columns (idempotent recompute).
                uint32_t curWo = woL0_;
                uint32_t woChunkStart = woOff;
                if (woChunkStart + curWo > actualWo_) {
                    if (actualWo_ >= curWo) {
                        woChunkStart = actualWo_ - curWo;
                    } else {
                        curWo = actualWo_ - woChunkStart;
                    }
                }
                woOff = woChunkStart + curWo;
                uint32_t woStart = woIdxStart_ + woChunkStart;
                uint32_t woEnd = woStart + curWo - 1;
                uint32_t wiS = woStart * tiling_->sw;
                uint32_t wiE = woEnd * tiling_->sw + tiling_->dw * (tiling_->kw - 1);
                uint32_t padLeftL1 = 0;
                uint32_t padRightL1 = 0;
                uint32_t wiLoadStart = 0;
                uint32_t wiTotal = wiE - wiS + 1;
                uint32_t curWi = wiTotal;
                if (wiS < tiling_->pl) {
                    padLeftL1 = tiling_->pl - wiS;
                    curWi -= padLeftL1;
                    wiLoadStart = 0;
                } else {
                    wiLoadStart = wiS - tiling_->pl;
                }
                if (wiE >= tiling_->win + tiling_->pl) {
                    padRightL1 = wiE - (tiling_->win + tiling_->pl) + 1;
                    curWi -= padRightL1;
                }
                bool fullyPaddedW = (wiE < tiling_->pl) || (wiS >= tiling_->win + tiling_->pl) ||
                                    (curWi == 0);
                bool fullyPadded = fullyPaddedH || fullyPaddedW;
                if (curWi == 0) curWi = 1;

                uint32_t curM = curHo * curWo;
                uint32_t curMAlign = CAup(curM, M0);
                uint64_t xm = (uint64_t)kChunk | ((uint64_t)0 << 32) |
                              ((uint64_t)curMAlign << 16);  // posM = 0: window starts at this chunk
                uint64_t xt = (uint64_t)tiling_->sw | ((uint64_t)tiling_->sh << 6) |
                              ((uint64_t)tiling_->kw << 12) | ((uint64_t)tiling_->kh << 20) |
                              ((uint64_t)tiling_->dw << 28) | ((uint64_t)tiling_->dh << 36) |
                              ((uint64_t)cb_ << 48);
                Load3DBitModeParam param3d;
                param3d.SetConfig0(xm);
                param3d.SetConfig1(xt);
                Load2DBitModeParam param2d;
                param2d.SetMStartPosition(0);
                param2d.SetKStartPosition(0);
                param2d.SetMStep((uint16_t)n1PerCore);
                param2d.SetKStep((uint16_t)kStep);
                param2d.SetSrcStride((int32_t)n1PerCore);
                param2d.SetDstStride((uint16_t)n1PerCore);
                param2d.SetIfTranspose(false);

                uint32_t l1Slot0 = l1Phase % l1Depth_;
                if (fullyPadded) {
                    PipeBarrier<PIPE_ALL>();
                    InitConstValueParams<Tin> ivpF(1, (uint16_t)(l1Depth_ * fmapBytes_ / 32), 0, (Tin)0);
                    InitConstValue<Tin>(al1_, ivpF);
                    PipeBarrier<PIPE_ALL>();
                }
                WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot0]);
                uint8_t padList[4] = {(uint8_t)padLeftL1, (uint8_t)padRightL1,
                                      (uint8_t)curPadTop, (uint8_t)255};
                Load3DSetFMatrixCal(curHiLoad, curWi, padList);
                Load3DSetPaddingCal((float)0);
                LoadDataRepeatParamWithStride rp(0, 1, 0, (uint16_t)(curMAlign / M0));
                SetLoadDataRepeatWithStride(rp);

                LoadFmapWindow(0, l1Slot0, curHiLoad, hiLoadStart, curWi, wiLoadStart, fullyPadded);
                if (!tiling_->fullW) {
                    uint32_t validCh = tiling_->cin;
                    if (validCh > cb_) validCh = cb_;
                    LoadWeightChunk(0, l1Slot0, validCh, n1PerCore);
                }
                SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot0]);

                LocalTensor<float> cL0 = qCL0_.AllocTensor<float>();

                const uint32_t kL0 = kL0_;
                uint32_t kIters = kChunk / kL0;

                for (uint32_t ccb = 0; ccb < c1; ++ccb) {
                    uint32_t l1Slot = (l1Phase + ccb) % l1Depth_;
                    WaitFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot]);
                    for (uint32_t ki = 0; ki < kIters; ++ki) {
                        uint32_t kStart = ki * kL0;
                        uint32_t curK = kL0;
                        uint32_t slotA = l0Phase_ % l0aDepth_;
                        uint32_t slotB = l0Phase_ % l0bDepth_;
                        event_t evA = evAM[slotA];
                        event_t evB = evBM[slotB];
                        event_t evMAId = evMA[slotA];
                        event_t evMBId = evMB[slotB];
                        LocalTensor<Tin> a = al0All_[slotA * l0aElems_];
                        LocalTensor<Tin> b = bl0All_[slotB * l0bElems_];

                        // Partial-K chunk: advance both the im2col start point
                        // (L0A) and the weight K start (L0B).
                        if (kIters > 1) {
                            Load3DBitModeParam p3;
                            p3.SetConfig0((uint64_t)curK | ((uint64_t)kStart << 32) |
                                          ((uint64_t)curMAlign << 16));
                            p3.SetConfig1(xt);
                            param3d = p3;
                            param2d.SetKStartPosition((uint32_t)(kStart / c0_));
                            param2d.SetKStep((uint16_t)(curK / c0_));
                        }
                        WaitFlag<HardEvent::M_MTE1>(evMAId);
                        WaitFlag<HardEvent::M_MTE1>(evMBId);
                        LoadData<TPosition::A2, TPosition::A1, Tin>(a, al1_[l1Slot * fmapElems_], param3d);
                        if (tiling_->fullW) {
                            LoadData<TPosition::B2, TPosition::B1, Tin>(b, wFull_[ccb * slabElems_], param2d);
                        } else {
                            LoadData<TPosition::B2, TPosition::B1, Tin>(b, bl1_[l1Slot * wElems_], param2d);
                        }
                        if (ki + 1 == kIters) {
                            SetFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot]);
                            if (ccb + 1 < c1) {
                                uint32_t nextL1 = (l1Phase + ccb + 1) % l1Depth_;
                                uint32_t validCh = tiling_->cin - (ccb + 1) * cb_;
                                if (validCh > cb_) validCh = cb_;
                                WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                                LoadFmapWindow(ccb + 1, nextL1, curHiLoad, hiLoadStart, curWi,
                                               wiLoadStart, fullyPadded);
                                if (!tiling_->fullW) {
                                    LoadWeightChunk(ccb + 1, nextL1, validCh, n1PerCore);
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                            }
                        }
                        SetFlag<HardEvent::MTE1_M>(evA);
                        SetFlag<HardEvent::MTE1_M>(evB);
                        WaitFlag<HardEvent::MTE1_M>(evA);
                        WaitFlag<HardEvent::MTE1_M>(evB);
                        MmadParams mp;
                        mp.m = curMAlign;
                        mp.n = singleCoreCo_;
                        mp.k = curK;
                        mp.unitFlag = (ccb == c1 - 1 && ki + 1 == kIters) ? 3 : 2;
                        mp.cmatrixInitVal = false;
                        mp.cmatrixSource = (ccb == 0 && ki == 0);
                        Mmad(cL0, a, b, mp);
                        SetFlag<HardEvent::M_MTE1>(evMAId);
                        SetFlag<HardEvent::M_MTE1>(evMBId);
                        l0Phase_++;
                    }
                }
                l1Phase = (l1Phase + c1) % l1Depth_;
                qCL0_.EnQue(cL0);
                uint64_t outOffset = (uint64_t)hoStart * tiling_->wout + woStart;
                CopyOutHW(curHo, curWo, curM, curMAlign, outOffset);
            }
        }
    }

    // Weight-reuse pass: two chunks share one L1 weight slice.  Loop order is
    //   group(2 tiles) -> K channel block -> tile -> kL0
    // so the per-ccb weight MTE2 is paid once for both tiles, while each tile
    // keeps its own L0C accumulator.  fmap and weight live in separate 2-slot
    // L1 rings (window prefetch across tiles, weight prefetch across ccb).
    __aicore__ inline void ProcessHWGrouped()
    {
        const uint32_t c1 = tiling_->cinAlign / cb_;
        const uint32_t n1PerCore = singleCoreCo_ / N0;
        const uint32_t kChunk = tiling_->khkw * cb_;
        const uint32_t kL0 = kL0_;
        const uint32_t kIters = kChunk / kL0;
        const uint64_t xt = (uint64_t)tiling_->sw | ((uint64_t)tiling_->sh << 6) |
                            ((uint64_t)tiling_->kw << 12) | ((uint64_t)tiling_->kh << 20) |
                            ((uint64_t)tiling_->dw << 28) | ((uint64_t)tiling_->dh << 36) |
                            ((uint64_t)cb_ << 48);

        PrepareBiasAndWeight(c1, n1PerCore);  // grouped path always has fullW == 0

        event_t evFReady[2];
        event_t evFFree[2];
        event_t evWReady[2];
        event_t evWFree[2];
        event_t evAM[2];
        event_t evBM[2];
        event_t evMA[2];
        event_t evMB[2];
        for (uint32_t s = 0; s < 2; ++s) {
            evFReady[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            evFFree[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>());
            evWReady[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            evWFree[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>());
            evAM[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>());
            evBM[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>());
            evMA[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>());
            evMB[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>());
        }
        SetFlag<HardEvent::MTE1_MTE2>(evFFree[0]);
        SetFlag<HardEvent::MTE1_MTE2>(evFFree[1]);
        SetFlag<HardEvent::MTE1_MTE2>(evWFree[0]);
        SetFlag<HardEvent::MTE1_MTE2>(evWFree[1]);
        for (uint32_t s = 0; s < l0aDepth_; ++s) SetFlag<HardEvent::M_MTE1>(evMA[s]);
        for (uint32_t s = 0; s < l0bDepth_; ++s) SetFlag<HardEvent::M_MTE1>(evMB[s]);
        l0Phase_ = 0;

        const uint32_t nHoT = (actualHo_ + hoL0_ - 1) / hoL0_;
        const uint32_t nWoT = (actualWo_ + woL0_ - 1) / woL0_;
        const uint32_t totalT = nHoT * nWoT;
        uint32_t fPhase = 0;
        uint32_t wPhase = 0;

        for (uint32_t base = 0; base < totalT; base += 2) {
            uint32_t n = totalT - base;
            if (n > 2) n = 2;
            HwChunkGeo geo[2];
            PrepareHwChunk(base, nWoT, geo[0]);
            if (n > 1) PrepareHwChunk(base + 1, nWoT, geo[1]);

            LocalTensor<float> acc[2];
            for (uint32_t g = 0; g < n; ++g) acc[g] = qCL0_.AllocTensor<float>();

            const uint32_t fSlot0 = fPhase & 1u;
            const uint32_t wSlot0 = wPhase & 1u;
            WaitFlag<HardEvent::MTE1_MTE2>(evFFree[fSlot0]);
            LoadHwWindow(geo[0], 0, fSlot0);
            SetFlag<HardEvent::MTE2_MTE1>(evFReady[fSlot0]);
            {
                uint32_t vc = tiling_->cin;
                if (vc > cb_) vc = cb_;
                WaitFlag<HardEvent::MTE1_MTE2>(evWFree[wSlot0]);
                LoadWeightChunk(0, wSlot0, vc, n1PerCore);
                SetFlag<HardEvent::MTE2_MTE1>(evWReady[wSlot0]);
            }

            uint32_t idx = 0;
            for (uint32_t ccb = 0; ccb < c1; ++ccb) {
                const uint32_t wSlot = (wPhase + ccb) & 1u;
                WaitFlag<HardEvent::MTE2_MTE1>(evWReady[wSlot]);
                for (uint32_t g = 0; g < n; ++g, ++idx) {
                    const uint32_t fSlot = (fPhase + idx) & 1u;
                    ApplyHwFMatrix(geo[g]);
                    WaitFlag<HardEvent::MTE2_MTE1>(evFReady[fSlot]);
                    for (uint32_t ki = 0; ki < kIters; ++ki) {
                        const uint32_t kStart = ki * kL0;
                        const uint32_t slotA = l0Phase_ % l0aDepth_;
                        const uint32_t slotB = l0Phase_ % l0bDepth_;
                        const event_t evA = evAM[slotA];
                        const event_t evB = evBM[slotB];
                        const event_t evMAId = evMA[slotA];
                        const event_t evMBId = evMB[slotB];
                        LocalTensor<Tin> a = al0All_[slotA * l0aElems_];
                        LocalTensor<Tin> b = bl0All_[slotB * l0bElems_];
                        Load3DBitModeParam p3;
                        p3.SetConfig0((uint64_t)kL0 | ((uint64_t)kStart << 32) |
                                      ((uint64_t)geo[g].curMAlign << 16));
                        p3.SetConfig1(xt);
                        Load2DBitModeParam p2;
                        p2.SetMStartPosition(0);
                        p2.SetKStartPosition((uint32_t)(kStart / c0_));
                        p2.SetMStep((uint16_t)n1PerCore);
                        p2.SetKStep((uint16_t)(kL0 / c0_));
                        p2.SetSrcStride((int32_t)n1PerCore);
                        p2.SetDstStride((uint16_t)n1PerCore);
                        p2.SetIfTranspose(false);
                        WaitFlag<HardEvent::M_MTE1>(evMAId);
                        WaitFlag<HardEvent::M_MTE1>(evMBId);
                        LoadData<TPosition::A2, TPosition::A1, Tin>(a, al1_[fSlot * fmapElems_], p3);
                        LoadData<TPosition::B2, TPosition::B1, Tin>(b, bl1_[wSlot * wElems_], p2);
                        if (ki + 1 == kIters) {
                            SetFlag<HardEvent::MTE1_MTE2>(evFFree[fSlot]);
                            uint32_t nidx = idx + 1;
                            if (nidx < c1 * n) {
                                uint32_t nccb = nidx / n;
                                uint32_t ng = nidx % n;
                                uint32_t nf = (fPhase + nidx) & 1u;
                                WaitFlag<HardEvent::MTE1_MTE2>(evFFree[nf]);
                                LoadHwWindow(geo[ng], nccb, nf);
                                SetFlag<HardEvent::MTE2_MTE1>(evFReady[nf]);
                            }
                        }
                        SetFlag<HardEvent::MTE1_M>(evA);
                        SetFlag<HardEvent::MTE1_M>(evB);
                        WaitFlag<HardEvent::MTE1_M>(evA);
                        WaitFlag<HardEvent::MTE1_M>(evB);
                        MmadParams mp;
                        mp.m = geo[g].curMAlign;
                        mp.n = singleCoreCo_;
                        mp.k = kL0;
                        mp.unitFlag = (ccb == c1 - 1 && ki + 1 == kIters) ? 3 : 2;
                        mp.cmatrixInitVal = false;
                        mp.cmatrixSource = (ccb == 0 && ki == 0);
                        Mmad(acc[g], a, b, mp);
                        SetFlag<HardEvent::M_MTE1>(evMAId);
                        SetFlag<HardEvent::M_MTE1>(evMBId);
                        l0Phase_++;
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(evWFree[wSlot]);
                if (ccb + 1 < c1) {
                    uint32_t nw = (wPhase + ccb + 1) & 1u;
                    uint32_t vc = tiling_->cin - (ccb + 1) * cb_;
                    if (vc > cb_) vc = cb_;
                    WaitFlag<HardEvent::MTE1_MTE2>(evWFree[nw]);
                    LoadWeightChunk(ccb + 1, nw, vc, n1PerCore);
                    SetFlag<HardEvent::MTE2_MTE1>(evWReady[nw]);
                }
            }
            fPhase += c1 * n;
            wPhase += c1;

            for (uint32_t g = 0; g < n; ++g) {
                qCL0_.EnQue(acc[g]);
                LocalTensor<float> cl = qCL0_.DeQue<float>();
                DoFixpipeHW(geo[g], cl);
                qCL0_.FreeTensor(cl);
            }
        }
    }

    __aicore__ inline void PrepareBiasAndWeight(uint32_t c1, uint32_t n1PerCore)
    {
        // Bias: native-dtype GM -> L1 (zero padded to a 32B/16-element boundary)
        // -> C2 BiasTable.  The L1->BT copy converts half/bf16 to the float bias
        // table on the fly (no separate cast kernel, no host-side workspace).
        // The first Mmad of each chunk seeds L0C through cmatrixSource.
        {
            const uint32_t nBias = CAup(actualCo_, M0);           // <= singleCoreCo_
            uint32_t blkCnt = (uint32_t)((uint64_t)nBias * sizeof(Tin) / 32);  // 32B units
            if (blkCnt < 2) blkCnt = 2;                          // 950 requires an even blockLen
            uint32_t nZero = blkCnt * 32 / (uint32_t)sizeof(Tin); // L1 elements covered by the copy
            LocalTensor<Tin> bL1 = qBiasL1_.AllocTensor<Tin>();
            InitConstValueParams<Tin> ivp(1, (uint16_t)blkCnt, 0, (Tin)0);
            InitConstValue<Tin>(bL1, ivp);
            PipeBarrier<PIPE_MTE2>();
            uint8_t rightPad = (uint8_t)(CAup((uint64_t)actualCo_ * sizeof(Tin), 32) / sizeof(Tin) - actualCo_);
            DataCopyPadParams pp(true, 0, rightPad, 0);
            DataCopyParams cpGm(1, (uint16_t)(actualCo_ * sizeof(Tin)), 0, 0);
            DataCopyPad<Tin>(bL1, biasGm_[0], cpGm, pp);
            qBiasL1_.EnQue(bL1);
            bL1 = qBiasL1_.DeQue<Tin>();
            biasBT_ = qBiasBT_.AllocTensor<float>();
            DataCopyParams cp(1, (uint16_t)blkCnt, 0, 0);
            DataCopy(biasBT_, bL1, cp);   // dtype-converting L1->C2 copy
            qBiasBT_.EnQue(biasBT_);
            biasBT_ = qBiasBT_.DeQue<float>();
            qBiasL1_.FreeTensor(bL1);
            // MTE2 -> MAD: only the BT write must complete before the first Mmad.
            event_t evBias = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            SetFlag<HardEvent::MTE2_MTE1>(evBias);
            WaitFlag<HardEvent::MTE2_MTE1>(evBias);
        }

        // fullW: load the WHOLE per-core weight into L1 exactly once; every M chunk
        // then reuses it (only its cb-channel slab is loaded into L0B per K chunk).
        if (tiling_->fullW) {
            for (uint32_t ccb = 0; ccb < c1; ++ccb) {
                uint32_t validCh = tiling_->cin - ccb * cb_;
                if (validCh > cb_) validCh = cb_;
                Dn2NzParams p;
                p.dnNum = (uint16_t)actualCo_;
                p.nValue = (uint16_t)tiling_->khkw;
                p.dValue = (uint16_t)validCh;
                p.srcDnMatrixStride = tiling_->cin * tiling_->khkw;
                p.srcDValue = tiling_->khkw;
                p.dstNzC0Stride = (uint16_t)(tiling_->khkw * n1PerCore * N0);
                p.dstNzNStride = (uint16_t)(n1PerCore * N0);
                p.dstNzMatrixStride = c0_;
                uint64_t base = (uint64_t)nStart_ * tiling_->cin * tiling_->khkw
                                + (uint64_t)ccb * cb_ * tiling_->khkw;
                DataCopy(wFull_[ccb * slabElems_], wGm_[base], p);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void AllocEvents(event_t *evL1Ready, event_t *evL1Free,
                                       event_t *evAM, event_t *evBM, event_t *evMA, event_t *evMB)
    {
        for (uint32_t s = 0; s < 2; ++s) {
            evL1Ready[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            evL1Free[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>());
            evAM[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>());
            evBM[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>());
            evMA[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>());
            evMB[s] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>());
        }
        for (uint32_t s = 0; s < l1Depth_; ++s) {
            SetFlag<HardEvent::MTE1_MTE2>(evL1Free[s]);
        }
        for (uint32_t s = 0; s < l0aDepth_; ++s) {
            SetFlag<HardEvent::M_MTE1>(evMA[s]);
        }
        for (uint32_t s = 0; s < l0bDepth_; ++s) {
            SetFlag<HardEvent::M_MTE1>(evMB[s]);
        }
    }

    __aicore__ inline void CopyOut(uint32_t curM, uint32_t curMAlign, uint32_t outOffset)
    {
        LocalTensor<float> cL0 = qCL0_.DeQue<float>();
        uint64_t hwOut = (uint64_t)tiling_->hout * tiling_->wout;
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = actualCo_;
        fp.mSize = curM;
        fp.srcStride = curMAlign;
        fp.dstStride = (uint32_t)hwOut;
        SetQuantPre(fp);
        fp.unitFlag = 3;
        fp.params.dnNum = 1;
        fp.params.srcNzMatrixStride = curMAlign * ((singleCoreCo_ + N0 - 1) / N0);
        fp.params.dstDnMatrixStride = (uint32_t)hwOut;
        fp.params.srcNzC0Stride = 1;
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cout * hwOut
                        + (uint64_t)nStart_ * hwOut + outOffset;
        Fixpipe<Tin, float, CFG_COLUMN_MAJOR>(fGm_[base], cL0, fp);
        qCL0_.FreeTensor(cL0);
    }

    struct HwChunkGeo {
        uint32_t hoStart = 0, woStart = 0;
        uint32_t curHo = 0, curWo = 0, curM = 0, curMAlign = 0;
        uint32_t hiLoadStart = 0, curHiLoad = 0, curWi = 0, wiLoadStart = 0;
        uint32_t padL = 0, padR = 0, padTop = 0;
        uint64_t outOffset = 0;
        bool fullyPadded = false;
    };

    // Geometry of the tileIdx-th (hoOff x woOff) chunk of this core.  The last Wo
    // chunk is shifted back so every non-full-width chunk is 16-aligned.
    __aicore__ inline void PrepareHwChunk(uint32_t tileIdx, uint32_t nWoT, HwChunkGeo &gh)
    {
        uint32_t hoOff = (tileIdx / nWoT) * hoL0_;
        uint32_t woOff = (tileIdx % nWoT) * woL0_;
        uint32_t curHo = hoL0_;
        if (hoOff + curHo > actualHo_) curHo = actualHo_ - hoOff;
        if (woOff + woL0_ > actualWo_) woOff = actualWo_ - woL0_;
        uint32_t curWo = woL0_;
        if (woOff + curWo > actualWo_) curWo = actualWo_ - woOff;
        uint32_t hoStart = hoIdxStart_ + hoOff;
        uint32_t woStart = woIdxStart_ + woOff;
        gh.hoStart = hoStart;
        gh.woStart = woStart;
        gh.curHo = curHo;
        gh.curWo = curWo;
        gh.curM = curHo * curWo;
        gh.curMAlign = CAup(gh.curM, M0);
        gh.outOffset = (uint64_t)hoStart * tiling_->wout + woStart;

        uint32_t hoEnd = hoStart + curHo - 1;
        uint32_t hiS = hoStart * tiling_->sh;
        uint32_t hiE = hoEnd * tiling_->sh + tiling_->dh * (tiling_->kh - 1);
        uint32_t realLast = tiling_->pt + tiling_->hin - 1;
        uint32_t padTop = (hiS < tiling_->pt) ? (tiling_->pt - hiS) : 0;
        uint32_t realFirst = (hiS < tiling_->pt) ? tiling_->pt : hiS;
        uint32_t realEnd = (hiE < realLast) ? hiE : realLast;
        bool padH = (realEnd < realFirst);
        gh.curHiLoad = padH ? 1u : (realEnd - realFirst + 1);
        gh.hiLoadStart = padH ? 0u : (realFirst - tiling_->pt);
        gh.padTop = padH ? 0u : padTop;

        uint32_t woEnd = woStart + curWo - 1;
        uint32_t wiS = woStart * tiling_->sw;
        uint32_t wiE = woEnd * tiling_->sw + tiling_->dw * (tiling_->kw - 1);
        uint32_t padL = 0;
        uint32_t padR = 0;
        uint32_t wiLoadStart = 0;
        uint32_t curWi = wiE - wiS + 1;
        if (wiS < tiling_->pl) {
            padL = tiling_->pl - wiS;
            curWi -= padL;
            wiLoadStart = 0;
        } else {
            wiLoadStart = wiS - tiling_->pl;
        }
        if (wiE >= tiling_->win + tiling_->pl) {
            padR = wiE - (tiling_->win + tiling_->pl) + 1;
            curWi -= padR;
        }
        bool padW = (wiE < tiling_->pl) || (wiS >= tiling_->win + tiling_->pl) || (curWi == 0);
        if (curWi == 0) curWi = 1;
        gh.padL = padL;
        gh.padR = padR;
        gh.curWi = curWi;
        gh.wiLoadStart = wiLoadStart;
        gh.fullyPadded = padH || padW;
    }

    __aicore__ inline void ApplyHwFMatrix(const HwChunkGeo &gh)
    {
        uint8_t padList[4] = {(uint8_t)gh.padL, (uint8_t)gh.padR, (uint8_t)gh.padTop, (uint8_t)255};
        Load3DSetFMatrixCal(gh.curHiLoad, gh.curWi, padList);
        Load3DSetPaddingCal((float)0);
        LoadDataRepeatParamWithStride rp(0, 1, 0, (uint16_t)(gh.curMAlign / M0));
        SetLoadDataRepeatWithStride(rp);
    }

    __aicore__ inline void LoadHwWindow(const HwChunkGeo &gh, uint32_t ccb, uint32_t slot)
    {
        uint32_t validCh = tiling_->cin - ccb * cb_;
        if (validCh > cb_) validCh = cb_;
        Dn2NzParams p;
        p.dValue = (uint16_t)validCh;
        p.srcDValue = tiling_->hin * tiling_->win;
        p.dstNzC0Stride = (uint16_t)(gh.curHiLoad * gh.curWi);
        p.dstNzNStride = 1;
        if (gh.curWi == tiling_->win) {
            p.dnNum = 1;
            p.nValue = (uint16_t)(gh.curHiLoad * gh.curWi);
            p.srcDnMatrixStride = 0;
            p.dstNzMatrixStride = 0;
        } else {
            p.dnNum = (uint16_t)gh.curHiLoad;
            p.nValue = (uint16_t)gh.curWi;
            p.srcDnMatrixStride = (uint16_t)tiling_->win;
            p.dstNzMatrixStride = gh.curWi * c0_;
        }
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cin * tiling_->hin * tiling_->win
                        + (uint64_t)ccb * cb_ * tiling_->hin * tiling_->win
                        + (uint64_t)gh.hiLoadStart * tiling_->win + gh.wiLoadStart;
        DataCopy(al1_[slot * fmapElems_], xGm_[base], p);
    }

    __aicore__ inline void DoFixpipeHW(const HwChunkGeo &gh, LocalTensor<float> &cL0)
    {
        uint64_t hwOut = (uint64_t)tiling_->hout * tiling_->wout;
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = actualCo_;
        fp.srcStride = gh.curMAlign;
        fp.dstStride = (uint32_t)hwOut;
        SetQuantPre(fp);
        fp.unitFlag = 3;
        fp.params.srcNzC0Stride = 1;
        if (gh.curWo == tiling_->wout) {
            fp.mSize = gh.curM;
            fp.params.dnNum = 1;
            fp.params.srcNzMatrixStride = gh.curMAlign * ((singleCoreCo_ + N0 - 1) / N0);
            fp.params.dstDnMatrixStride = (uint32_t)hwOut;
        } else {
            fp.mSize = gh.curWo;
            fp.params.dnNum = (uint16_t)gh.curHo;
            fp.params.srcNzMatrixStride = (uint16_t)gh.curWo;
            fp.params.dstDnMatrixStride = (uint32_t)tiling_->wout;
        }
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cout * hwOut
                        + (uint64_t)nStart_ * hwOut + gh.outOffset;
        Fixpipe<Tin, float, CFG_COLUMN_MAJOR>(fGm_[base], cL0, fp);
    }

    // Full-width chunk -> single Dn (contiguous M).  Wo-split chunk -> one Dn per
    // output row (dst stride = global Wout), which keeps every row's M segment
    // contiguous in GM.
    __aicore__ inline void CopyOutHW(uint32_t curHo, uint32_t curWo, uint32_t curM,
                                     uint32_t curMAlign, uint64_t outOffset)
    {
        LocalTensor<float> cL0 = qCL0_.DeQue<float>();
        uint64_t hwOut = (uint64_t)tiling_->hout * tiling_->wout;
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = actualCo_;
        fp.srcStride = curMAlign;
        fp.dstStride = (uint32_t)hwOut;
        SetQuantPre(fp);
        fp.unitFlag = 3;
        fp.params.srcNzC0Stride = 1;
        if (curWo == tiling_->wout) {
            fp.mSize = curM;
            fp.params.dnNum = 1;
            fp.params.srcNzMatrixStride = curMAlign * ((singleCoreCo_ + N0 - 1) / N0);
            fp.params.dstDnMatrixStride = (uint32_t)hwOut;
        } else {
            fp.mSize = curWo;
            fp.params.dnNum = (uint16_t)curHo;
            fp.params.srcNzMatrixStride = (uint16_t)curWo;
            fp.params.dstDnMatrixStride = (uint32_t)tiling_->wout;
        }
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cout * hwOut
                        + (uint64_t)nStart_ * hwOut + outOffset;
        Fixpipe<Tin, float, CFG_COLUMN_MAJOR>(fGm_[base], cL0, fp);
        qCL0_.FreeTensor(cL0);
    }

    template <class FP>
    __aicore__ inline void SetQuantPre(FP &fp)
    {
        if constexpr (std::is_same<Tin, float>::value) {
            fp.quantPre = QuantMode_t::NoQuant;
        } else if constexpr (std::is_same<Tin, bfloat16_t>::value) {
            fp.quantPre = QuantMode_t::F322BF16;
        } else {
            fp.quantPre = QuantMode_t::F322F16;
        }
    }

    TPipe pipe_;
    TBuf<TPosition::A1> bufAL1_;
    TBuf<TPosition::B1> bufBL1_;
    TBuf<TPosition::A2> bufAL0_;
    TBuf<TPosition::B2> bufBL0_;
    TQue<TPosition::CO1, 2> qCL0_;
    TQue<TPosition::A1, 1> qBiasL1_;
    TQue<TPosition::C2, 1> qBiasBT_;
    TBuf<TPosition::B1> bufWFull_;
    LocalTensor<Tin> al1_, bl1_, al0All_, bl0All_, wFull_;
    LocalTensor<float> biasBT_;
    uint32_t l0aElems_ = 0, l0bElems_ = 0, kL0_ = 0;
    uint32_t l0aDepth_ = 1, l0bDepth_ = 1, l1Depth_ = 1;
    uint32_t fmapElems_ = 0, wElems_ = 0;
    uint32_t slabElems_ = 0;
    uint32_t fmapBytes_ = 32, wBytes_ = 32;
    GlobalTensor<Tin> xGm_, wGm_;
    GlobalTensor<Tin> fGm_;
    GlobalTensor<Tin> biasGm_;
    const Conv2DTiling *tiling_;
    uint32_t batchIdx_ = 0, nIdx_ = 0, mIdx_ = 0, rem_ = 0;
    uint32_t totalM_ = 0, mIdxStart_ = 0, actualM_ = 0, nStart_ = 0, hoL0_ = 0;
    uint32_t singleCoreCo_ = 0, c0_ = 8, cb_ = 8;
    uint32_t rowSafeM_ = 0;
    uint32_t hwMode_ = 0;
    uint32_t hoIdx_ = 0, woIdx_ = 0, hoIdxStart_ = 0, woIdxStart_ = 0;
    uint32_t actualHo_ = 0, actualWo_ = 0, woL0_ = 0, actualCo_ = 0;
    uint32_t l0Phase_ = 0;
    bool singleL0cSlot_ = false;
    bool coreActive_ = false;
};

template <typename Tin>
__global__ __aicore__ __cube__ void conv2d_cube_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y,
                                                       Conv2DTiling tiling)
{
    Conv2DKernel<Tin> op;
    op.Init(x, w, bias, y, tiling);
    op.Process();
}

extern "C" {
// Default entry: uses the built-in calibration (kConv2DCostModelDefault).
// Same behavior as conv2d_calc_tiling_cm() with that model passed in.
void conv2d_calc_tiling(Conv2DTiling *out, uint32_t batch, uint32_t cin, uint32_t hin, uint32_t win,
                        uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t dh,
                        uint32_t dw, uint32_t pt, uint32_t pb, uint32_t pl, uint32_t pr, uint32_t dtypeCode)
{
    *out = calc_conv2d_tiling(batch, cin, hin, win, cout, kh, kw, sh, sw, dh, dw, pt, pb, pl, pr, dtypeCode);
}

// Cost-model entry: same tiling logic, with per-target rate calibration supplied
// by the caller.  Use this when the target SoC differs from the built-in
// calibration; only the candidate ranking changes, never correctness.
void conv2d_calc_tiling_cm(Conv2DTiling *out, uint32_t batch, uint32_t cin, uint32_t hin,
                           uint32_t win, uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh,
                           uint32_t sw, uint32_t dh, uint32_t dw, uint32_t pt, uint32_t pb,
                           uint32_t pl, uint32_t pr, uint32_t dtypeCode, ConvCostModel cm)
{
    *out = calc_conv2d_tiling(batch, cin, hin, win, cout, kh, kw, sh, sw, dh, dw, pt, pb, pl, pr,
                              dtypeCode, cm);
}

// inCode selects the cube datatype (input == output dtype). Bias is fp32 (already
// cast/padded by the host). Single cube kernel: bias is fused via the C2 BiasTable
// and Fixpipe writes y directly with the fused cast.
void launch_conv2d_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y, const Conv2DTiling &tiling,
                          uint32_t blocks, uint32_t inCode, void *stream)
{
    if (inCode == 1) {
        conv2d_cube_kernel<float><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    } else if (inCode == 2) {
        conv2d_cube_kernel<bfloat16_t><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    } else {
        conv2d_cube_kernel<half><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    }
}

}  // extern "C"