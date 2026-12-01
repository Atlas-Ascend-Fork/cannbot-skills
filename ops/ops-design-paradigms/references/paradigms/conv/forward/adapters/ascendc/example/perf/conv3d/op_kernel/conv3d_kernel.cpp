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
 * \file conv3d_kernel.cpp
 * \brief Conv3D Cube kernel
 *
 * 2D 教学版（单缓冲 / 单一路径 tiling）见 ../../conv2d/op_kernel/conv2d_kernel.cpp。
 *
 * 数据流主线：
 *   GM --DataCopy(Dn2Nz, 单个 D 切片)--> L1(NZ) --LoadData(Load3D, H/W Im2Col)--> L0A
 *   weight --DataCopy(Dn2Nz, 单个 Kd 切片)--> L1(NZ) --LoadData(Load2D)--> L0B
 *   L0A x L0B --Mmad(fp32 accum)--> L0C --Fixpipe(COLUMN_MAJOR)--> GM
 *
 * 越界的 D 切片在 L1 内软件填零，H/W 方向 pad 仍由 Load3D FMatrix 处理。
 *
 * 两种核间切分模式（由 host tiling 的代价模型选择）：
 *   M-mode ：blockDim = batch*nDim*doDim*hoDim，每核连续展平 M；
 *   HW-mode：blockDim = batch*nDim*doDim*hoDim*woDim，每核 Ho x Wo 矩形，
 *            chunk 为 2D、fmap 按行取窗。
 *
 * 流水：L1 双槽（fmap/weight，earlyL1 控制预取时机）、L0A/L0B 双缓冲、
 * L0C 两半槽 ping-pong、权重全量驻留（fullW）。
 */

#include <algorithm>
#include <vector>
#include "kernel_operator.h"
#include "conv3d_tiling_data.h"
#include "conv3d_tiling.h"

using namespace AscendC;

namespace {
__aicore__ inline uint32_t CAup(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
}  // namespace

// ---------------------------------------------------------------------------
// Cube kernel
// ---------------------------------------------------------------------------
template <typename Tin>
class Conv3DKernel {
public:
    __aicore__ inline Conv3DKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y, const Conv3DTiling &tiling)
    {
        tiling_ = &tiling;
        uint32_t blockIdx = GetBlockIdx();
        c0_ = 32 / sizeof(Tin);
        cb_ = tiling_->cb;
        hwMode_ = tiling_->hwMode != 0;
        coreActive_ = true;
        // Defensive: the plugin rejects unsupported shapes before launch.  If a
        // tiling flagged unsupported ever reaches the device every buffer size
        // below would be derived from a configuration that does not fit L0.
        if (tiling_->unsupported != 0) {
            coreActive_ = false;
            return;
        }

        if (hwMode_) {
            if (tiling_->nDim == 0 || tiling_->doDim == 0 || tiling_->hoDim == 0 || tiling_->woDim == 0) {
                coreActive_ = false;
                return;
            }
            uint32_t nxdxhxw = tiling_->nDim * tiling_->doDim * tiling_->hoDim * tiling_->woDim;
            batchIdx_ = blockIdx / nxdxhxw;
            if (batchIdx_ >= tiling_->batch) {
                coreActive_ = false;
                return;
            }
            uint32_t rem = blockIdx % nxdxhxw;
            uint32_t perN = tiling_->doDim * tiling_->hoDim * tiling_->woDim;
            nIdx_ = rem / perN;
            rem = rem % perN;
            uint32_t perDo = tiling_->hoDim * tiling_->woDim;
            doIdx_ = rem / perDo;
            rem = rem % perDo;
            hoIdx_ = rem / tiling_->woDim;
            woIdx_ = rem % tiling_->woDim;
        } else {
            uint32_t nxdxm = tiling_->nDim * tiling_->doDim * tiling_->hoDim;
            batchIdx_ = blockIdx / nxdxm;
            uint32_t rem = blockIdx % nxdxm;
            uint32_t ndxm = tiling_->doDim * tiling_->hoDim;
            nIdx_ = rem / ndxm;
            rem = rem % ndxm;
            doIdx_ = rem / tiling_->hoDim;
            mIdx_ = rem % tiling_->hoDim;
        }

        singleCoreCo_ = tiling_->singleCoreCo;
        nStart_ = nIdx_ * singleCoreCo_;
        doStart_ = doIdx_ * tiling_->singleCoreDo;
        doEnd_ = doStart_ + tiling_->singleCoreDo;
        if (doEnd_ > tiling_->dout) doEnd_ = tiling_->dout;
        if (doStart_ >= tiling_->dout) {
            coreActive_ = false;
            return;
        }

        // N tail: the last N core may own fewer real output channels than the
        // aligned per-core slice.  GM reads/writes use the real count; the
        // aligned tail of L0B/L0C is ignored by Fixpipe.nSize.
        actualCo_ = singleCoreCo_;
        if (nStart_ + actualCo_ > tiling_->cout) {
            actualCo_ = (nStart_ < tiling_->cout) ? (tiling_->cout - nStart_) : 0;
        }
        if (actualCo_ == 0) {
            coreActive_ = false;
            return;
        }

        if (hwMode_) {
            hoIdxStart_ = hoIdx_ * tiling_->singleCoreHo;
            if (hoIdxStart_ >= tiling_->hout) {
                coreActive_ = false;
                return;
            }
            actualHo_ = tiling_->singleCoreHo;
            if (hoIdxStart_ + actualHo_ > tiling_->hout) actualHo_ = tiling_->hout - hoIdxStart_;
            woIdxStart_ = woIdx_ * tiling_->singleCoreWo;
            if (woIdxStart_ >= tiling_->wout) {
                coreActive_ = false;
                return;
            }
            actualWo_ = tiling_->singleCoreWo;
            if (woIdxStart_ + actualWo_ > tiling_->wout) actualWo_ = tiling_->wout - woIdxStart_;
            if (actualHo_ == 0 || actualWo_ == 0) {
                coreActive_ = false;
                return;
            }
            totalM_ = actualHo_ * actualWo_;
            actualM_ = totalM_;
            hoL0_ = tiling_->hoL0 ? tiling_->hoL0 : actualHo_;
            if (hoL0_ > actualHo_) hoL0_ = actualHo_;
            woL0_ = tiling_->woL0 ? tiling_->woL0 : actualWo_;
            if (woL0_ > actualWo_) woL0_ = actualWo_;
        } else {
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

        kd_ = tiling_->kd;
        c1_ = tiling_->cinAlign / cb_;
        kIters_ = kd_ * c1_;
        kChunk_ = tiling_->khkw * cb_;
        kL0_ = tiling_->kL0 ? tiling_->kL0 : kChunk_;
        if (kL0_ > kChunk_) kL0_ = kChunk_;
        if ((kL0_ % c0_) != 0 || (kChunk_ % kL0_) != 0) kL0_ = kChunk_;
        kItersK_ = kChunk_ / kL0_;

        // Keep one accumulator tile inside half of L0C.
        {
            uint32_t tilePos = hwMode_ ? (hoL0_ * woL0_) : hoL0_;
            uint32_t maxHoFp = (singleCoreCo_ ? (L0C_SLOT_FLOATS / singleCoreCo_) : M0);
            maxHoFp = maxHoFp / M0 * M0;
            if (maxHoFp < M0) maxHoFp = M0;
            if (tilePos > maxHoFp) {
                if (hwMode_) {
                    hoL0_ = maxHoFp / woL0_;
                    if (hoL0_ == 0) hoL0_ = 1;
                } else {
                    hoL0_ = maxHoFp;
                }
            }
        }
        rowSafeM_ = hwMode_ ? 0 : tiling_->rowSafeM;
        l1Depth_ = tiling_->l1Depth ? tiling_->l1Depth : 1;
        earlyL1_ = tiling_->earlyL1;

        xGm_.SetGlobalBuffer((__gm__ Tin *)x);
        wGm_.SetGlobalBuffer((__gm__ Tin *)w);
        fGm_.SetGlobalBuffer((__gm__ Tin *)y);
        biasGm_.SetGlobalBuffer((__gm__ Tin *)bias + nStart_);

        uint32_t fmapElems;
        if (hwMode_) {
            // Largest 2D input window of a chunk (padding clipping only shrinks
            // it).  +1 row / +16 positions of slack: Load3D aligns M to 16.
            uint32_t maxRows = (hoL0_ - 1) * tiling_->sh + tiling_->dh * (tiling_->kh - 1) + 1;
            uint32_t maxCols = (woL0_ - 1) * tiling_->sw + tiling_->dw * (tiling_->kw - 1) + 1;
            fmapElems = cb_ * CAup((maxRows + 1) * maxCols + 16, M0);
        } else {
            // Max input rows needed by one M chunk (hoL0_ consecutive positions).
            uint32_t rRows = (hoL0_ + tiling_->wout - 1) / tiling_->wout;
            uint32_t rows = (rRows > 0 ? rRows - 1 : 0) * tiling_->sh
                            + tiling_->dh * (tiling_->kh - 1) + 2;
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
            slabElems_ = wElems;
            uint32_t wResElems = c1_ * kd_ * wElems;
            pipe_.InitBuffer(bufWFull_, wResElems * sizeof(Tin));
            wFull_ = bufWFull_.Get<Tin>();
        } else {
            pipe_.InitBuffer(bufBL1_, l1Depth_ * wElems * sizeof(Tin));
            bl1_ = bufBL1_.Get<Tin>();
        }

        l0aDepth_ = tiling_->l0aDepth ? tiling_->l0aDepth : 1;
        l0bDepth_ = tiling_->l0bDepth ? tiling_->l0bDepth : 1;
        // curMAlign can exceed the nominal chunk for a tail chunk; size each L0A
        // slot by the aligned chunk footprint (HW-mode: hoL0_ * woL0_ positions).
        tilePosAlign_ = CAup(hwMode_ ? (hoL0_ * woL0_) : hoL0_, M0);
        l0aElems_ = tilePosAlign_ * kL0_;
        l0bElems_ = kL0_ * n1PerCore * N0;
        pipe_.InitBuffer(bufAL0_, l0aDepth_ * l0aElems_ * sizeof(Tin));
        pipe_.InitBuffer(bufBL0_, l0bDepth_ * l0bElems_ * sizeof(Tin));
        al0All_ = bufAL0_.Get<Tin>();
        bl0All_ = bufBL0_.Get<Tin>();
        {
            uint32_t slotElems = tilePosAlign_ * singleCoreCo_;
            if (slotElems > L0C_SLOT_FLOATS) slotElems = L0C_SLOT_FLOATS;
            if (slotElems < 1024) slotElems = 1024;
            pipe_.InitBuffer(qCL0_, 2, slotElems * sizeof(float));
        }
        pipe_.InitBuffer(qBiasL1_, 1, CAup(singleCoreCo_ * sizeof(Tin), 32));
        pipe_.InitBuffer(qBiasBT_, 1, CAup(singleCoreCo_ * sizeof(float), 64));
    }

    // Issue GM->L1 copies for one K chunk.  A K chunk is one (kd, cb) pair:
    // the fmap part is a 2D H/W window from one D slice; the weight part is the
    // matching Kd slice of the filter.  kIt = kdIdx * c1_ + ccb.
    __aicore__ inline void LoadL1Chunk(uint32_t kIt, uint32_t l1Slot, uint32_t curHiLoad,
                                       uint32_t hiLoadStart, bool fullyPadded, uint32_t n1PerCore)
    {
        uint32_t kdIdx = kIt / c1_;
        uint32_t ccb = kIt - kdIdx * c1_;
        uint32_t validCh = tiling_->cin - ccb * cb_;
        if (validCh > cb_) validCh = cb_;
        int64_t di = (int64_t)curDo_ * (int64_t)tiling_->sd - (int64_t)tiling_->pdh
                     + (int64_t)kdIdx * (int64_t)tiling_->dd;
        bool validD = (di >= 0) && (di < (int64_t)tiling_->din);
        bool zeroFmap = fullyPadded || !validD;

        if (!zeroFmap) {
            Dn2NzParams p;
            p.dnNum = 1;
            p.nValue = (uint16_t)(curHiLoad * tiling_->win);
            p.dValue = (uint16_t)validCh;
            p.srcDnMatrixStride = 0;
            p.srcDValue = tiling_->din * tiling_->hin * tiling_->win;
            p.dstNzC0Stride = (uint16_t)(curHiLoad * tiling_->win);
            p.dstNzNStride = 1;
            p.dstNzMatrixStride = 0;
            uint64_t base = (uint64_t)batchIdx_ * tiling_->cin * tiling_->din * tiling_->hin * tiling_->win
                            + (uint64_t)ccb * cb_ * tiling_->din * tiling_->hin * tiling_->win
                            + (uint64_t)di * tiling_->hin * tiling_->win
                            + (uint64_t)hiLoadStart * tiling_->win;
            DataCopy(al1_[l1Slot * fmapElems_], xGm_[base], p);
        } else {
            // D slice outside the input (or the whole H/W window is padding):
            // the A tile of this K chunk must be exactly zero.  Load3D still
            // consumes it normally.
            InitConstValueParams<Tin> ivp(1, (uint16_t)(fmapBytes_ / 32), 0, (Tin)0);
            InitConstValue<Tin>(al1_[l1Slot * fmapElems_], ivp);
            PipeBarrier<PIPE_ALL>();
        }
        if (!tiling_->fullW) {
            LoadWeightChunk(ccb, kdIdx, l1Slot, validCh, n1PerCore);
        }
    }

    // Per-core N slice weight chunk of one Kd slice: [cb][Kh*Kw] -> NZ matching
    // Load3D's (kpos, ic) K order.  `slot` indexes the L1 weight ring.
    __aicore__ inline void LoadWeightChunk(uint32_t ccb, uint32_t kdIdx, uint32_t slot,
                                           uint32_t validCh, uint32_t n1PerCore)
    {
        Dn2NzParams p;
        p.dnNum = (uint16_t)actualCo_;
        p.nValue = (uint16_t)tiling_->khkw;
        p.dValue = (uint16_t)validCh;
        p.srcDnMatrixStride = tiling_->cin * tiling_->kdKhKw;
        p.srcDValue = tiling_->kdKhKw;
        p.dstNzC0Stride = (uint16_t)(tiling_->khkw * n1PerCore * N0);
        p.dstNzNStride = (uint16_t)(n1PerCore * N0);
        p.dstNzMatrixStride = c0_;
        uint64_t base = (uint64_t)nStart_ * tiling_->cin * tiling_->kdKhKw
                        + (uint64_t)ccb * cb_ * tiling_->kdKhKw
                        + (uint64_t)kdIdx * tiling_->khkw;
        DataCopy(bl1_[slot * wElems_], wGm_[base], p);
    }

    __aicore__ inline void Process()
    {
        if (!coreActive_ || actualM_ == 0) {
            return;
        }
        if (hwMode_) {
            ProcessHW();
        } else {
            ProcessM();
        }
    }

    // Bias and (when the whole weight fits) the resident weight copy.  Shared by
    // the M-mode and HW-mode kernels; the resident weight is loaded exactly once
    // per core and then reused for every chunk and every Do slice.
    __aicore__ inline void PrepareBiasAndWeight()
    {
        uint32_t n1PerCore = singleCoreCo_ / N0;
        // Bias: native-dtype GM -> L1 (zero padded to a 32B/16-element boundary)
        // -> C2 BiasTable.  The L1->BT copy converts half/bf16 to the float bias
        // table on the fly (no separate cast kernel, no host-side workspace).
        {
            const uint32_t nBias = CAup(actualCo_, M0);
            uint32_t blkCnt = (uint32_t)((uint64_t)nBias * sizeof(Tin) / 32);
            if (blkCnt < 2) blkCnt = 2;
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
            DataCopy(biasBT_, bL1, cp);
            qBiasBT_.EnQue(biasBT_);
            biasBT_ = qBiasBT_.DeQue<float>();
            qBiasL1_.FreeTensor(bL1);
            event_t evBias = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            SetFlag<HardEvent::MTE2_MTE1>(evBias);
            WaitFlag<HardEvent::MTE2_MTE1>(evBias);
        }

        // fullW: whole per-core weight (all Kd slices, all channel chunks) once.
        if (tiling_->fullW) {
            for (uint32_t kdIdx = 0; kdIdx < kd_; ++kdIdx) {
                for (uint32_t ccb = 0; ccb < c1_; ++ccb) {
                    uint32_t validCh = tiling_->cin - ccb * cb_;
                    if (validCh > cb_) validCh = cb_;
                    Dn2NzParams p;
                    p.dnNum = (uint16_t)actualCo_;
                    p.nValue = (uint16_t)tiling_->khkw;
                    p.dValue = (uint16_t)validCh;
                    p.srcDnMatrixStride = tiling_->cin * tiling_->kdKhKw;
                    p.srcDValue = tiling_->kdKhKw;
                    p.dstNzC0Stride = (uint16_t)(tiling_->khkw * n1PerCore * N0);
                    p.dstNzNStride = (uint16_t)(n1PerCore * N0);
                    p.dstNzMatrixStride = c0_;
                    uint64_t base = (uint64_t)nStart_ * tiling_->cin * tiling_->kdKhKw
                                    + (uint64_t)ccb * cb_ * tiling_->kdKhKw
                                    + (uint64_t)kdIdx * tiling_->khkw;
                    DataCopy(wFull_[(kdIdx * c1_ + ccb) * slabElems_], wGm_[base], p);
                }
            }
            event_t evWFull = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>());
            SetFlag<HardEvent::MTE2_MTE1>(evWFull);
            WaitFlag<HardEvent::MTE2_MTE1>(evWFull);
        }
    }

    __aicore__ inline void ProcessM()
    {
        uint32_t n1PerCore = singleCoreCo_ / N0;
        const uint32_t kChunk = kChunk_;
        const uint32_t kL0 = kL0_;
        const uint32_t kItersK = kItersK_;

        PrepareBiasAndWeight();

        event_t evL1Ready[2];
        event_t evL1Free[2];
        event_t evAM[2];
        event_t evBM[2];
        event_t evMA[2];
        event_t evMB[2];
        AllocEvents(evL1Ready, evL1Free, evAM, evBM, evMA, evMB);
        uint32_t l1Phase = 0;
        uint32_t l0Phase = 0;

        uint32_t mOff = 0;
        while (mOff < actualM_) {
            uint32_t mStart = mIdxStart_ + mOff;
            uint32_t curM = hoL0_;
            if (mOff + curM > actualM_) curM = actualM_ - mOff;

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

            uint64_t xt = (uint64_t)tiling_->sw | ((uint64_t)tiling_->sh << 6) |
                          ((uint64_t)tiling_->kw << 12) | ((uint64_t)tiling_->kh << 20) |
                          ((uint64_t)tiling_->dw << 28) | ((uint64_t)tiling_->dh << 36) |
                          ((uint64_t)cb_ << 48);
            // Load3D M field: chunk length plus the start column inside the row.
            // A flattened M range may start mid-row, so it must be carried in
            // every per-kL0 config0.
            uint64_t loadMExt = (rowSafeM_ != 0) ? curM : curMAlign;
            uint64_t xmTmp = ((uint64_t)loadMExt << 16) |
                             ((uint64_t)(mStart % tiling_->wout) << 48);

            // The H/W window and the Load3D register setup are independent of Do.
            uint8_t padList[4] = {(uint8_t)tiling_->pl, (uint8_t)tiling_->pr,
                                  (uint8_t)curPadTop, (uint8_t)255};
            Load3DSetFMatrixCal(curHiLoad, tiling_->win, padList);
            Load3DSetPaddingCal((float)0);
            LoadDataRepeatParamWithStride rp(0, 1, 0, (uint16_t)(curMAlign / M0));
            SetLoadDataRepeatWithStride(rp);

            for (uint32_t dcur = doStart_; dcur < doEnd_; ++dcur) {
                curDo_ = dcur;
                uint32_t l1Slot0 = l1Phase % l1Depth_;
                WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot0]);
                LoadL1Chunk(0, l1Slot0, curHiLoad, hiLoadStart, fullyPadded, n1PerCore);
                SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot0]);

                LocalTensor<float> cL0 = qCL0_.AllocTensor<float>();

                for (uint32_t kIt = 0; kIt < kIters_; ++kIt) {
                    uint32_t kdIdx = kIt / c1_;
                    uint32_t ccb = kIt - kdIdx * c1_;
                    uint32_t l1Slot = (l1Phase + kIt) % l1Depth_;
                    WaitFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot]);
                    // Prefetch the next K chunk as soon as its L1 slot is free,
                    // i.e. before this chunk's first Load3D.  Issuing it after
                    // the last Load3D (as the ring depth alone would allow)
                    // leaves the GM->L1 copy overlapping a single Mmad, which
                    // puts most of the MTE2 time on the critical path.
                    if (earlyL1_ && l1Depth_ > 1 && kIt + 1 < kIters_) {
                        uint32_t nextL1 = (l1Phase + kIt + 1) % l1Depth_;
                        WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                        LoadL1Chunk(kIt + 1, nextL1, curHiLoad, hiLoadStart, fullyPadded, n1PerCore);
                        SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                    }

                    for (uint32_t ki = 0; ki < kItersK; ++ki) {
                        const uint32_t kStart = ki * kL0;
                        uint32_t slotA = l0Phase % l0aDepth_;
                        uint32_t slotB = l0Phase % l0bDepth_;
                        event_t evA = evAM[slotA];
                        event_t evB = evBM[slotB];
                        event_t evMAId = evMA[slotA];
                        event_t evMBId = evMB[slotB];
                        LocalTensor<Tin> a = al0All_[slotA * l0aElems_];
                        LocalTensor<Tin> b = bl0All_[slotB * l0bElems_];

                        Load3DBitModeParam p3;
                        p3.SetConfig0((uint64_t)kL0 | ((uint64_t)kStart << 32) | xmTmp);
                        p3.SetConfig1(xt);
                        Load2DBitModeParam p2;
                        p2.SetMStartPosition(0);
                        p2.SetKStartPosition(kStart / c0_);
                        p2.SetMStep((uint16_t)n1PerCore);
                        p2.SetKStep((uint16_t)(kL0 / c0_));
                        p2.SetSrcStride((int32_t)n1PerCore);
                        p2.SetDstStride((uint16_t)n1PerCore);
                        p2.SetIfTranspose(false);

                        WaitFlag<HardEvent::M_MTE1>(evMAId);
                        WaitFlag<HardEvent::M_MTE1>(evMBId);
                        LoadData<TPosition::A2, TPosition::A1, Tin>(a, al1_[l1Slot * fmapElems_], p3);
                        if (tiling_->fullW) {
                            LoadData<TPosition::B2, TPosition::B1, Tin>(
                                b, wFull_[(kdIdx * c1_ + ccb) * slabElems_], p2);
                        } else {
                            LoadData<TPosition::B2, TPosition::B1, Tin>(b, bl1_[l1Slot * wElems_], p2);
                        }
                        SetFlag<HardEvent::MTE1_M>(evA);
                        SetFlag<HardEvent::MTE1_M>(evB);
                        if (ki + 1 == kItersK) {
                            SetFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot]);
                            // Single-slot ring: the next chunk reuses this very
                            // slot, so its copy can only start after this
                            // chunk's last Load3D.
                            if ((l1Depth_ == 1 || !earlyL1_) && kIt + 1 < kIters_) {
                                uint32_t nextL1 = (l1Phase + kIt + 1) % l1Depth_;
                                WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                                LoadL1Chunk(kIt + 1, nextL1, curHiLoad, hiLoadStart, fullyPadded, n1PerCore);
                                SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evA);
                        WaitFlag<HardEvent::MTE1_M>(evB);
                        MmadParams mp;
                        mp.m = curMAlign;
                        mp.n = singleCoreCo_;
                        mp.k = kL0;
                        mp.unitFlag = (kIt + 1 == kIters_ && ki + 1 == kItersK) ? 3 : 2;
                        mp.cmatrixInitVal = false;
                        mp.cmatrixSource = (kIt == 0 && ki == 0);
                        Mmad(cL0, a, b, mp);
                        SetFlag<HardEvent::M_MTE1>(evMAId);
                        SetFlag<HardEvent::M_MTE1>(evMBId);
                        l0Phase++;
                    }
                }
                l1Phase = (l1Phase + kIters_) % l1Depth_;
                qCL0_.EnQue(cL0);
                CopyOut(curM, curMAlign, mStart, dcur);
            }
            mOff += curM;
        }
    }

    // -----------------------------------------------------------------------
    // HW-mode: per-core Ho x Wo rectangle of every Do slice.  Chunks are
    // hoL0 x woL0; the fmap window is copied per input row when it is narrower
    // than a full input row, and padding is clipped so the hardware's derived
    // Wo equals the chunk width exactly.
    // -----------------------------------------------------------------------
    struct HwGeo {
        uint32_t hoStart = 0, woStart = 0;
        uint32_t curHo = 0, curWo = 0, curM = 0, curMAlign = 0;
        uint32_t hiLoadStart = 0, curHiLoad = 0, curWi = 0, wiLoadStart = 0;
        uint32_t padL = 0, padR = 0, padTop = 0;
        uint64_t outOffset = 0;
        bool fullyPadded = false;
    };

    // Geometry of one (hoOff, woOff) chunk of this core.  The last Wo chunk is
    // shifted back so every non-full-width chunk is 16-aligned on the output.
    __aicore__ inline void PrepareHwGeo(uint32_t hoOff, uint32_t woOff, HwGeo &gh)
    {
        uint32_t curHo = hoL0_;
        if (hoOff + curHo > actualHo_) curHo = actualHo_ - hoOff;
        uint32_t curWo = woL0_;
        if (woOff + curWo > actualWo_) {
            if (actualWo_ >= curWo) {
                woOff = actualWo_ - curWo;
            } else {
                curWo = actualWo_ - woOff;
            }
        }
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
        uint32_t wiTotal = wiE - wiS + 1;
        bool padW;
        if (wiS >= tiling_->win + tiling_->pl) {
            // The whole chunk lies right of the input: one virtual column plus
            // the remaining ones as right padding keeps the derived Wo exact.
            gh.padL = 0;
            gh.padR = wiTotal - 1;
            gh.curWi = 1;
            gh.wiLoadStart = 0;
            padW = true;
        } else if (wiE < tiling_->pl) {
            gh.padL = wiTotal - 1;
            gh.padR = 0;
            gh.curWi = 1;
            gh.wiLoadStart = 0;
            padW = true;
        } else {
            uint32_t padL = 0;
            uint32_t padR = 0;
            uint32_t wiLoadStart = 0;
            uint32_t curWi = wiTotal;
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
            gh.padL = padL;
            gh.padR = padR;
            gh.curWi = curWi;
            gh.wiLoadStart = wiLoadStart;
            padW = (curWi == 0);
        }
        gh.fullyPadded = padH || padW;
    }

    // One (kd, cb) chunk of the chunk's fmap window plus its weight slice.
    __aicore__ inline void LoadHwChunk(uint32_t kIt, uint32_t l1Slot, const HwGeo &gh, uint32_t n1PerCore)
    {
        uint32_t kdIdx = kIt / c1_;
        uint32_t ccb = kIt - kdIdx * c1_;
        uint32_t validCh = tiling_->cin - ccb * cb_;
        if (validCh > cb_) validCh = cb_;
        int64_t di = (int64_t)curDo_ * (int64_t)tiling_->sd - (int64_t)tiling_->pdh
                     + (int64_t)kdIdx * (int64_t)tiling_->dd;
        bool validD = (di >= 0) && (di < (int64_t)tiling_->din);
        if (gh.fullyPadded || !validD) {
            // D slice outside the input (or the whole H/W window is padding):
            // the A tile of this K chunk must be exactly zero.
            InitConstValueParams<Tin> ivp(1, (uint16_t)(fmapBytes_ / 32), 0, (Tin)0);
            InitConstValue<Tin>(al1_[l1Slot * fmapElems_], ivp);
            PipeBarrier<PIPE_ALL>();
        } else {
            Dn2NzParams p;
            p.dValue = (uint16_t)validCh;
            p.srcDValue = tiling_->din * tiling_->hin * tiling_->win;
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
            uint64_t base = (uint64_t)batchIdx_ * tiling_->cin * tiling_->din * tiling_->hin * tiling_->win
                            + (uint64_t)ccb * cb_ * tiling_->din * tiling_->hin * tiling_->win
                            + (uint64_t)di * tiling_->hin * tiling_->win
                            + (uint64_t)gh.hiLoadStart * tiling_->win + gh.wiLoadStart;
            DataCopy(al1_[l1Slot * fmapElems_], xGm_[base], p);
        }
        if (!tiling_->fullW) {
            LoadWeightChunk(ccb, kdIdx, l1Slot, validCh, n1PerCore);
        }
    }

    __aicore__ inline void ProcessHW()
    {
        uint32_t n1PerCore = singleCoreCo_ / N0;
        const uint32_t kL0 = kL0_;
        const uint32_t kItersK = kItersK_;

        PrepareBiasAndWeight();

        event_t evL1Ready[2];
        event_t evL1Free[2];
        event_t evAM[2];
        event_t evBM[2];
        event_t evMA[2];
        event_t evMB[2];
        AllocEvents(evL1Ready, evL1Free, evAM, evBM, evMA, evMB);

        uint32_t l1Phase = 0;
        uint32_t l0Phase = 0;

        const uint64_t xt = (uint64_t)tiling_->sw | ((uint64_t)tiling_->sh << 6) |
                            ((uint64_t)tiling_->kw << 12) | ((uint64_t)tiling_->kh << 20) |
                            ((uint64_t)tiling_->dw << 28) | ((uint64_t)tiling_->dh << 36) |
                            ((uint64_t)cb_ << 48);

        for (uint32_t hoOff = 0; hoOff < actualHo_; hoOff += hoL0_) {
            for (uint32_t woOff = 0; woOff < actualWo_;) {
                HwGeo gh;
                PrepareHwGeo(hoOff, woOff, gh);
                woOff = (gh.woStart - woIdxStart_) + gh.curWo;

                // The H/W window and the Load3D register setup are independent of Do.
                uint8_t padList[4] = {(uint8_t)gh.padL, (uint8_t)gh.padR,
                                      (uint8_t)gh.padTop, (uint8_t)255};
                Load3DSetFMatrixCal((uint16_t)gh.curHiLoad, (uint16_t)gh.curWi, padList);
                Load3DSetPaddingCal((float)0);
                LoadDataRepeatParamWithStride rp(0, 1, 0, (uint16_t)(gh.curMAlign / M0));
                SetLoadDataRepeatWithStride(rp);
                // The window starts at this chunk, so posM is always 0.
                const uint64_t xmTmp = (uint64_t)gh.curMAlign << 16;

                for (uint32_t dcur = doStart_; dcur < doEnd_; ++dcur) {
                    curDo_ = dcur;
                    uint32_t l1Slot0 = l1Phase % l1Depth_;
                    WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot0]);
                    LoadHwChunk(0, l1Slot0, gh, n1PerCore);
                    SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot0]);

                    LocalTensor<float> cL0 = qCL0_.AllocTensor<float>();

                    for (uint32_t kIt = 0; kIt < kIters_; ++kIt) {
                        uint32_t kdIdx = kIt / c1_;
                        uint32_t ccb = kIt - kdIdx * c1_;
                        uint32_t l1Slot = (l1Phase + kIt) % l1Depth_;
                        WaitFlag<HardEvent::MTE2_MTE1>(evL1Ready[l1Slot]);
                        // Same early prefetch as ProcessM: start the next K
                        // chunk's GM->L1 copy before this chunk's Load3D so the
                        // copy overlaps the whole chunk instead of one Mmad.
                        if (earlyL1_ && l1Depth_ > 1 && kIt + 1 < kIters_) {
                            uint32_t nextL1 = (l1Phase + kIt + 1) % l1Depth_;
                            WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                            LoadHwChunk(kIt + 1, nextL1, gh, n1PerCore);
                            SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                        }

                        for (uint32_t ki = 0; ki < kItersK; ++ki) {
                            const uint32_t kStart = ki * kL0;
                            uint32_t slotA = l0Phase % l0aDepth_;
                            uint32_t slotB = l0Phase % l0bDepth_;
                            event_t evA = evAM[slotA];
                            event_t evB = evBM[slotB];
                            event_t evMAId = evMA[slotA];
                            event_t evMBId = evMB[slotB];
                            LocalTensor<Tin> a = al0All_[slotA * l0aElems_];
                            LocalTensor<Tin> b = bl0All_[slotB * l0bElems_];

                            Load3DBitModeParam p3;
                            p3.SetConfig0((uint64_t)kL0 | ((uint64_t)kStart << 32) | xmTmp);
                            p3.SetConfig1(xt);
                            Load2DBitModeParam p2;
                            p2.SetMStartPosition(0);
                            p2.SetKStartPosition(kStart / c0_);
                            p2.SetMStep((uint16_t)n1PerCore);
                            p2.SetKStep((uint16_t)(kL0 / c0_));
                            p2.SetSrcStride((int32_t)n1PerCore);
                            p2.SetDstStride((uint16_t)n1PerCore);
                            p2.SetIfTranspose(false);

                            WaitFlag<HardEvent::M_MTE1>(evMAId);
                            WaitFlag<HardEvent::M_MTE1>(evMBId);
                            LoadData<TPosition::A2, TPosition::A1, Tin>(a, al1_[l1Slot * fmapElems_], p3);
                            if (tiling_->fullW) {
                                LoadData<TPosition::B2, TPosition::B1, Tin>(
                                    b, wFull_[(kdIdx * c1_ + ccb) * slabElems_], p2);
                            } else {
                                LoadData<TPosition::B2, TPosition::B1, Tin>(b, bl1_[l1Slot * wElems_], p2);
                            }
                            SetFlag<HardEvent::MTE1_M>(evA);
                            SetFlag<HardEvent::MTE1_M>(evB);
                            if (ki + 1 == kItersK) {
                                SetFlag<HardEvent::MTE1_MTE2>(evL1Free[l1Slot]);
                                // Single-slot ring: this slot is reused by the
                                // next chunk, so it can only be refilled after
                                // the last Load3D.
                                if ((l1Depth_ == 1 || !earlyL1_) && kIt + 1 < kIters_) {
                                    uint32_t nextL1 = (l1Phase + kIt + 1) % l1Depth_;
                                    WaitFlag<HardEvent::MTE1_MTE2>(evL1Free[nextL1]);
                                    LoadHwChunk(kIt + 1, nextL1, gh, n1PerCore);
                                    SetFlag<HardEvent::MTE2_MTE1>(evL1Ready[nextL1]);
                                }
                            }
                            WaitFlag<HardEvent::MTE1_M>(evA);
                            WaitFlag<HardEvent::MTE1_M>(evB);
                            MmadParams mp;
                            mp.m = gh.curMAlign;
                            mp.n = singleCoreCo_;
                            mp.k = kL0;
                            mp.unitFlag = (kIt + 1 == kIters_ && ki + 1 == kItersK) ? 3 : 2;
                            mp.cmatrixInitVal = false;
                            mp.cmatrixSource = (kIt == 0 && ki == 0);
                            Mmad(cL0, a, b, mp);
                            SetFlag<HardEvent::M_MTE1>(evMAId);
                            SetFlag<HardEvent::M_MTE1>(evMBId);
                            l0Phase++;
                        }
                    }
                    l1Phase = (l1Phase + kIters_) % l1Depth_;
                    qCL0_.EnQue(cL0);
                    CopyOutHW(gh, dcur);
                }
            }
        }
    }

    __aicore__ inline void CopyOutHW(const HwGeo &gh, uint32_t dcur)
    {
        LocalTensor<float> cL0 = qCL0_.DeQue<float>();
        uint64_t hwOut = (uint64_t)tiling_->hout * tiling_->wout;
        uint64_t dPlane = (uint64_t)tiling_->dout * hwOut;
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = actualCo_;
        fp.srcStride = gh.curMAlign;
        fp.dstStride = (uint32_t)dPlane;
        SetQuantPre(fp);
        fp.unitFlag = 3;
        fp.params.srcNzC0Stride = 1;
        if (gh.curWo == tiling_->wout) {
            fp.mSize = gh.curM;
            fp.params.dnNum = 1;
            fp.params.srcNzMatrixStride = gh.curMAlign * ((singleCoreCo_ + N0 - 1) / N0);
            fp.params.dstDnMatrixStride = (uint32_t)dPlane;
        } else {
            fp.mSize = gh.curWo;
            fp.params.dnNum = (uint16_t)gh.curHo;
            fp.params.srcNzMatrixStride = (uint16_t)gh.curWo;
            fp.params.dstDnMatrixStride = (uint32_t)tiling_->wout;
        }
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cout * dPlane
                        + (uint64_t)nStart_ * dPlane
                        + (uint64_t)dcur * hwOut + gh.outOffset;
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

    __aicore__ inline void CopyOut(uint32_t curM, uint32_t curMAlign, uint32_t outOffset, uint32_t dcur)
    {
        LocalTensor<float> cL0 = qCL0_.DeQue<float>();
        uint64_t hwOut = (uint64_t)tiling_->hout * tiling_->wout;
        uint64_t dPlane = (uint64_t)tiling_->dout * hwOut;
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = actualCo_;
        fp.mSize = curM;
        fp.srcStride = curMAlign;
        fp.dstStride = (uint32_t)dPlane;
        SetQuantPre(fp);
        fp.unitFlag = 3;
        fp.params.dnNum = 1;
        fp.params.srcNzMatrixStride = curMAlign * ((singleCoreCo_ + N0 - 1) / N0);
        fp.params.dstDnMatrixStride = (uint32_t)dPlane;
        fp.params.srcNzC0Stride = 1;
        uint64_t base = (uint64_t)batchIdx_ * tiling_->cout * dPlane
                        + (uint64_t)nStart_ * dPlane
                        + (uint64_t)dcur * hwOut + outOffset;
        Fixpipe<Tin, float, CFG_COLUMN_MAJOR>(fGm_[base], cL0, fp);
        qCL0_.FreeTensor(cL0);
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
    uint32_t l0aElems_ = 0, l0bElems_ = 0;
    uint32_t l0aDepth_ = 1, l0bDepth_ = 1, l1Depth_ = 1;
    uint32_t fmapElems_ = 0, wElems_ = 0;
    uint32_t slabElems_ = 0;
    uint32_t fmapBytes_ = 32, wBytes_ = 32;
    GlobalTensor<Tin> xGm_, wGm_;
    GlobalTensor<Tin> fGm_;
    GlobalTensor<Tin> biasGm_;
    const Conv3DTiling *tiling_;
    uint32_t batchIdx_ = 0, nIdx_ = 0, doIdx_ = 0, mIdx_ = 0;
    uint32_t totalM_ = 0, mIdxStart_ = 0, actualM_ = 0, nStart_ = 0, hoL0_ = 0;
    uint32_t singleCoreCo_ = 0, c0_ = 8, cb_ = 8;
    uint32_t kd_ = 1, c1_ = 1, kIters_ = 1;
    uint32_t kChunk_ = 1, kL0_ = 1, kItersK_ = 1;
    uint32_t doStart_ = 0, doEnd_ = 0, curDo_ = 0;
    uint32_t rowSafeM_ = 0;
    uint32_t hwMode_ = 0;
    uint32_t earlyL1_ = 0;
    uint32_t hoIdx_ = 0, woIdx_ = 0, hoIdxStart_ = 0, woIdxStart_ = 0;
    uint32_t actualHo_ = 0, actualWo_ = 0, woL0_ = 0, actualCo_ = 0;
    uint32_t tilePosAlign_ = 0;
    bool coreActive_ = false;
};

template <typename Tin>
__global__ __aicore__ __cube__ void conv3d_cube_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y,
                                                       Conv3DTiling tiling)
{
    Conv3DKernel<Tin> op;
    op.Init(x, w, bias, y, tiling);
    op.Process();
}

extern "C" {
// Default entry: uses the built-in calibration (kConv3DCostModelDefault).
// Same behavior as conv3d_calc_tiling_cm() with that model passed in.
void conv3d_calc_tiling(Conv3DTiling *out, uint32_t batch, uint32_t cin, uint32_t din, uint32_t hin,
                        uint32_t win, uint32_t cout, uint32_t kd, uint32_t kh, uint32_t kw, uint32_t sd,
                        uint32_t sh, uint32_t sw, uint32_t dd, uint32_t dh, uint32_t dw, uint32_t pdh,
                        uint32_t pdt, uint32_t pt, uint32_t pb, uint32_t pl, uint32_t pr, uint32_t dtypeCode)
{
    *out = calc_conv3d_tiling(batch, cin, din, hin, win, cout, kd, kh, kw, sd, sh, sw, dd, dh, dw,
                              pdh, pdt, pt, pb, pl, pr, dtypeCode);
}

// Cost-model entry: same tiling logic, with per-target rate calibration supplied
// by the caller.  Use this when the target SoC differs from the built-in
// calibration; only the candidate ranking changes, never correctness.
void conv3d_calc_tiling_cm(Conv3DTiling *out, uint32_t batch, uint32_t cin, uint32_t din,
                           uint32_t hin, uint32_t win, uint32_t cout, uint32_t kd, uint32_t kh,
                           uint32_t kw, uint32_t sd, uint32_t sh, uint32_t sw, uint32_t dd,
                           uint32_t dh, uint32_t dw, uint32_t pdh, uint32_t pdt, uint32_t pt,
                           uint32_t pb, uint32_t pl, uint32_t pr, uint32_t dtypeCode,
                           Conv3DCostModel cm)
{
    *out = calc_conv3d_tiling(batch, cin, din, hin, win, cout, kd, kh, kw, sd, sh, sw, dd, dh, dw,
                              pdh, pdt, pt, pb, pl, pr, dtypeCode, cm);
}

void launch_conv3d_kernel(GM_ADDR x, GM_ADDR w, GM_ADDR bias, GM_ADDR y, const Conv3DTiling &tiling,
                          uint32_t blocks, uint32_t inCode, void *stream)
{
    if (inCode == 1) {
        conv3d_cube_kernel<float><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    } else if (inCode == 2) {
        conv3d_cube_kernel<bfloat16_t><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    } else {
        conv3d_cube_kernel<half><<<blocks, nullptr, stream>>>(x, w, bias, y, tiling);
    }
}

}  // extern "C"
