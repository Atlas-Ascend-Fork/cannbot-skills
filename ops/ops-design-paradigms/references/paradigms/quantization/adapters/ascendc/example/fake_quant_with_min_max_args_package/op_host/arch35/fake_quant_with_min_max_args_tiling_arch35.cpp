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
 * \file fake_quant_with_min_max_args_tiling_arch35.cpp
 * \brief
 *
 * Host-side Nudge (per design §1.1 & §5):
 *   H1) scaleInv = (qMax-qMin)/(fMax-fMin)  [re-divide, NOT 1/scale]
 *   H2) zeroPointFromMin = qMin - fMin/scale  [division, NOT * scaleInv]
 *   H3) nudgedZeroPoint = std::round(zeroPointFromMin)  [round-half-away，TF StdRound 同义]
 *   H4) clip: TF 严格 < qMin / > qMax 走边界，边界点走 round（整数自映射）
 *   H5) quantZero = floor(-nudgedMin * scaleInv + ROUND_BIAS)  [based on nudgedMin, NOT reusing nudgedZeroPoint]
 */

#include "fake_quant_with_min_max_args_tiling_arch35.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "../../op_kernel/arch35/fake_quant_with_min_max_args_struct.h"

using namespace FakeQuantWithMinMaxArgsOp;

namespace optiling {

constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t ATTR_MIN_INDEX = 0;
constexpr size_t ATTR_MAX_INDEX = 1;
constexpr size_t ATTR_NUM_BITS_INDEX = 2;
constexpr size_t ATTR_NARROW_RANGE_INDEX = 3;
constexpr size_t SYNC_WORKSPACE_SIZE = 0;
constexpr int64_t DEFAULT_BASE_LEN = 8192; // 32KB per buffer (fp32)
constexpr int64_t BLOCK_ALIGN_FP32 = 8;    // 32B / 4B
constexpr int64_t VL_ELEM_FP32 = 64; // VECTOR_REG_WIDTH/sizeof(float)=256/4，kernel 无掩码整寄存器加载宽度
constexpr int64_t BUFF_NUM = 2;      // in + out double-buffering => 2 * 2 buffers logically
constexpr int64_t MIN_BLOCK_FACTOR = 64;   // 至少给单核 256B 工作量
constexpr int64_t UB_RESERVE_BYTES = 2048; // UB 预算预留
constexpr int64_t IO_BUFFER_NUM = 2;       // in + out 两类 buffer
constexpr float ROUND_BIAS = 0.5f;         // floor(z + 0.5)
constexpr float DEFAULT_MIN = -6.0f;
constexpr float DEFAULT_MAX = 6.0f;
constexpr int64_t DEFAULT_NUM_BITS = 8;
constexpr size_t MIN_RANK = 1;
constexpr size_t MAX_RANK = 8;
constexpr int64_t MAX_TILING_ELEMS = std::numeric_limits<int64_t>::max() / 2;

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF((coreNum_ <= 0 || ubSize_ == 0),
                OP_LOGE(context_->GetNodeName(),
                        "FakeQuantWithMinMaxArgs GetPlatformInfo failed, coreNum:%ld, ubSize:%lu.", coreNum_, ubSize_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::GetOpParam()
{
    // Shape -> totalLen.
    auto xShape = context_->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    const gert::Shape& shape = xShape->GetStorageShape();
    const size_t rank = shape.GetDimNum();
    OP_CHECK_IF((rank < MIN_RANK || rank > MAX_RANK),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs rank must be in [%zu,%zu], got %zu.",
                        MIN_RANK, MAX_RANK, rank),
                return ge::GRAPH_FAILED);
    totalLen_ = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF((dim < 0 || (dim != 0 && totalLen_ > MAX_TILING_ELEMS / dim)),
                    OP_LOGE(context_->GetNodeName(), "Invalid input shape at dim %zu: %ld, accumulated totalLen %ld.",
                            i, dim, totalLen_),
                    return ge::GRAPH_FAILED);
        totalLen_ *= dim;
    }

    // Dtype check (kernel only supports fp32).
    auto xDesc = context_->GetInputDesc(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_IF((xDesc->GetDataType() != ge::DT_FLOAT),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs only supports float32 input."),
                return ge::GRAPH_FAILED);

    // Attrs.
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const float* attrMin = attrs->GetAttrPointer<float>(ATTR_MIN_INDEX);
    const float* attrMax = attrs->GetAttrPointer<float>(ATTR_MAX_INDEX);
    const int64_t* attrNumBits = attrs->GetAttrPointer<int64_t>(ATTR_NUM_BITS_INDEX);
    const bool* attrNarrowRange = attrs->GetAttrPointer<bool>(ATTR_NARROW_RANGE_INDEX);

    fMin_ = (attrMin != nullptr) ? *attrMin : DEFAULT_MIN;
    fMax_ = (attrMax != nullptr) ? *attrMax : DEFAULT_MAX;
    numBits_ = (attrNumBits != nullptr) ? *attrNumBits : DEFAULT_NUM_BITS;
    narrowRange_ = (attrNarrowRange != nullptr) ? *attrNarrowRange : false;

    OP_CHECK_IF((std::isnan(fMin_) || std::isnan(fMax_) || std::isinf(fMin_) || std::isinf(fMax_)),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs requires finite min/max, got min=%f max=%f.",
                        fMin_, fMax_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((fMin_ >= fMax_),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs requires min < max, got min=%f max=%f.",
                        fMin_, fMax_),
                return ge::GRAPH_FAILED);
    // min/max 各自有限且 min<max 仍可能使 (max-min) 在 float32 中溢出为 inf（如 min=-1e38,max=2.5e38），
    // 导致 scale=inf/scaleInv=0/nudgedMin=NaN。此处直接拒绝该合法值域边界，避免 NaN 传播。
    OP_CHECK_IF(
        (std::isinf(fMax_ - fMin_)),
        OP_LOGE(context_->GetNodeName(),
                "FakeQuantWithMinMaxArgs requires (max-min) finite in float32 (no overflow), got min=%f max=%f.", fMin_,
                fMax_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (numBits_ < 2 || numBits_ > 16),
        OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs num_bits must be in [2,16], got %ld.", numBits_),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::CalcNudge()
{
    // TF Eigen Nudge() algorithm with all H1-H5 precision-sensitive cases handled.
    const float qMinF = narrowRange_ ? 1.0f : 0.0f;
    const float qMaxF = static_cast<float>((1ULL << static_cast<uint32_t>(numBits_)) - 1ULL);

    const float scale = (fMax_ - fMin_) / (qMaxF - qMinF); // 反量化
    // H1: scaleInv must be re-divided, NOT 1/scale.
    const float scaleInv = (qMaxF - qMinF) / (fMax_ - fMin_);

    // H2: zeroPointFromMin uses division (qMin - fMin / scale), NOT (qMin - fMin * scaleInv).
    const float zeroPointFromMin = qMinF - fMin_ / scale;

    // H3 & H4: TF 源码为严格开区间比较（zero_point_from_min < qMin / > qMax 才 clip），
    // 边界点（== qMin/== qMax）走 StdRound（round-half-away，整数取整返回自身，结果等价）。
    float nudgedZeroPoint = 0.0f;
    if (zeroPointFromMin < qMinF) {
        nudgedZeroPoint = qMinF;
    } else if (zeroPointFromMin > qMaxF) {
        nudgedZeroPoint = qMaxF;
    } else {
        nudgedZeroPoint = std::round(zeroPointFromMin);
    }

    const float nudgedMin = (qMinF - nudgedZeroPoint) * scale;
    const float nudgedMax = (qMaxF - nudgedZeroPoint) * scale;

    // H5: quantZero must be recomputed from nudgedMin, NOT directly reuse nudgedZeroPoint.
    const float quantZero = std::floor(-nudgedMin * scaleInv + ROUND_BIAS);

    // 兜底校验：区间宽度过小（如 min=0,max=最小正子正规数）时 (max-min) 虽有限，
    // 但 scale 下溢为 0 / scaleInv 溢出为 inf，零点和 nudged 参数会退化为 NaN/Inf。
    // 此处统一拦截：任一量化参数非有限 或 scale<=0 均视为无法表示的区间，拒绝。
    const bool nudgeFinite = std::isfinite(scale) && std::isfinite(scaleInv) && std::isfinite(zeroPointFromMin) &&
                             std::isfinite(nudgedMin) && std::isfinite(nudgedMax) && std::isfinite(quantZero) &&
                             std::isfinite(nudgedZeroPoint);
    OP_CHECK_IF(!nudgeFinite || scale <= 0.0f,
                OP_LOGE(context_->GetNodeName(),
                        "FakeQuantWithMinMaxArgs: interval [%f,%f] not representable in float32 (scale=%f "
                        "scaleInv=%f zp=%f nudgedMin=%f nudgedMax=%f quantZero=%f)",
                        fMin_, fMax_, scale, scaleInv, zeroPointFromMin, nudgedMin, nudgedMax, quantZero),
                return ge::GRAPH_FAILED);

    tilingData_.nudgedMin = nudgedMin;
    tilingData_.nudgedMax = nudgedMax;
    tilingData_.scale = scale;
    tilingData_.scaleInv = scaleInv;
    tilingData_.quantZero = quantZero;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::CalcTiling()
{
    if (totalLen_ == 0) {
        numCore_ = 0;
        blockFactor_ = 0;
        blockTailFactor_ = 0;
        baseLen_ = DEFAULT_BASE_LEN;
        return ge::GRAPH_SUCCESS;
    }

    // baseLen: 限制在 UB 单次能放下 2 份 fp32 buffer 的范围内（in + out），
    //          每份双缓冲（BUFF_NUM），保留少量预留。
    int64_t ubAvail = static_cast<int64_t>(ubSize_) - UB_RESERVE_BYTES;
    int64_t maxBaseLen = ubAvail / (IO_BUFFER_NUM * BUFF_NUM * static_cast<int64_t>(sizeof(float)));
    // 向下对齐到 VL_ELEM_FP32：kernel Compute 无掩码整寄存器加载按 VL=64 整块读取，
    // baseLen 必须是 64 的倍数，才能保证任意 dataCount<=baseLen 的末 repeat 加载不越出缓冲
    // （否则 baseLen<64 时单次 256B 加载即越过 baseLen*4B 的缓冲边界）。
    maxBaseLen = (maxBaseLen / VL_ELEM_FP32) * VL_ELEM_FP32;
    if (maxBaseLen <= 0) {
        OP_LOGE(context_->GetNodeName(), "UB size %lu too small for fake_quant_with_min_max_args.", ubSize_);
        return ge::GRAPH_FAILED;
    }
    baseLen_ = (DEFAULT_BASE_LEN < maxBaseLen) ? DEFAULT_BASE_LEN : maxBaseLen;
    if (baseLen_ > totalLen_) {
        // 数据少于一份 baseLen，向上取整对齐到 VL_ELEM_FP32（防止 0 且满足整寄存器加载）。
        baseLen_ = ((totalLen_ + VL_ELEM_FP32 - 1) / VL_ELEM_FP32) * VL_ELEM_FP32;
        if (baseLen_ == 0) {
            baseLen_ = VL_ELEM_FP32;
        }
    }

    // 选核数：每核工作量不少于 MIN_BLOCK_FACTOR，但不超过 coreNum_。
    int64_t coreUpper = (totalLen_ + MIN_BLOCK_FACTOR - 1) / MIN_BLOCK_FACTOR;
    numCore_ = (coreNum_ < coreUpper) ? coreNum_ : coreUpper;
    if (numCore_ < 1) {
        numCore_ = 1;
    }

    // blockFactor: 向 BLOCK_ALIGN_FP32 对齐，让每核都能整块对齐搬运。
    int64_t bf = (totalLen_ + numCore_ - 1) / numCore_;
    bf = ((bf + BLOCK_ALIGN_FP32 - 1) / BLOCK_ALIGN_FP32) * BLOCK_ALIGN_FP32;
    if (bf == 0) {
        bf = BLOCK_ALIGN_FP32;
    }
    // 调整 numCore_ 以保证守恒：blockFactor*(numCore-1) + blockTail == totalLen
    numCore_ = (totalLen_ + bf - 1) / bf;
    if (numCore_ > coreNum_) {
        numCore_ = coreNum_;
    }
    blockFactor_ = bf;
    blockTailFactor_ = totalLen_ - blockFactor_ * (numCore_ - 1);

    OP_CHECK_IF((blockTailFactor_ <= 0 || blockTailFactor_ > blockFactor_),
                OP_LOGE(context_->GetNodeName(), "tiling not conservative: totalLen=%ld numCore=%ld bf=%ld bt=%ld",
                        totalLen_, numCore_, blockFactor_, blockTailFactor_),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::WriteTilingData()
{
    tilingData_.totalLen = totalLen_;
    tilingData_.numCore = numCore_;
    tilingData_.blockFactor = blockFactor_;
    tilingData_.blockTailFactor = blockTailFactor_;
    tilingData_.baseLen = baseLen_;

    tilingKey_ = GET_TPL_TILING_KEY(static_cast<uint64_t>(FAKE_QUANT_WITH_MIN_MAX_ARGS_TPL_DEFAULT));

    context_->SetBlockDim(static_cast<uint32_t>(numCore_ > 0 ? numCore_ : 1));
    context_->SetTilingKey(tilingKey_);

    const size_t dataSize = sizeof(tilingData_);
    auto rawTiling = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTiling);
    errno_t ret =
        memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(), reinterpret_cast<void*>(&tilingData_), dataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s tiling failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    rawTiling->SetDataSize(dataSize);

    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = SYNC_WORKSPACE_SIZE;

    OP_LOGD(context_->GetNodeName(),
            "FakeQuantWithMinMaxArgs tiling: totalLen=%ld numCore=%ld blockFactor=%ld blockTail=%ld baseLen=%ld "
            "nudgedMin=%f nudgedMax=%f scale=%f scaleInv=%f quantZero=%f tilingKey=%lu",
            totalLen_, numCore_, blockFactor_, blockTailFactor_, baseLen_, tilingData_.nudgedMin, tilingData_.nudgedMax,
            tilingData_.scale, tilingData_.scaleInv, tilingData_.quantZero, tilingKey_);
    OP_LOGI(context_->GetNodeName(),
            "FakeQuantWithMinMaxArgs TilingData: totalLen=%ld numCore=%ld blockFactor=%ld blockTail=%ld baseLen=%ld "
            "nudgedMin=%f nudgedMax=%f scale=%f scaleInv=%f quantZero=%f tilingKey=%lu",
            totalLen_, numCore_, blockFactor_, blockTailFactor_, baseLen_, tilingData_.nudgedMin, tilingData_.nudgedMax,
            tilingData_.scale, tilingData_.scaleInv, tilingData_.quantZero, tilingKey_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantWithMinMaxArgsTilingArch35::DoTiling()
{
    OP_CHECK_IF((GetPlatformInfo() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs GetPlatformInfo failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((GetOpParam() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs GetOpParam failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((CalcNudge() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs CalcNudge failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF((CalcTiling() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "FakeQuantWithMinMaxArgs CalcTiling failed."),
                return ge::GRAPH_FAILED);
    return WriteTilingData();
}

static ge::graphStatus TilingForFakeQuantWithMinMaxArgs(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("FakeQuantWithMinMaxArgs", "Tiling context is null."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "Enter TilingForFakeQuantWithMinMaxArgs");
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    FakeQuantWithMinMaxArgsTilingArch35 tiling(context);
    return tiling.DoTiling();
}

IMPL_OP_OPTILING(FakeQuantWithMinMaxArgs).Tiling(TilingForFakeQuantWithMinMaxArgs);

} // namespace optiling
