/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <limits>

#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "exe_graph/runtime/shape.h"
#include "op_common/log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "custom_rfft1d_tiling.h"
#include "dft_gen_tiling.h"
#include "rfft_plan_gen_tiling.h"
#include "../../op_kernel/arch35/custom_rfft1d_tiling_data.h"

namespace optiling {

static bool CheckedAddU64(const uint64_t lhs, const uint64_t rhs, uint64_t& result)
{
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

static bool CheckedMulU64(const uint64_t lhs, const uint64_t rhs, uint64_t& result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

static ge::graphStatus CustomRfft1DTilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 0;
    uint64_t aivNum = 0;
    uint64_t ubSize = 0;
    uint64_t l0aSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t l1Size = 0;
    uint64_t libApiWorkSpaceSize = 0;
    auto platformPtr = context->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const CustomRfft1DCompileInfo*>(context->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compile info is null"), return ge::GRAPH_FAILED);
        coreNum = static_cast<uint32_t>(compileInfoPtr->coreNum);
        aivNum = compileInfoPtr->aivNum;
        ubSize = compileInfoPtr->ubSize;
        l0aSize = compileInfoPtr->l0aSize;
        l0bSize = compileInfoPtr->l0bSize;
        l0cSize = compileInfoPtr->l0cSize;
        l1Size = compileInfoPtr->l1Size;
        libApiWorkSpaceSize = compileInfoPtr->libApiWorkSpaceSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAic());
        aivNum = ascendcPlatform.GetCoreNumAiv();
        // 预留 SIMT 运行上下文后，通过平台接口读取实际可用 UB。
        ascendcPlatform.ReserveLocalMemory(platform_ascendc::ReservedSize::RESERVED_SIZE_32K);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        libApiWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    }
    OP_CHECK_IF(coreNum < 1 || aivNum < 1, OP_LOGE(context, "coreNum/aivNum < 1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(aivNum > std::numeric_limits<uint32_t>::max(), OP_LOGE(context, "aivNum overflows uint32_t"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0 || l0aSize == 0 || l0bSize == 0 || l0cSize == 0 || l1Size == 0,
                OP_LOGE(context, "platform memory size is 0"), return ge::GRAPH_FAILED);

    auto inputX = context->GetInputShape(0);
    OP_CHECK_IF(inputX == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    auto xShape = inputX->GetStorageShape();
    OP_CHECK_IF(xShape.IsScalar(), OP_LOGE(context, "scalar x is not supported"), return ge::GRAPH_FAILED);

    auto inputXDesc = context->GetInputDesc(0);
    OP_CHECK_IF(inputXDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputXDesc->GetDataType() != ge::DataType::DT_FLOAT, OP_LOGE(context, "x dtype must be float32"),
                return ge::GRAPH_FAILED);

    auto runtimeAttrs = context->GetAttrs();
    OP_CHECK_IF(runtimeAttrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs"),
                return ge::GRAPH_FAILED);
    const int64_t length = *runtimeAttrs->GetAttrPointer<int64_t>(0);
    const int64_t normal = *runtimeAttrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(length < 1 || length > RFFT_MAX_LENGTH, OP_LOGE(context, "n should be in [1, 262144]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShape.GetDimNum() == 0 || xShape.GetDim(xShape.GetDimNum() - 1) != length,
                OP_LOGE(context, "x.shape[-1] must equal n"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(normal != 1 && normal != 2 && normal != 3, OP_LOGE(context, "norm should be 1/2/3"),
                return ge::GRAPH_FAILED);

    uint64_t batches64 = 1;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        const int64_t dim = xShape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "x shape dim must be non-negative"), return ge::GRAPH_FAILED);
        uint64_t nextBatches = 0;
        OP_CHECK_IF(!CheckedMulU64(batches64, static_cast<uint64_t>(dim), nextBatches),
                    OP_LOGE(context, "batch count overflows"), return ge::GRAPH_FAILED);
        batches64 = nextBatches;
    }
    OP_CHECK_IF(batches64 == 0, OP_LOGE(context, "empty batch is not supported"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(batches64 > std::numeric_limits<uint32_t>::max(), OP_LOGE(context, "batch count overflows uint32_t"),
                return ge::GRAPH_FAILED);
    const uint32_t batches = static_cast<uint32_t>(batches64);

    const uint32_t len = static_cast<uint32_t>(length);
    uint32_t factors[MAX_FACTORS_LEN] = {1, 1, 1};
    RfftPlanGenResult layout;
    const bool useSmallCt = RfftPlanGenIsSmallCt(length);
    const bool usePlanGen = len > DFT_BORDER_VALUE || useSmallCt;
    if (usePlanGen) {
        layout = RfftPlanGenCompute(len, normal);
        OP_CHECK_IF(layout.errCode != 0, OP_LOGE(context, "CT/Bluestein plan tiling failed"), return ge::GRAPH_FAILED);
        for (size_t i = 0; i < MAX_FACTORS_LEN; ++i) {
            factors[i] = layout.factors[i];
        }
    } else {
        layout.length = static_cast<int32_t>(len);
        layout.lengthPad = static_cast<int32_t>(len);
        layout.isBluestein = 0;
        const uint32_t fftPadRow = len + (COL_PAD - len % COL_PAD);
        const uint32_t fftPadCol = len + (ROW_PAD - len % ROW_PAD);
        layout.dftRealOverallSize = fftPadRow * fftPadCol;
        layout.dftImagOverallSize = 0;
        layout.twiddleOverallSize = 0;
        layout.fftMatrOverallSize = layout.dftRealOverallSize;
    }

    const bool isBluestein = layout.isBluestein != 0;
    const uint32_t lengthPad = usePlanGen ? layout.lengthPad : len;
    OP_CHECK_IF(usePlanGen && lengthPad != layout.lengthPad, OP_LOGE(context, "plan lengthPad mismatch"),
                return ge::GRAPH_FAILED);

    auto roundUpBlock = [](const uint32_t& src, const uint32_t blockLen) {
        return src != 0 ? src + (blockLen - src % blockLen) % blockLen : blockLen;
    };
    uint32_t lastRadix = 1;
    for (size_t i = 0; i < MAX_FACTORS_LEN; ++i) {
        if (factors[i] > 1) {
            lastRadix = factors[i];
        }
    }
    const uint32_t tailSize =
        (usePlanGen && !isBluestein && lastRadix > 1) ?
            COMPLEX_PART * (((len / COMPLEX_PART) + 1) - (lastRadix / COMPLEX_PART) * (len / lastRadix)) :
            0U;
    const uint32_t tmpLenPerBatch =
        usePlanGen ? 3 * roundUpBlock(COMPLEX_PART * (isBluestein ? lengthPad : len) + lastRadix * tailSize + 1,
                                      BYTES_ALIGN * SIZE_PER_BATCH_MULTIPLIER) :
                     0U;

    uint64_t path;
    if (len <= DFT_BORDER_VALUE && !useSmallCt) {
        path = FFT_PATH_FAST_DFT;
    } else if (!isBluestein) {
        path = FFT_PATH_COOLEY_TUKEY;
    } else {
        path = FFT_PATH_BLUESTEIN;
    }

    auto* td = context->GetTilingData<CustomRfft1DTilingData>();
    OP_CHECK_IF(td == nullptr, OP_LOGE(context, "get tiling data failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(memset_s(td, sizeof(CustomRfft1DTilingData), 0, sizeof(CustomRfft1DTilingData)) != EOK,
                OP_LOGE(context, "memset tiling data failed"), return ge::GRAPH_FAILED);

    td->length = static_cast<int32_t>(len);
    td->isBluestein = isBluestein ? 1 : 0;
    td->lengthPad = static_cast<int32_t>(lengthPad);
    td->outLength = static_cast<int32_t>((len / COMPLEX_PART) + 1);
    td->batchesPerCore = batches / coreNum;
    td->leftOverBatches = batches % coreNum;
    td->tailSize = tailSize;
    td->tmpLenPerBatch = tmpLenPerBatch;
    uint64_t matmulTmpsSize = 0;
    bool validWorkspaceSize = CheckedMulU64(static_cast<uint64_t>(coreNum), tmpLenPerBatch, matmulTmpsSize) &&
                              CheckedMulU64(matmulTmpsSize, sizeof(float), matmulTmpsSize);
    OP_CHECK_IF(!validWorkspaceSize || matmulTmpsSize > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "matmulTmpsSize overflows uint32_t"), return ge::GRAPH_FAILED);
    td->matmulTmpsSize = static_cast<uint32_t>(matmulTmpsSize);
    // Host 通过运行期平台接口获取预留后的可用 UB，并原样下发同一份预算。
    OP_CHECK_IF(ubSize > std::numeric_limits<uint32_t>::max(), OP_LOGE(context, "ubSize overflows uint32_t"),
                return ge::GRAPH_FAILED);
    const uint32_t kernelUbSize = static_cast<uint32_t>(ubSize);
    OP_CHECK_IF(usePlanGen && layout.requiredUbBytes > kernelUbSize,
                OP_LOGE(context, "plan generation UB budget is insufficient"), return ge::GRAPH_FAILED);
    td->ubSize = kernelUbSize;
    for (size_t i = 0; i < MAX_FACTORS_LEN; ++i) {
        td->factors[i] = factors[i];
    }

    td->dftRealOverallSize = layout.dftRealOverallSize;
    td->dftImagOverallSize = layout.dftImagOverallSize;
    td->twiddleOverallSize = layout.twiddleOverallSize;
    td->fftMatrOverallSize = layout.fftMatrOverallSize;
    for (size_t i = 0; i < MAX_FACTORS_LEN; ++i) {
        td->dftRealOffsets[i] = layout.dftRealOffsets[i];
        td->dftImagOffsets[i] = layout.dftImagOffsets[i];
        td->twiddleOffsets[i] = layout.twiddleOffsets[i];
    }

    const uint64_t planFloats =
        path == FFT_PATH_FAST_DFT     ? td->dftRealOverallSize :
        path == FFT_PATH_COOLEY_TUKEY ? td->fftMatrOverallSize :
                                        2ULL * td->fftMatrOverallSize + 2ULL * len + 8ULL * lengthPad;
    OP_CHECK_IF(usePlanGen && planFloats != layout.planFloats, OP_LOGE(context, "planFloats mismatch"),
                return ge::GRAPH_FAILED);
    uint64_t planBytes = 0;
    uint64_t planAlignedBytes = 0;
    validWorkspaceSize =
        CheckedMulU64(planFloats, sizeof(float), planBytes) && CheckedAddU64(planBytes, 511ULL, planAlignedBytes);
    planAlignedBytes = planAlignedBytes / 512ULL * 512ULL;
    OP_CHECK_IF(!validWorkspaceSize || planFloats > std::numeric_limits<uint32_t>::max() ||
                    planAlignedBytes > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "internal plan is too large"), return ge::GRAPH_FAILED);
    td->planAlignedBytes = static_cast<uint32_t>(planAlignedBytes);
    const double normScale = normal == 1 ? 1.0 :
                             normal == 2 ? 1.0 / static_cast<double>(len) :
                                           1.0 / std::sqrt(static_cast<double>(len));
    td->planNormScale = static_cast<float>(normScale);
    td->planInvNormScale = static_cast<float>(1.0 / normScale);

    if (path == FFT_PATH_FAST_DFT) {
        const auto dftGen = DftGenTilingCompute(len, normal, static_cast<uint32_t>(aivNum), kernelUbSize);
        OP_CHECK_IF(dftGen.errCode != 0, OP_LOGE(context, "FastDFT plan generator validation failed"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(dftGen.planFloats != planFloats || dftGen.planAlignedBytes != planAlignedBytes ||
                        dftGen.normScale != td->planNormScale,
                    OP_LOGE(context, "FastDFT plan layout mismatch"), return ge::GRAPH_FAILED);
    }

    context->SetBlockDim(coreNum);
    context->SetTilingKey(EncodeTilingKeyDirect(path));
    OP_CHECK_IF(context->SetDynUBufSize(kernelUbSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "failed to set dynamic UB size"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "failed to enable schedule mode for SyncAll"), return ge::GRAPH_FAILED);

    uint64_t computeWorkspaceBytes = 0;
    if (path == FFT_PATH_COOLEY_TUKEY) {
        // 每核 CT 临时区在 Batch 循环中复用，不需要再乘 Batch。
        computeWorkspaceBytes = matmulTmpsSize;
    } else if (path == FFT_PATH_BLUESTEIN) {
        // 每个双平面/中间结果槽预留 8 个 float。
        const uint64_t tmpResSize = 2ULL * lengthPad + 8ULL;
        uint64_t ctResSlots = 0;
        uint64_t doubleXAndCtResBytes = 0;
        validWorkspaceSize = CheckedMulU64(2ULL * coreNum, tmpResSize, ctResSlots) &&
                             CheckedAddU64(ctResSlots, 1ULL, ctResSlots) &&
                             CheckedMulU64(ctResSlots, sizeof(float), doubleXAndCtResBytes) &&
                             CheckedAddU64(matmulTmpsSize, doubleXAndCtResBytes, computeWorkspaceBytes);
        // wrappedBeta 需要 2*lengthPad 个 float，与 compute workspace 起始区域分阶段复用。
    } else {
        OP_CHECK_IF(path != FFT_PATH_FAST_DFT, OP_LOGE(context, "workspace sizing for this path is not supported"),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(!validWorkspaceSize, OP_LOGE(context, "compute workspace size overflows uint64_t"),
                return ge::GRAPH_FAILED);

    uint64_t workspaceSize = 0;
    validWorkspaceSize = CheckedAddU64(planAlignedBytes, computeWorkspaceBytes, workspaceSize) &&
                         CheckedAddU64(workspaceSize, libApiWorkSpaceSize, workspaceSize);
    OP_CHECK_IF(!validWorkspaceSize || workspaceSize > std::numeric_limits<size_t>::max(),
                OP_LOGE(context, "total workspace size overflows size_t"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(currentWorkspace == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "workspaceSizes"),
                return ge::GRAPH_FAILED);
    currentWorkspace[0] = static_cast<size_t>(workspaceSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CustomRfft1DTilingPrepare(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<CustomRfft1DCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compile info is null"), return ge::GRAPH_FAILED);
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platform info is null"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.ReserveLocalMemory(platform_ascendc::ReservedSize::RESERVED_SIZE_32K);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfoPtr->ubSize = ubSize;
    uint64_t l0Size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0Size);
    compileInfoPtr->l0aSize = l0Size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0Size);
    compileInfoPtr->l0bSize = l0Size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0Size);
    compileInfoPtr->l0cSize = l0Size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l0Size);
    compileInfoPtr->l1Size = l0Size;
    compileInfoPtr->libApiWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CustomRfft1D)
    .Tiling(CustomRfft1DTilingFunc)
    .TilingParse<CustomRfft1DCompileInfo>(CustomRfft1DTilingPrepare);

} // namespace optiling
