/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUSTOM_RFFT1D_RFFT_PLAN_GEN_TILING_H
#define CUSTOM_RFFT1D_RFFT_PLAN_GEN_TILING_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "../../op_kernel/arch35/rfft_plan_gen/rfft_plan_gen_params.h"

namespace optiling {

constexpr uint32_t RFFT_PLAN_MAX_FACTORS = 3;
constexpr uint32_t RFFT_PLAN_LAST_FACTOR = 64;
constexpr uint32_t RFFT_PLAN_COMPLEX = 2;
constexpr uint32_t RFFT_PLAN_DFT_BORDER = 4096;
constexpr int64_t RFFT_PLAN_MAX_LENGTH = 262144;
constexpr uint64_t RFFT_PLAN_REQUIRED_UB = 4 * CustomRfft1D::RFFT_PLAN_ZERO_TILE * sizeof(float);

struct RfftPlanGenResult : CustomRfft1D::RfftPlanGenParams {
    uint8_t isBluestein = 0;
    uint32_t lengthPad = 0;
    uint32_t planFloats = 0;
    uint32_t dftRealOverallSize = 0;
    uint32_t dftImagOverallSize = 0;
    uint32_t twiddleOverallSize = 0;
    uint32_t fftMatrOverallSize = 0;
    uint32_t dftRealOffsets[3] = {0, 0, 0};
    uint32_t dftImagOffsets[3] = {0, 0, 0};
    uint32_t twiddleOffsets[3] = {0, 0, 0};
    uint64_t requiredUbBytes = 0;
    int32_t errCode = 0;
};

// 小长度 CT 白名单：仅 4096；1024/2048 保持 FastDFT。
inline bool RfftPlanGenIsSmallCt(const int64_t n)
{
    return n == 4096;
}

inline void RfftPlanCalcCtFactors(uint32_t factors[], const uint32_t len)
{
    std::vector<uint32_t> availableFactors(RFFT_PLAN_LAST_FACTOR - 1);
    std::iota(availableFactors.begin(), availableFactors.end(), RFFT_PLAN_COMPLEX);
    std::vector<uint32_t> factorsTmp;
    int curFactorIndex = static_cast<int>(availableFactors.size()) - 1;
    uint32_t tmpN = len;

    if (RfftPlanGenIsSmallCt(tmpN)) {
        factors[0] = 64;
        factors[1] = 32;
        factors[2] = 2;
        return;
    }
    if (tmpN == RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_COMPLEX) {
        for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
            factors[i] = RFFT_PLAN_LAST_FACTOR;
        }
        factors[0] = RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_COMPLEX;
    } else if (tmpN > RFFT_PLAN_DFT_BORDER) {
        while (curFactorIndex >= 0) {
            const uint32_t curFactor = availableFactors[curFactorIndex];
            while (tmpN % curFactor == 0) {
                tmpN /= curFactor;
                factorsTmp.emplace_back(curFactor);
            }
            --curFactorIndex;
        }
        while (factorsTmp.size() < RFFT_PLAN_MAX_FACTORS) {
            factorsTmp.emplace_back(1);
        }
        for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
            factors[i] = factorsTmp[i];
        }
    }
}

inline void RfftPlanCalcBluesteinFactors(uint32_t factors[], const uint32_t pow2)
{
    std::vector<uint32_t> availableFactors(RFFT_PLAN_LAST_FACTOR - 1);
    std::iota(availableFactors.begin(), availableFactors.end(), RFFT_PLAN_COMPLEX);
    std::vector<uint32_t> factorsTmp;
    if (pow2 == RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_COMPLEX) {
        for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
            factors[i] = RFFT_PLAN_LAST_FACTOR;
        }
        factors[0] = RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_COMPLEX;
        return;
    }

    uint32_t tmpN = pow2;
    int curFactorIndex = static_cast<int>(availableFactors.size()) - 1;
    while (curFactorIndex >= 0) {
        const uint32_t curFactor = availableFactors[curFactorIndex];
        while (tmpN % curFactor == 0) {
            tmpN /= curFactor;
            factorsTmp.emplace_back(curFactor);
        }
        --curFactorIndex;
    }
    while (factorsTmp.size() < RFFT_PLAN_MAX_FACTORS) {
        factorsTmp.emplace_back(1);
    }
    for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
        factors[i] = factorsTmp[i];
    }
}

inline void RfftPlanCalcDftSizes(RfftPlanGenResult& result)
{
    size_t prevFactors = 1;
    for (size_t stage = 0; stage < RFFT_PLAN_MAX_FACTORS; ++stage) {
        const size_t curFactor = result.factors[stage];
        const size_t rowsNum = curFactor * (1 + static_cast<size_t>(stage == 0 && result.isBluestein != 0));
        const size_t colsNum = curFactor * (2 - static_cast<size_t>(stage != 0));
        const size_t dftCurSize = rowsNum * colsNum;
        const size_t twiddleCurSize = rowsNum * prevFactors * RFFT_PLAN_COMPLEX;

        if (stage != 0) {
            result.dftRealOffsets[stage] = result.dftRealOverallSize;
            result.dftImagOffsets[stage] = result.dftImagOverallSize;
            if (stage != 1) {
                result.twiddleOffsets[stage] = result.twiddleOverallSize;
            }
        }
        result.dftRealOverallSize += dftCurSize;
        if (stage != 0) {
            result.dftImagOverallSize += dftCurSize;
            result.twiddleOverallSize += twiddleCurSize;
        }
        prevFactors *= curFactor;
    }

    result.fftMatrOverallSize = result.dftRealOverallSize + result.dftImagOverallSize + 2 * result.twiddleOverallSize;
}

struct RfftPlanCtCandidate {
    uint32_t length = 0;
    uint32_t factors[RFFT_PLAN_MAX_FACTORS] = {1, 1, 1};
};

inline const std::vector<RfftPlanCtCandidate>& RfftPlanCtCandidates()
{
    static const std::vector<RfftPlanCtCandidate> candidates = [] {
        std::vector<RfftPlanCtCandidate> result;
        result.reserve(RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR * RFFT_PLAN_LAST_FACTOR);
        for (uint32_t a = 2; a <= RFFT_PLAN_LAST_FACTOR; ++a) {
            for (uint32_t b = 2; b <= RFFT_PLAN_LAST_FACTOR; ++b) {
                for (uint32_t c = 2; c <= RFFT_PLAN_LAST_FACTOR; ++c) {
                    const uint32_t length = a * b * c;
                    if (length <= static_cast<uint32_t>(RFFT_PLAN_MAX_LENGTH)) {
                        RfftPlanCtCandidate candidate;
                        candidate.length = length;
                        candidate.factors[0] = a;
                        candidate.factors[1] = b;
                        candidate.factors[2] = c;
                        result.push_back(candidate);
                    }
                }
            }
        }
        return result;
    }();
    return candidates;
}

inline double RfftPlanTileEfficiency(uint32_t m, uint32_t n, uint32_t k, uint32_t bm, uint32_t bn, uint32_t bk)
{
    const auto pad = [](uint32_t value, uint32_t base) { return (value + base - 1) / base * base; };
    const double logical = static_cast<double>(m) * n * k;
    const double padded = static_cast<double>(pad(m, bm)) * pad(n, bn) * pad(k, bk);
    return logical > 0.0 && padded > 0.0 ? logical / padded : 1.0;
}

inline double RfftPlanCtScore(const RfftPlanCtCandidate& candidate)
{
    const uint32_t n = candidate.length;
    const uint32_t a = candidate.factors[0];
    const uint32_t b = candidate.factors[1];
    const uint32_t c = candidate.factors[2];
    const uint64_t tail = 2ULL * ((n / 2 + 1) - (c / 2) * (n / c));
    const double macFirst = 2.0 * n * a;
    const double macMiddle = 4.0 * n * b;
    const double macLast = 4.0 * n * (c / 2);
    const double macTail = 2.0 * c * tail;
    const double effFirst = RfftPlanTileEfficiency(n / a, 2 * a, a, 128, 128, 64);
    const double effMiddle = RfftPlanTileEfficiency(b, 2 * a, b, 64, 128, 64);
    const double effLast = RfftPlanTileEfficiency(c / 2, 2 * (n / c), c, 16, 256, 16);
    const double effTail = RfftPlanTileEfficiency(1, static_cast<uint32_t>(tail), c, 16, 256, 16);
    const uint64_t packFloats = 2ULL * a * a + 2ULL * b * b + 2ULL * c * c + 4ULL * a * b + 4ULL * n;
    double score = macFirst / std::sqrt(effFirst) + macMiddle / std::sqrt(effMiddle) + macLast / std::sqrt(effLast) +
                   4.0 * packFloats + 4.0 * n + 10000.0 * c;
    if (tail != 0) {
        score += macTail / std::sqrt(effTail);
    }
    if ((2 * a) % 8 != 0) {
        score += 12.0 * n;
    }
    return score;
}

inline double RfftPlanBluesteinScore(const uint32_t n, const RfftPlanCtCandidate& candidate)
{
    const uint32_t m = candidate.length;
    const uint32_t a = candidate.factors[0];
    const uint32_t b = candidate.factors[1];
    const uint32_t c = candidate.factors[2];
    const double macFirst = 4.0 * m * a;
    const double macMiddle = 4.0 * m * b;
    const double macLast = 4.0 * m * c;
    const double effFirst = RfftPlanTileEfficiency(m / a, 2 * a, 2 * a, 16, 256, 16);
    const double effMiddle = RfftPlanTileEfficiency(b, 2 * a, b, 64, 128, 64);
    const double effLast = RfftPlanTileEfficiency(c, 2 * (m / c), c, 16, 256, 16);
    const uint64_t packFloats = 4ULL * a * a + 2ULL * b * b + 2ULL * c * c + 4ULL * a * b + 4ULL * m;
    const uint64_t planFloats = 2ULL * packFloats + 2ULL * n + 8ULL * m;
    double score =
        3.0 * (macFirst / std::sqrt(effFirst) + macMiddle / std::sqrt(effMiddle) + macLast / std::sqrt(effLast)) +
        2.0 * planFloats + 4.0 * m;
    if ((2 * a) % 8 != 0) {
        score += 12.0 * m;
    }
    return score;
}

inline bool RfftPlanCandidateLess(const RfftPlanCtCandidate& lhs, const RfftPlanCtCandidate& rhs)
{
    if (lhs.length != rhs.length) {
        return lhs.length < rhs.length;
    }
    for (uint32_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
        if (lhs.factors[i] != rhs.factors[i]) {
            return lhs.factors[i] < rhs.factors[i];
        }
    }
    return false;
}

inline bool RfftPlanSelectCt(const uint32_t n, RfftPlanCtCandidate& best)
{
    bool found = false;
    double bestScore = 0.0;
    for (const auto& candidate : RfftPlanCtCandidates()) {
        if (candidate.length != n) {
            continue;
        }
        const double score = RfftPlanCtScore(candidate);
        if (!found || score < bestScore || (score == bestScore && RfftPlanCandidateLess(candidate, best))) {
            found = true;
            best = candidate;
            bestScore = score;
        }
    }
    return found;
}

inline bool RfftPlanSelectBluestein(const uint32_t n, const uint32_t oldM, RfftPlanCtCandidate& best)
{
    const uint32_t minM = 2 * n - 1;
    bool found = false;
    double bestScore = 0.0;
    for (const auto& candidate : RfftPlanCtCandidates()) {
        if (candidate.length < minM || candidate.length > oldM) {
            continue;
        }
        const double score = RfftPlanBluesteinScore(n, candidate);
        if (!found || score < bestScore || (score == bestScore && RfftPlanCandidateLess(candidate, best))) {
            found = true;
            best = candidate;
            bestScore = score;
        }
    }
    // 第一级 radix 扩展（96/128），用于覆盖 M 上界 524288；属于示例声明的支持域。
    for (uint32_t a : {96U, 128U}) {
        for (uint32_t b = 2; b <= RFFT_PLAN_LAST_FACTOR; ++b) {
            for (uint32_t c = 2; c <= RFFT_PLAN_LAST_FACTOR; ++c) {
                const uint32_t length = a * b * c;
                if (length < minM || length > oldM) {
                    continue;
                }
                RfftPlanCtCandidate candidate;
                candidate.length = length;
                candidate.factors[0] = a;
                candidate.factors[1] = b;
                candidate.factors[2] = c;
                const double score = RfftPlanBluesteinScore(n, candidate);
                if (!found || score < bestScore || (score == bestScore && RfftPlanCandidateLess(candidate, best))) {
                    found = true;
                    best = candidate;
                    bestScore = score;
                }
            }
        }
    }
    return found;
}

// 纯 Host 计算，不依赖 TilingContext；调用方负责填充自己的 TilingData 和设置 BlockDim。
inline RfftPlanGenResult RfftPlanGenCompute(const int64_t n, const int64_t norm)
{
    RfftPlanGenResult result;
    if ((n <= RFFT_PLAN_DFT_BORDER && !RfftPlanGenIsSmallCt(n)) || n > RFFT_PLAN_MAX_LENGTH) {
        result.errCode = -1;
        return result;
    }
    if (norm < 1 || norm > 3) {
        result.errCode = -2;
        return result;
    }

    const uint32_t len = static_cast<uint32_t>(n);
    result.length = static_cast<int32_t>(len);
    for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
        result.factors[i] = 1;
    }

    RfftPlanCtCandidate candidate;
    bool useCt = false;
    if (RfftPlanGenIsSmallCt(n)) {
        RfftPlanCalcCtFactors(result.factors, len);
        useCt = result.factors[0] * result.factors[1] * result.factors[2] == len;
    } else if (len > RFFT_PLAN_DFT_BORDER) {
        useCt = RfftPlanSelectCt(len, candidate);
        if (useCt) {
            for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
                result.factors[i] = candidate.factors[i];
            }
        }
    }

    const bool isBluestein = !useCt;
    uint32_t lengthPad = len;
    if (isBluestein) {
        const uint32_t oldM =
            RFFT_PLAN_COMPLEX * static_cast<uint32_t>(std::pow(2, std::ceil(std::log2(static_cast<double>(len)))));
        if (RfftPlanSelectBluestein(len, oldM, candidate)) {
            lengthPad = candidate.length;
            for (size_t i = 0; i < RFFT_PLAN_MAX_FACTORS; ++i) {
                result.factors[i] = candidate.factors[i];
            }
        } else {
            lengthPad = oldM;
            RfftPlanCalcBluesteinFactors(result.factors, oldM);
        }
    }
    result.isBluestein = isBluestein ? 1 : 0;
    result.lengthPad = lengthPad;
    RfftPlanCalcDftSizes(result);

    const uint64_t planFloats =
        isBluestein ? 2ULL * result.fftMatrOverallSize + 2ULL * len + 8ULL * lengthPad : result.fftMatrOverallSize;
    if (planFloats > 0xffffffffULL) {
        result.errCode = -3;
        return result;
    }
    result.planFloats = static_cast<uint32_t>(planFloats);
    const double normScale = norm == 1 ? 1.0 :
                             norm == 2 ? 1.0 / static_cast<double>(len) :
                                         1.0 / std::sqrt(static_cast<double>(len));
    result.normScale = static_cast<float>(normScale);
    result.requiredUbBytes = result.isBluestein != 0 ? RFFT_PLAN_REQUIRED_UB : 0;
    return result;
}

} // namespace optiling

#endif // CUSTOM_RFFT1D_RFFT_PLAN_GEN_TILING_H
