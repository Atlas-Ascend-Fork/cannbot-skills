// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "tiling/sort/topk_tiling.h"
#include <cstdio>
#include <initializer_list>

int main(int argc, char** argv)
{
    if (argc != 2)
        return 2;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(argv[1]);
    if (!platform)
        return 3;
    constexpr auto mode = AscendC::TopKMode::TOPK_NORMAL;
    std::puts("bytes,inner,k,init_index,min_tmp,max_tmp,inner_data_size,sort_repeat,k_align_4,k_align_2");
    for (unsigned bytes : {2U, 4U}) {
        for (int n : {64, 256}) {
            for (int k : {8, 17}) {
                for (bool init : {false, true}) {
                    uint32_t hi = 0, lo = 0;
                    AscendC::tiling::TopkTiling t{};
                    if (!AscendC::GetTopKMaxMinTmpSize(*platform, n, 1, false, init, mode, true, bytes, hi, lo) ||
                        !AscendC::TopKTilingFunc(*platform, n, 1, k, bytes, init, mode, true, t) || !lo || hi < lo)
                        return 4;
                    std::printf("%u,%d,%d,%d,%u,%u,%d,%u,%d,%d\n", bytes, n, k, int(init), lo, hi, t.innerDataSize,
                                t.sortRepeat, t.kAlignFourBytes, t.kAlignTwoBytes);
                }
            }
        }
    }
    return 0;
}
