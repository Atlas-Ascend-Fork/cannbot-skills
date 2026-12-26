// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <torch/all.h>
#include <torch/python.h>

namespace ops_profiling_warmup {
torch::Tensor compiled_warmup_npu(const torch::Tensor& x, const torch::Tensor& out);
torch::Tensor compiled_warmup_meta(const torch::Tensor& x);
} // namespace ops_profiling_warmup

PYBIND11_MODULE(_C, module)
{
    module.def("compiled_warmup_npu", &ops_profiling_warmup::compiled_warmup_npu);
    module.def("compiled_warmup_meta", &ops_profiling_warmup::compiled_warmup_meta);
}
