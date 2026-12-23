/*
 * Copyright (C) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * SPDX-License-Identifier: MIT-0
 */

#ifndef CUDA_COMPAT_ERROR_H
#define CUDA_COMPAT_ERROR_H

#include "cann_compat_error_types.h"

#ifdef __cplusplus
#include <stdexcept>

extern "C" const char *cudaGetErrorString(cudaError_t error);

namespace cuda {

// C++ exception class for CUDA errors
class error : public std::runtime_error {
public:
    explicit error(cudaError_t e) : std::runtime_error(cudaGetErrorString(e)),
        status_(e) {}

    cudaError_t status() const noexcept { return status_; }

private:
    cudaError_t status_;
};

// Check and throw on error
inline void check(cudaError_t e)
{
    if (e != cudaSuccess) {
        throw error(e);
    }
}

} // namespace cuda

#endif /* __cplusplus */

#endif /* CUDA_COMPAT_ERROR_H */
