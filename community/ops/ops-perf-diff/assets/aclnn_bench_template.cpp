// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------
// aclnn_bench_template.cpp  (ops-perf-diff aclnn fallback template)
//
// 用途：源码工程（如 ops-nn 的 activation/sigmoid）没有 model.py / *_perf_cases.jsonl 时，
//       直接调用 aclnn 接口做微基准，再由 msprof 采 kernel Task Duration。
//
// 占位符（由 scripts/gen_aclnn_bench.py 替换）：
//   OPS_PERF_DIFF_OP_HEADER  例如 aclnnop/aclnn_sigmoid.h
//   OPS_PERF_DIFF_FN         例如 aclnnSigmoid（约定同时存在 <FN>GetWorkspaceSize 与 <FN>）
//   OPS_PERF_DIFF_CASES      形如 { "f32_8M", ACL_FLOAT, 1, {8000000} },
//
// 约定：本模板覆盖“单输入单输出、无 attr、连续 ND、按元素”的算子（多数激活算子）。
//       带 attr / 多输入 / inplace 的算子请复制本文件后修改 run_once 区域。
//
// 每个 case 会预热 5 次再连续执行 M 次（同一 stream），msprof 统计 <OP Type> 的
// Task Duration 中位数即为该 (dtype, shape) 的 kernel 时间。进程最后打印
//   tag,dtype,numel,checksum
// 仅用于确认算子确实执行、输出非异常。
// ----------------------------------------------------------------------------------------------------------

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "OPS_PERF_DIFF_OP_HEADER"

#define CK(cond, msg) \
    do { \
        if (!(cond)) { \
            printf("[ERR] %s\n", msg); \
            return -1; \
        } \
    } while (0)

static const char* dt_name(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT:
            return "float32";
        case ACL_FLOAT16:
            return "float16";
        case ACL_BF16:
            return "bfloat16";
        default:
            return "?";
    }
}

static size_t dt_size(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT:
            return 4;
        case ACL_FLOAT16:
            return 2;
        case ACL_BF16:
            return 2;
        default:
            return 4;
    }
}

struct Case {
    const char* tag;
    aclDataType dt;
    int ndim;
    int64_t dims[8];
};

static std::vector<Case> build_cases()
{
    return {OPS_PERF_DIFF_CASES};
}

static aclTensor* make_tensor(void* dev, const Case& c, std::vector<int64_t>& strides)
{
    strides.assign(c.ndim, 1);
    for (int i = c.ndim - 2; i >= 0; i--)
        strides[i] = c.dims[i + 1] * strides[i + 1];
    return aclCreateTensor(c.dims, c.ndim, c.dt, strides.data(), 0, ACL_FORMAT_ND, c.dims, c.ndim, dev);
}

static void fill_host(std::vector<uint8_t>& host, int64_t numel, aclDataType dt)
{
    for (int64_t i = 0; i < numel; i++) {
        float v = (float)(((int64_t)(i * 2654435761u) % 100000) / 12500.0f - 4.0f);
        if (dt == ACL_FLOAT) {
            ((float*)host.data())[i] = v;
        } else {
            unsigned f;
            memcpy(&f, &v, 4);
            uint16_t h;
            if (dt == ACL_FLOAT16) {
                unsigned sign = (f >> 16) & 0x8000;
                int exp = ((f >> 23) & 0xff) - 127;
                unsigned mant = (f >> 13) & 0x3ff;
                if (exp <= -15)
                    h = sign;
                else if (exp >= 16)
                    h = sign | 0x7c00;
                else
                    h = sign | ((exp + 15) << 10) | mant;
            } else { // bfloat16
                h = (uint16_t)(f >> 16);
            }
            ((uint16_t*)host.data())[i] = h;
        }
    }
}

static double checksum(const std::vector<uint8_t>& back, int64_t n, aclDataType dt)
{
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) {
        if (dt == ACL_FLOAT) {
            s += ((float*)back.data())[i];
        } else if (dt == ACL_FLOAT16) {
            uint16_t h = ((uint16_t*)back.data())[i];
            unsigned sign = (h >> 15) & 1;
            unsigned exp = (h >> 10) & 0x1f;
            unsigned mant = h & 0x3ff;
            float val;
            if (exp == 0)
                val = mant ? (mant / 1024.0f) * std::pow(2.0f, -14) : 0.0f;
            else if (exp == 31)
                val = mant ? NAN : INFINITY;
            else
                val = (1.0f + mant / 1024.0f) * std::pow(2.0f, (int)exp - 15);
            s += sign ? -val : val;
        } else {
            uint16_t h = ((uint16_t*)back.data())[i];
            unsigned f = (unsigned)h << 16;
            float val;
            memcpy(&val, &f, 4);
            s += val;
        }
    }
    return s;
}

int main(int argc, char** argv)
{
    int devId = argc > 1 ? atoi(argv[1]) : 0;
    int repeats = argc > 2 ? atoi(argv[2]) : 3;
    if (repeats <= 0) {
        printf("[ERR] repeats must be > 0\n");
        return -1;
    }

    CK(aclInit(nullptr) == ACL_SUCCESS, "aclInit");
    CK(aclrtSetDevice(devId) == ACL_SUCCESS, "aclrtSetDevice");
    aclrtStream stream;
    CK(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream");

    printf("tag,dtype,numel,host_us,checksum\n");
    fflush(stdout);

    for (const auto& c : build_cases()) {
        int64_t numel = 1;
        for (int i = 0; i < c.ndim; i++)
            numel *= c.dims[i];
        size_t esz = dt_size(c.dt);
        size_t nbytes = (size_t)numel * esz;

        void* dIn = nullptr;
        void* dOut = nullptr;
        CK(aclrtMalloc(&dIn, nbytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc in");
        CK(aclrtMalloc(&dOut, nbytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc out");

        std::vector<uint8_t> host(nbytes);
        fill_host(host, numel, c.dt);
        CK(aclrtMemcpy(dIn, nbytes, host.data(), nbytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "memcpy in");

        std::vector<int64_t> s1, s2;
        aclTensor* self = make_tensor(dIn, c, s1);
        aclTensor* out = make_tensor(dOut, c, s2);
        CK(self && out, "create tensor");

        uint64_t wsSize = 0;
        aclOpExecutor* exec0 = nullptr;
        aclnnStatus st = OPS_PERF_DIFF_FNGetWorkspaceSize(self, out, &wsSize, &exec0);
        CK(st == ACL_SUCCESS, "GetWorkspaceSize");
        void* ws = nullptr;
        if (wsSize > 0)
            CK(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc ws");

        auto run_once = [&]() -> int {
            uint64_t w = 0;
            aclOpExecutor* e = nullptr;
            aclnnStatus s = OPS_PERF_DIFF_FNGetWorkspaceSize(self, out, &w, &e);
            if (s != ACL_SUCCESS)
                return (int)s;
            if (w > wsSize) {
                printf("[ERR] workspace size changed: %llu > %llu\n", (unsigned long long)w,
                       (unsigned long long)wsSize);
                return -1;
            }
            return (int)OPS_PERF_DIFF_FN(ws, w, e, stream);
        };

        // 复用首次 GetWorkspaceSize 返回的 executor 完成一次预热；其余调用逐次获取 executor。
        CK(OPS_PERF_DIFF_FN(ws, wsSize, exec0, stream) == ACL_SUCCESS, "warmup");
        for (int i = 1; i < 5; i++) {
            CK(run_once() == 0, "warmup");
        }
        aclrtSynchronizeStream(stream);

        int64_t M = numel <= 4000000 ? 200 : (numel <= 20000000 ? 80 : 40);
        std::vector<double> per;
        for (int r = 0; r < repeats; r++) {
            aclrtSynchronizeStream(stream);
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int64_t i = 0; i < M; i++) {
                if (run_once() != 0) {
                    printf("[ERR] run failed\n");
                    return -1;
                }
            }
            aclrtSynchronizeStream(stream);
            auto t1 = std::chrono::high_resolution_clock::now();
            per.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)M);
        }
        std::sort(per.begin(), per.end());
        double host_us = per[per.size() / 2];

        int64_t chk_n = std::min<int64_t>(numel, 1024);
        std::vector<uint8_t> back((size_t)chk_n * esz);
        CK(aclrtMemcpy(back.data(), back.size(), dOut, back.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
           "memcpy out");

        printf("%s,%s,%" PRId64 ",%.3f,%.6f\n", c.tag, dt_name(c.dt), numel, host_us, checksum(back, chk_n, c.dt));
        fflush(stdout);

        aclDestroyTensor(self);
        aclDestroyTensor(out);
        if (ws)
            aclrtFree(ws);
        aclrtFree(dIn);
        aclrtFree(dOut);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();
    return 0;
}
