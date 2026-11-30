/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INCLUDE_SIMT_API_DEVICE_FUNCTIONS_H
#define INCLUDE_SIMT_API_DEVICE_FUNCTIONS_H

#if !defined(__ASCENDC_INCLUDE_INTERNAL_HEADERS__)
#define __ASCENDC_INCLUDE_INTERNAL_HEADERS__
#define __UNDEF_ASCENDC_INCLUDE_INTERNAL_HEADERS_DEVICE_FUNCTIONS_H__
#endif

#include "simt_api/device_types.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_atomic_functions.h"

#ifndef __NPU_COMPILER_INTERNAL_PURE_SIMT__

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long int asc_ldcg(__gm__ long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long int asc_ldcg(__gm__ unsigned long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long long int asc_ldcg(__gm__ long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long long int asc_ldcg(__gm__ unsigned long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long2 asc_ldcg(__gm__ long2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong2 asc_ldcg(__gm__ ulong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline long4 asc_ldcg(__gm__ long4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong4 asc_ldcg(__gm__ ulong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong2 asc_ldcg(__gm__ longlong2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong2 asc_ldcg(__gm__ ulonglong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong4 asc_ldcg(__gm__ longlong4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong4 asc_ldcg(__gm__ ulonglong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline signed char asc_ldcg(__gm__ signed char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned char asc_ldcg(__gm__ unsigned char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char2 asc_ldcg(__gm__ char2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar2 asc_ldcg(__gm__ uchar2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char4 asc_ldcg(__gm__ char4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar4 asc_ldcg(__gm__ uchar4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short asc_ldcg(__gm__ short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned short asc_ldcg(__gm__ unsigned short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short2 asc_ldcg(__gm__ short2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort2 asc_ldcg(__gm__ ushort2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short4 asc_ldcg(__gm__ short4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort4 asc_ldcg(__gm__ ushort4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int asc_ldcg(__gm__ int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int asc_ldcg(__gm__ unsigned int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int2 asc_ldcg(__gm__ int2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint2 asc_ldcg(__gm__ uint2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int4 asc_ldcg(__gm__ int4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint4 asc_ldcg(__gm__ uint4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float asc_ldcg(__gm__ float* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float2 asc_ldcg(__gm__ float2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float4 asc_ldcg(__gm__ float4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long int asc_ldca(__gm__ long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long int asc_ldca(__gm__ unsigned long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long long int asc_ldca(__gm__ long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long long int asc_ldca(__gm__ unsigned long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long2 asc_ldca(__gm__ long2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong2 asc_ldca(__gm__ ulong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline long4 asc_ldca(__gm__ long4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong4 asc_ldca(__gm__ ulong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong2 asc_ldca(__gm__ longlong2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong2 asc_ldca(__gm__ ulonglong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong4 asc_ldca(__gm__ longlong4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong4 asc_ldca(__gm__ ulonglong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline signed char asc_ldca(__gm__ signed char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned char asc_ldca(__gm__ unsigned char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char2 asc_ldca(__gm__ char2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar2 asc_ldca(__gm__ uchar2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char4 asc_ldca(__gm__ char4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar4 asc_ldca(__gm__ uchar4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short asc_ldca(__gm__ short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned short asc_ldca(__gm__ unsigned short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short2 asc_ldca(__gm__ short2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort2 asc_ldca(__gm__ ushort2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short4 asc_ldca(__gm__ short4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort4 asc_ldca(__gm__ ushort4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int asc_ldca(__gm__ int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int asc_ldca(__gm__ unsigned int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int2 asc_ldca(__gm__ int2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint2 asc_ldca(__gm__ uint2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int4 asc_ldca(__gm__ int4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint4 asc_ldca(__gm__ uint4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float asc_ldca(__gm__ float* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float2 asc_ldca(__gm__ float2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float4 asc_ldca(__gm__ float4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long int asc_ldcg(long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long int asc_ldcg(unsigned long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long long int asc_ldcg(long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long long int asc_ldcg(unsigned long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long2 asc_ldcg(long2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong2 asc_ldcg(ulong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline long4 asc_ldcg(long4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong4 asc_ldcg(ulong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong2 asc_ldcg(longlong2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong2 asc_ldcg(ulonglong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong4 asc_ldcg(longlong4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldcg`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong4 asc_ldcg(ulonglong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline signed char asc_ldcg(signed char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned char asc_ldcg(unsigned char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char2 asc_ldcg(char2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar2 asc_ldcg(uchar2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char4 asc_ldcg(char4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar4 asc_ldcg(uchar4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short asc_ldcg(short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned short asc_ldcg(unsigned short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short2 asc_ldcg(short2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort2 asc_ldcg(ushort2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short4 asc_ldcg(short4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort4 asc_ldcg(ushort4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int asc_ldcg(int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int asc_ldcg(unsigned int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int2 asc_ldcg(int2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint2 asc_ldcg(uint2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int4 asc_ldcg(int4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint4 asc_ldcg(uint4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float asc_ldcg(float* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float2 asc_ldcg(float2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float4 asc_ldcg(float4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long int asc_ldca(long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long int asc_ldca(unsigned long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long long int asc_ldca(long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned long long int asc_ldca(unsigned long long int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline long2 asc_ldca(long2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong2 asc_ldca(ulong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline long4 asc_ldca(long4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulong4 asc_ldca(ulong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong2 asc_ldca(longlong2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong2 asc_ldca(ulonglong2* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline longlong4 asc_ldca(longlong4* address);

__ASC_SIMT_SIMULATION_CHECK__(3510, 5102, 9201, 9202,
                            "Hardware lacks native support for `asc_ldca`. Falling back to software emulation.")
__SIMT_DEVICE_FUNCTIONS_DECL__ inline ulonglong4 asc_ldca(ulonglong4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline signed char asc_ldca(signed char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned char asc_ldca(unsigned char* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char2 asc_ldca(char2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar2 asc_ldca(uchar2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline char4 asc_ldca(char4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uchar4 asc_ldca(uchar4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short asc_ldca(short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned short asc_ldca(unsigned short* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short2 asc_ldca(short2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort2 asc_ldca(ushort2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline short4 asc_ldca(short4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline ushort4 asc_ldca(ushort4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int asc_ldca(int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int asc_ldca(unsigned int* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int2 asc_ldca(int2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint2 asc_ldca(uint2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline int4 asc_ldca(int4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint4 asc_ldca(uint4* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float asc_ldca(float* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float2 asc_ldca(float2* address);

__SIMT_DEVICE_FUNCTIONS_DECL__ inline float4 asc_ldca(float4* address);

#endif // INCLUDE_SIMT_API_DEVICE_FUNCTIONS_H
