# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""二分缓存树的纯 Python 对照实现。

对应 ``reduction/adapters/dsl/binary-tree.md``：

- ``tree_reduce``：通用层算法（主尾配对 + trailing-ones 正序吸收 + 覆盖写）
- ``no_pairing``：只修覆盖写、不做主尾配对（用于展示非 2 幂错误）
- ``buggy_pseudo``：原文档的错误伪码（先累加旧 cache[k]，再被 partial 覆盖）

不依赖 NPU 或 CANNBotDSL。
"""

from math import isclose


def nearest_power2_less(value):
    """严格小于 value 的最大 2 的幂；value <= 2 时取 1。"""
    if value <= 0:
        return 0
    if value <= 2:
        return 1
    return 1 << ((value - 1).bit_length() - 1)


def trailing_ones(index):
    """index 的二进制末尾连续 1 的个数，即写入层级 k。"""
    return (index ^ (index + 1)).bit_count() - 1


def tree_reduce(values):
    """通用层算法：返回 (sum, trace)。"""
    m = len(values)
    if m == 0:
        return 0.0, []

    p = nearest_power2_less(m)
    t = m - p
    levels = p.bit_length()  # log2(P) + 1
    cache = [0.0] * levels
    trace = []

    for i in range(p):
        if i < t:
            partial = values[i] + values[i + p]
            action = f"pair({i},{i + p})"
        else:
            partial = values[i]
            action = f"single({i})"

        k = trailing_ones(i)
        result = partial
        for j in range(k):
            result += cache[j]
        cache[k] = result
        trace.append(f"i={i:2d} {action:>10s} k={k} cache={cache}")

    return cache[levels - 1], trace


def tree_reduce_with_consumption(values):
    """返回 (sum, 树根消费的输入索引集合)，用于校验每个块恰好消费一次。"""
    m = len(values)
    if m == 0:
        return 0.0, set()

    p = nearest_power2_less(m)
    t = m - p
    levels = p.bit_length()
    cache = [0.0] * levels
    cache_idx = [set() for _ in range(levels)]

    for i in range(p):
        if i < t:
            partial = values[i] + values[i + p]
            consumed = {i, i + p}
        else:
            partial = values[i]
            consumed = {i}

        k = trailing_ones(i)
        result = partial
        used = set(consumed)
        for j in range(k):
            result += cache[j]
            used |= cache_idx[j]
        cache[k] = result
        cache_idx[k] = used

    return cache[levels - 1], cache_idx[levels - 1]


def no_pairing(values):
    """只修覆盖写、不做主尾配对；2 的幂正确，非 2 幂错误。"""
    m = len(values)
    if m == 0:
        return 0.0
    levels = m.bit_length()
    cache = [0.0] * levels
    for i in range(m):
        partial = values[i]
        k = trailing_ones(i)
        result = partial
        for j in range(k):
            result += cache[j]
        cache[k] = result
    return cache[levels - 1]


def buggy_pseudo(values):
    """原文档的错误顺序：先累加旧 cache[k]，再被 partial 覆盖。"""
    m = len(values)
    if m == 0:
        return 0.0
    levels = m.bit_length()
    cache = [0.0] * levels
    for i in range(m):
        partial = values[i]
        k = trailing_ones(i)
        for j in range(k):
            cache[k] = cache[k] + cache[j]
        cache[k] = partial
    return cache[levels - 1]


def main():
    for m in range(1, 1025):
        values = [float(i + 1) for i in range(m)]
        got, consumed = tree_reduce_with_consumption(values)
        assert isclose(got, sum(values), rel_tol=0, abs_tol=1e-9), (m, got, sum(values))
        assert consumed == set(range(m)), (m, len(consumed))

    for m in (2, 4, 8, 16, 32):
        values = [float(i + 1) for i in range(m)]
        assert isclose(no_pairing(values), sum(values), abs_tol=1e-9), m

    for m in (3, 6, 10, 20, 40):
        values = [float(i + 1) for i in range(m)]
        assert not isclose(no_pairing(values), sum(values), abs_tol=1e-9), m

    for m in (2, 4, 8, 10):
        values = [float(i + 1) for i in range(m)]
        assert not isclose(buggy_pseudo(values), sum(values), abs_tol=1e-9), m

    for m in (6, 10):
        values = [float(i + 1) for i in range(m)]
        total, trace = tree_reduce(values)
        print(f"tree_reduce M={m} P={nearest_power2_less(m)} sum={total:g}")
        for line in trace:
            print("  " + line)

    print("tree reduction: PASS")


if __name__ == "__main__":
    main()
