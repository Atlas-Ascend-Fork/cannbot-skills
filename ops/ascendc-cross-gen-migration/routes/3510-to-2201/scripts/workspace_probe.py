# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check one-to-one producer/consumer byte ranges within workspace lifetimes."""

import argparse
import json
from pathlib import Path
import sys


def check(trace):
    capacity = trace["capacity_bytes"]
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("invalid workspace capacity")
    expected, parts = {}, {}
    for row in trace["expected"]:
        key = (row["epoch"], row["id"])
        if key in expected or type(row["bytes"]) is not int or row["bytes"] <= 0:
            raise ValueError(f"invalid or duplicate contract {key}")
        expected[key] = row["bytes"]
    if not expected:
        raise ValueError("empty contract")
    for side in ("writes", "reads"):
        seen = {}
        for row in trace[side]:
            key = (row["epoch"], row["id"])
            start, size = row["offset"], row["bytes"]
            if key in seen or key not in expected:
                raise ValueError(f"{side}: unexpected or repeated range {key}")
            if (
                type(start) is not int
                or type(size) is not int
                or size != expected[key]
                or start < 0
                or start + size > capacity
            ):
                raise ValueError(f"{side}: invalid byte range {key}")
            seen[key] = (start, start + size)
        if seen.keys() != expected.keys():
            raise ValueError(
                f"{side}: missing range {next(iter(expected.keys() - seen.keys()))}"
            )
        parts[side] = seen
    ends = {}
    for key, (start, end) in sorted(parts["writes"].items(), key=lambda item: item[1]):
        epoch = key[0]
        if start < ends.get(epoch, 0):
            raise ValueError(f"overlapping live writes {key}")
        ends[epoch] = end
        if (start, end) != parts["reads"][key]:
            raise ValueError(
                f"address mismatch {key}: wrote {(start, end)}, read {parts['reads'][key]}"
            )
    return len(expected)


def demo(n, fixed):
    # Eight rows per tile, two lanes, 32 bytes per row, alternating slots.
    data = {"capacity_bytes": 512, "expected": [], "writes": [], "reads": []}
    for i in range(n):
        tile, row = divmod(i, 8)
        half = (min(8, n - tile * 8) + 1) // 2
        lane, local = divmod(row, half)
        base = (tile % 2) * 256
        key = {"epoch": tile, "id": i, "bytes": 32}
        data["expected"].append(key)
        data["writes"].append(dict(key, offset=base + row * 32))
        data["reads"].append(
            dict(key, offset=base + (lane * (4 if fixed else half) + local) * 32)
        )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--trace", type=Path)
    g.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        failed = []
        for n in range(1, 25):
            check(demo(n, False))
            try:
                check(demo(n, True))
            except ValueError:
                failed.append(n)
        print(
            json.dumps(
                {"tested": 24, "fixed_half_failed": failed, "actual_half_failed": []}
            )
        )
        return
    print(json.dumps({"checked_ranges": check(json.loads(args.trace.read_text()))}))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        sys.exit(f"BLOCKED: {exc}")
