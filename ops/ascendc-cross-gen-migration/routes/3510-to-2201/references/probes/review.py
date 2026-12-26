# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Recompute Markdown summaries or validate an external probe capture, without an NPU."""

import argparse
import csv
import itertools
import hashlib
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
import sys


def rows(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def check(ok, description):
    if not ok:
        raise ValueError(description)


def check_dependencies(folder):
    expected = set(itertools.product(range(20), range(2), range(2)))
    for r in rows(folder, "slots"):
        t, s, m = map(int, (r["trial"], r["skew"], r["use_src"]))
        expected.remove((t, s, m))

        def value(i, j):
            return t * 4096 + 2 * ((2 * i + (i + s * m) % 2) * 96 + j) + 1

        check(
            int(r["bad"]) == 1152 * s * (1 - m)
            and int(r["first"]) == value(0, 0)
            and int(r["last"]) == value(11, 95),
            r,
        )
    check(not expected, "missing slot observations")
    expected = set(itertools.product((128, 512, 2048), range(12), range(2)))
    for r in rows(folder, "carry"):
        n, t, m = map(int, (r["n"], r["trial"], r["carry"]))
        expected.remove((n, t, m))
        j = ((n - 1 - 13 * t) * pow(109, -1, n)) % n
        key = 4096 + 8192 * t + 3 * j
        check(
            int(r["bad_value"]) == 0
            and int(r["bad_identity"]) == n * (1 - m)
            and int(r["expected_id"]) == key
            and int(r["first_id"]) == (key if m else j),
            r,
        )
    check(not expected, "missing identity observations")
    expected = set(itertools.product((64, 160, 768, 3072), range(24), range(2)))
    wrong = calls = 0
    for r in rows(folder, "handoff"):
        w, t, m = map(int, (r["width"], r["trial"], r["mode"]))
        expected.remove((w, t, m))
        bad, pos = int(r["bad"]), int(r["first"])
        check(
            bad == int(r["next_input"])
            and 0 <= bad <= 16 * w
            and int(r["bad_last"]) == 0,
            r,
        )
        check((0 <= pos < 16 * w and not m) if bad else pos == -1, r)
        check(
            float(r["observed"]) == 2 * t * 4096 * 17 + (2 * (pos + w) if bad else 1), r
        )
        calls += int(bad > 0)
        wrong += bad
    check(not expected and wrong, "missing handoff contrast")
    print(
        "slots 80, identities 72, handoffs 192, affected launches/elements",
        calls,
        wrong,
    )


def check_torch(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    try:
        from torch_reference import require_910b
    finally:
        sys.path.pop(0)
    smoke = json.loads(path.read_bytes())["cases"]
    check(set(smoke) == {"torch.float16", "torch.bfloat16"}, "missing dtype")
    source = (
        Path(__file__).with_name("torch_smoke.py").read_bytes().replace(b"\r\n", b"\n")
    )
    for dtype, rec in smoke.items():
        check(
            rec["reference_sha256"] == hashlib.sha256(source).hexdigest(),
            "changed torch smoke",
        )
        check(
            rec["ops"] == ["aten.mm.default", "aten.add.Tensor", "aten.relu.default"],
            dtype,
        )
        require_910b(rec["device"])
        check(len(rec["samples"]) == 20, dtype)
        groups = {"torch": [], "migrated": []}
        for i, row in enumerate(rec["samples"]):
            g = i // 2
            check(
                row["group"] == g
                and row["role"] == ("torch", "migrated")[(g + i) % 2]
                and math.isfinite(row["us"])
                and row["us"] > 0,
                row,
            )
            groups[row["role"]].append(row["us"])
        print(
            "transport only",
            dtype,
            [round(median(group), 4) for group in groups.values()],
        )


def review(folder):
    check_dependencies(folder)
    check_torch(folder / "torch-smoke.json")
    slices = rows(folder, "slice")
    expected = {
        (model, n, trial)
        for n in (31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 160, 192, 224)
        for model in (0, 1)
        for trial in range(10)
    }
    changed = Counter()
    for row in slices:
        model, n, trial = (int(row[key]) for key in ("model", "count", "trial"))
        expected.remove((model, n, trial))
        limit = int(row["capacity_bytes"])
        check(limit == (384 if model == 0 else (n * 4 + 31) // 32 * 32), row)
        check(int(row["wrong_payload"]) == int(row["changed_prefix"]) == 0, row)
        check(int(row["changed_guard"]) == max(0, n - limit // 4), row)
        changed[model] += int(int(row["changed_guard"]) > 0)
    check(not expected, "missing slice data")
    print("changed guard by model / 130", dict(changed))

    fills = rows(folder, "stack-fill")
    expected = {
        (hex(bits), n, mode, i)
        for bits in (0xFC00, 0xFF80, 0x1234)
        for n in (32, 64, 128, 512, 4096)
        for mode in range(3)
        for i in range(30)
    }
    counts = Counter()
    for row in fills:
        key = row["bits"], int(row["n"]), int(row["mode"]), int(row["round"])
        expected.remove(key)
        wrong = int(row["bad_idx"])
        check(
            0 <= wrong == int(row["pattern_hits"]) <= key[1]
            and int(row["bad_value"]) == 0,
            key,
        )
        counts[key[2]] += int(wrong > 0)
    check(not expected, "incomplete fills")
    print("wrong index by mode / 450", dict(counts))

    trials = defaultdict(list)
    for row in rows(folder, "reuse"):
        key = tuple(int(row[k]) for k in ("late", "m", "n", "split"))
        trials[key].append(row)
    expected = {
        (late, m, n, s)
        for late in (0, 1)
        for m in (16, 64)
        for n in (128, 256)
        for s in (1, 2)
    }
    check(trials.keys() == expected, "missing matrix configuration")
    outcomes = [Counter(), Counter()]
    for key, group in trials.items():
        late, m, n, split = key
        check(0 < len(group) <= 10, key)
        for i, row in enumerate(group):
            check(i == int(row["trial"]), key)
            if row["status"] == "507015_L0B":
                check(
                    i == len(group) - 1 and not row["count"] and not row["wrong"], key
                )
            else:
                check(
                    int(row["count"]) == m * n * 12
                    and 0 <= int(row["wrong"]) <= m * n * 12,
                    key,
                )
                check(
                    row["status"] == ("ok" if int(row["wrong"]) == 0 else "mismatch"),
                    key,
                )
            outcomes[late][row["status"]] += 1
        check(len(group) == 10 or group[-1]["status"] == "507015_L0B", key)
    print("matrix outcomes by late", [dict(x) for x in outcomes])

    channel = {}
    for row in rows(folder, "channel"):
        key = tuple(int(row[k]) for k in ("round", "group", "it"))
        check(key not in channel and 0 < float(row["task_us"]) < float("inf"), key)
        channel[key] = float(row["task_us"])
    expected = set(itertools.product(range(5), (1, 2, 4, 5), range(40)))
    check(set(channel) == expected, "wrong channel timing matrix")
    for g in (1, 2, 4, 5):
        round_meds = []
        for r in range(5):
            round_meds.append(median(channel[r, g, i] for i in range(10, 40)))
        print("channel task us", g, round(median(round_meds), 3))

    data = {}
    for row in rows(folder, "merge"):
        key = tuple(int(row[k]) for k in ("round", "n", "mode", "it"))
        check(key not in data and 0 < float(row["task_us"]) < float("inf"), key)
        data[key] = float(row["task_us"])
    expected_merge = {
        (r, n, m, i)
        for r in range(5)
        for n in (128, 512, 2048)
        for m in range(3)
        for i in range(40)
    }
    check(set(data) == expected_merge, "wrong timing matrix")
    for n in (128, 512, 2048):
        mode_medians = []
        for m in range(3):
            round_meds = []
            for r in range(5):
                round_meds.append(median(data[r, n, m, i] for i in range(10, 40)))
            mode_medians.append(round(median(round_meds), 3))
        print("task us", n, mode_medians)


def table(path, prefix):
    """Read the simple numeric Markdown tables, without scanning prose for numbers."""
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = []
    for i, line in enumerate(lines):
        if line.startswith("| " + prefix + " |"):
            starts.append(i)
    check(len(starts) == 1, f"{path.name}: missing or repeated header {prefix}")
    start = starts[0]
    count = lines[start].count("|") - 1
    result = []
    data_start = start + 2
    for line in lines[data_start:]:
        if not line.startswith("|"):
            break
        fields = [x.strip() for x in line.strip().split("|")[1:-1]]
        check(len(fields) == count and all(fields), line)
        result.append(fields)
    check(result, f"{path.name}: empty table {prefix}")
    return result


def timings(path, prefix, keys, samples=5):
    groups = {}
    key_length = len(next(iter(keys)))
    for fields in table(path, prefix):
        key = tuple(fields[:key_length])
        values = [Decimal(x.strip()) for x in fields[-2].split("/")]
        check(key in keys and key not in groups, f"unexpected or duplicate row {key}")
        check(
            len(values) == samples and all(x.is_finite() and x > 0 for x in values), key
        )
        check(median(values) == Decimal(fields[-1]), f"median mismatch {key}")
        groups[key] = values
    check(groups.keys() == keys, f"{path.name}: missing {keys - groups.keys()}")
    return groups


def review_docs(folder):
    branch = folder / "branch-probes.md"
    device = folder / "device-lifetimes.md"
    modes = ("标量", "分段", "整段")
    ub_keys = set(itertools.product(("64", "512", "4096", "8192"), modes))
    ub = timings(branch, "元素数 | 路径 | 五组中位数（µs）", ub_keys)
    examples = {("64", "标量")} | {("8192", mode) for mode in modes}
    for n, mode, a, b, first in table(branch, "元素数 | 路径 | 第 15 小值（µs）"):
        check((n, mode) in examples and Decimal(a) <= Decimal(b), (n, mode))
        examples.remove((n, mode))
        check(
            (Decimal(a) + Decimal(b)) / 2 == Decimal(first) == ub[n, mode][0],
            "first round mismatch",
        )
    check(not examples, "missing first-round examples")

    sizes = {96, 97, 127, 160, 192, 224}
    for fields in table(device, "写入元素数"):
        n, wrong, capacity, adaptive = map(int, fields)
        check(n in sizes and wrong == max(0, n - 96), fields)
        check(capacity == (n * 4 + 31) // 32 * 32 and adaptive == 0, fields)
        sizes.remove(n)
    check(not sizes, "missing capacity boundaries")

    widths = {64, 160, 768, 3072}
    calls = errors = 0
    for fields in table(folder / "dependency-checks.md", "复用宽度"):
        width, failed, elements, fixed = map(int, fields)
        check(width in widths and 0 <= failed <= 24 and fixed == 0, fields)
        check(failed <= elements <= failed * width * 16, fields)
        widths.remove(width)
        calls += failed
        errors += elements
    check(not widths and (calls, errors) == (78, 362400), "handoff totals differ")
    print("handoff affected launches/elements", calls, errors)

    channel = timings(device, "每次通知块数", {(str(n),) for n in (1, 2, 4, 5)})
    merge_keys = set(itertools.product(("128", "512", "2048"), ("逐组", "批量", "SDK")))
    merge = timings(device, "元素数 | 归并方式", merge_keys)
    delta = 1 - median(channel[("4",)]) / median(channel[("1",)])
    saved = median(merge["2048", "逐组"]) - median(merge["2048", "批量"])
    print(f"channel reduction {delta:.1%}, merge savings {saved} us")

    smoke_keys = {
        (dtype, method)
        for dtype in ("FP16", "BF16")
        for method in ("mm + add + ReLU", "addmm + ReLU")
    }
    smoke = timings(
        folder / "performance-contract.md", "类型 | 框架组合", smoke_keys, samples=10
    )
    for (dtype, method), series in smoke.items():
        print("transport only", dtype, method, median(series), "us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "folder", nargs="?", type=Path, help="complete external capture directory"
    )
    actions.add_argument(
        "--dependencies",
        type=Path,
        help="directory with slots, carry and handoff CSV files",
    )
    actions.add_argument(
        "--torch", type=Path, help="Torch smoke JSON from a 910B device"
    )
    args = parser.parse_args()
    if args.dependencies:
        check_dependencies(args.dependencies)
    elif args.torch:
        check_torch(args.torch)
    elif args.folder:
        review(args.folder)
    else:
        review_docs(Path(__file__).resolve().parents[2] / "references")


if __name__ == "__main__":
    main()
