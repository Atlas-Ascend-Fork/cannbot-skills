# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Decode a bounded, single-writer trace. Negative sentinels denote absent rows."""

from dataset import instance, link, new, require, natural, validate


def decode(plan, rows, capture, rank=0, launch=0, tiles=None, **metadata):
    height, width = plan["shape"]
    require(
        len(rows) == height and all(len(z) == width for z in rows), "shape mismatch"
    )
    sites = {v["side"]: v for v in plan["sites"]}
    report = new(
        capture,
        launch,
        plan["graph"],
        unit="raw_ticks",
        scope=plan["scope"],
        **metadata,
    )
    observed = {"cube": set(), "vec": set()}
    parents = {}
    for slot, z in enumerate(rows):
        if z == [-1] * width:
            continue
        lane, t = divmod(slot, plan["capacity"])
        side = "vec" if lane else "cube"
        require(
            side in sites
            and t == z[0]
            and all(natural(a) for a in z[:6])
            and z[4] >= z[3],
            "bad slot or truncated record",
        )
        require(z[7] == -1, "reduction capacity exceeded")
        site = sites[side]
        row = instance(
            report,
            site["node"],
            rank,
            launch,
            t,
            z[1],
            z[2],
            z[3],
            z[4],
            slot_index=slot,
            engine=side,
        )
        if side == "vec":
            require(z[5] == lane - 1, "bad subblock")
            row.update(subblock=z[5])
            if site.get("extent"):
                require(natural(z[6]), "missing vector extent")
                row.update(
                    iterations=z[6], extent_expr=site["extent"], zero_work=z[6] == 0
                )
            observed["vec"].add((t, z[5]))
            if t in parents:
                link(
                    report,
                    parents[t],
                    row,
                    "data",
                    "matching tile; verify producer and partition",
                    evidence="candidate",
                )
            require(all(x == -1 for x in z[8:]), "unexpected vector reduction")
            continue
        observed["cube"].add(t)
        parents[t] = row
        prev = None
        missing = False
        for k, off in enumerate(range(8, width, 4)):
            end = off + 4
            data = z[off:end]
            if data == [-1] * 4:
                missing = True
                continue
            require(not missing and "k" in sites, "non-contiguous reduction")
            axes = sites["k"]["coords"]
            coords = dict(zip(axes, data[2:]))
            require(all(natural(x) for x in coords.values()), "missing loop coordinate")
            require(z[3] <= data[0] <= data[1] <= z[4], "outside tile")
            item = instance(
                report,
                sites["k"]["node"],
                rank,
                launch,
                t,
                z[1],
                z[2],
                data[0],
                data[1],
                k=k,
                loops=coords,
                parent=row["id"],
                engine=side,
            )
            if prev:
                link(
                    report,
                    prev,
                    item,
                    "reduction",
                    "ordered repetitions at a matmul site",
                    evidence="candidate",
                )
            prev = item
    if tiles is not None:
        if "vec" in sites:
            require(
                observed["vec"] == {(i, side) for i in range(tiles) for side in (0, 1)},
                "incomplete vector coverage",
            )
        require(
            tiles <= plan["capacity"] and observed["cube"] == set(range(tiles)),
            "incomplete tile coverage",
        )
    report["meta"]["coverage"] = dict(
        observed_tiles=len(observed["cube"]),
        expected_tiles=tiles,
        observed_vector_partitions=len(observed["vec"]),
        reductions=sum("k" in x for x in report["instances"]),
    )
    return validate(report)
