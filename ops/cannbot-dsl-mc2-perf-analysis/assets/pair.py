# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Synthetic two-rank evidence. Run with PYTHONPATH=scripts."""

import sys
from pathlib import Path

import dataset as ds
import flow
import fusion
from correlation import correlate
from exchange import join


def build(out):
    out.mkdir()
    stage = flow.read(Path(__file__).with_name("events.json"))
    stage.update(synthetic=True, origins={"0": 100, "1": 800}, cycles_per_us=10)
    task = stage["tasks"][1]
    task.update(physical_core=7)
    stage["tasks"].append(dict(task, id="c", rank=1, name="Consumer"))
    flow.validate(stage)
    graph = dict(
        nodes=[dict(id="op", op="Matmul"), dict(id="consumer", op="Consume")],
        edges=[{"from": "op", "to": "consumer"}],
    )
    r = ds.new(
        "example",
        0,
        graph,
        synthetic=True,
        origins=stage["origins"],
        unit="rank-local ticks",
        stage_identity=stage["identity"],
        mode="same_capture",
        image="mock",
        binary="sample",
        protocol="ub",
        sequence=1,
        group="pair",
    )
    keys = []
    for ticket, start in [(0, 190), (16, 250)]:
        fields = dict(engine="AIC", stage="b", ticket=ticket)
        tile = ds.instance(r, "op", 0, 0, 7, 0, 7, start, start + 50, **fields)
        children = []
        for k in range(2):
            a = start + 20 * k
            row = ds.instance(
                r, "op", 0, 0, 7, 0, 7, a, a + 15, parent=tile["id"], k=k, **fields
            )
            keys.append(row["id"])
            children.append(row)
        ds.link(r, *children, "reduction", "same synthetic accumulator")
    peer = ds.instance(
        r, "consumer", 1, 0, 7, 0, 7, 920, 940, engine="AIC", stage="c", ticket=3
    )
    message = dict(
        capture="example",
        call="0",
        group="pair",
        sequence=1,
        source=0,
        destination=1,
        tile=7,
        generation=1,
        slot=0,
        payload="slice",
        protocol="ub",
    )
    events = [
        dict(instance=row["id"], role=role, message=message)
        for row, role in [(tile, "publish"), (peer, "observe")]
    ]
    ds.save(r, out / "local")
    (out / "endpoints.jsonl").write_text("".join(ds.encode(e) + "\n" for e in events))
    join(r, events)
    # One distinct PC and one repeated PC on the same ordered track.
    path = list(zip([8, 12, 12, 12], keys))
    samples = [
        dict(pid="CUBE", ts=t, dur=1, offset=pc, name="MMAD")
        for t, pc in [(9, 8), (15, 12)]
    ]
    r["correlations"] = correlate(
        samples, {0: path}, "mock", "mock", 10, "same_capture"
    )
    ds.save(r, out / "instances")
    (out / "stage.json").write_text(ds.encode(stage), encoding="utf8")
    hardware = dict(
        samples=[
            dict(
                kind=kind,
                channel="CUBE",
                capture=capture,
                call="0",
                rank=0,
                image="mock",
                binary="sample",
                source="synthetic",
                events=items,
            )
            for kind, capture, items in [
                ("Pipe", "other", [["CUBE", 1, 3, "busy", None]]),
                (
                    "Instr",
                    "example",
                    [
                        ["CUBE", e["ts"], e["dur"], e["name"], str(e["offset"])]
                        for e in samples
                    ],
                ),
            ]
        ]
    )
    (out / "samples.json").write_text(ds.encode(hardware))
    fusion.fuse(
        out / "stage.json", out / "instances", out / "samples.json", out / "review.html"
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
