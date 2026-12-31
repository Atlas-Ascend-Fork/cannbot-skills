# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Join validated stage and instance captures without aligning profiler clocks."""

import math
from pathlib import Path

import flow
from dataset import load, require, encode, digest, tile_group, validate


def bind(stage, report):
    validate(report)
    meta = report["meta"]
    require(
        stage.get("identity")
        and flow.validate(stage)["identity"] == meta.get("stage_identity"),
        "stage identity mismatch",
    )
    for field in ("capture", "call", "origins"):
        require(stage[field] == meta[field], "capture or clock mismatch")
    scale = stage["cycles_per_us"]
    require(
        math.isfinite(scale) and scale > 0 and meta["unit"] == "rank-local ticks",
        "unsupported clock",
    )
    tasks = {t["id"]: t for t in stage["tasks"]}
    rows = {x["id"]: x for x in report["instances"]}
    require(
        rows and len(tasks) == len(stage["tasks"]),
        "missing instances or duplicate stages",
    )
    for x in rows.values():
        t = tasks.get(x.get("stage"))
        require(
            t
            and (x["rank"], x["block"], x["engine"])
            == (t["rank"], t["core"], t["lane"])
            and x["core"] is not None
            and x["core"] == t.get("physical_core"),
            "placement mismatch",
        )
        zero = stage["origins"][str(x["rank"])]
        require(
            x["clock"] == f"rank:{x['rank']}"
            and x["time_semantics"] == "device_marker"
            and t["evidence"] == "measured"
            and t["start"] - 0.00051
            <= (x["start"] - zero) / scale
            <= (x["end"] - zero) / scale
            <= t["end"] + 0.00051,
            "outside measured stage",
        )
        if "parent" in x:
            parent = rows[x["parent"]]
            require(
                parent["stage"] == x["stage"] and "parent" not in parent,
                "invalid stage parent",
            )
    return rows


def tracks(meta, hardware, rows):
    if not hardware:
        return []
    result = []
    channels = set()
    runs = {}
    for sample in hardware["samples"]:
        require(
            meta.get("image")
            and sample["image"] == meta["image"]
            and sample["binary"]
            and meta.get("binary")
            and (
                sample["capture"] != meta["capture"]
                or sample["binary"] == meta["binary"]
            )
            and sample["call"] == meta["call"],
            "foreign program",
        )
        require(
            sample["kind"] in ("Pipe", "Instr")
            and sample["capture"]
            and sample["source"]
            and sample["channel"]
            and sample["events"],
            "invalid sample",
        )
        require(sample["rank"] in {x["rank"] for x in rows.values()}, "unknown rank")
        key = (sample["capture"], sample["rank"], sample["channel"])
        run = (sample["kind"], sample["binary"])
        require(
            key not in channels and runs.setdefault(key[0], run) == run,
            "duplicate channel or mixed capture",
        )
        channels.add(key)
        for event in sample["events"]:
            lane, start, duration, label, _pc = event
            require(
                isinstance(lane, str)
                and lane
                and isinstance(label, str)
                and math.isfinite(start)
                and math.isfinite(duration)
                and duration >= 0
                and math.isfinite(start + duration),
                "invalid profiler event",
            )
        result.append(sample)
    return result


def fuse(path, instances, hardware, out):
    stage = flow.read(path)
    report = load(instances)
    rows = bind(stage, report)
    raw = flow.read(hardware) if hardware else None
    samples = tracks(report["meta"], raw, rows)
    bundle = dict(
        identity=digest([report, raw]),
        nodes=report["graph"]["nodes"],
        rows=[dict(row, pickup=tile_group(row)) for row in rows.values()],
        edges=[
            e
            for e in report["dependencies"]
            if "parent" not in rows[e["from"]] and "parent" not in rows[e["to"]]
        ],
        samples=samples,
    )
    assets = Path(__file__).resolve().parents[1] / "assets"
    template = (assets / "timeline.html").read_text(encoding="utf-8")
    detail = (assets / "drill.html").read_text(encoding="utf-8")
    html = template.replace(
        "__REPORT__", encode(stage).replace("<", "\\u003c")
    ).replace(
        "<!--DRILL-->",
        detail.replace("__DETAIL__", encode(bundle).replace("<", "\\u003c")),
    )
    with out.open("x", encoding="utf8") as stream:
        stream.write(html)


def selected(stage, ids, directory, hardware=None, *, identity):
    """Only return selected dynamic rows and their explicit evidence."""
    report = load(directory)
    raw = flow.read(hardware) if hardware else None
    require(identity == digest([report, raw]), "fusion identity mismatch")
    rows = bind(stage, report)
    targets = set(ids)
    hits = {k: v for k, v in rows.items() if v["stage"] in targets}
    nodes = {v["node"] for v in hits.values()}
    result = dict(
        instances=list(hits.values()),
        nodes=[n for n in report["graph"]["nodes"] if n["id"] in nodes],
        correlations=[
            c for c in report["correlations"] if any(i in hits for i in c["candidates"])
        ],
        unmapped=sorted(targets - {v["stage"] for v in hits.values()}),
    )
    if hardware:
        ranks = {x["rank"] for x in stage["tasks"] if x["id"] in targets}
        samples = tracks(report["meta"], raw, rows)
        result["rank_samples"] = [
            dict(
                capture=s["capture"],
                kind=s["kind"],
                rank=s["rank"],
                channel=s["channel"],
                source=s["source"],
                events=len(s["events"]),
                scope="rank_only",
                clock="independent",
            )
            for s in samples
            if s["rank"] in ranks
        ]
    return result
