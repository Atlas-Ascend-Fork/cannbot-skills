# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Version 2: one invocation, evidence separated from interpretation."""

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from flow import validate as legacy_validate

TABLES = ("instances", "dependencies", "correlations")
FILES = ("graph.json",) + tuple(n + ".jsonl" for n in TABLES)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def tile_group(row):
    """One pickup within a local launch. Unticketed stages retain Tile grouping."""
    tile = row["tile"] if row["tile"] is not None else row["id"]
    return encode([row["rank"], row["launch"], tile, row.get("ticket")])


def unique(rows):
    indexed = {}
    for row in rows:
        key = row["id"]
        require(
            isinstance(key, str) and key and key not in indexed, "missing/duplicate id"
        )
        indexed[key] = row
    return indexed


def natural(v):
    return type(v) is int and v >= 0


def new(capture, call, graph, **metadata):
    return dict(
        meta=dict(version=2, capture=capture, call=str(call), **metadata),
        graph=graph,
        instances=[],
        dependencies=[],
        correlations=[],
    )


def instance(report, node, rank, launch, tile, block, core, start, end, **details):
    key = f"i{len(report['instances'])}"
    row = dict(
        id=key,
        node=node,
        rank=rank,
        launch=launch,
        tile=tile,
        block=block,
        core=core,
        start=start,
        end=end,
        clock=f"rank:{rank}",
        time_semantics="device_marker",
        **details,
    )
    row["capture"] = report["meta"]["capture"]
    row["call"] = report["meta"]["call"]
    report["instances"].append(row)
    return row


def link(report, x, y, kind, reason, **details):
    row = {
        "id": f"d{len(report['dependencies'])}",
        "from": x["id"],
        "to": y["id"],
        "kind": kind,
        "reason": reason,
        "evidence": "derived",
        **details,
    }
    report["dependencies"].append(row)
    return row


def check_transfer(meta, x, y, e):
    a = e.get("message")
    for row, role in ((x, "publish"), (y, "observe")):
        raw = row.get(role)
        messages = raw if isinstance(raw, list) else [raw]
        require(
            a and messages.count(a) == 1, "missing or conflicting transfer evidence"
        )
    require(
        a["source"] == x["rank"]
        and a["destination"] == y["rank"]
        and x["rank"] != y["rank"]
        and a["tile"] == x["tile"] == y["tile"],
        "transfer endpoints",
    )
    require(
        a["capture"] == meta["capture"]
        and a["call"] == meta["call"]
        and a["group"] == meta["group"]
        and a["sequence"] == meta["sequence"]
        and a["protocol"] == meta["protocol"]
        and bool(a["payload"]),
        "transfer identity",
    )
    if a["protocol"] == "ub":
        require(
            a["generation"] == a["sequence"] and natural(a["slot"]), "slot generation"
        )


def validate(report):
    m = report["meta"]
    require(m["version"] == 2 and m["capture"] and m["call"], "invalid header")
    graph = report["graph"]
    nodes = unique(graph["nodes"])
    for edge in graph.get("edges", []):
        require(edge["from"] in nodes and edge["to"] in nodes, "unknown logical node")
    rows = unique(report["instances"])
    unique(report["dependencies"])
    unique(report["correlations"])
    slots = set()
    for t in rows.values():
        require(
            t["node"] in nodes
            and (t["capture"], t["call"]) == (m["capture"], m["call"]),
            "foreign node or call",
        )
        require(
            natural(t["rank"]) and t["launch"] is not None and t["clock"],
            "invalid placement",
        )
        for field in ("core", "block"):
            require(t[field] is None or natural(t[field]), "invalid hardware id")
        a, b = t["start"], t["end"]
        require(
            t["time_semantics"]
            in (
                "device_marker",
                "hardware",
                "legacy",
                "publication",
                "observation",
                "unknown",
            ),
            "time semantics",
        )
        if t["time_semantics"] == "unknown":
            require(b is None, "unknown duration")
        else:
            require(
                math.isfinite(a)
                and (
                    b is None
                    and t["time_semantics"] == "legacy"
                    or b is not None
                    and math.isfinite(b)
                    and b >= a
                ),
                "invalid interval",
            )
        if "parent" in t:
            parent = rows[t["parent"]]
            require(
                parent is not t
                and all(
                    parent[k] == t[k]
                    for k in ("rank", "launch", "tile", "core", "block", "clock")
                )
                and parent.get("ticket") == t.get("ticket")
                and parent["start"] <= a <= b <= parent["end"],
                "invalid enclosing tile",
            )
        if "slot_index" in t:
            key = (t["rank"], t["launch"], t["slot_index"])
            require(
                natural(t["slot_index"]) and key not in slots, "duplicate writer slot"
            )
            slots.add(key)
    transfers = set()
    bound = set()
    for e in report["dependencies"]:
        x, y = rows[e["from"]], rows[e["to"]]
        require(
            x != y
            and e["reason"]
            and e["evidence"] in ("derived", "observed", "candidate"),
            "invalid edge",
        )
        require(not e.get("wait") or e.get("wait_event"), "wait unproven")
        if e["kind"] == "communication":
            check_transfer(m, x, y, e)
            if "timing" in e:
                from dependency import transfer_timing

                expected = transfer_timing(m, x, y)
                require(expected == e["timing"], "unverified time alignment")
            msg = digest({k: v for k, v in e["message"].items() if k != "payload"})
            for row, role in ((x, "publish"), (y, "observe")):
                bound.add((row["id"], role, digest(e["message"])))
            require(msg not in transfers, "duplicate transfer")
            transfers.add(msg)
        else:
            require(
                x["rank"] == y["rank"]
                and e["kind"]
                in ("data", "sync", "resource", "buffer", "control", "reduction"),
                "unsupported dependency",
            )
        if e["kind"] == "reduction":
            require(
                x["node"] == y["node"]
                and x["launch"] == y["launch"]
                and x["tile"] == y["tile"]
                and x.get("ticket") == y.get("ticket")
                and x.get("parent") == y.get("parent")
                and x["k"] + 1 == y["k"],
                "wrong reduction",
            )
    for row in rows.values():
        for role in ("publish", "observe"):
            if role not in row:
                continue
            value = row[role]
            messages = value if isinstance(value, list) else [value]
            require(
                messages
                and all((row["id"], role, digest(msg)) in bound for msg in messages),
                "orphan transfer endpoint",
            )
    for e in report["correlations"]:
        require(
            e["status"] in ("unique", "ambiguous", "unmapped", "cross", "structural")
            and e["mode"] in ("same_capture", "replay", "structural"),
            "bad attribution",
        )
        require(all(i in rows for i in e["candidates"]), "unknown candidate")
        if e["mode"] != "structural":
            require(
                e["mode"] == m.get("mode")
                and e.get("image")
                and e["image"] == m.get("image"),
                "inconsistent hardware evidence",
            )
            first, last = set(e.get("begin", [])), set(e.get("end", []))
            require(first | last == set(e["candidates"]), "wrong endpoint candidates")
            if e["status"] == "unique":
                require(first == last and first, "missing unique endpoint")
            if e["status"] == "cross":
                require(
                    first and last and not first & last, "overlapping cross endpoints"
                )
        if e["status"] != "unique":
            require(e.get("duration") is None, "ambiguous duration")
        if e["status"] == "unique":
            require(
                len(e["candidates"]) == 1
                and e.get("basis")
                and e["mode"] != "structural"
                and e.get("image")
                and m.get("image") == e["image"],
                "unproven correlation",
            )
    return report


def evidence_paths(directory, header):
    if header.get("packed"):
        root = directory / "evidence"
        return root / "capture.raw", root / "plan.json"
    root = directory.parent / "evidence"
    return root / (directory.name + ".raw"), root / "plan.json"


def save(report, out, *, source=None):
    validate(report)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), "use fresh output")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p = Path(tmp) / "publish"
        p.mkdir()
        (p / "graph.json").write_text(encode(report["graph"]), encoding="utf8")
        for table in TABLES:
            with (p / (table + ".jsonl")).open("w", encoding="utf8") as f:
                for row in report[table]:
                    f.write(encode(row) + "\n")
        header = dict(
            report["meta"],
            files={k: file_hash(p / k) for k in FILES},
            counts={k: len(report[k]) for k in TABLES},
        )
        if source is not None and "raw_hash" in header:
            directory = Path(source)
            if directory.is_file():
                directory = directory.parent
            raw, plan = evidence_paths(directory, header)
            header["packed"] = True
            dest_raw, dest_plan = evidence_paths(p, header)
            dest_raw.parent.mkdir()
            shutil.copyfile(raw, dest_raw)
            shutil.copyfile(plan, dest_plan)
        header.pop("identity", None)
        header["identity"] = digest(header)
        (p / "compute-flow.json").write_text(encode(header), encoding="utf8")
        _read(p / "compute-flow.json", out if not header.get("packed") else p)
        os.rename(p, out)
    return header


def load(path):
    p = Path(path)
    p = p / "compute-flow.json" if p.is_dir() else p
    return _read(p, p.parent)


def _read(p, directory):
    m = json.loads(p.read_text(encoding="utf8"))
    if m.get("version", 1) == 1:
        return legacy_validate(m)
    require(
        m["version"] == 2 and m.pop("identity") == digest(m),
        "wrong schema or header digest",
    )
    require(
        m["files"] == {k: file_hash(p.parent / k) for k in FILES}, "changed evidence"
    )
    data = dict(
        meta=m, graph=json.loads((p.parent / "graph.json").read_text(encoding="utf8"))
    )
    for table in TABLES:
        with (p.parent / (table + ".jsonl")).open(encoding="utf8") as f:
            data[table] = [json.loads(line) for line in f]
        require(len(data[table]) == m["counts"][table], "incomplete table")
    if "raw_hash" in m:
        raw, plan = evidence_paths(directory, m)
        require(
            file_hash(raw) == m["raw_hash"] and file_hash(plan) == m["plan_hash"],
            "capture provenance mismatch",
        )
    return validate(data)


def migrate(d):
    legacy_validate(d)
    names = sorted({t["name"] for t in d["tasks"]})
    g = {"nodes": [dict(id=n, op="business_stage", name=n) for n in names]}
    r = new(
        d["capture"],
        d["call"],
        g,
        legacy_identity=d["identity"],
        unit="us",
        legacy_clock=d["clock"],
    )
    for t in d["tasks"]:
        row = instance(
            r,
            t["name"],
            t["rank"],
            "legacy",
            None,
            None,
            None,
            t["start"],
            t.get("end"),
            legacy=t,
            core_group=t["core"],
            lane=t["lane"],
        )
        row.update(id=t["id"], time_semantics="legacy")
    r["dependencies"] = [dict(e, evidence="candidate") for e in d["edges"]]
    return validate(r)


def read_call(path, rank_count=None):
    """Read the full evidence package, including graph, hashes and provenance."""
    report = load(path)
    if "tasks" in report:
        report = migrate(report)
    rows = unique(report["instances"])
    ranks = {t["rank"] for t in rows.values()}
    if rank_count is not None:
        require(
            natural(rank_count) and rank_count > 0 and ranks == set(range(rank_count)),
            "missing or unexpected ranks",
        )
    parents = {key: [] for key in rows}
    for edge in report["dependencies"]:
        parents[edge["to"]].append(edge)
    return report, rows, parents
