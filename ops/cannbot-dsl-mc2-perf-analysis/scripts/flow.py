# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Offline, one capture / invocation per file. Times in rank-local microseconds."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

VERSION = 1
LANES = ["AIV-UB", "AIV-URMA", "AIC", "AIV0", "AIV1"]
ROLES = dict(cubecore="AIC", veccore0="AIV0", veccore1="AIV1")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def audit(data, name):
    if data.get("bad") != [] or not data.get("binary"):
        raise ValueError("Require verified marker audit with binary and empty bad list")
    tasks = []
    for i, row in enumerate(data["rows"]):
        lane = ROLES[row["role"]]
        stage = row["stage"]
        tasks.append(
            dict(
                id=str(i),
                rank=row["rank"],
                core=row["core"],
                lane=lane,
                name=stage,
                unit="Tile " + str(row["tile"]),
                start=row["start"],
                end=row["end"],
                evidence="measured",
                reason="阶段标记区间 · " + row["role"],
                source="audit.json rows[%d]" % i,
            )
        )
    return dict(
        capture=name,
        call="audit",
        clock="PipeTimeline",
        operator=data["case"],
        binary=data["binary"],
        tasks=tasks,
        edges=[],
        expected=data["samples"],
        note="采样核组 · Tile 为各核局部序号，未证实跨核对应关系。仅有阶段标记，通信完成未知。",
    )


def validate(d):
    if (
        not all(d.get(k) for k in ("capture", "clock", "operator", "tasks"))
        or "call" not in d
    ):
        raise ValueError("Missing capture, call, operator, clock or tasks")
    if d.get("time_unit", "us") != "us" or d.get("version", VERSION) != VERSION:
        raise ValueError("Unsupported schema version or time unit")
    if "identity" in d:
        if d["identity"] != digest({k: v for k, v in d.items() if k != "identity"}):
            raise ValueError("Changed report")
        if not all(k in d for k in ("edges", "version", "time_unit")):
            raise ValueError("Incomplete report")
    index = {}
    clocks = {}
    roles = {}
    for t in d["tasks"]:
        key = t["id"]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError("Invalid or duplicate task id")
        index[key] = t
        if any(type(t[x]) is not int or t[x] < 0 for x in ("rank", "core")):
            raise ValueError("Invalid rank/core")
        if any(t.get(k, d[k]) != d[k] for k in ("capture", "call", "clock")):
            raise ValueError("Mixed captures, calls or clocks")
        if not all(isinstance(t.get(k), str) for k in ("lane", "name", "reason")):
            raise ValueError("Task labels and evidence must be text")
        if t["lane"] not in LANES or not t["name"] or "unit" not in t:
            raise ValueError("Invalid resource or business unit")
        if "role_group" in t:
            role = t["role_group"]
            owner = (t["rank"], t["lane"], t["core"])
            if (
                not isinstance(role, str)
                or not role.strip()
                or t["lane"] not in ROLES.values()
            ):
                raise ValueError("Invalid role_group")
            if roles.setdefault(owner, role) != role:
                raise ValueError(
                    "Conflicting role_group for the same rank, lane and core"
                )
        if t["evidence"] not in ("measured", "inferred", "unknown") or not t.get(
            "reason"
        ):
            raise ValueError("Missing time evidence")
        a, b = t["start"], t.get("end")
        if not math.isfinite(a) or (b is not None and (not math.isfinite(b) or b < a)):
            raise ValueError("Invalid bounds")
        if (b is None) != (t["evidence"] == "unknown"):
            raise ValueError("Open end must be unknown")
        if t.get("link"):
            clocks.setdefault((t["rank"], t["link"]), []).append(t)
    if "expected" in d and (type(d["expected"]) is not int or d["expected"] <= 0):
        raise ValueError("Expected positive integer core count")
    edges = d.setdefault("edges", [])
    for i, e in enumerate(edges):
        if e["from"] not in index or e["to"] not in index:
            raise ValueError("Unknown dependency endpoint")
        if "identity" in d and e.get("id") != "e" + str(i):
            raise ValueError("Invalid edge id")
        x, y = index[e["from"]], index[e["to"]]
        if (
            x["rank"] != y["rank"]
            or e["kind"] not in ("data", "sync", "resource", "buffer")
            or not e.get("reason")
        ):
            raise ValueError("Invalid or unsupported dependency")
        if e.get("wait") and not e.get("wait_event"):
            raise ValueError("Wait requires event evidence")
    if "identity" in d:
        return d
    for group in clocks.values():
        for x in group:
            if x.get("io") == "produce":
                for y in group:
                    if y.get("io") == "consume":
                        edges.append(
                            dict(
                                kind="data",
                                **{"from": x["id"], "to": y["id"]},
                                reason="生产与消费匹配 " + str(x["link"]),
                            )
                        )
    for i, e in enumerate(edges):
        e["id"] = "e" + str(i)
    d.update(version=VERSION, time_unit="us")
    d["identity"] = digest(d)
    return d


def resolve(d, s):
    if "identity" not in d:
        raise ValueError("Missing report identity")
    validate(d)
    for k in ("identity", "version", "capture", "call", "clock", "time_unit"):
        if s[k] != d[k]:
            raise ValueError("Context mismatch: " + k)
    a, b = s["interval"]
    if not math.isfinite(a) or not math.isfinite(b) or b < a:
        raise ValueError("Invalid interval")
    rows = [
        t
        for t in d["tasks"]
        if t["rank"] == s["rank"] and s["core"] in (None, t["core"])
    ]
    if not rows:
        raise ValueError("Unknown rank/core")
    selected = {
        t["id"]
        for t in rows
        if t["start"] <= b
        and (t["end"] if t.get("end") is not None else t["start"]) >= a
        and (s.get("focus") is None or t["id"] in s["focus"])
    }
    if "resources" in s and set(s["resources"]) != {
        t["lane"] for t in rows if t["id"] in selected
    }:
        raise ValueError("Resource mismatch")
    if s.get("focus") is not None and selected != set(s["focus"]):
        raise ValueError("Invalid focus")
    edges = [e for e in d["edges"] if selected.intersection([e["from"], e["to"]])]
    if set(s["tasks"]) != selected or set(s["edges"]) != {e["id"] for e in edges}:
        raise ValueError("Selection mismatch")
    ids = selected.union(*(set([e["from"], e["to"]]) for e in edges))
    neighbors = []
    lane = s.get("lane")
    if lane and lane not in LANES:
        raise ValueError("Unknown lane")
    if lane and s.get("focus") is None:
        track = [t for t in rows if t["lane"] == lane]
        for group in {t["core"] for t in track}:
            local = [t for t in track if t["core"] == group]
            prev = max(
                (t for t in local if t.get("end") is not None and t["end"] <= a),
                key=lambda t: t["end"],
                default=None,
            )
            nxt = min(
                (t for t in local if t["start"] >= b),
                key=lambda t: t["start"],
                default=None,
            )
            neighbors.extend(t for t in [prev, nxt] if t)
    return dict(
        context=s,
        neighbors=neighbors,
        tasks=[t for t in d["tasks"] if t["id"] in ids],
        edges=edges,
    )


def render(d, out):
    data = json.dumps(validate(d), ensure_ascii=False, allow_nan=False)
    html = (Path(__file__).resolve().parents[1] / "assets" / "timeline.html").read_text(
        encoding="utf-8"
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["json", "html"]:
        if (out / ("compute-flow." + ext)).exists():
            raise FileExistsError("Choose a fresh output directory")
    (out / "compute-flow.json").write_text(data, encoding="utf8")
    (out / "compute-flow.html").write_text(
        html.replace("__REPORT__", data.replace("<", "\\u003c")), encoding="utf8"
    )


def read_capture(path, frequency=None):
    from extensions.megamoe import decode, describe_ranges, confirmed_counts

    sources = sorted(path.glob("rank[0-9]*.json")) if path.is_dir() else [path]
    if not sources:
        raise ValueError("No rank records")
    reports = []
    for src in sources:
        raw = read(src)
        if "ticks" not in raw:
            if path.is_dir():
                raise ValueError("Directory must contain only rank probe files")
            return raw
        if frequency is not None:
            if raw.get("cycles_per_us") and raw["cycles_per_us"] != frequency:
                raise ValueError("Clock conflict")
            raw["cycles_per_us"] = frequency
        report = decode(raw)
        describe_ranges(report["tasks"], confirmed_counts(src, raw))
        reports.append(report)
    result = dict(reports[0], tasks=[], edges=[], origins={})
    result.pop("origin_ticks")
    for r in reports:
        if any(
            r[k] != result[k]
            for k in (
                "manifest",
                "capture",
                "call",
                "clock",
                "cycles_per_us",
                "expected",
                "transport",
            )
        ):
            raise ValueError("Incompatible rank captures")
        rank = str(r["tasks"][0]["rank"])
        if rank in result["origins"]:
            raise ValueError("Duplicate rank")
        result["origins"][rank] = r["origin_ticks"]
        prefix = rank + ":"
        result["tasks"].extend(dict(t, id=prefix + t["id"]) for t in r["tasks"])
        for e in r["edges"]:
            result["edges"].append(
                {**e, "from": prefix + e["from"], "to": prefix + e["to"]}
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--out")
    parser.add_argument("--context")
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--measurement", type=Path)
    parser.add_argument("--capture")
    parser.add_argument("--cycles-per-us", type=float)
    args = parser.parse_args()
    raw = read_capture(args.input, args.cycles_per_us)
    if args.hardware and not args.instances:
        parser.error("--hardware requires --instances")
    if args.instances and not args.context:
        parser.error("--instances requires --context")
    if args.context:
        result = resolve(raw, read(args.context))
        if result["context"].get("fusion") and not args.instances:
            parser.error("fusion selection requires --instances")
        if args.instances:
            from fusion import selected

            result.update(
                selected(
                    raw,
                    result["context"]["tasks"],
                    args.instances,
                    args.hardware,
                    identity=result["context"].get("fusion"),
                )
            )
        # Keep selection JSON readable by UTF-8 consumers even on legacy consoles.
        escape = sys.stdout.encoding not in ("utf-8", "utf8")
        print(json.dumps(result, ensure_ascii=escape, indent=2))
    else:
        if not args.out:
            parser.error("render requires -o")
        if "rows" in raw:
            raw = audit(raw, args.capture or args.input.parent.name)
        if args.measurement or "identity" not in raw:
            from measurement import inspect_capture

            validate(raw)
            ref = (
                read(args.measurement)
                if args.measurement
                else {"identity": raw["identity"]}
            )
            raw["measurement"] = inspect_capture(raw, ref)
            raw.pop("identity")
            raw["identity"] = digest(raw)
        render(raw, args.out)
