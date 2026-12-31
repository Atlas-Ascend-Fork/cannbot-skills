# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Import rank-local msOpProf exports. Never infer block IDs from channel names."""

from collections import defaultdict
import json
from math import isfinite
from pathlib import Path

from dataset import file_hash, require


def one(directory, name):
    matches = list(directory.rglob(name))
    require(len(matches) == 1, "expected one " + name)
    return matches[0]


def require_fields(obj, keys, context):
    require(isinstance(obj, dict), f"expected object in {context}")
    for key in keys.split():
        require(key in obj, f"missing {key} in {context}")


def read_channels(trace, instr, base):
    channels = defaultdict(list)
    data = json.loads(trace.read_text(encoding="utf-8"))
    require_fields(data, "traceEvents", "trace.json")
    require(isinstance(data["traceEvents"], list), "expected traceEvents array")
    for event in data["traceEvents"]:
        require(isinstance(event, dict), "expected trace event object")
        if event.get("ph") != "X":
            continue
        require_fields(event, "ts dur", "X event")
        start, duration = event["ts"], event["dur"]
        require(
            all(
                type(x) in (int, float) and isfinite(x) and x >= 0
                for x in (start, duration)
            )
            and isfinite(start + duration),
            "bad interval",
        )
        if not duration:
            continue
        require_fields(event, "pid tid name", "positive X event")
        channel, lane, name = event["pid"], event["tid"], event["name"]
        require(
            all(isinstance(x, str) and x.strip() for x in (channel, lane, name)),
            "invalid track",
        )
        args = event.get("args", {})
        require(isinstance(args, dict), "invalid event args")
        pc = args.get("pc_addr")
        require(bool(pc) == instr, "unexpected PC coverage")
        if instr:
            require(isinstance(pc, str), "invalid instruction PC")
            try:
                offset = int(pc, 0) - base
            except ValueError as exc:
                raise ValueError("invalid instruction PC") from exc
            require(offset >= 0, "PC below base")
            pc = f"PC {pc} (+{offset:#x})"
        channels[channel].append([lane, start, duration, name, pc])
    require(channels, "no positive duration samples")
    return channels


def parse_device(folder, run, rank, device, manifest):
    info = one(folder, "op_basic_info.txt").read_text(encoding="utf-8").splitlines()
    for k, v in {
        "Device Id": device,
        "Block Dim": manifest["blocks"],
        "Op Name": manifest["kernel"],
    }.items():
        require(
            [line for line in info if line.startswith(k + "=")] == [f"{k}={v}"],
            "wrong " + k,
        )
    image = file_hash(one(folder, "aicore_binary.o"))
    require(image == manifest["image"], "wrong device image")
    trace = one(folder, "trace.json")
    sha = file_hash(trace)
    require(run["traces"][rank] == sha, "trace hash mismatch")
    instr = run["kind"] == "Instr"
    base = (
        int(one(folder, "pc_start_addr.txt").read_text().strip(), 0) if instr else None
    )
    channels = read_channels(trace, instr, base)
    return [
        dict(
            kind=run["kind"],
            capture=run["capture"],
            call=manifest["call"],
            binary=run["binary"],
            image=image,
            rank=rank,
            device=device,
            channel=channel,
            source=sha,
            events=events,
        )
        for channel, events in sorted(channels.items())
    ]


def check_run(run, captures, ranks):
    require_fields(run, "kind directory capture binary devices traces", "capture run")
    require(
        isinstance(run["directory"], str) and run["directory"].strip(),
        "invalid capture directory",
    )
    require(
        isinstance(run["devices"], list) and isinstance(run["traces"], list),
        "expected devices and traces arrays",
    )
    require(
        isinstance(run["capture"], str)
        and run["capture"].strip()
        and run["capture"] not in captures
        and run["kind"] in ("Pipe", "Instr")
        and isinstance(run["binary"], str)
        and run["binary"].strip(),
        "invalid or reused run",
    )
    captures.add(run["capture"])
    devices = run["devices"]
    require(
        all(type(x) is int and x >= 0 for x in devices)
        and len(set(devices)) == len(devices) == ranks == len(run["traces"]),
        "bad rank mapping",
    )
    return devices


def ingest(path):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        isinstance(manifest, dict)
        and "metric" in manifest
        and isinstance(manifest.get("ranks"), list)
    ):
        raise ValueError(
            "distributed-profiling audit index cannot be imported directly. "
            "Prepare flow-manifest.json as described in references/profiling.md"
        )
    require_fields(
        manifest, "unit kernel call ranks blocks image runs", "flow manifest"
    )
    require(isinstance(manifest["runs"], list), "expected runs array")
    samples = []
    captures = set()
    require(
        manifest["unit"] == "us"
        and manifest["kernel"]
        and manifest["call"]
        and type(manifest["ranks"]) is int
        and manifest["ranks"] > 0,
        "missing capture contract",
    )
    for run in manifest["runs"]:
        devices = check_run(run, captures, manifest["ranks"])
        root = path.parent / run["directory"]
        require(
            {p.name for p in root.glob("device*") if p.is_dir()}
            == {f"device{x}" for x in devices},
            "unexpected device set",
        )
        for rank, device in enumerate(devices):
            try:
                samples.extend(
                    parse_device(root / f"device{device}", run, rank, device, manifest)
                )
            except ValueError as exc:
                raise ValueError(
                    f"{run['kind']} rank {rank} device {device}: {exc}"
                ) from exc
    require(samples, "empty campaign")
    return dict(samples=samples)
