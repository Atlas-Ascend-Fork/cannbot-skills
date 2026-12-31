# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Conservative endpoint matching for an ordered hardware queue."""

from collections import defaultdict
from itertools import permutations
from math import isfinite
from dataset import require


def positions(path, groups, reverse):
    """Earliest reachable endpoints. Tied samples may occur in any order."""
    data = path[::-1] if reverse else path
    start = 0
    bounds = {}
    for group in groups[::-1] if reverse else groups:
        require(len(group) <= 6, "unresolved large timestamp tie")
        next_start = None
        for sequence in permutations(group):
            cursor = start
            positions = {}
            for key, pc in sequence:
                while cursor < len(data) and data[cursor][0] != pc:
                    cursor += 1
                if cursor == len(data):
                    break
                positions[key] = cursor
                cursor += 1
            else:
                next_start = (
                    min(cursor, next_start) if next_start is not None else cursor
                )
                for key, v in positions.items():
                    bounds[key] = min(bounds.get(key, v), v)
        if next_start is None:
            return None
        start = next_start
    if reverse:
        return {k: len(data) - 1 - i for k, i in bounds.items()}
    return bounds


def match(events, template, rate):
    points = defaultdict(list)
    require(isfinite(rate) and rate > 0, "missing clock rate")
    for i, e in enumerate(events):
        require(e["dur"] >= 0, "negative hardware duration")
        for end in (0, 1):
            points[round((e["ts"] + end * e["dur"]) * rate)].append(
                ((i, end), e["offset"])
            )
    groups = [points[t] for t in sorted(points)]
    path = []
    for op in template:
        path.extend((op, op))
    lo = positions(path, groups, False)
    hi = positions(path, groups, True)
    if not lo or not hi:
        return None
    out = []
    for i, e in enumerate(events):
        first, last = [
            [j for j in range(lo[i, k], hi[i, k] + 1) if path[j][0] == e["offset"]]
            for k in (0, 1)
        ]
        begin, end = ({path[j][1] for j in z} for z in (first, last))
        ok = (
            len(first) == len(last) == 1
            and first[0] % 2 == 0
            and last[0] == first[0] + 1
        )
        out.append((begin, end, ok))
    return out


def feasible(choices, pid, block):
    # Is there an injective track allocation containing this pair?
    used = {block: pid}

    def augment(track, seen):
        for b in choices[track]:
            if b in seen:
                continue
            seen.add(b)
            if b not in used or augment(used[b], seen):
                used[b] = track
                return True
        return False

    return all(augment(t, {block}) for t in choices if t != pid)


def correlate(events, templates, image, expected, rate, mode):
    require(image and expected == image, "binary mismatch")
    require(mode in ("replay", "same_capture"), "invalid capture mode")
    tracks = defaultdict(list)
    for i, e in enumerate(events):
        tracks[e["pid"]].append((i, e))
    require(tracks, "no sampled track")
    choices = {}
    for track, items in tracks.items():
        choices[track] = {}
        for b, path in templates.items():
            mapping = match([e for i, e in items], path, rate)
            if mapping:
                choices[track][b] = mapping
    result = []
    for pid, items in tracks.items():
        maps = [v for b, v in choices[pid].items() if feasible(choices, pid, b)]
        require(maps, "inconsistent track order")
        for j, (i, e) in enumerate(items):
            starts = set.union(*(v[j][0] for v in maps))
            ends = set.union(*(v[j][1] for v in maps))
            unique = all(v[j][2] for v in maps) and len(starts | ends) == 1
            status = (
                "unique" if unique else "cross" if not starts & ends else "ambiguous"
            )
            result.append(
                dict(
                    id=str(i),
                    pid=pid,
                    pc=e["offset"],
                    op=e["name"],
                    image=image,
                    mode=mode,
                    candidates=sorted(starts | ends),
                    status=status,
                    begin=sorted(starts),
                    end=sorted(ends),
                    duration=e["dur"] if unique else None,
                    basis="ordered queue, omissions allowed, distinct tracks",
                )
            )
    return result
