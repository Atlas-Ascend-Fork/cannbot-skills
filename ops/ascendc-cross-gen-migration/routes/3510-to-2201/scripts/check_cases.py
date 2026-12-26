# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate a frozen set of cases and its per-output, per-repeat observations."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
import sys

from check_artifacts import (
    EMPTY_SHA256,
    check_build,
    compare,
    digest,
    payload,
    read,
    require,
    write,
)
from derive_target_spec import validate_spec_dict


def names(value, label):
    require(
        isinstance(value, list)
        and value
        and all(isinstance(x, str) and x.strip() for x in value),
        f"missing or invalid {label}",
    )
    require(len(set(value)) == len(value), f"duplicate {label}")
    return set(value)


def validate(plan):
    require(plan["mode"] in ("full", "quick"), "invalid mode")
    require(type(plan["performance"]) is bool, "declare performance requirement")
    required = names(plan["outputs"], "outputs")
    conditions = plan.get("output_when", {})
    require(
        isinstance(conditions, dict)
        and conditions.keys() <= required
        and all(isinstance(c, dict) and c for c in conditions.values()),
        "invalid output conditions",
    )
    seen, matrix, exercised, tags = set(), set(), set(), set()
    for case in plan["cases"]:
        key = case["id"]
        require(
            isinstance(key, str) and key.strip() and key not in seen,
            f"invalid or repeated id {key}",
        )
        seen.add(key)
        groups = names(case["groups"], key)
        require(
            groups <= {"smoke", "matrix", "performance", "regression"},
            f"bad groups for {key}",
        )
        tags.update(groups)
        params = case["inputs"]
        require(
            isinstance(params, dict) and params and type(case["seed"]) is int,
            f"invalid inputs for {key}",
        )
        outputs = names(case["outputs"], key)
        require(outputs <= required, f"undeclared outputs for {key}")
        for output, condition in conditions.items():
            require(
                condition.keys() <= params.keys(), f"missing output switch for {key}"
            )
            enabled = all(params[k] == v for k, v in condition.items())
            require(
                (output in outputs) == enabled, f"output switch mismatch {key}/{output}"
            )
        exercised.update(outputs)
        if "matrix" in groups:
            matrix.add(json.dumps(params, sort_keys=True, allow_nan=False))
    require(
        "smoke" in tags and "matrix" in tags and exercised == required,
        "missing smoke, matrix or output",
    )
    require(
        not plan["performance"] or "performance" in tags, "missing performance inputs"
    )
    require(
        plan["mode"] == "quick" or len(matrix) >= 30,
        "need 30 distinct matrix configurations",
    )
    crossings = plan.get("crossings", [])
    require(isinstance(crossings, list), "invalid crossings")
    if plan.get("benchmark") and plan["performance"]:
        require(
            crossings or str(plan.get("no_crossing_reason") or "").strip(),
            "declare multi-axis boundaries or document why there are none",
        )
    for rule in crossings:
        axes, when = rule["axes"], rule.get("when", {})
        require(
            isinstance(axes, dict)
            and len(axes) >= 2
            and isinstance(when, dict)
            and not axes.keys() & when.keys()
            and all(type(x) is int and x >= 0 for x in axes.values()),
            "invalid crossing",
        )
        groups = {}
        for c in plan["cases"]:
            x = dict(c["inputs"])
            if not all(k in x and x[k] == v for k, v in when.items()):
                continue
            if not all(
                type(x.get(k)) is int and x[k] in (cut, cut + 1)
                for k, cut in axes.items()
            ):
                continue
            point = tuple(x.pop(k) for k in axes)
            key = (c["seed"], json.dumps(x, sort_keys=True, allow_nan=False))
            groups.setdefault(key, set()).add(point)
        require(
            any(len(g) == 2 ** len(axes) for g in groups.values()),
            f"missing crossing {axes} for {when}",
        )
    pairs = plan.get("pairs", [])
    require(isinstance(pairs, list), "invalid pair rules")
    for pair in pairs:
        axis, when = pair["axis"], pair.get("when", {})
        require(
            isinstance(axis, str)
            and axis
            and isinstance(when, dict)
            and axis not in when,
            "invalid pair axis or filter",
        )
        options = pair["values"]
        require(isinstance(options, list), "invalid pair values")
        required_options = set()
        for x in options:
            required_options.add(json.dumps(x, sort_keys=True, allow_nan=False))
        require(len(required_options) == len(options) >= 2, "need distinct pair values")
        by_input = {}
        for case in plan["cases"]:
            fields = dict(case["inputs"])
            matched_when = True
            for k, v in when.items():
                if k not in fields or fields[k] != v:
                    matched_when = False
                    break
            if axis not in fields or not matched_when:
                continue
            option = json.dumps(fields.pop(axis), sort_keys=True, allow_nan=False)
            key = (case["seed"], json.dumps(fields, sort_keys=True, allow_nan=False))
            by_input.setdefault(key, set()).add(option)
        require(
            any(required_options <= group for group in by_input.values()),
            f"missing same-input comparison for {axis} under {when}",
        )
    require(isinstance(plan["coverage"], list), "invalid coverage rules")
    if not plan["coverage"]:
        require(
            str(plan.get("no_split_reason") or "").strip(),
            "explain why no split or threshold applies",
        )
    for rule in plan["coverage"]:
        field, when = rule["axis"], rule.get("when", {})
        values = {
            c["inputs"][field]
            for c in plan["cases"]
            if all(k in c["inputs"] and c["inputs"][k] == v for k, v in when.items())
        }
        require(
            values and all(type(x) is int and x >= 0 for x in values),
            f"invalid axis {field}",
        )
        require("period" in rule or rule.get("cuts"), f"empty rule for {field}")
        if "period" in rule:
            period = rule["period"]
            require(type(period) is int and period > 0, "invalid period")
            residues = {x % period for x in values if x}
            require(
                len(residues) == period,
                f"{field}: covered {len(residues)}/{period} residues for {when}",
            )
        for cut in rule.get("cuts", []):
            require(
                type(cut) is int and {cut, cut + 1} <= values,
                f"{field}: missing boundary at {cut} for {when}",
            )
    scale_cov = plan.get("scale_coverage")
    if plan.get("benchmark") and plan["performance"]:
        require(
            scale_cov is not None
            or str(plan.get("no_scale_coverage_reason") or "").strip(),
            "declare scale_coverage (short <=8K and long 8K-256K) or document no_scale_coverage_reason",
        )
    if scale_cov is not None:
        require(isinstance(scale_cov, dict), "invalid scale_coverage")
        axes = scale_cov.get("axes")
        names(axes, "scale_coverage.axes")
        short_min = scale_cov.get("short_min", 1)
        short_max = scale_cov.get("short_max", 8192)
        long_min = scale_cov.get("long_min", 8192)
        long_max = scale_cov.get("long_max", 262144)
        require(
            all(
                type(x) is int and x > 0
                for x in (short_min, short_max, long_min, long_max)
            )
            and short_min <= short_max
            and long_min <= long_max,
            "invalid scale_coverage bounds",
        )
        long_match = scale_cov.get("long_match", "all")
        require(long_match in ("all", "any"), "invalid scale_coverage.long_match")
        if long_match == "any":
            require(
                str(scale_cov.get("long_match_reason") or "").strip(),
                "scale_coverage.long_match='any' requires long_match_reason",
            )
        default_groups = ["performance"] if plan["performance"] else ["matrix"]
        target_groups = names(
            scale_cov.get("groups", default_groups), "scale_coverage.groups"
        )
        require(
            target_groups <= {"smoke", "matrix", "performance", "regression"},
            "bad scale_coverage.groups",
        )
        min_short = scale_cov.get("min_short_cases", 1)
        min_long = scale_cov.get("min_long_cases", 1)
        require(
            type(min_short) is int
            and min_short >= 0
            and type(min_long) is int
            and min_long >= 0,
            "invalid scale_coverage case counts",
        )
        no_short_reason = str(scale_cov.get("no_short_reason") or "").strip()
        no_long_reason = str(scale_cov.get("no_long_reason") or "").strip()
        no_long_high_reason = str(scale_cov.get("no_long_high_reason") or "").strip()
        no_long_diversity_reason = str(
            scale_cov.get("no_long_diversity_reason") or ""
        ).strip()
        if min_short == 0:
            require(
                no_short_reason,
                "scale_coverage.min_short_cases=0 requires no_short_reason",
            )
        if min_long == 0:
            require(
                no_long_reason,
                "scale_coverage.min_long_cases=0 requires no_long_reason",
            )
        default_high_needed = long_max >= 65536 and long_min < 32768 and min_long >= 1
        if "long_high_min" in scale_cov:
            long_high_min = scale_cov["long_high_min"]
            if long_high_min is not None:
                require(
                    type(long_high_min) is int
                    and long_min <= long_high_min <= long_max,
                    "invalid scale_coverage.long_high_min",
                )
            elif default_high_needed:
                require(
                    no_long_high_reason,
                    "scale_coverage.long_high_min=null requires no_long_high_reason",
                )
        elif default_high_needed:
            long_high_min = 32768
        else:
            long_high_min = None
        dim_floors = scale_cov.get("min_dim_floors", {})
        require(
            isinstance(dim_floors, dict)
            and all(
                isinstance(k, str) and k.strip() and type(v) is int and v > 0
                for k, v in dim_floors.items()
            ),
            "invalid scale_coverage.min_dim_floors",
        )
        for grp in sorted(target_groups):
            scoped = [
                c
                for c in plan["cases"]
                if grp in c["groups"] and all(a in c["inputs"] for a in axes)
            ]
            require(scoped, f"scale_coverage: no {grp} cases define axes {axes}")
            valid_axes = True
            for c in scoped:
                for a in axes:
                    if not (type(c["inputs"][a]) is int and c["inputs"][a] > 0):
                        valid_axes = False
                        break
            require(
                valid_axes,
                f"scale_coverage: non-positive or non-int axis value in {grp}",
            )
            for dim, floor_val in dim_floors.items():
                for c in scoped:
                    require(
                        dim in c["inputs"]
                        and type(c["inputs"][dim]) is int
                        and c["inputs"][dim] >= floor_val,
                        f"scale_coverage ({grp}): case {c['id']} violates min_dim_floors {dim}>={floor_val}",
                    )
            if long_match == "all":
                long_hits = [
                    c
                    for c in scoped
                    if all(long_min <= c["inputs"][a] <= long_max for a in axes)
                ]
            else:
                long_hits = [
                    c
                    for c in scoped
                    if (
                        any(long_min <= c["inputs"][a] <= long_max for a in axes)
                        and all(c["inputs"][a] <= long_max for a in axes)
                    )
                ]
            long_ids = {c["id"] for c in long_hits}
            short_hits = []
            for c in scoped:
                if short_max == long_min and c["id"] in long_ids:
                    continue
                if all(short_min <= c["inputs"][a] <= short_max for a in axes):
                    short_hits.append(c)
            short_ids = {c["id"] for c in short_hits}
            if len(short_hits) < min_short:
                require(
                    no_short_reason,
                    f"scale_coverage ({grp}): need >= {min_short} short cases "
                    f"(axes {axes} in [{short_min}, {short_max}]), got {len(short_hits)}",
                )
            if len(long_hits) < min_long:
                require(
                    no_long_reason,
                    f"scale_coverage ({grp}): need >= {min_long} long cases "
                    f"(axes {axes} in [{long_min}, {long_max}], match={long_match}), got {len(long_hits)}",
                )
            if (
                min_short > 0
                and min_long > 0
                and not no_short_reason
                and not no_long_reason
            ):
                require(
                    len(short_ids | long_ids) >= min_short + min_long,
                    f"scale_coverage ({grp}): short and long cases overlap; need at least "
                    f"{min_short + min_long} distinct cases across short and long",
                )
            if long_high_min is not None and long_hits:
                high_hits = [
                    c
                    for c in long_hits
                    if any(c["inputs"][a] >= long_high_min for a in axes)
                ]
                if not high_hits:
                    require(
                        no_long_high_reason,
                        f"scale_coverage ({grp}): long cases cluster below {long_high_min}; "
                        f"need >= 1 long case with any axis in [{long_high_min}, {long_max}] "
                        "or document no_long_high_reason",
                    )
            if min_long >= 2 and len(long_hits) >= min_long:
                long_shapes = {tuple(c["inputs"][a] for a in axes) for c in long_hits}
                if len(long_shapes) < 2:
                    require(
                        no_long_diversity_reason,
                        f"scale_coverage ({grp}): need >= 2 distinct long axis shapes for axes {axes}, "
                        f"got {len(long_shapes)} (or document no_long_diversity_reason)",
                    )
            # Non-aligned tail coverage check: prevent performance suites from testing only power-of-two aligned tiles
            no_tail_reason = str(
                scale_cov.get("no_nonaligned_tail_reason")
                or plan.get("no_nonaligned_tail_reason")
                or ""
            ).strip()
            tail_rules = []
            if (
                "tail_alignment" in scale_cov
                and scale_cov["tail_alignment"] is not None
            ):
                raw_ta = scale_cov["tail_alignment"]
                if isinstance(raw_ta, dict):
                    raw_ta = [raw_ta]
                require(
                    isinstance(raw_ta, list) and raw_ta,
                    "invalid scale_coverage.tail_alignment",
                )
                for item in raw_ta:
                    require(
                        isinstance(item, dict)
                        and isinstance(item.get("axis"), str)
                        and item["axis"].strip()
                        and type(item.get("align")) is int
                        and item["align"] >= 2,
                        "invalid scale_coverage.tail_alignment entry (expected {axis: str, align: int>=2})",
                    )
                    tail_rules.append((item["axis"], item["align"]))
            elif grp == "performance" and plan.get("benchmark") and len(scoped) >= 4:
                seen_tail_axes = set()
                for cov_rule in plan.get("coverage", []):
                    ax = cov_rule.get("axis")
                    if not (
                        isinstance(ax, str)
                        and all(
                            ax in c["inputs"]
                            and type(c["inputs"][ax]) is int
                            and c["inputs"][ax] > 0
                            for c in scoped
                        )
                    ):
                        continue
                    per = cov_rule.get("period")
                    if type(per) is int and per >= 32:
                        tail_rules.append((ax, per))
                        seen_tail_axes.add(ax)
                    else:
                        cuts = cov_rule.get("cuts")
                        if isinstance(cuts, list):
                            cut_aligns = [v for v in cuts if type(v) is int and v >= 32]
                            if cut_aligns and ax not in seen_tail_axes:
                                tail_rules.append((ax, max(cut_aligns)))
                                seen_tail_axes.add(ax)
                if not tail_rules:
                    # Default fallback: forbid all >=4 perf cases from being 100% tile-aligned (mod 64)
                    all_mod64 = True
                    for c in scoped:
                        for ax in axes:
                            if (c["inputs"][ax] % 64) != 0:
                                all_mod64 = False
                                break
                    if all_mod64:
                        require(
                            no_tail_reason,
                            f"scale_coverage ({grp}): all {len(scoped)} cases are aligned to 64 "
                            f"on every scale axis {axes}; "
                            "include >= 1 non-aligned tail case (axis % 64 != 0) "
                            "or document no_nonaligned_tail_reason",
                        )
            for t_axis, t_align in tail_rules:
                vals_t = [
                    c["inputs"][t_axis]
                    for c in scoped
                    if (
                        t_axis in c["inputs"]
                        and type(c["inputs"][t_axis]) is int
                        and c["inputs"][t_axis] > 0
                    )
                ]
                require(
                    vals_t,
                    f"scale_coverage ({grp}): no positive int values for tail_alignment axis {t_axis}",
                )
                if all((v % t_align) == 0 for v in vals_t):
                    require(
                        no_tail_reason,
                        f"scale_coverage ({grp}): all {len(vals_t)} cases have {t_axis} aligned to {t_align}; "
                        f"include >= 1 non-aligned tail case ({t_axis} % {t_align} != 0) "
                        "or document no_nonaligned_tail_reason",
                    )

    # Mode-symmetry coverage gate for performance plans (prevents det=True or secondary mode cliffs)
    if plan.get("benchmark") and plan["performance"]:
        perf_cases = [c for c in plan["cases"] if "performance" in c["groups"]]
        has_det_axis = False
        for c in plan["cases"]:
            if isinstance(c["inputs"].get("deterministic"), bool):
                has_det_axis = True
                break
        if has_det_axis:
            det_vals = {
                c["inputs"]["deterministic"]
                for c in perf_cases
                if isinstance(c["inputs"].get("deterministic"), bool)
            }
            if det_vals != {False, True}:
                require(
                    str(plan.get("no_deterministic_perf_reason") or "").strip(),
                    "performance cases must cover both deterministic=False and deterministic=True "
                    "(or document no_deterministic_perf_reason)",
                )
        mode_cov = plan.get("mode_coverage")
        if mode_cov is not None:
            require(isinstance(mode_cov, dict), "invalid mode_coverage")
            no_mode_reason = str(plan.get("no_mode_coverage_reason") or "").strip()
            for axis, expected_vals in mode_cov.items():
                require(
                    isinstance(expected_vals, list) and len(expected_vals) >= 2,
                    f"mode_coverage.{axis} must declare at least 2 values",
                )
                seen_vals = {
                    json.dumps(c["inputs"][axis], sort_keys=True, allow_nan=False)
                    for c in perf_cases
                    if axis in c["inputs"]
                }
                req_vals = {
                    json.dumps(v, sort_keys=True, allow_nan=False)
                    for v in expected_vals
                }
                if not req_vals <= seen_vals:
                    require(
                        no_mode_reason,
                        f"mode_coverage ({axis}): performance cases missing required mode values "
                        f"{sorted(req_vals - seen_vals)}",
                    )
        # Non-degenerate index/mask distribution gate: forbid perf suites built exclusively on trivial
        # identity/constant OR cross-row shared/broadcast indices (e.g. random_batch)
        index_style_keys = {
            "index_style",
            "indices_style",
            "sparse_style",
            "index_pattern",
            "index_mode",
            "sparse_pattern",
            "mask_style",
        }
        degenerate_styles = {
            "identity",
            "constant",
            "const",
            "zero",
            "zeros",
            "all_zero",
            "trivial",
            "arange",
            "sequential_0",
            "fixed",
            "static",
            "shared",
            "broadcast",
            "random_batch",
            "batch_shared",
            "shared_batch",
            "row_shared",
            "same_across_rows",
            "uniform_batch",
            "single_pattern",
        }
        shared_token_re = re.compile(
            r"(?:^|_)(?:shared|broadcast|batch|constant|const|identity|trivial|fixed)(?:_|$)"
        )
        per_row_token_re = re.compile(
            r"(?:^|_)(?:per_row|per_token|independent|distinct)(?:_|$)"
        )

        def _is_degenerate_index_style(style_val):
            if style_val in degenerate_styles:
                return True
            return bool(
                shared_token_re.search(style_val)
                and not per_row_token_re.search(style_val)
            )

        no_nondeg_reason = str(
            plan.get("no_nondegenerate_perf_index_reason") or ""
        ).strip()
        for style_key in sorted(index_style_keys):
            vals = [
                str(c["inputs"][style_key]).strip().lower()
                for c in perf_cases
                if (
                    isinstance(c.get("inputs"), dict)
                    and style_key in c["inputs"]
                    and isinstance(c["inputs"][style_key], str)
                )
            ]
            if vals and all(_is_degenerate_index_style(v) for v in vals):
                require(
                    no_nondeg_reason,
                    f"performance cases use only degenerate/shared-row {style_key}={sorted(set(vals))}; "
                    "include per-row independent scattered/random distributions or document "
                    "no_nondegenerate_perf_index_reason",
                )

        # Fine-granularity coverage gate: if precision/matrix cases support block granularity == 1 (e.g. token-level
        # sparse_block_size=1 / bs=1), forbid perf suites from exclusively testing coarse contiguous blocks (> 1)
        granularity_keys = {
            "sparse_block_size",
            "block_size",
            "bs",
            "page_block_size",
            "group_block_size",
        }
        no_fine_gran_reason = str(
            plan.get("no_fine_granularity_perf_reason") or ""
        ).strip()
        for g_key in sorted(granularity_keys):
            all_g = [
                c["inputs"][g_key]
                for c in plan["cases"]
                if isinstance(c.get("inputs"), dict)
                and type(c["inputs"].get(g_key)) is int
                and c["inputs"][g_key] > 0
            ]
            perf_g = [
                c["inputs"][g_key]
                for c in perf_cases
                if isinstance(c.get("inputs"), dict)
                and type(c["inputs"].get(g_key)) is int
                and c["inputs"][g_key] > 0
            ]
            if all_g and perf_g and min(all_g) == 1 and min(perf_g) > 1:
                require(
                    no_fine_gran_reason,
                    f"performance cases only test coarse {g_key}={sorted(set(perf_g))} while plan supports {g_key}=1; "
                    "include >= 1 fine-granularity performance case (value=1) or document "
                    "no_fine_granularity_perf_reason",
                )


def observe(run, case, repeat, outputs, library, buffers):
    """Call inside the runner after successful synchronization, readback and comparison."""
    run = Path(run)
    installed = read(run / "installed.json")
    lib = Path(library).resolve(strict=True)
    expected = Path(installed["installed"]) / "op_api/lib" / lib.name
    require(
        lib == expected and installed["libraries"][lib.name] == digest(lib),
        "unexpected API library",
    )
    maps = Path("/proc/self/maps").read_text().splitlines()
    require(
        any(row.endswith(" " + str(lib)) for row in maps), "API not mapped by runner"
    )
    require(set(buffers) == set(outputs), "missing output buffers")
    fingerprints = {}
    for key, buf in buffers.items():
        require(
            memoryview(buf).nbytes > 0 or case.get("empty", False) is True,
            f"empty output {key}",
        )
        fingerprints[key] = hashlib.sha256(buf).hexdigest()
    return {
        "id": case["id"],
        "inputs": case["inputs"],
        "seed": case["seed"],
        "repeat": repeat,
        "outputs": outputs,
        "library": str(lib),
        "fingerprints": fingerprints,
        "installed_sha256": digest(run / "installed.json"),
        "plan_sha256": digest(run / "plan.json"),
    }


def failure_dir(run):
    """Identify a payload across run directories and re-packaging in this project."""
    installed = read(run / "installed.json")
    identity = [installed["objects"], installed["libraries"]]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path.cwd() / ".migration-build" / "comparison-failures" / key


def record_failure(run, case, repeat, reason, outputs, fingerprints=None):
    if not (run / "installed.json").exists():  # standalone adapter smoke test
        return
    folder = failure_dir(run)
    folder.mkdir(parents=True, exist_ok=True)
    event = dict(
        id=case["id"],
        seed=case["seed"],
        inputs=case["inputs"],
        repeat=repeat,
        reason=reason,
        checks={k: v is True for k, v in outputs.items()},
        fingerprints=fingerprints,
        plan_sha256=digest(run / "plan.json"),
        package_sha256=read(run / "installed.json")["package_sha256"],
    )
    write(folder / f"{time.time_ns()}.json", event)
    write(run / "comparison-failure.json", event)


def audit(run, smoke=False):
    plan = read(run / "plan.json")
    validate(plan)
    require(smoke or plan["mode"] == "full", "quick plan cannot prove full precision")
    plan_hash = digest(run / "plan.json")
    require((run / "plan.sha256").read_text().strip() == plan_hash, "plan changed")
    installed = read(run / "installed.json")
    require(
        not failure_dir(run).exists(), "unresolved comparison failure on this payload"
    )
    stamp = digest(run / "installed.json")
    build = read(run / "build.json")
    require(
        installed["package_sha256"]
        == build["sha256"]
        == digest(Path(build["package"])),
        "package changed",
    )
    require(installed["objects"] == build["objects"], "installed object list changed")
    compare(build["objects"], check_build(build), "build outputs")
    compare(
        installed["libraries"],
        payload(Path(installed["installed"]), build),
        "installed API",
    )
    root = Path(installed["installed"]) / "op_api/lib"
    cases = {c["id"]: c for c in plan["cases"]}
    expected = {
        (key, i)
        for key, c in cases.items()
        if not smoke or "smoke" in c["groups"]
        for i in range(1 if smoke else 3)
    }
    seen, fingerprints = set(), {}
    with (run / "observations.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            key, i = row["id"], row["repeat"]
            require(
                type(i) is int and (key, i) in expected and (key, i) not in seen,
                f"unexpected or duplicate {key}/{i}",
            )
            case = cases[key]
            require(
                row["plan_sha256"] == plan_hash and row["installed_sha256"] == stamp,
                f"stale evidence {key}",
            )
            lib = Path(row["library"])
            require(
                lib.parent == root and installed["libraries"][lib.name] == digest(lib),
                "wrong API path or hash",
            )
            require(
                row["seed"] == case["seed"] and row["inputs"] == case["inputs"],
                f"inputs changed {key}",
            )
            out = row["outputs"]
            require(
                isinstance(out, dict)
                and set(out) == set(case["outputs"])
                and all(value is True for value in out.values()),
                f"failed or missing output {key}/{i}",
            )
            hashes = row["fingerprints"]
            require(
                isinstance(hashes, dict)
                and hashes.keys() == out.keys()
                and all(
                    isinstance(h, str) and len(h) == 64 and len(bytes.fromhex(h)) == 32
                    for h in hashes.values()
                ),
                "bad output fingerprints",
            )
            require(
                case.get("empty", False) is True or EMPTY_SHA256 not in hashes.values(),
                f"empty output {key}/{i}",
            )
            allow_nd = case.get("allow_nondeterministic", False) is True
            if allow_nd:
                require(
                    case["inputs"].get("deterministic") is False,
                    f"allow_nondeterministic requires inputs.deterministic=false on {key}",
                )
            else:
                require(
                    fingerprints.setdefault(key, hashes) == hashes,
                    f"unstable outputs {key}/{i}",
                )
            seen.add((key, i))
    require(seen == expected, f"missing {sorted(expected - seen)[:5]}")
    return {
        "cases": len({key for key, _ in seen}),
        "observations": len(seen),
        "plan_sha256": plan_hash,
        "installed_sha256": stamp,
        "observations_sha256": digest(run / "observations.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "smoke", "full"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    run = args.run
    if args.action == "freeze":
        require(
            args.plan and not (run / "plan.json").exists(),
            "supply a new run and --plan",
        )
        plan = read(args.plan)
        validate(plan)
        bench = plan.get("benchmark")
        if isinstance(bench, dict):
            for key in ("target", "source"):
                ref = bench.get(key)
                if isinstance(ref, dict) and isinstance(ref.get("file"), str):
                    p = (run / ref["file"]).resolve()
                    if p.is_file():
                        issues = validate_spec_dict(read(p))
                        require(
                            not issues,
                            f"{key} spec unit check failed ({ref['file']}): {'; '.join(issues)}",
                        )
        write(run / "plan.json", plan)
        (run / "plan.sha256").write_text(digest(run / "plan.json") + "\n")
    else:
        status = run / "case-check.json"
        if status.exists():
            status.unlink()
        result = audit(run, args.action == "smoke")
        result["scope"] = args.action
        write(status, result)
        print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        sys.exit(2)
