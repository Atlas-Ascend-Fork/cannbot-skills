# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Re-decode one capture without a device, checking plan and raw evidence."""

import json
from pathlib import Path
from dataset import require, load, file_hash, TABLES
from decode import decode


def verify(root):
    root = Path(root)
    index = json.loads((root / "index.json").read_text())
    evidence = root / "evidence"
    plan = json.loads((evidence / "plan.json").read_text())
    receipt = json.loads((root / "provenance/receipt.json").read_text())
    require(
        type(receipt.get("returncode")) is int
        and receipt["returncode"] == 0
        and receipt.get("tool") == plan["tools"]
        and plan["tools"]
        and receipt.get("source") == plan["graph"]["sha256"],
        "failed or inconsistent runner receipt",
    )
    filename = plan["graph"]["file"]
    require(Path(filename).name == filename, "expected local module")
    require(
        file_hash(evidence / plan["graph"]["file"]) == plan["instrumented"],
        "wrong instrumented source",
    )
    for name, sha in plan["tools"].items():
        require(
            Path(name).name == name and file_hash(root / "provenance" / name) == sha,
            "changed tooling",
        )
    calls = index["calls"]
    require(
        calls
        and len(calls) == len(list(evidence.glob("*.raw")))
        and {c["id"] for c in calls} == {p.stem for p in evidence.glob("*.raw")},
        "incomplete invocation index",
    )
    for c in calls:
        data = load(root / c["id"])
        raw = json.loads((evidence / (c["id"] + ".raw")).read_text())
        require(raw["launch"] == c["id"] and raw["rank"] == c["rank"], "call mismatch")
        target = decode(plan, capture=index["run"], **raw)
        require(
            all(target[k] == data[k] for k in TABLES + ("graph",))
            and all(data["meta"].get(k) == value for k, value in target["meta"].items())
            and c["coverage"] == target["meta"]["coverage"],
            "non-reproducible decode",
        )
        head = json.loads((root / c["id"] / "compute-flow.json").read_text())
        require(head["identity"] == c["identity"], "changed report index")
    return len(calls)
