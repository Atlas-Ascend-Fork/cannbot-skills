# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Create one small synthetic, offline fixture. The generated DSL is never imported."""

import sys
from pathlib import Path

import dataset as ds
import flow
import graph


def build(folder):
    folder.mkdir()
    (folder / "domain.md").write_text(
        "Synthetic grouped projection. The caller selects the phase. "
        "A shared multiply alone cannot distinguish the two projections."
    )
    source = folder / "math_ops.py"
    source.write_text(
        "import cannbotdsl as d\n@d.jit\ndef product(c, a, b):\n    d.matmul(c, a, b)\n"
    )
    caller = folder / "layer.py"
    caller.write_text(
        "from .math_ops import product as mm\ndef first(c, x, w):\n    mm(c, x, w)\n"
        "def second(c, x, w):\n    mm(c, x, w)\n"
    )
    model = dict(
        domain_sha256=ds.file_hash(folder / "domain.md"),
        nodes=[
            dict(id="ffn", meaning="Expert feed-forward network"),
            dict(id="up", meaning="First projection", parent="ffn"),
            dict(id="down", meaning="Second projection", parent="ffn"),
        ],
        edges=[{"from": "up", "to": "down", "kind": "data"}],
    )
    sites = []
    for semantic, name, stage in [("up", "first", "GMM1"), ("down", "second", "GMM2")]:
        sites.append(
            dict(
                semantic=semantic,
                file=source.name,
                line=4,
                path=["layer." + name, "math_ops.product"],
                stage=stage,
                role="projection",
            )
        )
    files = {path.name: ds.file_hash(path) for path in (caller, source)}
    (folder / "semantic_graph.json").write_text(ds.encode(model))
    (folder / "bindings.json").write_text(ds.encode(dict(files=files, sites=sites)))
    stage = flow.read(Path(__file__).with_name("events.json"))
    stage.update(synthetic=True, origins={"0": 100}, cycles_per_us=10)
    stage["tasks"][1].update(physical_core=7, name="GMM1")
    flow.validate(stage)
    (folder / "stages.json").write_text(ds.encode(stage), encoding="utf8")
    static = graph.inspect_source(source)
    report = ds.new(
        "example",
        0,
        static,
        synthetic=True,
        origins=stage["origins"],
        unit="rank-local ticks",
        stage_identity=stage["identity"],
    )
    ds.instance(
        report,
        static["nodes"][0]["id"],
        0,
        0,
        7,
        0,
        7,
        190,
        240,
        engine="AIC",
        stage="b",
    )
    ds.save(report, folder / "instances")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
