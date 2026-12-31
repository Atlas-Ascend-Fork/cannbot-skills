# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import json
import random
import time
import statistics
import importlib
import sys
from pathlib import Path

import torch
import torch_npu
import cannbotdsl as d

from claims import rewrite, analyze
from dataset import save
from instrument import transform

torch.npu.set_device(0)
p = Path("claim_kernel.py")
try:
    transform(p)
except ValueError as e:
    print("expected unsupported", e)
else:
    raise AssertionError("unexpected transform")
text, proof = rewrite(p)
Path("extended.py").write_text(text)
Path("recipe.json").write_text(json.dumps(proof))
ops = []
shapes = [(16, 256), (32, 2), (1,), (32,), (32, 7)]
for i, name in enumerate(("claim_kernel", "extended")):
    fn = str(Path(name + ".so").resolve())
    d.compile(
        importlib.import_module(name).run,
        *[d.TensorSpec(s, d.dtypes.int64) for s in shapes[: 4 + i]],
    ).save(fn)
    ops.append(d.load(fn))
torch.manual_seed(15)
x = torch.randint(-3, 4, shapes[0])


def setup(queue):
    ref = torch.stack([x[t, :k].sum() for t, k in queue])
    return [
        x.npu(),
        torch.tensor(queue, dtype=torch.int64).npu(),
        torch.zeros(1, dtype=torch.long).npu(),
        torch.zeros(32, dtype=torch.long).npu(),
        torch.full(shapes[-1], -1, dtype=torch.long).npu(),
    ], ref


q = [[i % 16, 256 if i in (30, 31) else 4 + i % 5] for i in range(32)]
queues = [q, sorted(q, key=lambda a: -a[1])]
data = [setup(z) for z in queues]


def issue(i, tag):
    arr, ref = data[i]
    arr[2].zero_()
    arr[3].fill_(-1000)
    arr[4].fill_(-1)
    a = torch.npu.Event(enable_timing=True)
    b = torch.npu.Event(enable_timing=True)
    torch.npu.synchronize()
    a.record()
    ops[tag](*arr[: 4 + tag])
    b.record()
    b.synchronize()
    t = a.elapsed_time(b) * 1000
    assert torch.equal(ref, arr[3].cpu()) and arr[2].item() == 36
    return t, arr[4].cpu().tolist() if tag else []


for i in range(2):
    for k in range(5):
        issue(i, 0)
        issue(i, 1)
rows = []
rng = random.Random(12)
for j in range(40):
    rec = {}
    for i, tag in rng.sample([(0, 0), (1, 0), (0, 1), (1, 1)], 4):
        t, z = issue(i, tag)
        rec[f"{i}-{tag}"] = [t, z]
        if tag:
            report = analyze(z, queues[i], f"run-{j}-{i}", p)
            if j == 0:
                save(report, Path("flow" + str(i)))
    rows.append(rec)
Path("ab.json").write_text(json.dumps(dict(queues=queues, rounds=rows)))
for key in rows[0]:
    print(key, statistics.median(a[key][0] for a in rows))
