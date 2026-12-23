# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""直接调用与图回放的成对计时。每批只采集一次，保留 profiler 原始 CSV。"""

import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import torch
from torch_npu import profiler


def _positive_int(value):
    return type(value) is int and value > 0


class Direct:
    """直接调用只读、可重复的生产入口，预热和编译不计入采样。"""

    def __init__(self, call, *, kernels=1):
        if not _positive_int(kernels):
            raise ValueError("kernels 必须为正整数")
        self.kernels = kernels
        self._call = call
        self.stream = torch.npu.current_stream()
        self._output = call()
        torch.npu.synchronize()

    def replay(self):
        self._output = self._call()


class Replay(Direct):
    """录制固定输入的生产调用，并与直接调用核对。"""

    def __init__(self, call, *, kernels=1):
        super().__init__(call, kernels=kernels)
        expected = self._output
        self._graph = torch.npu.NPUGraph()
        with torch.npu.graph(self._graph):
            self._output = call()
        for _ in range(2):
            self._graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(self._output, expected, rtol=0, atol=0)

    def replay(self):
        self._graph.replay()


def _read_samples(path, order, repeats):
    # 同名 Kernel 也按实际启动顺序区分。设备时间戳精度高，求跨度前保留小数位。
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if not all(
            (row.get(k) or "").strip() for k in ("Device_id", "Name", "Stream ID")
        ):
            raise ValueError(f"缺少设备、流或 Kernel 标识，见 {path}")
        for key in ("Start Time(us)", "Duration(us)"):
            try:
                row[key] = Decimal(row[key])
            except (ArithmeticError, KeyError, TypeError) as exc:
                raise ValueError(f"无法解析 {key}，见 {path}") from exc
            if not row[key].is_finite() or (key == "Duration(us)" and row[key] <= 0):
                raise ValueError(f"{key} 无效，见 {path}")
    rows.sort(key=lambda r: r["Start Time(us)"])
    expected = repeats * sum(graph.kernels for _, _, graph in order)
    if len(rows) != expected or len({r["Device_id"] for r in rows}) != 1:
        raise ValueError(
            f"核对设备与启动次数，预期单设备 {expected} 条，实际 {len(rows)} 条，见 {path}"
        )

    # 各图可能有独立的内部流。每段同步，按用例和版本校验重复启动的签名。
    direct_streams = set()
    samples, signatures = {}, {}
    pos = 0
    for case, version, graph in order:
        values = samples.setdefault(case, ([], []))[version]
        for _ in range(repeats):
            group = rows[pos:pos + graph.kernels]
            pos += graph.kernels
            if not isinstance(graph, Replay):
                direct_streams.update(r["Stream ID"] for r in group)
                if len(direct_streams) > 1:
                    raise ValueError(f"直接调用跨流，请分开采集，见 {path}")
            signature = tuple((r["Name"], r["Stream ID"]) for r in group)
            if signatures.setdefault((case, version), signature) != signature:
                raise ValueError(
                    f"{case} 的 Kernel 启动序列发生变化，请分开采集，见 {path}"
                )
            end = max(r["Start Time(us)"] + r["Duration(us)"] for r in group)
            values.append(float(end - group[0]["Start Time(us)"]))
    return samples


def _stats(values):
    mid = median(values)
    return {
        "n": len(values),
        "median_us": mid,
        "mad_us": median(abs(v - mid) for v in values),
    }


def _summary(pairs, samples, repeats, rounds, path):
    records = []
    for case, (a, b) in samples.items():
        before, after = _stats(a), _stats(b)
        records.append(
            {
                "case_id": str(case),
                "mode": "graph" if isinstance(pairs[case][0], Replay) else "direct",
                "kernels": [call.kernels for call in pairs[case]],
                "before": before,
                "after": after,
                "reduction_pct": (1 - after["median_us"] / before["median_us"]) * 100,
            }
        )
    return {
        "csv": str(path),
        "order": "ABBA",
        "repeats": repeats,
        "rounds": rounds,
        "cases": records,
    }


def profile_pairs(pairs, output_dir, *, repeats=12, rounds=1, metadata=None):
    """每个用例传入一对 Direct 或 Replay。返回 CSV 路径和各版逐次耗时（µs）。"""
    if not pairs or not all(map(_positive_int, (repeats, rounds))):
        raise ValueError("请提供用例和正整数 repeats、rounds")
    for case, pair in pairs.items():
        if len(pair) != 2 or type(pair[0]) is not type(pair[1]):
            raise ValueError(f"{case} 需提供同一计时方式的两个版本")
    order = [
        (case, i, pair[i])
        for case, pair in pairs.items()
        for _ in range(rounds)
        for i in (0, 1, 1, 0)
    ]
    if any(
        graph.stream != torch.npu.current_stream()
        for pair in pairs.values()
        for graph in pair
    ):
        raise RuntimeError("请在准备调用时的设备和流上采集")

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="replay-", dir=root))
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.AiCoreNone,
        ),
        on_trace_ready=profiler.tensorboard_trace_handler(str(run)),
    ) as prof:
        for pair in pairs.values():
            for graph in pair:
                graph.replay()
                graph.replay()
        torch.npu.synchronize()
        prof.step()
        for _, _, graph in order:
            for _ in range(repeats):
                graph.replay()
            graph.stream.synchronize()
        prof.step()

    files = list(run.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(
            f"预期一份 kernel_details.csv，实际 {len(files)} 份，见 {run}"
        )
    samples = _read_samples(files[0], order, repeats)
    summary = _summary(pairs, samples, repeats, rounds, files[0].relative_to(run))
    if metadata is not None:
        summary["metadata"] = metadata
    (run / "paired_timing.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return files[0], samples
