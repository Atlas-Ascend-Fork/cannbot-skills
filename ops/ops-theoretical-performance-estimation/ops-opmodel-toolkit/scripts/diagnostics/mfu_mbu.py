#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""mfu_mbu.py — 算子当前 case 的 MFU / MBU（全 case 全核口径）。

需要用户模型中的 metrics.py。可提供完整 case 的 --t-cycles 或 CSV，
未给周期时运行模型并在 OPMODEL_WORKSPACE 保存执行结果。详见利用率指南。
"""

import argparse
import csv
import importlib
import importlib.util
import inspect
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4


def _workspace():
    if not os.environ.get("OPMODEL_WORKSPACE"):
        raise SystemExit("请先设置 OPMODEL_WORKSPACE")
    root = Path(os.environ["OPMODEL_WORKSPACE"]).resolve()
    if root.is_relative_to("/tmp") or root.is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        raise SystemExit("请在 Skill 和系统临时目录外选择用户工作区")
    root.mkdir(parents=True, exist_ok=True)
    return root


class HwView:
    """为 metrics hook 提供当前硬件的算力、字节和整机 HBM 服务率。"""

    def __init__(self, hw_cfg):
        from accel_model.kernel.resources.pipeline import CycleModel, DEFAULT_CLOCK_GHZ
        from accel_model.kernel.resources.topology import shared_service

        self._cm = CycleModel(hw_cfg)
        self.name = hw_cfg.get("name", "?")
        self.used_core_num = hw_cfg.get("usedCoreNum", 1)
        self.clock_ghz = hw_cfg.get("clock_ghz", DEFAULT_CLOCK_GHZ)
        config = hw_cfg.get("shared_services", {}).get("HBM")
        self.hbm = shared_service(hw_cfg, "HBM", config) if config is not None else None

    @property
    def hbm_bw_per_core(self):
        """供已有 metrics hook 读取整机读带宽的平均每核份额。"""
        if self.hbm is None:
            raise ValueError("硬件未声明整机 HBM 读带宽")
        return self.hbm.bandwidth / self.used_core_num

    def dtype_bytes(self, dtype):
        return self._cm.dtype_bytes(dtype)

    def cube_mac_per_cycle(self, dtype=None):
        return self._cm.cube_mac_per_cycle(dtype)


def _load_metrics(op_dir, op_name):
    """加载 <op>/metrics.py（复刻 SplitHooks/OpHooks 模式；只由本脚本调用）。"""
    try:
        return importlib.import_module(f"{op_name}.metrics")
    except ImportError as e:
        if importlib.util.find_spec(f"{op_name}.metrics") is None:
            raise SystemExit(
                f"[mfu_mbu.py] 算子 '{op_name}' 未提供 metrics.py —— 理论 "
                f"FLOPs/Bytes 公式须由算子提供。请在 {op_dir}/metrics.py 实现 "
                f"flops/bytes_in/bytes_out，有 Cube 工作量时提供 dtype(shape) 或 DTYPE"
            )
        raise SystemExit(
            f"[mfu_mbu.py] {op_name}.metrics 存在但导入失败（{e}）——公式未生效，"
            f"先修导入错误再运行"
        )


def _num(v):
    """字符串 → int/float；不可解析返回 None。"""
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            continue
    return None


def _parse_shape(text):
    """--shape "B=1,S1=8192" → dict。"""
    shape = {}
    for item in text.split(","):
        k, _, v = item.partition("=")
        k, v = k.strip(), v.strip()
        n = _num(v)
        if not k or not v or n is None and not v:
            raise SystemExit(f"[mfu_mbu.py] --shape 项格式错误：'{item}'（应 KEY=VAL）")
        shape[k] = n if n is not None else v
    return shape


def _load_cases_csv(path, t_column):
    """CSV → [(shape, T)]。shape 列 = 无单位括号的数值列（T 列除外）。"""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"[mfu_mbu.py] CSV 为空：{path}")
    header = list(rows[0].keys())
    if t_column not in header:
        raise SystemExit(f"[mfu_mbu.py] CSV 无 T 列 '{t_column}'，可用列：{header}")
    shape_cols = [
        c
        for c in header
        if c != t_column
        and "(" not in c
        and "（" not in c
        and (_num(rows[0][c]) is not None or c == "quant_format")
    ]
    cases = []
    for row in rows:
        shape = {
            c: (_num(row[c]) if _num(row[c]) is not None else row[c])
            for c in shape_cols
        }
        t = _num(row[t_column])
        if t is None:
            raise SystemExit(f"[mfu_mbu.py] T 列值不可解析：{row[t_column]!r}")
        cases.append((shape, t))
    return cases


def _fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def _evaluate(m, hw, shape, total_cycles):
    """套公式，返回结果 dict（MFU/MBU 是纯 cycle 域比值，clock 只用于展示）。"""
    if not math.isfinite(total_cycles) or total_cycles <= 0:
        raise ValueError("有效总耗时必须为正的有限周期数")
    flops = m.flops(shape, hw)
    bytes_in = m.bytes_in(shape, hw)
    bytes_out = m.bytes_out(shape, hw)
    core_count = hw.used_core_num
    dtype = m.dtype(shape) if hasattr(m, "dtype") else getattr(m, "DTYPE", None)
    mfu = peak_tflops = None
    if flops:
        if dtype is None:
            raise ValueError(
                "Cube 工作量需要 metrics.dtype(shape) 或 DTYPE 指明输入类型"
            )
        peak_mac = hw.cube_mac_per_cycle(dtype)
        mfu = flops / (peak_mac * 2 * core_count * total_cycles)
        peak_tflops = peak_mac * 2 * core_count * hw.clock_ghz / 1000
    total_bytes = bytes_in + bytes_out
    mbu = peak_gbps = None
    hbm = {"source": None, "reason": "硬件未声明整机 shared_services.HBM"}
    if hw.hbm is not None:
        read = hw.hbm.bandwidth
        write = hw.hbm.write_bandwidth or read
        service_cycles = bytes_in / read + bytes_out / write
        mbu = service_cycles / total_cycles
        if read == write:
            peak_gbps = read * hw.clock_ghz
        elif service_cycles:
            peak_gbps = total_bytes / service_cycles * hw.clock_ghz
        hbm = {
            "source": "shared_services.HBM",
            "qualification": hw.hbm.qualification,
            "evidence": hw.hbm.source,
            "read_bytes_per_cycle": read,
            "write_bytes_per_cycle": write,
        }
    return {
        "shape": shape,
        "T_cycles": total_cycles,
        "T_us": total_cycles / hw.clock_ghz / 1000,
        "used_core_num": core_count,
        "dtype": dtype,
        "flops": flops,
        "bytes_in": bytes_in,
        "bytes_out": bytes_out,
        "MFU": mfu,
        "mfu_reason": "本 case 无 Cube 工作量" if mfu is None else None,
        "MBU": mbu,
        "achieved_tflops": flops / total_cycles * hw.clock_ghz / 1000,
        "peak_tflops": peak_tflops,
        "achieved_gbps": total_bytes / total_cycles * hw.clock_ghz,
        "peak_gbps_hbm": peak_gbps,
        "hbm": hbm,
    }


def _print_card(op_name, hw, r, t_source):
    print(f"\n=== MFU / MBU — {op_name}（全 case 全核口径）===")
    print(f"  shape    : {r['shape']}")
    print(f"  hardware : {hw.name}  C={r['used_core_num']}  clock={hw.clock_ghz} GHz")
    print(f"  T        : {r['T_cycles']:.0f} cyc = {r['T_us']:.2f} μs（{t_source}）")
    if r["MFU"] is None:
        print(f"  MFU      : 不适用（{r['mfu_reason']}）")
    else:
        print(
            f"  FLOPs    : {r['flops'] / 1e9:.3f} GFLOP（理论, dtype={r['dtype']}, "
            f"peak {hw.cube_mac_per_cycle(r['dtype'])} MAC/cyc/核）"
        )
        print(
            f"  MFU      : {r['MFU'] * 100:5.1f}%  （{r['achieved_tflops']:.2f} / "
            f"{r['peak_tflops']:.2f} TFLOPS）"
        )
    print(
        f"  Bytes    : in {_fmt_bytes(r['bytes_in'])} + out "
        f"{_fmt_bytes(r['bytes_out'])}（理论最小 GM 流量）"
    )
    bandwidth = f"{r['achieved_gbps']:.2f} GB/s"
    if r["peak_gbps_hbm"] is not None:
        bandwidth += f"（当前读写配比的整机峰值 {r['peak_gbps_hbm']:.2f} GB/s）"
    print(f"  有效带宽 : {bandwidth}")
    if r["MBU"] is None:
        print(f"  MBU      : 未计（{r['hbm']['reason']}）")
    else:
        hbm = r["hbm"]
        print(
            f"  MBU      : {r['MBU'] * 100:5.1f}%  （{hbm['source']}，"
            f"读 {hbm['read_bytes_per_cycle']:g}、写 {hbm['write_bytes_per_cycle']:g} B/周期）"
        )


def _run_sim(op_name, shape, hardware, op_dir, expected_hw):
    """驱动该算子的实际入口，保持耗时与指标使用相同硬件。"""
    try:
        run_mod = importlib.import_module(f"{op_name}.run")
    except ImportError as e:
        raise SystemExit(
            f"[mfu_mbu.py] {op_name}.run 导入失败（{e}）——sim 路径 "
            f"经算子 run.launch(**shape) 驱动仿真"
        )
    launch_kwargs = dict(shape)
    if hardware is not None:
        parameter = inspect.signature(run_mod.launch).parameters.get("hardware")
        if parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            launch_kwargs["hardware"] = hardware
        else:
            from accel_model.model.case import load_config

            default = load_config(op_dir)
            if default["hardware"] != expected_hw:
                raise SystemExit(
                    f"{op_name}.run.launch 没有显式 hardware 关键字参数。"
                    f"算子默认配置为 {default['operator']['hardware']}，"
                    f"本次请求 {hardware}（{expected_hw.get('name', hardware)}）。"
                    "可用 --t-cycles 提供该配置的完整 case 耗时。"
                )
    total = run_mod.launch(**launch_kwargs)
    if not isinstance(total, (int, float)):
        raise SystemExit(
            f"[mfu_mbu.py] {op_name}.run.launch 未返回 total_cycles —— 请在 run.py "
            f"末尾加 return（见 references/diagnostics/utilization.md）"
        )
    return total


def main():
    ap = argparse.ArgumentParser(description="算子当前 case 的 MFU/MBU（全核口径）")
    ap.add_argument("op_dir", help="含 metrics.py 的用户算子目录")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--shape", help='总 case shape："B=1,S1=8192,S2=8192"')
    src.add_argument("--shape-yaml", help="总 case shape YAML 文件")
    tsrc = ap.add_mutually_exclusive_group()
    tsrc.add_argument(
        "--t-cycles", type=float, default=None, help="T 文档直给（cycles），跳过仿真"
    )
    tsrc.add_argument("--csv", help="批量 CSV：每行一个 case（shape 列 + T 列）")
    ap.add_argument(
        "--t-column",
        default="当前方案耗时(cyc)",
        help="--csv 的 T 列名（缺省：当前方案耗时(cyc)）",
    )
    ap.add_argument(
        "--hardware",
        default=None,
        help="峰值和带宽使用的硬件 YAML 名或路径。仿真时由支持 hardware 的入口切换，"
        "其他入口使用算子默认配置。",
    )
    ap.add_argument(
        "--json",
        nargs="?",
        const="mfu_mbu.json",
        metavar="FILE",
        help="结果写入工作区的新文件，默认 mfu_mbu.json",
    )
    args = ap.parse_args()
    op_dir = os.path.realpath(args.op_dir)
    op_name = os.path.basename(op_dir)
    # 确保导入的是该目录提供的 hook，避免同名已安装模块遮蔽用户模型。
    if not (Path(op_dir) / "metrics.py").is_file():
        ap.error(
            "需要模型提供 metrics.py，定义 flops、bytes_in、bytes_out 和适用的 dtype"
        )
    sys.path.insert(0, os.path.dirname(op_dir))

    # ── 1) case 收集：(shape, T|None) 列表；T=None 表示走 sim ──
    if args.csv:
        cases = _load_cases_csv(args.csv, args.t_column)
    else:
        if args.shape_yaml:
            import yaml

            with open(args.shape_yaml) as f:
                shape = yaml.safe_load(f)
        elif args.shape:
            shape = _parse_shape(args.shape)
        else:
            raise SystemExit(
                "[mfu_mbu.py] 单 case 需 --shape/--shape-yaml；批量用 --csv"
            )
        cases = [(shape, args.t_cycles)]

    # ── 2) 理论公式 hook 先行加载（缺 metrics.py 时 fail fast，不白跑 sim）──
    m = _load_metrics(op_dir, op_name)

    # ── 3) 硬件加载入口（峰值/带宽唯一来源）──
    from accel_model.model.case import load_config, resolve_cli_hardware

    # ── 4) 逐 case：T（sim 或直给）→ 公式 → 输出 ──
    results = []
    hardware_views = []
    batch = len(cases) > 1
    for shape, t in cases:
        # 多格式算子可按 shape 声明缺省硬件变体；CLI 显式 --hardware 始终优先。
        hw_arg = args.hardware
        if hw_arg is None and hasattr(m, "hardware"):
            hw_arg = m.hardware(shape)
        cfg = load_config(op_dir, hardware_path=resolve_cli_hardware(op_dir, hw_arg))
        hw = HwView(cfg["hardware"])
        hardware_views.append(hw)
        if t is None:
            if (Path(op_dir) / "run.py").is_file():
                t = _run_sim(op_name, shape, hw_arg, op_dir, cfg["hardware"])
                t_source = "算子 run.launch"
            else:
                from accel_model.app.case.native_case import run_native_case

                path = _workspace() / ("utilization-" + uuid4().hex)
                if hw_arg is not None and not cfg["operator"].get("physical_execution"):
                    from accel_model.model.case import resolve_eval_hardware

                    if resolve_eval_hardware(op_dir, hw_arg) != resolve_eval_hardware(
                        op_dir
                    ):
                        ap.error("普通原生模型请提供同硬件的 --t-cycles 或 CSV")
                override = (
                    resolve_cli_hardware(op_dir, hw_arg)
                    if cfg["operator"].get("physical_execution")
                    else None
                )
                t = run_native_case(
                    op_dir, shape, derive=True, output_dir=path, hardware_path=override
                )["total_cycles"]
                t_source = f"run_native_case ({path})"
        else:
            t_source = "外部输入"
        r = _evaluate(m, hw, shape, t)
        r["hardware"] = hw.name
        r["time_source"] = t_source
        results.append(r)
        if batch:
            keys = ",".join(f"{k}={v}" for k, v in shape.items())
            mbu_text = (
                r["hbm"].get("reason")
                if r["MBU"] is None
                else f"{r['MBU'] * 100:5.1f}%"
            )
            mfu_text = (
                f"不适用（{r['mfu_reason']}）"
                if r["MFU"] is None
                else f"{r['MFU'] * 100:5.1f}%"
            )
            print(
                f"  [{keys}] hardware={hw.name} T={t:.0f} cyc | "
                f"MFU {mfu_text} | MBU {mbu_text} | 有效带宽 {r['achieved_gbps']:.2f} GB/s"
            )
        else:
            _print_card(op_name, hw, r, t_source)
    if batch:
        names = sorted({view.name for view in hardware_views})
        print(f"\n  共 {len(results)} case；hardware={','.join(names)}")

    if args.json:
        root = _workspace()
        path = (root / args.json).resolve()
        if not path.is_relative_to(root) or path.is_relative_to(
            Path(__file__).resolve().parents[2]
        ):
            ap.error("--json 必须在工作区内且位于 Skill 外")
        path.parent.mkdir(parents=True, exist_ok=True)
        names = sorted({view.name for view in hardware_views})
        out = {
            "op": op_name,
            "hardware": names[0] if len(names) == 1 else names,
            "cases": results if batch else results[0],
        }
        with path.open("x", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"  JSON     -> {path}")


if __name__ == "__main__":
    main()
