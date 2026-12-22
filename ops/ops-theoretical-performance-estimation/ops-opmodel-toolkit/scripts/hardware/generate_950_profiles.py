# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从指定 CANN 平台目录生成独立可回放的 950 硬件 YAML。"""

import argparse
import configparser
from pathlib import Path
import re

DETAILED = """
mte2_profile: {family: ascend_950}
mte3_profile: {family: ascend_950}
mte1_profile: {family: ascend_950}
fixpipe_profile: {family: ascend_950}
pipeline_execution:
  pipes:
    MTE2_AIC: {outstanding_depth: 4}
    MTE2_AIV: {outstanding_depth: 4}
"""


def render(path):
    ini = configparser.ConfigParser(interpolation=None, strict=False)
    ini.read(path, encoding="utf-8-sig")
    soc, spec = ini["SoCInfo"], ini["AICoreSpec"]
    aic, aiv = ini["AICoreMemoryRates"], ini["VectorCoreMemoryRates"]
    name = ini["version"]["SoC_version"].replace("Ascend950", "ascend_950", 1)
    if not re.fullmatch(r"ascend_950[A-Za-z0-9_]+", name) or path.stem != name.replace(
        "ascend_950", "Ascend950", 1
    ):
        raise ValueError(f"{path.name} 的 SoC_version 与文件名不一致")
    groups = soc.getint("cube_core_cnt")
    clock = spec.getint("cube_freq") / 1000
    read = aic.getint("l2_read_rate")
    write = aic.getint("l2_write_rate")
    if (
        read != aiv.getint("l2_read_rate")
        or write != aiv.getint("l2_write_rate")
        or spec.getint("cube_freq") != ini["VectorCoreSpec"].getint("vec_freq")
        or spec.getint("ub_size") != 248 * 1024
    ):
        raise ValueError(f"{path.name} 超出当前同频端口或 UB 容量约定")
    lanes, remainder = divmod(soc.getint("vector_core_cnt"), groups)
    if remainder:
        raise ValueError(f"{path.name} 核组不完整")
    hbm = soc.getint("memory_bandwidth") / clock
    ub_gm_l2 = ub_gm_default = aiv.getint("l2_write_rate")
    ub_gm_hbm = aiv.getint("ddr_write_rate")
    if name == "ascend_950DT_9584":
        # DT 9584 沿用原路由的 HBM 默认档及 UB→L2 分档。
        ub_gm_hbm = ub_gm_default = aiv.getint("ub_to_ddr_rate")
        ub_gm_l2 = aiv.getint("ub_to_l2_rate")
    fixed = f"""clock_ghz: {clock}
usedCoreNum: {groups}
l2_size_mb: {soc.getint("l2_size") // 2**20}
memories:
  - {{name: GM, size_kb: null}}
  - {{name: L1, size_kb: {spec.getint("l1_size") // 1024}}}
  - {{name: L0A, size_kb: {spec.getint("l0_a_size") // 1024}}}
  - {{name: L0B, size_kb: {spec.getint("l0_b_size") // 1024}}}
  - {{name: L0C, size_kb: {spec.getint("l0_c_size") // 1024}}}
  - {{name: UB, size_kb: 256}}  # 每 AIV 总容量
dtypes:
  {{fp32: 4, fp16: 2, bf16: 2, fp8: 1, fp8_e4m3: 1, hif8: 1, fp4: 0.5,
   int64: 8, int32: 4, int16: 2, int8: 1, int4: 0.5,
   uint64: 8, uint32: 4, uint16: 2, uint8: 1, uint4: 0.5}}
dtype_capabilities:
  fp8_e4m3: {{alignment_bytes: 32}}
compute: {{cube: {{}}, vec: {{target_family: "950", aiv_per_aic: {lanes}}}}}
pipelines: [MTE2_AIC, MTE1, M, FIX, MTE2_AIV, VEC, MTE3]
issue_queues:
  depths: {{MTE2_AIC: 16, MTE1: 32, M: 16, FIX: 32, MTE2_AIV: 16, VEC: 32, MTE3: 16}}
mov_routes:
  - {{src: GM, dst: L1, pipe: MTE2_AIC, bw: {aic["ddr_rate"]}, bw_tiers: {{HBM: {aic["ddr_rate"]}, L2: {read}}}}}
  - {{src: GM, dst: UB, pipe: MTE2_AIV, bw: {aiv["ddr_rate"]}, bw_tiers: {{HBM: {aiv["ddr_rate"]}, L2: {read}}}}}
  - {{src: L1, dst: L0A, pipe: MTE1, bw: {aic["l1_to_l0_a_rate"]}}}
  - {{src: L1, dst: L0B, pipe: MTE1, bw: {aic["l1_to_l0_b_rate"]}}}
  - {{src: UB, dst: L1, pipe: MTE3, bw: {aic["ub_to_l1_rate"]}}}
  - {{src: UB, dst: GM, pipe: MTE3, bw: {ub_gm_default}, bw_tiers: {{HBM: {ub_gm_hbm}, L2: {ub_gm_l2}}}}}
"""
    for dst, rate in [
        ("L1", 128),
        ("UB", aic.getint("l0_c_to_ub_rate")),
        ("GM", min(128, write)),
    ]:
        fixed += f"""  - {{src: L0C, dst: {dst}, pipe: FIX, bw: {rate},
     fixpipe_modes: [NoQuant, F322F16, F322BF16],
     bw_by_dtype: {{fp32->fp16: {2 * rate}, fp32->bf16: {2 * rate}}}}}
"""
    fixed += f"""shared_services:
  HBM: {{bandwidth: {hbm}, write_bandwidth: {hbm}}}
  L2: {{bandwidth: {groups * read}, write_bandwidth: {groups * write}}}
"""
    for suffix, preset in [("", ""), ("_detailed", DETAILED)]:
        profile = name + suffix
        yield (
            profile,
            f"# 由 generate_950_profiles.py 从 platform_config/{path.name} 生成。\nname: {profile}\n"
            + fixed
            + preset,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.platform_config.glob("Ascend950*.ini"))
    if not paths:
        parser.error("平台目录中缺少 Ascend950 INI")
    target = args.output.resolve()
    protected = (
        Path(__file__).resolve().parents[2],
        Path("/tmp"),
        args.platform_config.resolve(),
    )
    if any(target.is_relative_to(root) for root in protected):
        parser.error("请在用户工作区选择新的配置目录")
    target.mkdir(parents=True, exist_ok=False)
    for path in paths:
        for name, data in render(path):
            (args.output / (name + ".yaml")).write_text(data)


if __name__ == "__main__":
    main()
