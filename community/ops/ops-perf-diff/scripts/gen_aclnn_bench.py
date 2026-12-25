#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# gen_aclnn_bench.py
#
# 由 cases.json 生成可直接编译的 aclnn 微基准 .cpp（基于 assets/aclnn_bench_template.cpp）。
# 适用于“单输入单输出、无 attr、按元素”的算子；其它形态请手改模板。
#
# cases.json 格式：
# {
#   "op":   {"header": "aclnnop/aclnn_sigmoid.h", "func": "aclnnSigmoid", "op_type": "Sigmoid"},
#   "cases": [
#     {"tag": "f32_8M",   "dtype": "float32",  "shape": [8000000]},
#     {"tag": "f16_3000x703", "dtype": "float16", "shape": [3000, 703]}
#   ]
# }
#
# Usage:
#   python3 gen_aclnn_bench.py --cases-json cases.json --output bench.cpp \
#       [--header aclnnop/aclnn_sigmoid.h] [--func aclnnSigmoid]
# ----------------------------------------------------------------------------------------------------------

import argparse
import json
import re
import sys
from pathlib import Path

DT = {
    "float32": "ACL_FLOAT",
    "float": "ACL_FLOAT",
    "fp32": "ACL_FLOAT",
    "float16": "ACL_FLOAT16",
    "half": "ACL_FLOAT16",
    "fp16": "ACL_FLOAT16",
    "bfloat16": "ACL_BF16",
    "bf16": "ACL_BF16",
}


def main():
    ap = argparse.ArgumentParser(
        description="generate aclnn micro-bench cpp from cases.json"
    )
    ap.add_argument("--cases-json", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--template", default=None, help="默认 <skill>/assets/aclnn_bench_template.cpp"
    )
    ap.add_argument("--header", default=None, help="覆盖 cases.json 中的 op.header")
    ap.add_argument("--func", default=None, help="覆盖 cases.json 中的 op.func")
    args = ap.parse_args()

    skill_dir = Path(__file__).resolve().parent.parent
    template_path = (
        Path(args.template)
        if args.template
        else skill_dir / "assets" / "aclnn_bench_template.cpp"
    )
    if not template_path.is_file():
        raise SystemExit(f"[ERROR] 模板不存在: {template_path}")

    doc = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    op = doc.get("op", {})
    header = args.header or op.get("header")
    func = args.func or op.get("func")
    cases = doc.get("cases", [])
    if not header or not func:
        raise SystemExit(
            "[ERROR] 需要 header/func（cases.json 的 op.header/op.func 或 --header/--func）"
        )
    if not cases:
        raise SystemExit("[ERROR] cases.json 中 cases 为空")

    lines = []
    for i, c in enumerate(cases):
        dtype = str(c.get("dtype", "")).lower()
        if dtype not in DT:
            raise SystemExit(
                f"[ERROR] 不支持 dtype={c.get('dtype')}（支持 {sorted(DT)}）"
            )
        shape = c.get("shape") or []
        if not shape:
            raise SystemExit(f"[ERROR] case[{i}] 缺 shape")
        if len(shape) > 8:
            raise SystemExit(f"[ERROR] case[{i}] shape 维度 > 8")
        tag = c.get("tag") or f"case{i}"
        dims = ", ".join(str(int(x)) for x in shape)
        lines.append(f'        {{"{tag}", {DT[dtype]}, {len(shape)}, {{{dims}}}}},')
    cases_block = "\n".join(lines)

    text = template_path.read_text(encoding="utf-8")
    for ph, val in (
        ("OPS_PERF_DIFF_OP_HEADER", header),
        ("OPS_PERF_DIFF_FN", func),
        ("OPS_PERF_DIFF_CASES", cases_block),
    ):
        text = text.replace(ph, val)
    rest = sorted(set(re.findall(r"OPS_PERF_DIFF_[A-Z_]+", text)))
    if rest:
        print(f"[WARN] 模板仍有未替换占位符: {rest[:5]}", file=sys.stderr)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[INFO] {out}: {len(cases)} cases, header={header}, func={func}")


if __name__ == "__main__":
    main()
