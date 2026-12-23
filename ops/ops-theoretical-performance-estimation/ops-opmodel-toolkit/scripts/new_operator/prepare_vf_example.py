# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""生成可编译的连续 FP32 加法满块或单元素尾块，并按需构建真实 ELF。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

# 这些入口值来自本示例已检查的调用方 PUSH_PB 与 VF 反汇编。
# 指纹覆盖整个 .text（包括调用方）；其他编译结果需要重新提供真实入口。
REVIEWED_TEXT = {
    "d926494237cc83e78c3694cd0671a726b1fbf77f17f7a483d983ba302abd0fae": dict(
        s2=0, s4=256, s6=512
    ),
    "510f0292adf247bb2f4267919e30ba47c58cc617fd1c514ca4abb875ecb14f4e": dict(
        s2=0, s4=32, s6=64
    ),
    "f089143495f5bc39627490410b3242d1b9be9e8efa18e5b393bf064c07808606": dict(
        s2=256, s4=0, s6=512
    ),
    "b03b99fe007d9adfb65f6968bd7b1341dff57237e0bfbefa87a4248d79decdea": dict(
        s2=32, s4=0, s6=64
    ),
    # CANN 9.3.0：PUSH_PB X2, X1, X1, X1；S2、S4、S6 的地址分别取 X2 高位、X1 低位、X1 高位（各 32 位）。
    "9600da403c6e077f6cedaf58b4452c444a419a69f208bc15f71d129dac43d48d": dict(
        s2=0, s4=256, s6=512
    ),
    "e8d2fcac96006da1264cbc85829e5d9e9e08f26262095e4d9e620ff5b07cad32": dict(
        s2=0, s4=32, s6=64
    ),
    "ad451ded4d6627b053b60026dcf1b8bdcc422a0bdc1880a66eba1b7edae2acae": dict(
        s2=256, s4=0, s6=512
    ),
    "d39005e257a9947849dda253ac6c86bc4164e3711c263552a1b635944970a151": dict(
        s2=32, s4=0, s6=64
    ),
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def generate(out, elements, reverse=False):
    if elements not in (1, 64):
        raise ValueError("示例覆盖 64 个 FP32 元素或单元素尾块")
    out = out.resolve()
    if out.is_relative_to("/tmp") or out.is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        raise ValueError("示例输出目录必须在 Skill 和系统临时目录以外")
    out.mkdir(parents=True, exist_ok=False)
    names = ("x@0", "y@0", "out@0")
    size = 256 if elements == 64 else 32
    offsets = dict(zip(names, [0, size, 2 * size]))
    shape = [elements, 1]
    program = dict(
        inputs=list(names[:2]),
        outputs={names[2]: "z"},
        steps=[dict(id="z", op="add", inputs=list(names[:2]), dtype="fp32")],
    )
    load = "asc_loadalign" if elements == 64 else "asc_loadalign_brc"
    mask = "PAT_ALL" if elements == 64 else "PAT_VL1"
    loads = [f"    {load}(a, x);", f"    {load}(b, y);"]
    if reverse:
        loads.reverse()
    body = f"""__simd_vf__ __attribute__((aligned(32))) inline void Example() {{
    auto x = (__ubuf__ float*)0;
    auto y = (__ubuf__ float*){size};
    auto out = (__ubuf__ float*){2 * size};
    vector_float a, b, c;
    vector_bool mask = asc_create_mask_b32({mask});
{chr(10).join(loads)}
    asc_add(c, a, b, mask);
    asc_storealign(out, c, mask);
}}
"""
    (out / "body.h").write_text(body)
    (out / "input.cpp").write_text(
        '#include "c_api/asc_simd.h"\n#include "body.h"\n'
        'extern "C" __global__ __aicore__ void example() { Example(); }\n'
    )
    request = dict(
        program=program,
        invocation=dict(
            shape=shape,
            ub_offsets=offsets,
            tensors={n: dict(shape=shape, dtype="fp32") for n in names},
        ),
        accept_estimated=True,
    )
    save(
        out / "code.json",
        dict(
            request,
            input=dict(
                kind="code",
                source="input.cpp",
                edit="body.h",
                function="Example",
                first_load_address=size if reverse else 0,
            ),
        ),
    )
    return request


def compile_example(out, sdk, request):
    scratch = str(out.resolve())
    env = dict(os.environ, TMPDIR=scratch, TEMP=scratch, TMP=scratch)
    root = sdk.resolve(strict=True)
    compiler = root / "bin/bisheng"
    asc = root / f"{platform.machine()}-linux/asc"
    flags = [
        "-x",
        "cce",
        "--cce-aicore-only",
        "--cce-aicore-arch=dav-c310-vec",
        "-O2",
        "-std=c++17",
        *(f"-I{p}" for p in (root / "include", asc, asc / "include", asc / "impl")),
    ]
    cmd = [str(compiler), *flags, "-c", "input.cpp", "-o", "device.o"]
    subprocess.run(cmd, cwd=out, env=env, check=True)
    tools = root / "tools/bisheng_compiler/bin"
    subprocess.run(
        [tools / "llvm-objcopy", "-O", "binary", "-j", ".text", "device.o", "text.bin"],
        cwd=out,
        env=env,
        check=True,
    )
    dump = subprocess.check_output(
        [tools / "llvm-objdump", "-d", "device.o"], cwd=out, env=env, text=True
    )
    (out / "disassembly.txt").write_text(dump)
    identity = hashlib.sha256((out / "text.bin").read_bytes()).hexdigest()
    toolchain = dict(
        compiler=subprocess.check_output(
            [compiler, "--version"], env=env, text=True
        ).splitlines()[0],
        compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
        target="dav-c310-vec",
        target_family="950",
        flags=flags,
    )
    sources = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("input.cpp", "body.h")
    }
    save(
        out / "build.json",
        dict(command=cmd, toolchain=toolchain, sources=sources, text_sha256=identity),
    )
    if identity not in REVIEWED_TEXT:
        raise ValueError(
            f"请按实际 .text 复核调用方与 VF 入口绑定，构建记录已保存。SHA-256 {identity}"
        )
    registers = REVIEWED_TEXT[identity]
    save(
        out / "elf.json",
        dict(
            request,
            input=dict(
                kind="elf",
                elf="device.o",
                function="_ZL7Examplev.vector.thread",
                workload=dict(scalar_registers=registers),
                toolchain=toolchain,
            ),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--elements", type=int, required=True, choices=[1, 64])
    parser.add_argument("--reverse-loads", action="store_true")
    parser.add_argument(
        "--cann", type=Path, help="显式 CANN 安装根目录，用该版本编译 ELF"
    )
    args = parser.parse_args()
    request = generate(args.output, args.elements, args.reverse_loads)
    if args.cann:
        compile_example(args.output, args.cann, request)


if __name__ == "__main__":
    main()
