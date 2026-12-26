# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Bind an operator build to its source, staged files, package and installed vendor."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def files(root, pattern):
    result = {}
    for path in sorted(root.glob(pattern)):
        if not path.is_file():
            continue
        require(not path.is_symlink(), f"unexpected link {path}")
        result[path.relative_to(root).as_posix()] = digest(path)
    return result


def compare(a, b, label):
    if a != b:
        diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        raise ValueError(f"{label} mismatch: {diff[:6]}")


def sources(roots):
    data = {"build.sh": digest(Path("build.sh"))}
    for op, root in roots.items():
        base = Path(root)
        for sub in ("op_kernel", "op_host", "op_api"):
            folder = base / sub
            if folder.is_dir():
                data[f"{op}/{sub}"] = files(folder, "**/*")
        if (base / "CMakeLists.txt").is_file():
            data[f"{op}/CMakeLists.txt"] = digest(base / "CMakeLists.txt")
        require(
            data.get(f"{op}/op_kernel") or data.get(f"{op}/op_host"),
            f"no source for {op}",
        )
    return data


def start(run):
    names = os.environ["OP_NAME"].split(",")
    dirs = os.environ.get("OP_DIRS", "").split(os.pathsep)
    if dirs == [""]:
        dirs = []
        for name in names:
            matches = [
                p
                for p in Path(".").glob(f"*/{name}")
                if (p / "op_kernel").is_dir() or (p / "op_host").is_dir()
            ]
            require(len(matches) == 1, f"set OP_DIRS for {name}")
            dirs.append(str(matches[0]))
    require(
        len(names) == len(set(names)) == len(dirs), "OP_NAME and OP_DIRS must match"
    )
    roots = {op: str(Path(d).resolve(strict=True)) for op, d in zip(names, dirs)}
    require(
        all(Path(d).name == op for op, d in roots.items()),
        "unexpected operator directory",
    )
    data = {"soc": os.environ["SOC_BUILD"], "roots": roots, "source": sources(roots)}
    write(run / "inputs.json", data)


def check_build(data):
    compare(data["source"], sources(data["roots"]), "working tree")
    binary = Path("build/binary") / data["soc"]
    objects = {}
    for op in data["roots"]:
        original = data["source"].get(f"{op}/op_kernel")
        if not original:
            continue
        staged = binary / "src" / op / "op_kernel"
        try:
            compare(original, files(staged, "**/*"), f"{op} compiler input")
        except ValueError as exc:
            raise ValueError(
                f"{exc} (hint: generated Make rules omit kernel header dependencies; "
                f"use 'build_target.sh retry' instead of direct 'build.sh --incremental', "
                f"and if op_host/def.cpp changed clear build/autogen/aic-{data['soc']}-ops-info.json "
                f"and build/binary/{data['soc']}/gen)"
            ) from exc
        obj = files(binary / "bin" / op, "*.o")
        require(
            obj and EMPTY_SHA256 not in obj.values(),
            f"missing or empty objects for {op}",
        )
        objects[op] = obj
    require(
        objects,
        "no device operator; use the repository-specific verification procedure",
    )
    return objects


EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def finish(run, package):
    data = read(run / "inputs.json")
    data["objects"] = check_build(data)
    prior = Path("build/.migration-last.json")
    expect = set(filter(None, os.environ.get("EXPECT_KERNEL_CHANGE", "").split(",")))
    require(expect <= data["objects"].keys(), "unknown EXPECT_KERNEL_CHANGE target")
    if prior.exists():
        prev = read(prior)
        for op, obj in data["objects"].items():
            key = f"{op}/op_kernel"
            changed = data["source"][key] != prev["source"].get(key)
            if obj == prev["objects"].get(op) and (op in expect or changed):
                reason = os.environ.get("EQUIVALENT_KERNEL_REASON", "").strip()
                require(
                    op not in expect and reason,
                    f"{op}: source changed but kernel objects identical",
                )
                data.setdefault("review", {})[op] = reason
    else:
        require(not expect, "no reference build for EXPECT_KERNEL_CHANGE")
    data["package"] = str(package.resolve(strict=True))
    data["sha256"] = digest(package)
    write(run / "build.json", data)
    write(prior, data)


def payload(root, data):
    kernel = root / "op_impl/ai_core/tbe/kernel" / data["soc"]
    for op, obj in data["objects"].items():
        compare(obj, files(kernel / op, "*.o"), f"{op} in {root}")
    libs = files(root / "op_api/lib", "*.so")
    require(
        libs and EMPTY_SHA256 not in libs.values(), f"missing API library in {root}"
    )
    tiling = root / "op_impl/ai_core/tbe/op_tiling/lib"
    for name, sha in files(tiling, "**/*.so").items():
        libs["tiling/" + name] = sha
    return libs


def verify(run, vendor, installed):
    data = read(run / "build.json")
    require(
        re.fullmatch(r"[a-zA-Z0-9_.-]+", vendor) and vendor not in (".", ".."),
        "bad vendor",
    )
    compare(data["objects"], check_build(data), "build outputs")
    package = Path(data["package"])
    require(digest(package) == data["sha256"], "package changed")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        destination = Path(tmp).resolve() / "payload"
        subprocess.run(
            ["bash", str(package), "--noexec", f"--extract={destination}"],
            check=True,
            timeout=120,
            stdout=sys.stderr,
        )
        vendors_root = destination / "packages/vendors"
        vendor_dir = vendors_root / vendor
        if not vendor_dir.is_dir():
            found = (
                sorted(p.name for p in vendors_root.iterdir() if p.is_dir())
                if vendors_root.is_dir()
                else []
            )
            require(
                False,
                f"vendor '{vendor}' not found in package; available vendors: {found}",
            )
        libs = payload(vendor_dir, data)
    result = {
        "package_sha256": data["sha256"],
        "vendor": vendor,
        "libraries": libs,
        "objects": data["objects"],
    }
    if installed:
        target = installed.resolve(strict=True) / "vendors" / vendor
        compare(libs, payload(target, data), "installed API")
        result["installed"] = str(target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "finish", "package", "installed"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--vendor")
    parser.add_argument("--install-dir", type=Path)
    args = parser.parse_args()
    run = args.run
    if args.action == "start":
        start(run)
    elif args.action == "finish":
        require(args.package, "missing --package")
        finish(run, args.package)
    else:
        path = run / (args.action + ".json")
        for stale in ("case-check.json", "installed.json"):
            if (run / stale).exists():
                (run / stale).unlink()
        if path.exists():
            path.unlink()
        require(args.vendor, "missing --vendor")
        if args.action == "installed":
            require(args.install_dir, "missing --install-dir")
        result = verify(
            run, args.vendor, args.install_dir if args.action == "installed" else None
        )
        write(path, result)
        print(f"verified {args.action} {result['package_sha256']}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        sys.exit(2)
