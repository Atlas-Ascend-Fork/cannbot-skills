# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Opt in a disposable checkout's Bash package entry to the verified retry path."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import tempfile

BEGIN = "# BEGIN migration incremental entry\n"
END = "# END migration incremental entry\n"
BODY = r"""if [[ ${MIGRATION_INNER_BUILD:-} != 1 && " $* " == *" --pkg "* &&
      " $* " == *" --incremental "* && " $* " != *" --help "* && " $* " != *" -h "* ]]; then
    (
        set -eu
        cd "$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")"
        unset OP_NAME SOC_BUILD JOBS
        for arg in "$@"; do
            case "$arg" in
                --pkg|--incremental) ;;
                --ops=*) export OP_NAME="${arg#*=}" ;;
                --soc=*) export SOC_BUILD="${arg#*=}" ;;
                -j[0-9]*) export JOBS="${arg#-j}" ;;
                *) echo "Unsupported argument $arg." >&2
                   echo "Use the repository-specific build and verify its artifacts separately." >&2
                   exit 2 ;;
            esac
        done
        : "${OP_NAME:?missing --ops}" "${SOC_BUILD:?missing --soc}"
        export BUILD_SECONDS="${BUILD_SECONDS:-900}"
        export VERIFY_RESERVE_SECONDS="${VERIFY_RESERVE_SECONDS:-1200}"
        export BUILD_ESTIMATE_SECONDS="${BUILD_ESTIMATE_SECONDS:-120}"
        echo "Verified retry via @ENTRY_DISPLAY@. Check installed files before testing." >&2
        bash @ENTRY@ retry
    )
    exit $?
fi
"""


def transform(raw, entry, remove):
    first, newline, rest = raw.partition("\n")
    if not newline or not re.fullmatch(
        r"#!(?:/bin/bash|/usr/bin/(?:env bash|bash))", first
    ):
        raise ValueError("expected a Bash script with LF line endings")
    if BEGIN in raw or END in raw:
        if not rest.startswith(BEGIN) or rest.count(BEGIN) != 1 or rest.count(END) != 1:
            raise ValueError("ambiguous hook")
        original = first + newline + rest.partition(END)[2]
        if transform(original, entry, False) != raw:
            raise ValueError("entry differs from installed hook")
        return original if remove else raw
    if remove:
        raise ValueError("no hook installed")
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", entry)
        or ".." in Path(entry).parts
        or Path(entry).is_absolute()
    ):
        raise ValueError("use a repository-relative script path without whitespace")
    body = BODY.replace("@ENTRY_DISPLAY@", entry).replace("@ENTRY@", shlex.quote(entry))
    return first + newline + BEGIN + body + END + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    path = Path("build.sh")
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular build.sh in this disposable checkout")
    entry = (
        Path(__file__)
        .resolve()
        .with_name("build_target.sh")
        .resolve(strict=True)
        .relative_to(Path.cwd())
    )
    if Path("build").exists() and not args.remove:
        raise ValueError("bind only before first build in a fresh checkout")
    src = path.read_bytes()
    dst = transform(src.decode(), entry.as_posix(), args.remove).encode()
    if dst != src:
        # Landlock may disallow cross-directory rename. Keep the temporary file beside build.sh.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
            tmp.write(dst)
        try:
            subprocess.run(["bash", "-n", str(temp)], check=True)
            temp.chmod(stat.S_IMODE(path.stat().st_mode))
            if path.is_symlink() or path.read_bytes() != src:
                raise ValueError("concurrent build.sh edit")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    print(
        "before",
        hashlib.sha256(src).hexdigest(),
        "after",
        hashlib.sha256(dst).hexdigest(),
    )


if __name__ == "__main__":
    main()
