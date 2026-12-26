#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# Probe offline `pip wheel . --no-deps` behavior across CLI flags, env vars, and local wheel caches.
set -euo pipefail

PYTHON="${PYTHON:-python3}"
WORK="$(mktemp -d)"
trap '[[ -d "$WORK" ]] && rm -r -- "$WORK"' EXIT
cd "$WORK"

mkdir -p pkg/foo localwheels
echo "x = 1" > pkg/foo/__init__.py
cat > pkg/setup.py <<'PYEOF'
from setuptools import setup, find_packages
setup(name="dummy_probe_pkg", version="0.1.0", packages=find_packages())
PYEOF

"$PYTHON" - <<'PY'
import os, sysconfig, zipfile
from pathlib import Path
sp = Path(sysconfig.get_paths()["purelib"])
dists = sorted(sp.glob("setuptools-*.dist-info"))
if not dists:
    raise SystemExit("setuptools dist-info not found in current Python environment")
dist = dists[0]
ver = dist.name[len("setuptools-"):-len(".dist-info")]
whl = Path("localwheels") / f"setuptools-{ver}-py3-none-any.whl"
with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as zf:
    for name in ("setuptools", "_distutils_hack", "pkg_resources", dist.name):
        p = sp / name
        if not p.exists():
            continue
        for r, ds, fs in os.walk(p):
            ds[:] = [d for d in ds if d != "__pycache__"]
            for f in fs:
                fp = Path(r) / f
                zf.write(fp, fp.relative_to(sp))
PY

"$PYTHON" -m pip --version
OFFLINE_ENV=(http_proxy=http://127.0.0.1:1 https_proxy=http://127.0.0.1:1 PIP_NO_CACHE_DIR=1 PIP_RETRIES=0 PIP_TIMEOUT=2)
echo "case,rc,wheel_count"
for c in default_offline explicit_no_iso env_no_iso_1 env_no_iso_0 conf_build_iso_false local_find_links; do
    [[ -e "out_$c" ]] && rm -r -- "out_$c"
    set +e
    case "$c" in
        default_offline)
            timeout 15 env "${OFFLINE_ENV[@]}" "$PYTHON" -m pip wheel ./pkg --no-deps -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
        explicit_no_iso)
            timeout 15 env "${OFFLINE_ENV[@]}" "$PYTHON" -m pip wheel ./pkg --no-deps --no-build-isolation -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
        env_no_iso_1)
            timeout 15 env "${OFFLINE_ENV[@]}" PIP_NO_BUILD_ISOLATION=1 "$PYTHON" -m pip wheel ./pkg --no-deps -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
        env_no_iso_0)
            timeout 15 env "${OFFLINE_ENV[@]}" PIP_NO_BUILD_ISOLATION=0 "$PYTHON" -m pip wheel ./pkg --no-deps -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
        conf_build_iso_false)
            printf '[global]\nbuild-isolation = false\n' > pip.conf
            timeout 15 env "${OFFLINE_ENV[@]}" PIP_CONFIG_FILE="$PWD/pip.conf" "$PYTHON" -m pip wheel ./pkg --no-deps -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
        local_find_links)
            timeout 15 env "${OFFLINE_ENV[@]}" PIP_NO_INDEX=1 PIP_FIND_LINKS="$PWD/localwheels" "$PYTHON" -m pip wheel ./pkg --no-deps -w "./out_$c" >/dev/null 2>&1; rc=$? ;;
    esac
    set -e
    cnt=$(find "out_$c" -maxdepth 1 -name '*.whl' 2>/dev/null | wc -l | tr -d ' ')
    echo "$c,$rc,$cnt"
done
