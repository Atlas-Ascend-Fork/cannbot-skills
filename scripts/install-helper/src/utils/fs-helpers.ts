// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { lstatSync, statSync, unlinkSync, rmSync, realpathSync } from "fs";
import { isAbsolute, relative, resolve, sep } from "path";

export function isSameDirectory(left: string, right: string): boolean {
  try {
    return realpathSync(left) === realpathSync(right);
  } catch {
    return false;
  }
}

export function isSymlink(path: string): boolean {
  try {
    return lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}

export function isDirectory(path: string): boolean {
  try {
    return statSync(path).isDirectory();
  } catch {
    return false;
  }
}

export function resolvePathWithin(root: string, name: string): string | null {
  // Skill names and aliases are single path segments, never paths.
  if (typeof name !== "string" || !name || name.trim() !== name || name === "." || name === ".."
      || name.includes("/") || name.includes("\\") || name.includes("\0") || /[. ]$/.test(name)) {
    return null;
  }
  const resolvedRoot = resolve(root);
  const resolvedTarget = resolve(resolvedRoot, name);
  const rel = relative(resolvedRoot, resolvedTarget);
  if (!rel || rel === ".." || rel.startsWith(`..${sep}`) || isAbsolute(rel)) {
    return null;
  }
  return resolvedTarget;
}

export function removePath(p: string): void {
  try {
    const stat = lstatSync(p);
    if (stat.isDirectory()) {
      rmSync(p, { recursive: true, force: true });
    } else {
      unlinkSync(p);
    }
  } catch {
    // path doesn't exist, nothing to remove
  }
}
