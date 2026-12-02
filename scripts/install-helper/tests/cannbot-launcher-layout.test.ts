// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

// Regression tests for #1231: @cannbot-plugin/cannbot >= 1.11.0 moved
// package.json#bin.cannbot to bin/npx-cannbot.js and dropped bin/cannbot.js
// plus dist/plugins. The delegation entry must resolve from the package's own
// declaration so both the full (<= 1.10.x) and launcher (>= 1.11.x) layouts
// pass the readiness/override checks.

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdirSync, writeFileSync, rmSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";

let testDir: string;
let savedEnv: Record<string, string | undefined>;

function setup() {
  testDir = join(tmpdir(), `ih-launcher-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
  savedEnv = {
    HOME: process.env.HOME,
    CANNBOT_INSTALLER_PATH: process.env.CANNBOT_INSTALLER_PATH,
  };
  process.env.HOME = testDir;
  delete process.env.CANNBOT_INSTALLER_PATH;
}

function teardown() {
  for (const [key, value] of Object.entries(savedEnv)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  rmSync(testDir, { recursive: true, force: true });
}

/** Writes a minimal installer package root with the given bin declaration
 *  and on-disk files, then points CANNBOT_INSTALLER_PATH at it. */
function writePackage(
  name: string,
  options: { binEntry?: string; files?: string[]; packageJson?: boolean }
): string {
  const root = join(testDir, name);
  mkdirSync(root, { recursive: true });
  if (options.packageJson !== false) {
    const pkg: Record<string, unknown> = { name: "@cannbot-plugin/cannbot", version: "1.11.2" };
    if (options.binEntry !== undefined) pkg.bin = { cannbot: options.binEntry };
    writeFileSync(join(root, "package.json"), JSON.stringify(pkg, null, 2));
  }
  for (const file of options.files ?? []) {
    mkdirSync(join(root, "bin"), { recursive: true });
    writeFileSync(join(root, file), "// entry\n");
  }
  process.env.CANNBOT_INSTALLER_PATH = root;
  return root;
}

describe("cannbot launcher layout (#1231)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("resolves the full layout (<= 1.10.x) from the bin declaration", async () => {
    const root = writePackage("full", { binEntry: "bin/cannbot.js", files: ["bin/cannbot.js"] });
    const { resolveCannbotInstallerLayout, isCannbotInstallerReady, ensureCannbotInstaller } =
      await import("../src/core/cannbot-installer.js");
    const layout = resolveCannbotInstallerLayout(root);
    expect(layout?.kind).toBe("full");
    expect(layout?.binPath).toBe(join(root, "bin", "cannbot.js"));
    expect(isCannbotInstallerReady()).toBe(true);
    await expect(ensureCannbotInstaller()).resolves.toBe(root);
  });

  it("resolves the launcher layout (>= 1.11.x) — bin/cannbot.js is gone", async () => {
    const root = writePackage("launcher", {
      binEntry: "bin/npx-cannbot.js",
      files: ["bin/npx-cannbot.js"],
    });
    const { resolveCannbotInstallerLayout, getCannbotBinPath, isCannbotInstallerReady, ensureCannbotInstaller } =
      await import("../src/core/cannbot-installer.js");
    const layout = resolveCannbotInstallerLayout(root);
    expect(layout?.kind).toBe("launcher");
    expect(layout?.version).toBe("1.11.2");
    expect(getCannbotBinPath()).toBe(join(root, "bin", "npx-cannbot.js"));
    expect(isCannbotInstallerReady()).toBe(true);
    // The #1231 failure mode: this used to throw "安装器路径无效".
    await expect(ensureCannbotInstaller()).resolves.toBe(root);
  });

  it("falls back to legacy bin/cannbot.js when no bin declaration exists", async () => {
    const root = writePackage("legacy", { files: ["bin/cannbot.js"] });
    const { resolveCannbotInstallerLayout, isCannbotInstallerReady } =
      await import("../src/core/cannbot-installer.js");
    expect(resolveCannbotInstallerLayout(root)?.kind).toBe("full");
    expect(isCannbotInstallerReady()).toBe(true);
  });

  it("rejects a declared entry that is missing on disk with a layout-specific error", async () => {
    writePackage("missing-entry", { binEntry: "bin/npx-cannbot.js" });
    const { isCannbotInstallerReady, ensureCannbotInstaller } =
      await import("../src/core/cannbot-installer.js");
    expect(isCannbotInstallerReady()).toBe(false);
    await expect(ensureCannbotInstaller()).rejects.toThrow(/布局不受支持|unsupported/);
  });

  it("rejects a declared entry escaping the package root", async () => {
    const root = writePackage("escape", { binEntry: "../outside.js" });
    writeFileSync(join(testDir, "outside.js"), "// outside\n");
    const { resolveCannbotInstallerLayout, ensureCannbotInstaller } =
      await import("../src/core/cannbot-installer.js");
    expect(resolveCannbotInstallerLayout(root)).toBeNull();
    await expect(ensureCannbotInstaller()).rejects.toThrow(/布局不受支持|unsupported/);
  });

  it("keeps the generic path-invalid error for a directory without any package", async () => {
    writePackage("empty-dir", { packageJson: false });
    const { ensureCannbotInstaller } = await import("../src/core/cannbot-installer.js");
    await expect(ensureCannbotInstaller()).rejects.toThrow(/路径无效|invalid/);
  });

  it("reports a dedicated launcher source and applies no tool whitelist (dsh/codearts stay allowed)", async () => {
    writePackage("launcher-tools", {
      binEntry: "bin/npx-cannbot.js",
      files: ["bin/npx-cannbot.js"],
    });
    const { deriveCannbotTools } = await import("../src/core/cannbot-tools.js");
    expect(deriveCannbotTools().source).toBe("launcher");
    const { boundaryErrors } = await import("../src/core/cannbot-delegate.js");
    // 1.10.x derived a six-tool declaration (incl. dsh/codearts); the launcher
    // must not narrow that to the four-tool legacy prior.
    expect(boundaryErrors("dsh", "project")).toEqual([]);
    expect(boundaryErrors("codearts", "project")).toEqual([]);
    // level gating is unaffected
    expect(boundaryErrors("dsh", "global").length).toBeGreaterThan(0);
  });

  it("findLauncherForbiddenArg flags local-source options only", async () => {
    const { findLauncherForbiddenArg } = await import("../src/core/cannbot-delegate.js");
    expect(findLauncherForbiddenArg(["install", "ops", "--tool", "opencode", "--target", "/t"])).toBeNull();
    // documented passthrough flags stay allowed
    expect(findLauncherForbiddenArg(["install", "ops", "--skills-repo", "/r", "--override-skills", "/s"])).toBeNull();
    expect(findLauncherForbiddenArg(["install", "ops", "--source", "/repo"])).toBe("--source");
    expect(findLauncherForbiddenArg(["install", "ops", "--source=/repo"])).toBe("--source");
    expect(findLauncherForbiddenArg(["install", "ops", "--plugin-dir", "/p"])).toBe("--plugin-dir");
    expect(findLauncherForbiddenArg(["install", "ops", "--bundled"])).toBe("--bundled");
  });
});
