// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdirSync, rmSync, readFileSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const execaCalls: string[][] = vi.hoisted(() => []);
vi.mock("execa", () => ({
  execa: async (_cmd: string, args: string[]) => {
    execaCalls.push(args);
    return { stdout: "", stderr: "" };
  },
}));

let testDir: string;
let savedHome: string | undefined;

function setup() {
  testDir = join(tmpdir(), `ih-off-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
  savedHome = process.env.HOME;
  process.env.HOME = testDir;
  delete process.env.CANNBOT_REPO_PATH;
  delete process.env.CANNBOT_REPO_URL;
  execaCalls.length = 0;
}

function teardown() {
  rmSync(testDir, { recursive: true, force: true });
  process.env.HOME = savedHome;
}

function readSrc(rel: string): string {
  return readFileSync(join(__dirname, "..", rel), "utf-8");
}

describe("--offline must gate the first clone (no local repo)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("throws a explicit offline error instead of attempting a network clone", async () => {
    const { createRepositoryManager } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    let err: any;
    try {
      await manager.ensureRepoAndScan({ offline: true });
    } catch (e) {
      err = e;
    }
    expect(err).toBeTruthy();
    expect(err.code).toBe("REPO_OFFLINE_NO_CACHE");
    // 不允许发起任何 git 网络操作（clone 被短路）
    expect(execaCalls.some((args) => args[0] === "clone")).toBe(false);
  });
});

describe("pull-state persistence failure must be visible", () => {
  it("writePullState warns instead of silently swallowing write failures", () => {
    const src = readSrc("src/core/repository.ts");
    expect(src).toContain("repo_pull_state_unpersisted");
    const m = src.slice(src.indexOf("function writePullState"), src.indexOf("function writePullState") + 900);
    expect(m).toMatch(/logger\.warn/);
  });

  it("repo_pull_state_unpersisted i18n key exists in zh_CN and en_US", () => {
    const zh = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "zh_CN.json"), "utf-8"));
    const en = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "en_US.json"), "utf-8"));
    expect(zh.repo_pull_state_unpersisted).toBeDefined();
    expect(en.repo_pull_state_unpersisted).toBeDefined();
    expect(zh.repo_offline_no_cache).toBeDefined();
    expect(en.repo_offline_no_cache).toBeDefined();
  });
});

describe("cannbot mainline cache honors --offline", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("uses an existing cache without any git traffic and never clones", async () => {
    const cachePath = join(testDir, ".cannbot", "repo-cannbot");
    mkdirSync(join(cachePath, "plugins-official"), { recursive: true });

    const mod = await import("../src/core/cannbot-installer.js");
    const got = await mod.ensureCannbotRepoCache({ offline: true } as any);
    expect(got).toBe(cachePath);
    expect(execaCalls.length).toBe(0);
  });

  it("returns null (no clone attempt) when no cache exists", async () => {
    const mod = await import("../src/core/cannbot-installer.js");
    const got = await mod.ensureCannbotRepoCache({ offline: true } as any);
    expect(got).toBeNull();
    expect(execaCalls.some((args) => args[0] === "clone")).toBe(false);
  });
});

describe("--offline is wired through every repo-touching command", () => {
  it("install/update pass offline to ensureCannbotDiscovery", () => {
    const install = readSrc("src/commands/install.ts");
    const update = readSrc("src/commands/update.ts");
    expect(install).toContain("ensureCannbotDiscovery({ offline: options.offline })");
    expect(update).toContain("ensureCannbotDiscovery({ offline: options.offline })");
  });

  it("list/info/init accept offline, forward it and surface pull status", () => {
    for (const rel of ["src/commands/list.ts", "src/commands/info.ts", "src/commands/init.ts"]) {
      const src = readSrc(rel);
      expect(src, rel).toContain("offline?: boolean");
      expect(src, rel).toContain("ensureRepoAndScan({ offline");
      expect(src, rel).toContain("ensureCannbotDiscovery({ offline");
      expect(src, rel).toContain("logPullStatus");
    }
  });

  it("uninstall forwards offline to discovery", () => {
    const src = readSrc("src/commands/uninstall.ts");
    expect(src).toContain("ensureCannbotDiscovery({ offline");
  });

  it("cli exposes --offline on list, info and init", () => {
    const src = readSrc("src/cli.ts");
    for (const cmd of ['list', 'info', 'init']) {
      const idx = src.indexOf(`.command("${cmd}`);
      expect(idx).toBeGreaterThan(-1);
      expect(src.indexOf('"--offline"', idx)).toBeGreaterThan(idx);
    }
  });
});
