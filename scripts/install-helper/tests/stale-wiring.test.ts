// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdirSync, writeFileSync, rmSync, readFileSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

let testDir: string;
let savedHome: string | undefined;

function setup() {
  testDir = join(tmpdir(), `ih-wire-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(join(testDir, ".cannbot"), { recursive: true });
  savedHome = process.env.HOME;
  process.env.HOME = testDir;
}

function teardown() {
  rmSync(testDir, { recursive: true, force: true });
  process.env.HOME = savedHome;
}

function writeState(state: unknown) {
  writeFileSync(join(testDir, ".cannbot", "repo-pull-state.json"), JSON.stringify(state));
}

describe("doctor pull-state check (issue #1083)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("returns nothing when no pull state exists", async () => {
    const { checkRepoPullState } = await import("../src/commands/doctor.js");
    expect(checkRepoPullState()).toEqual([]);
  });

  it("warns when the last pull failed", async () => {
    writeState({
      lastFailureAt: "2026-11-18T10:00:00.000Z",
      lastError: "boom",
      lastSuccessAt: "2026-11-01T10:00:00.000Z",
      lastCommit: "c0ffee",
    });
    const { checkRepoPullState } = await import("../src/commands/doctor.js");
    const lines = checkRepoPullState();
    expect(lines.length).toBe(1);
    expect(lines[0]).toContain("2026-11-18");
  });

  it("warns with the day count when the cache has not updated for long", async () => {
    const old = new Date(Date.now() - 30 * 24 * 3600 * 1000).toISOString();
    writeState({ lastSuccessAt: old, lastCommit: "c0ffee" });
    const { checkRepoPullState } = await import("../src/commands/doctor.js");
    const lines = checkRepoPullState();
    expect(lines.length).toBe(1);
    expect(lines[0]).toContain("30");
  });

  it("stays quiet after a fresh successful pull", async () => {
    writeState({ lastSuccessAt: new Date().toISOString(), lastCommit: "c0ffee" });
    const { checkRepoPullState } = await import("../src/commands/doctor.js");
    expect(checkRepoPullState()).toEqual([]);
  });

  it("doctor surfaces the rebuild hint when the last pull diverged", async () => {
    writeState({
      lastFailureAt: "2026-11-21T10:00:00.000Z",
      lastError: "fatal: refusing to merge unrelated histories",
      lastCommit: "c0ffee",
      diverged: true,
    });
    const { checkRepoPullState } = await import("../src/commands/doctor.js");
    const lines = checkRepoPullState();
    expect(lines.length).toBe(1);
    expect(lines[0]).toContain(".cannbot");
  });
});

describe("stale-cache wiring (source verification)", () => {
  it("doctor.ts wires checkRepoPullState into the command and its warning count", async () => {
    const src = readSrc("src/commands/doctor.ts");
    expect(src).toContain("checkRepoPullState");
    expect(src).toContain("doctor_pull_failed_last");
    expect(src).toContain("doctor_pull_stale");
    expect(src).toMatch(/warnings \+= |warnings \+=\n?\s*pull/);
  });

  it("install.ts accepts --offline, forwards it and surfaces the degraded warning", async () => {
    const src = readSrc("src/commands/install.ts");
    expect(src).toContain("offline?: boolean");
    expect(src).toContain("offline: options.offline");
    // 命令层通过共享 logPullStatus（repository.ts）输出降级警告/离线提示
    expect(src).toContain("logPullStatus");
    const repo = readSrc("src/core/repository.ts");
    expect(repo).toContain("export function logPullStatus");
    expect(repo).toContain("formatPullWarning(outcome)");
    expect(repo).toContain("repo_offline_notice");
  });

  it("update.ts surfaces the degraded warning too", async () => {
    const src = readSrc("src/commands/update.ts");
    expect(src).toContain("logPullStatus");
  });

  it("cli.ts exposes --offline on install and update", async () => {
    const src = readSrc("src/cli.ts");
    const installIdx = src.indexOf('.command("install');
    const updateIdx = src.indexOf('.command("update');
    expect(src.indexOf('"--offline"', installIdx)).toBeGreaterThan(installIdx);
    expect(src.indexOf('"--offline"', updateIdx)).toBeGreaterThan(updateIdx);
  });
  it("install.ts forwards --offline on every scan call site (incl. interactive)", async () => {
    const src = readSrc("src/commands/install.ts");
    const total = src.split("ensureRepoAndScan({ offline: options.offline })").length - 1;
    const bare = src.split("ensureRepoAndScan()").length - 1;
    expect(total).toBeGreaterThanOrEqual(4);
    expect(bare).toBe(0);
  });

  it("update.ts collectSkillLocations returns targets only (no dead unmatched field)", async () => {
    const src = readSrc("src/commands/update.ts");
    expect(src).not.toContain("unmatched");
  });

  it("cli.ts action option types include offline for install and update", async () => {
    const src = readSrc("src/cli.ts");
    const installPos = src.indexOf("installCommand(names, options)");
    const updatePos = src.indexOf("updateCommand(plugins, options)");
    const installCtx = src.slice(Math.max(0, installPos - 400), installPos + 50);
    const updateCtx = src.slice(Math.max(0, updatePos - 400), updatePos + 50);
    expect(installCtx).toContain("offline?: boolean");
    expect(updateCtx).toContain("offline?: boolean");
  });
});

function readSrc(rel: string): string {
  return readFileSync(join(__dirname, "..", rel), "utf-8");
}
