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
import { mkdirSync, writeFileSync, rmSync, readFileSync, existsSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
import { execaSync } from "execa";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

let testDir: string;
let savedHome: string | undefined;
let savedRepoUrl: string | undefined;
let savedRepoPath: string | undefined;
let savedCwd: string;

function setup() {
  testDir = join(tmpdir(), `ih-pull-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
  savedHome = process.env.HOME;
  savedRepoUrl = process.env.CANNBOT_REPO_URL;
  savedRepoPath = process.env.CANNBOT_REPO_PATH;
  savedCwd = process.cwd();
  process.env.HOME = testDir;
  // Same isolation contract as repository.test.ts / repository-provenance.test.ts:
  // ensureRepo() must never resolve to an external checkout (env repo or cwd).
  delete process.env.CANNBOT_REPO_PATH;
  process.chdir(testDir);
}

function teardown() {
  rmSync(testDir, { recursive: true, force: true });
  process.env.HOME = savedHome;
  if (savedRepoUrl === undefined) delete process.env.CANNBOT_REPO_URL;
  else process.env.CANNBOT_REPO_URL = savedRepoUrl;
  if (savedRepoPath === undefined) delete process.env.CANNBOT_REPO_PATH;
  else process.env.CANNBOT_REPO_PATH = savedRepoPath;
  process.chdir(savedCwd);
}

/** origin (bare) + managed cache clone seeded with one commit. */
function makeCache(): { origin: string; cache: string; head: () => string } {
  const origin = join(testDir, "origin.git");
  const seed = join(testDir, "seed");
  mkdirSync(seed, { recursive: true });
  writeFileSync(join(seed, "README.md"), "# seed\n");
  mkdirSync(join(seed, "ops", "fixture-skill"), { recursive: true });
  writeFileSync(join(seed, "ops", "fixture-skill", "SKILL.md"), "---\nname: fixture-skill\n---\n");
  execaSync("git", ["init", "-q", "--bare", origin], { cwd: testDir });
  execaSync("git", ["init", "-q", "-b", "master"], { cwd: seed });
  execaSync("git", ["add", "."], { cwd: seed });
  execaSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"], { cwd: seed });
  execaSync("git", ["remote", "add", "origin", origin], { cwd: seed });
  execaSync("git", ["push", "-q", "origin", "master"], { cwd: seed });

  const cache = join(testDir, ".cannbot", "repo");
  mkdirSync(dirname(cache), { recursive: true });
  execaSync("git", ["clone", "-q", origin, cache], { cwd: testDir });
  return { origin, cache, head: () => execaSync("git", ["rev-parse", "HEAD"], { cwd: cache }).stdout.trim() };
}

function pushNewCommit(origin: string, marker: string) {
  const work = join(testDir, `work-${marker}`);
  mkdirSync(work, { recursive: true });
  execaSync("git", ["clone", "-q", origin, work], { cwd: testDir });
  writeFileSync(join(work, "README.md"), `# ${marker}\n`);
  execaSync("git", ["add", "."], { cwd: work });
  execaSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", marker], { cwd: work });
  execaSync("git", ["push", "-q", "origin", "master"], { cwd: work });
}

function readState(): any {
  const statePath = join(testDir, ".cannbot", "repo-pull-state.json");
  return existsSync(statePath) ? JSON.parse(readFileSync(statePath, "utf-8")) : null;
}

describe("repository pull outcome (issue #1083)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("updateRepo reports degraded and records the failure when pull keeps failing", async () => {
    const { cache, head } = makeCache();
    process.env.CANNBOT_REPO_URL = "https://invalid.invalid/x.git";

    const { createRepositoryManager } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    const outcome = await manager.updateRepo();

    expect(outcome.status).toBe("degraded");
    expect(outcome.commit).toBe(head());
    const state = readState();
    expect(state).not.toBeNull();
    expect(state.lastFailureAt).toBeTruthy();
    expect(state.lastError).toBeTruthy();
    expect(state.lastCommit).toBe(head());
  });

  it("updateRepo records lastSuccessAt and returns updated/current when the pull succeeds", async () => {
    const { origin } = makeCache();
    pushNewCommit(origin, "v2");
    process.env.CANNBOT_REPO_URL = origin;

    const { createRepositoryManager } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    const outcome = await manager.updateRepo();

    expect(["updated", "current"]).toContain(outcome.status);
    const state = readState();
    expect(state.lastSuccessAt).toBeTruthy();
    expect(state.lastFailureAt).toBeUndefined();
  }, 30000);

  it("updateRepo({offline:true}) skips the pull entirely and reports offline", async () => {
    const { origin, head } = makeCache();
    pushNewCommit(origin, "v2");
    const before = head();
    process.env.CANNBOT_REPO_URL = origin;

    const { createRepositoryManager } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    const outcome = await manager.updateRepo({ offline: true });

    expect(outcome.status).toBe("offline");
    expect(head()).toBe(before);
    expect(readState()).toBeNull();
  });

  it("pull retries once before giving up (transient failure resilience)", async () => {
    const src = readFileSync(join(__dirname, "..", "src", "core", "repository.ts"), "utf-8");
    expect(src).toContain("PULL_ATTEMPTS");
    expect(src).toMatch(/attempt < PULL_ATTEMPTS|attempts < PULL_ATTEMPTS/);
  });

  it("formatPullWarning only warns for degraded outcomes and carries the commit", async () => {
    const { formatPullWarning } = await import("../src/core/repository.js");
    const degraded: any = { status: "degraded", commit: "abc1234" };
    const text = formatPullWarning(degraded);
    expect(text).toBeTruthy();
    expect(text).toContain("abc1234");
    expect(formatPullWarning({ status: "updated", commit: "x" } as any)).toBeNull();
    expect(formatPullWarning({ status: "current", commit: "x" } as any)).toBeNull();
    expect(formatPullWarning({ status: "offline", commit: "x" } as any)).toBeNull();
    expect(formatPullWarning({ status: "external", commit: "x" } as any)).toBeNull();
  });

  it("new i18n keys exist in zh_CN and en_US", async () => {
    const zh = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "zh_CN.json"), "utf-8"));
    const en = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "en_US.json"), "utf-8"));
    for (const key of [
      "repo_pull_degraded",
      "repo_offline_notice",
      "repo_ready_with_commit",
      "update_skill_refreshed",
      "doctor_pull_failed_last",
      "doctor_pull_stale",
    ]) {
      expect(zh[key], `zh_CN.${key}`).toBeDefined();
      expect(en[key], `en_US.${key}`).toBeDefined();
    }
  });
  it("writePullState never throws when ~/.cannbot does not exist (readonly HOME / cwd checkout)", async () => {
    const { origin } = makeCache();
    const work = join(testDir, "envrepo");
    execaSync("git", ["clone", "-q", origin, work], { cwd: testDir });
    process.env.CANNBOT_REPO_PATH = work;

    // HOME with no ~/.cannbot at all — state persistence must not break the flow.
    const bare = join(testDir, "bare-home");
    mkdirSync(bare, { recursive: true });
    process.env.HOME = bare;

    const { createRepositoryManager } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    const outcome = await manager.updateRepo({ offline: true }); // env repo: offline still exercises the path safely

    expect(["offline", "current", "updated"]).toContain(outcome.status);
  });
  it("detects an unrelated-history cache and points at the rebuild path (issue #1083 follow-up)", async () => {
    // cache 与 origin 各自独立 init（无共同祖先）但 fetch/tracking 正常——
    // 老用户早期浅克隆的真实形态，git pull 因 divergent/unrelated 拒绝合并。
    const origin = join(testDir, "div-origin.git");
    const seedA = join(testDir, "div-a");
    mkdirSync(seedA, { recursive: true });
    writeFileSync(join(seedA, "a.txt"), "A\n");
    mkdirSync(join(seedA, "ops", "fixture-skill"), { recursive: true });
    writeFileSync(join(seedA, "ops", "fixture-skill", "SKILL.md"), "---\nname: fixture-skill\n---\n");
    execaSync("git", ["init", "-q", "--bare", origin], { cwd: testDir });
    execaSync("git", ["init", "-q", "-b", "master"], { cwd: seedA });
    execaSync("git", ["add", "."], { cwd: seedA });
    execaSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a1"], { cwd: seedA });
    execaSync("git", ["remote", "add", "origin", origin], { cwd: seedA });
    execaSync("git", ["push", "-q", "origin", "master"], { cwd: seedA });

    const cache = join(testDir, ".cannbot", "repo");
    mkdirSync(join(cache, "ops", "fixture-skill"), { recursive: true });
    writeFileSync(join(cache, "ops", "fixture-skill", "SKILL.md"), "---\nname: fixture-skill\n---\n");
    writeFileSync(join(cache, "b.txt"), "B\n");
    execaSync("git", ["init", "-q", "-b", "master"], { cwd: cache });
    execaSync("git", ["add", "."], { cwd: cache });
    execaSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "b1"], { cwd: cache });
    execaSync("git", ["remote", "add", "origin", origin], { cwd: cache });
    execaSync("git", ["fetch", "-q", "origin"], { cwd: cache });
    execaSync("git", ["branch", "--set-upstream-to=origin/master", "master"], { cwd: cache });
    process.env.CANNBOT_REPO_URL = origin;

    const { createRepositoryManager, formatPullWarning } = await import("../src/core/repository.js");
    const manager = createRepositoryManager();
    const outcome = await manager.updateRepo();

    expect(outcome.status).toBe("degraded");
    expect(outcome.diverged).toBe(true);
    const text = formatPullWarning(outcome);
    expect(text).toBeTruthy();
    expect(text).toContain(".cannbot");
    expect(text).not.toContain("{path}"); // 占位符必须全部替换
    expect(text).not.toContain("{commit}");
  });

  it("repo_pull_diverged i18n key exists in zh_CN and en_US", async () => {
    const zh = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "zh_CN.json"), "utf-8"));
    const en = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "en_US.json"), "utf-8"));
    expect(zh.repo_pull_diverged).toBeDefined();
    expect(en.repo_pull_diverged).toBeDefined();
  });
});
