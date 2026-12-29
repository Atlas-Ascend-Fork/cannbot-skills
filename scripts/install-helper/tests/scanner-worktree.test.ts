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
import { mkdirSync, writeFileSync, rmSync, existsSync, readFileSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
import { execFileSync } from "child_process";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

let testDir: string;
let savedHome: string | undefined;
let savedRepoPath: string | undefined;

function setup() {
  testDir = join(tmpdir(), `ih-wt-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
  savedHome = process.env.HOME;
  savedRepoPath = process.env.CANNBOT_REPO_PATH;
  process.env.HOME = testDir;
  delete process.env.CANNBOT_REPO_PATH;
}

function teardown() {
  rmSync(testDir, { recursive: true, force: true });
  process.env.HOME = savedHome;
  if (savedRepoPath === undefined) delete process.env.CANNBOT_REPO_PATH;
  else process.env.CANNBOT_REPO_PATH = savedRepoPath;
}

function git(cwd: string, args: string[]): string {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf-8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

function commitFile(cwd: string, rel: string, content: string, msg: string): string {
  const p = join(cwd, rel);
  mkdirSync(dirname(p), { recursive: true });
  writeFileSync(p, content);
  git(cwd, ["add", rel]);
  git(cwd, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg]);
  return git(cwd, ["rev-parse", "HEAD"]);
}

/** Bare-minimum "valid repo" for RepositoryManager: .git + a skill domain. */
function seedRepo(repo: string): void {
  mkdirSync(join(repo, "ops", "fixture-skill"), { recursive: true });
  writeFileSync(join(repo, "ops", "fixture-skill", "SKILL.md"), "---\nname: fixture-skill\n---\n");
  git(repo, ["init", "-q", "-b", "master"]);
  git(repo, ["add", "."]);
  git(repo, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"]);
}

function scanCachePath(): string {
  // ~/.cannbot/scan-cache.json (getCannbotConfigDir is HOME-based)
  return join(testDir, ".cannbot", "scan-cache.json");
}

describe("getCurrentCommit in linked worktrees (issue #774)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("resolves the real HEAD in a linked worktree instead of unknown", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    const wt = join(testDir, "linked");
    git(repo, ["worktree", "add", "-q", "--detach", wt, "HEAD"]);

    const { getCurrentCommit } = await import("../src/core/scanner.js");
    const got = getCurrentCommit(wt);
    expect(got).toBe(git(wt, ["rev-parse", "HEAD"]));
    expect(got).not.toBe("unknown");
  });

  it("follows HEAD changes inside the worktree (cache key must move)", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    const wt = join(testDir, "linked");
    git(repo, ["worktree", "add", "-q", "--detach", wt, "HEAD"]);

    const { getCurrentCommit } = await import("../src/core/scanner.js");
    const before = getCurrentCommit(wt);
    writeFileSync(join(wt, "marker.txt"), "v2\n");
    git(wt, ["add", "marker.txt"]);
    git(wt, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "v2"]);
    const after = getCurrentCommit(wt);

    expect(after).toBe(git(wt, ["rev-parse", "HEAD"]));
    expect(after).not.toBe(before);
  });

  it("keeps the fast file-based path for regular checkouts", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    const { getCurrentCommit } = await import("../src/core/scanner.js");
    expect(getCurrentCommit(repo)).toBe(git(repo, ["rev-parse", "HEAD"]));
  });

  it("returns unknown for a directory that is not a git repo (rev-parse fallback dead end)", async () => {
    const notRepo = join(testDir, "notrepo");
    mkdirSync(join(notRepo, "plugins-official"), { recursive: true });
    writeFileSync(join(notRepo, "plugins-official", ".gitkeep"), "");
    const { getCurrentCommit } = await import("../src/core/scanner.js");
    expect(getCurrentCommit(notRepo)).toBe("unknown");
  });
});

describe("scan cache is bypassed when the commit cannot be resolved (issue #774)", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("does not write the cache, and later scans observe directory changes", async () => {
    // A "repo" whose .git is an empty FILE: valid for isValidRepo (existsSync
    // on .git passes) but HEAD is unresolvable even via rev-parse.
    const repo = join(testDir, "fakerepo");
    mkdirSync(join(repo, "ops", "alpha-skill"), { recursive: true });
    // Keep a second skill so the fixture stays a valid skills repo after alpha-skill is deleted.
    mkdirSync(join(repo, "ops", "anchor-skill"), { recursive: true });
    writeFileSync(join(repo, "ops", "alpha-skill", "SKILL.md"), "---\nname: alpha-skill\n---\n# a\n");
    writeFileSync(join(repo, "ops", "anchor-skill", "SKILL.md"), "---\nname: anchor-skill\n---\n# anchor\n");
    writeFileSync(join(repo, ".git"), "");

    process.env.CANNBOT_REPO_PATH = repo;
    const { createRepositoryManager } = await import("../src/core/repository.js");
    const { getAllSkills } = await import("../src/core/skill-registry.js");
    const manager = createRepositoryManager();
    await manager.ensureRepoAndScan();

    expect(getAllSkills().map((s: any) => s.id)).toContain("alpha-skill");
    expect(existsSync(scanCachePath())).toBe(false); // unknown commit → no cache write

    // Directory change without a resolvable commit must still be observed
    // (no stale cache hit on the "unknown" key).
    rmSync(join(repo, "ops", "alpha-skill"), { recursive: true, force: true });
    const manager2 = createRepositoryManager();
    await manager2.ensureRepoAndScan();
    expect(getAllSkills().map((s: any) => s.id)).not.toContain("alpha-skill");
  });

  it("worktree scans write a real commit into the cache and refresh after HEAD moves", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    mkdirSync(join(repo, "ops", "alpha-skill"), { recursive: true });
    writeFileSync(join(repo, "ops", "alpha-skill", "SKILL.md"), "---\nname: alpha-skill\n---\n# a\n");
    git(repo, ["add", "."]);
    git(repo, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "skills"]);
    const wt = join(testDir, "linked");
    git(repo, ["worktree", "add", "-q", "--detach", wt, "HEAD"]);

    process.env.CANNBOT_REPO_PATH = wt;
    const { createRepositoryManager } = await import("../src/core/repository.js");
    const { getAllSkills } = await import("../src/core/skill-registry.js");

    const m1 = createRepositoryManager();
    await m1.ensureRepoAndScan();
    expect(getAllSkills().map((s: any) => s.id)).toContain("alpha-skill");
    const cache = JSON.parse(readFileSync(scanCachePath(), "utf-8"));
    expect(cache.repoCommit).toBe(git(wt, ["rev-parse", "HEAD"]));
    expect(cache.repoCommit).not.toBe("unknown");

    // HEAD moves in the worktree + a new skill appears → cache must miss.
    commitFile(wt, "ops/beta-skill/SKILL.md", "---\nname: beta-skill\n---\n# b\n", "beta");
    const m2 = createRepositoryManager();
    await m2.ensureRepoAndScan();
    expect(getAllSkills().map((s: any) => s.id)).toContain("beta-skill");
  });
});

describe("scan cache hits keep working after the guard (regression guards)", () => {
  beforeEach(setup);
  afterEach(teardown);

  function cacheTimestamp(): number | null {
    if (!existsSync(scanCachePath())) return null;
    return JSON.parse(readFileSync(scanCachePath(), "utf-8")).timestamp;
  }

  it("regular checkout: second scan hits the cache instead of rescanning", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    mkdirSync(join(repo, "ops", "alpha-skill"), { recursive: true });
    writeFileSync(join(repo, "ops", "alpha-skill", "SKILL.md"), "---\nname: alpha-skill\n---\n# a\n");
    git(repo, ["add", "."]);
    git(repo, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "skills"]);

    process.env.CANNBOT_REPO_PATH = repo;
    const { createRepositoryManager } = await import("../src/core/repository.js");
    await createRepositoryManager().ensureRepoAndScan();
    const ts1 = cacheTimestamp();
    expect(ts1).not.toBeNull();

    // 同一 commit 二次扫描：命中缓存，不重扫也不重写（timestamp 不变）。
    await createRepositoryManager().ensureRepoAndScan();
    expect(cacheTimestamp()).toBe(ts1);
  });

  it("worktree: second scan at the same HEAD also hits the cache", async () => {
    const repo = join(testDir, "repo");
    seedRepo(repo);
    mkdirSync(join(repo, "ops", "alpha-skill"), { recursive: true });
    writeFileSync(join(repo, "ops", "alpha-skill", "SKILL.md"), "---\nname: alpha-skill\n---\n# a\n");
    git(repo, ["add", "."]);
    git(repo, ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "skills"]);
    const wt = join(testDir, "linked");
    git(repo, ["worktree", "add", "-q", "--detach", wt, "HEAD"]);

    process.env.CANNBOT_REPO_PATH = wt;
    const { createRepositoryManager } = await import("../src/core/repository.js");
    await createRepositoryManager().ensureRepoAndScan();
    const ts1 = cacheTimestamp();
    expect(ts1).not.toBeNull();

    await createRepositoryManager().ensureRepoAndScan();
    expect(cacheTimestamp()).toBe(ts1);
  });
});
