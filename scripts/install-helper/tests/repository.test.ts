// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdirSync, writeFileSync, existsSync, rmSync, readFileSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
import { execaSync } from "execa";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

let testDir: string;

function setup() {
  testDir = join(tmpdir(), `ih-repo-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
}

function teardown() {
  rmSync(testDir, { recursive: true, force: true });
}

describe("repository", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("cloneRepo cleans up corrupted directory before re-cloning (source code verification)", async () => {
    const src = readFileSync(join(__dirname, "..", "src", "core", "repository.ts"), "utf-8");
    expect(src).toContain("rmSync(targetPath");
    expect(src).toContain("recursive: true, force: true");
  });

  it("repo_clone_failed i18n key exists with manual clone hint", async () => {
    const zh = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "zh_CN.json"), "utf-8"));
    const en = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "en_US.json"), "utf-8"));
    expect(zh.repo_clone_failed).toContain("git clone");
    expect(en.repo_clone_failed).toContain("git clone");
  });

  it("external_repo_update_failed i18n key exists", async () => {
    const zh = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "zh_CN.json"), "utf-8"));
    const en = JSON.parse(readFileSync(join(__dirname, "..", "src", "locales", "en_US.json"), "utf-8"));
    expect(zh.external_repo_update_failed).toBeDefined();
    expect(en.external_repo_update_failed).toBeDefined();
  });

  it("updateRepo re-points the managed cache origin at CANNBOT_REPO_URL (firewall after HTTPS cache)", async () => {
    // Same failure class the PR #1671 review found on the mainline cache:
    // the skills-repo cache is cloned once from the URL in effect at clone
    // time; a later CANNBOT_REPO_URL switch (firewall move) must govern the
    // refresh too — and must never rewrite the origin of a user's own
    // checkout. Real local git, no network.
    const git = (cwd: string, args: string[]) =>
      execaSync("git", ["-c", "user.name=test", "-c", "user.email=test@test", ...args], { cwd });

    // skills-a: first source of the managed cache (post-migration skills repo layout, no plugins-official)
    const originA = join(testDir, "skills-a");
    mkdirSync(originA, { recursive: true });
    git(originA, ["init", "--quiet"]);
    mkdirSync(join(originA, "ops", "fa-skill"), { recursive: true });
    writeFileSync(join(originA, "ops", "fa-skill", "SKILL.md"), "---\nname: fa-skill\n---\n");
    git(originA, ["add", "-A"]);
    git(originA, ["commit", "--quiet", "-m", "a"]);

    // skills-b: same history + one newer commit (shares history so pull works)
    const originB = join(testDir, "skills-b");
    git(testDir, ["clone", "--quiet", originA, originB]);
    mkdirSync(join(originB, "ops", "fb-skill"), { recursive: true });
    writeFileSync(join(originB, "ops", "fb-skill", "SKILL.md"), "---\nname: fb-skill\n---\n");
    git(originB, ["add", "-A"]);
    git(originB, ["commit", "--quiet", "-m", "b"]);

    const savedEnv = {
      HOME: process.env.HOME,
      CANNBOT_REPO_PATH: process.env.CANNBOT_REPO_PATH,
      CANNBOT_REPO_URL: process.env.CANNBOT_REPO_URL,
    };
    process.env.HOME = testDir;
    delete process.env.CANNBOT_REPO_PATH;
    try {
      process.env.CANNBOT_REPO_URL = originA;
      const { createRepositoryManager } = await import("../src/core/repository.js");
      await createRepositoryManager().ensureRepoAndScan();
      const cache = join(testDir, ".cannbot", "repo");
      expect(existsSync(join(cache, ".git"))).toBe(true);
      expect(existsSync(join(cache, "plugins-official"))).toBe(false);
      expect(existsSync(join(cache, "ops", "fa-skill"))).toBe(true);

      // firewall move: switch the override and refresh
      process.env.CANNBOT_REPO_URL = originB;
      await createRepositoryManager().ensureRepoAndScan();
      const remoteUrl = execaSync("git", ["remote", "get-url", "origin"], { cwd: cache }).stdout.trim();
      expect(remoteUrl).toBe(originB);
      expect(existsSync(join(cache, "ops", "fb-skill", "SKILL.md"))).toBe(true);
    } finally {
      for (const [key, value] of Object.entries(savedEnv)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
    }
  });

  it("accepts a real skills-repo layout without plugins-official in offline and cache modes", async () => {
    const repo = join(testDir, "skills-no-plugins");
    mkdirSync(join(repo, ".git"), { recursive: true });
    mkdirSync(join(repo, "ops", "sample-skill"), { recursive: true });
    writeFileSync(join(repo, ".git", "HEAD"), "0123456789abcdef0123456789abcdef01234567\n");
    writeFileSync(join(repo, "ops", "sample-skill", "SKILL.md"), "---\nname: sample-skill\n---\n");

    const savedEnv = {
      HOME: process.env.HOME,
      CANNBOT_REPO_PATH: process.env.CANNBOT_REPO_PATH,
      CANNBOT_REPO_URL: process.env.CANNBOT_REPO_URL,
    };
    const savedCwd = process.cwd();
    const emptyCwd = join(testDir, "empty-cwd");
    mkdirSync(emptyCwd, { recursive: true });
    process.env.HOME = testDir;
    process.env.CANNBOT_REPO_PATH = repo;
    process.env.CANNBOT_REPO_URL = "https://invalid.invalid/should-not-clone.git";
    process.chdir(emptyCwd);
    try {
      const { createRepositoryManager } = await import("../src/core/repository.js");
      const got = await createRepositoryManager().ensureRepoAndScan({ offline: true });
      expect(got).toBe(repo);

      // Managed cache without plugins-official must also be reused, not deleted and re-cloned.
      delete process.env.CANNBOT_REPO_PATH;
      const cache = join(testDir, ".cannbot", "repo");
      mkdirSync(join(cache, ".git"), { recursive: true });
      mkdirSync(join(cache, "ops", "cached-skill"), { recursive: true });
      writeFileSync(join(cache, ".git", "HEAD"), "fedcba9876543210fedcba9876543210fedcba98\n");
      writeFileSync(join(cache, "ops", "cached-skill", "SKILL.md"), "---\nname: cached-skill\n---\n");
      const gotCache = await createRepositoryManager().ensureRepoAndScan({ offline: true });
      expect(gotCache).toBe(cache);
      expect(existsSync(join(cache, "ops", "cached-skill", "SKILL.md"))).toBe(true);
    } finally {
      process.chdir(savedCwd);
      for (const [key, value] of Object.entries(savedEnv)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
    }
  });

  it("rejects plugins-official-only and unrelated git repos in offline mode", async () => {
    const savedEnv = {
      HOME: process.env.HOME,
      CANNBOT_REPO_PATH: process.env.CANNBOT_REPO_PATH,
    };
    const savedCwd = process.cwd();
    const emptyCwd = join(testDir, "empty-cwd-reject");
    mkdirSync(emptyCwd, { recursive: true });
    process.env.HOME = testDir;
    process.chdir(emptyCwd);
    try {
      const { createRepositoryManager } = await import("../src/core/repository.js");
      const cases: Array<{ name: string; setup: (dir: string) => void }> = [
        {
          name: "cannbot-like-plugins-only",
          setup: (dir) => {
            mkdirSync(join(dir, ".git"), { recursive: true });
            mkdirSync(join(dir, "plugins-official", "demo"), { recursive: true });
          },
        },
        {
          name: "ops-without-skill-md",
          setup: (dir) => {
            mkdirSync(join(dir, ".git"), { recursive: true });
            mkdirSync(join(dir, "ops"), { recursive: true });
            writeFileSync(join(dir, "ops", "deploy.yaml"), "kind: Service\n");
          },
        },
        {
          name: "non-domain-skills-dir",
          setup: (dir) => {
            mkdirSync(join(dir, ".git"), { recursive: true });
            mkdirSync(join(dir, "skills", "custom-skill"), { recursive: true });
            writeFileSync(join(dir, "skills", "custom-skill", "SKILL.md"), "---\nname: custom-skill\n---\n");
          },
        },
      ];

      for (const c of cases) {
        const dir = join(testDir, c.name);
        c.setup(dir);
        process.env.CANNBOT_REPO_PATH = dir;
        await expect(
          createRepositoryManager().ensureRepoAndScan({ offline: true }),
          c.name
        ).rejects.toMatchObject({ code: "REPO_OFFLINE_NO_CACHE" });
      }
    } finally {
      process.chdir(savedCwd);
      for (const [key, value] of Object.entries(savedEnv)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
    }
  });
});
