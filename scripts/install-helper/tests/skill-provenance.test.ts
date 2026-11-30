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

describe("skill install provenance (issue #1083)", () => {
  let testDir: string;
  let savedHome: string | undefined;
  let savedRepoPath: string | undefined;

  beforeEach(() => {
    testDir = join(tmpdir(), `ih-sprov-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    mkdirSync(testDir, { recursive: true });
    savedHome = process.env.HOME;
    savedRepoPath = process.env.CANNBOT_REPO_PATH;
    process.env.HOME = testDir;
  });

  afterEach(() => {
    rmSync(testDir, { recursive: true, force: true });
    process.env.HOME = savedHome;
    if (savedRepoPath === undefined) delete process.env.CANNBOT_REPO_PATH;
    else process.env.CANNBOT_REPO_PATH = savedRepoPath;
  });

  it("installSkills records the source commit in the skill record entry", async () => {
    const repo = join(testDir, "repo");
    const skillDir = join(repo, "ops", "dummy-skill");
    mkdirSync(skillDir, { recursive: true });
    mkdirSync(join(repo, "plugins-official"), { recursive: true });
    writeFileSync(join(repo, "plugins-official", ".gitkeep"), "");
    writeFileSync(join(skillDir, "SKILL.md"), "---\nname: dummy-skill\n---\n# v1\n");
    execaSync("git", ["init", "-q", "-b", "master"], { cwd: repo });
    execaSync("git", ["add", "."], { cwd: repo });
    execaSync("git", ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c1"], { cwd: repo });
    const head = execaSync("git", ["rev-parse", "HEAD"], { cwd: repo }).stdout.trim();

    const { initFromScan } = await import("../src/core/skill-registry.js");
    const { scanSkills } = await import("../src/core/scanner.js");
    initFromScan(scanSkills(repo));

    const project = join(testDir, "project");
    mkdirSync(project, { recursive: true });
    const prevCwd = process.cwd();
    process.chdir(project);
    try {
      const { installSkills } = await import("../src/core/skill-installer.js");
      const results = await installSkills(["dummy-skill"], "opencode" as any, "project" as any, repo);
      expect(results.every((r) => r.success)).toBe(true);

      const recordPath = join(testDir, ".cannbot", "installs", "skills.json");
      expect(existsSync(recordPath)).toBe(true);
      const record = JSON.parse(readFileSync(recordPath, "utf-8"));
      const entry = record.opencode?.project?.[project];
      expect(entry).toBeDefined();
      expect(entry.sourceCommit).toBe(head);
      expect(entry.skills).toContain("dummy-skill");
    } finally {
      process.chdir(prevCwd);
    }
  });
});
