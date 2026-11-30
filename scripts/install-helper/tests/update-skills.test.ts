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
import { mkdirSync, writeFileSync, rmSync, readFileSync, existsSync } from "fs";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";
import { execaSync } from "execa";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const fixture = vi.hoisted(() => ({
  installed: [] as Array<{ id: string; tool: string; level: string }>,
  cannbotInstalled: [] as Array<{ id: string; tool: string }>,
  skillRecord: {} as Record<string, any>,
  ensureRepoAndScan: vi.fn(async () => "/fixture/repo"),
  installPluginRouted: vi.fn(async ({ pluginId }: { pluginId: string }) => ({
    pluginId,
    success: true,
    errors: [],
    warnings: [],
    skillsCount: 1,
    agentsCount: 1,
  })),
  installSkills: vi.fn(async () => []),
  printInstallSummary: vi.fn(),
  logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), success: vi.fn() },
  spinner: { start: vi.fn(), succeed: vi.fn(), fail: vi.fn() },
}));

vi.mock("../src/core/repository.js", () => ({
  createRepositoryManager: () => ({
    ensureRepoAndScan: fixture.ensureRepoAndScan,
    getLastPullOutcome: () => undefined,
  }),
  formatPullWarning: () => null,
  logPullStatus: () => undefined,
  isOfflineNoCacheError: () => false,
}));
vi.mock("../src/core/cannbot-delegate.js", () => ({
  boundaryErrors: () => [],
  installPluginRouted: fixture.installPluginRouted,
}));
vi.mock("../src/core/cannbot-installer.js", () => ({
  ensureCannbotDiscovery: async () => undefined,
  ensureCannbotInstaller: async () => undefined,
}));
vi.mock("../src/core/cannbot-registry.js", () => ({
  scanCannbotInstalled: () => fixture.cannbotInstalled,
}));
vi.mock("../src/core/registry.js", () => ({
  findPlugin: () => undefined,
}));
vi.mock("../src/core/manifest.js", () => ({ scanInstalled: () => fixture.installed }));
vi.mock("../src/core/record.js", () => ({
  readSkillRecord: () => fixture.skillRecord,
  getInstalledSkills: (tool: string, level: string, installPath: string) =>
    fixture.skillRecord[tool]?.[level]?.[installPath]?.skills || [],
}));
vi.mock("../src/core/skill-installer.js", () => ({
  installSkills: fixture.installSkills,
}));
vi.mock("../src/ui/display.js", () => ({ printInstallSummary: fixture.printInstallSummary }));
vi.mock("../src/utils/logger.js", () => ({
  logger: fixture.logger,
  createSpinner: () => fixture.spinner,
}));
vi.mock("../src/utils/i18n.js", () => ({ t: (key: string) => key }));
vi.mock("../src/utils/paths.js", () => ({
  validateTool: (value: string) => value,
  validateLevel: (value: string) => value,
}));
vi.mock("chalk", () => ({ default: { cyan: (value: string) => value, yellow: (value: string) => value } }));

import { updateCommand } from "../src/commands/update.js";

describe("update covers atomic skills (issue #1083)", () => {
  const realCwd = process.cwd();
  let testDir: string;
  let projDir: string;
  let cfgDir: string;
  let skillCalls: Array<{ skillIds: string[]; tool: string; level: string; cwd: string }>;

  beforeEach(() => {
    testDir = join(tmpdir(), `ih-updsk-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    projDir = join(testDir, "proj");
    cfgDir = join(testDir, "cfg-root");
    mkdirSync(projDir, { recursive: true });
    mkdirSync(cfgDir, { recursive: true });
    fixture.installed.length = 0;
    fixture.cannbotInstalled.length = 0;
    fixture.skillRecord = {
      opencode: {
        project: {
          [projDir]: { skills: ["alpha-skill", "beta-skill"], installTime: "2026-01-01T00:00:00Z" },
        },
      },
      claude: {
        global: {
          [cfgDir]: { skills: ["gamma-skill"], installTime: "2026-01-01T00:00:00Z" },
        },
      },
    };
    vi.clearAllMocks();
    skillCalls = [];
    fixture.installSkills.mockImplementation(async (skillIds: string[], tool: string, level: string) => {
      skillCalls.push({ skillIds, tool, level, cwd: process.cwd() });
      return skillIds.map((skillId) => ({ skillId, success: true }));
    });
  });

  afterEach(() => {
    rmSync(testDir, { recursive: true, force: true });
    process.chdir(realCwd);
  });

  it("update <skill> refreshes the matching skill-record location", async () => {
    await updateCommand(["alpha-skill"], {});

    expect(skillCalls.length).toBe(1);
    expect(skillCalls[0].skillIds).toEqual(["alpha-skill"]);
    expect(skillCalls[0].tool).toBe("opencode");
    expect(skillCalls[0].level).toBe("project");
  });

  it("project-level skill refresh runs inside the recorded install path", async () => {
    await updateCommand(["alpha-skill"], {});

    expect(skillCalls[0].cwd).toBe(projDir);
    expect(process.cwd()).toBe(realCwd);
  });

  it("update (no names) refreshes every skill-record location", async () => {
    await updateCommand([], {});

    expect(skillCalls.length).toBe(2);
    const flat = skillCalls.flatMap((c) => c.skillIds).sort();
    expect(flat).toEqual(["alpha-skill", "beta-skill", "gamma-skill"]);
  });

  it("skill refresh honors --tool/--level scope filters", async () => {
    await updateCommand([], { tool: "opencode" });

    expect(skillCalls.length).toBe(1);
    expect(skillCalls[0].tool).toBe("opencode");
  });

  it("unknown skill name reports plugin-not-found and skips without failing", async () => {
    await updateCommand(["no-such-skill"], {});

    expect(skillCalls.length).toBe(0);
    const errors = fixture.logger.error.mock.calls.map((args: unknown[]) => String(args[0]));
    expect(errors.some((m: string) => m.includes("error_plugin_not_found"))).toBe(true);
  });

  it("skills-only installs are not swallowed by the no-plugins early return", async () => {
    await updateCommand([], {});

    expect(fixture.logger.info).not.toHaveBeenCalledWith("update_no_plugins");
    expect(skillCalls.length).toBe(2);
  });

  it("options.offline is forwarded to ensureRepoAndScan", async () => {
    await updateCommand([], { offline: true } as any);

    expect(fixture.ensureRepoAndScan).toHaveBeenCalledWith(
      expect.objectContaining({ updateCwd: true, offline: true })
    );
  });
  it("pure atomic-skill names do not log error_plugin_not_found before refreshing", async () => {
    await updateCommand(["alpha-skill"], {});

    const errorCalls = fixture.logger.error.mock.calls.map((args: unknown[]) => String(args[0]));
    expect(errorCalls.some((m: string) => m.includes("error_plugin_not_found"))).toBe(false);
    expect(skillCalls.length).toBe(1);
  });

  it("skill names are matched case/whitespace-insensitively like findSkill", async () => {
    await updateCommand(["  ALPHA-SKILL  "], {});

    expect(skillCalls.length).toBe(1);
    expect(skillCalls[0].skillIds).toEqual(["alpha-skill"]);
  });

  it("an empty project location restores cwd before the next location refreshes", async () => {
    const emptyDir = join(testDir, "empty-proj");
    mkdirSync(emptyDir, { recursive: true });
    fixture.skillRecord.opencode.project[emptyDir] = {
      skills: ["ghost-skill"],
      installTime: "2026-01-01T00:00:00Z",
    };

    await updateCommand([], {});

    // ghost-skill 在磁盘上不存在 → 该 location 被过滤；alpha/beta 所在的
    // projDir 仍必须以自己的 cwd 执行，而不是停留在 emptyDir。
    const projCall = skillCalls.find((c) => c.skillIds.includes("alpha-skill"));
    expect(projCall).toBeDefined();
    expect(projCall.cwd).toBe(projDir);
  });
});
