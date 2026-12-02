// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

// status must also surface standalone skill installs (skills.json record):
// previously a skills-only install printed "暂无已安装的插件", looking like
// nothing was installed at all.

import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdirSync, rmSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";

let testDir: string;
let savedHome: string | undefined;
let savedCwd: string;

function setup() {
  testDir = join(tmpdir(), `ih-status-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  mkdirSync(testDir, { recursive: true });
  savedHome = process.env.HOME;
  savedCwd = process.cwd();
  process.env.HOME = testDir;
  process.chdir(testDir);
}

function teardown() {
  process.chdir(savedCwd);
  if (savedHome === undefined) delete process.env.HOME;
  else process.env.HOME = savedHome;
  rmSync(testDir, { recursive: true, force: true });
  vi.restoreAllMocks();
}

async function captureStatus(): Promise<string> {
  const lines: string[] = [];
  vi.spyOn(console, "log").mockImplementation((...args: unknown[]) => {
    lines.push(args.map(String).join(" "));
  });
  const { statusCommand } = await import("../src/commands/status.js");
  await statusCommand();
  return lines.join("\n");
}

describe("status with standalone skills", () => {
  beforeEach(setup);
  afterEach(teardown);

  it("prints the empty hint only when nothing is installed at all", async () => {
    const output = await captureStatus();
    expect(output).toMatch(/暂无已安装的插件|No installed plugins/);
  });

  it("shows standalone skill installs instead of the empty hint", async () => {
    const { addSkillsToRecord } = await import("../src/core/record.js");
    addSkillsToRecord(["npu-arch", "ascendc-docs-search"], "opencode", "project", join(testDir, "target"));
    const output = await captureStatus();
    expect(output).not.toMatch(/暂无已安装的插件|No installed plugins/);
    expect(output).toMatch(/独立安装 Skills|Standalone Skills/);
    expect(output).toMatch(/2 个 Skills|2 skills/);
    expect(output).toContain(join(testDir, "target"));
    expect(output).toContain("opencode");
  });
});
