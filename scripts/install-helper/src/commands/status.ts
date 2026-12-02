// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import chalk from "chalk";
import { scanInstalled } from "../core/manifest.js";
import { scanCannbotInstalled } from "../core/cannbot-registry.js";
import { readSkillRecord } from "../core/record.js";
import { t } from "../utils/i18n.js";
import type { AITool } from "../types/index.js";

interface StandaloneSkillEntry {
  tool: string;
  level: string;
  installPath: string;
  skills: string[];
  installTime: string;
}

function collectStandaloneSkills(): StandaloneSkillEntry[] {
  const record = readSkillRecord();
  const entries: StandaloneSkillEntry[] = [];
  for (const [tool, levels] of Object.entries(record)) {
    for (const [level, paths] of Object.entries(levels ?? {})) {
      for (const [installPath, entry] of Object.entries(paths ?? {})) {
        if (!entry || !Array.isArray(entry.skills) || entry.skills.length === 0) continue;
        entries.push({
          tool,
          level,
          installPath,
          skills: entry.skills,
          installTime: entry.installTime ?? "",
        });
      }
    }
  }
  return entries;
}

export async function statusCommand(): Promise<void> {
  const installed = scanInstalled();
  const cannbotInstalled = scanCannbotInstalled();
  // Standalone skills live in their own record (skills.json), not in plugin
  // manifests — without this section a skills-only install looked like
  // "nothing installed" in status.
  const standaloneSkills = collectStandaloneSkills();
  const hasPlugins = installed.length > 0 || cannbotInstalled.length > 0;

  if (!hasPlugins && standaloneSkills.length === 0) {
    console.log();
    console.log(chalk.bold(`  ${t("status_title")}`));
    console.log();
    console.log(chalk.dim(`  ${t("status_none")}`));
    console.log(chalk.dim(`  ${t("status_hint")}`));
    console.log();
    return;
  }

  if (hasPlugins) {
    console.log();
    console.log(chalk.bold(`  ${t("status_title")}`));
    console.log();
  }

  for (const inst of installed) {
    console.log(
      chalk.green("  ✓") +
        ` ${inst.displayName}` +
        chalk.dim(` (${inst.tool}, ${inst.level})`)
    );
    console.log(
      chalk.dim(`    ${inst.skillsCount} skills, ${inst.agentsCount} agents`)
    );
    console.log(chalk.dim(`    ${inst.configRoot}`));
    console.log(chalk.dim(`    ${t("status_install_time")}: ${inst.installTime}`));
    console.log();
  }

  for (const entry of cannbotInstalled) {
    const versionSuffix = entry.version ? chalk.dim(` v${entry.version}`) : "";
    console.log(
      chalk.green("  ✓") +
        ` ${entry.id}${versionSuffix}` +
        chalk.magenta(" [cannbot]") +
        chalk.dim(` (${entry.tool}, project)`)
    );
    console.log(
      chalk.dim(`    ${entry.skillsCount} skills, ${entry.agentsCount} agents`)
    );
    console.log(chalk.dim(`    ${entry.target}`));
    console.log();
  }

  if (standaloneSkills.length > 0) {
    console.log(chalk.bold(`  ${t("status_skills_title")}`));
    console.log();
    for (const entry of standaloneSkills) {
      console.log(
        chalk.green("  ✓") +
          ` ${t("status_skills_count").replace("{count}", String(entry.skills.length))}` +
          chalk.dim(` (${entry.tool}, ${entry.level})`)
      );
      console.log(chalk.dim(`    ${entry.installPath}`));
      console.log(chalk.dim(`    ${t("status_install_time")}: ${entry.installTime}`));
      console.log();
    }
  }
}
