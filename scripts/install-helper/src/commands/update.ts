// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { createRepositoryManager, logPullStatus } from "../core/repository.js";
import { boundaryErrors, installPluginRouted } from "../core/cannbot-delegate.js";
import { ensureCannbotDiscovery, ensureCannbotInstaller } from "../core/cannbot-installer.js";
import { scanCannbotInstalled } from "../core/cannbot-registry.js";
import { findPlugin } from "../core/registry.js";
import { isMigratedPlugin } from "../core/migrated-plugins.js";
import { scanInstalled } from "../core/manifest.js";
import { readSkillRecord, getInstalledSkills } from "../core/record.js";
import { installSkills } from "../core/skill-installer.js";
import { getCurrentCommit } from "../core/scanner.js";
import { existsSync } from "fs";
import { printInstallSummary } from "../ui/display.js";
import { logger, createSpinner } from "../utils/logger.js";
import { t } from "../utils/i18n.js";
import { validateTool, validateLevel } from "../utils/paths.js";
import chalk from "chalk";
import type { AITool, InstalledPlugin, InstallLevel } from "../types/index.js";

interface UpdateTarget {
  pluginId: string;
  tool: AITool;
  level: InstallLevel;
  source: "cannbot" | "skills";
}

/** One skills.json location (tool+level+installPath) pending refresh.
 *  Issue #1083: atomic skills previously had no update path at all. */
interface SkillRefreshTarget {
  tool: AITool;
  level: InstallLevel;
  installPath: string;
  skills: string[];
}

function collectSkillLocations(
  pluginNames: string[],
  defaultTool?: AITool,
  defaultLevel?: InstallLevel
): { targets: SkillRefreshTarget[] } {
  const record = readSkillRecord();
  const locations: SkillRefreshTarget[] = [];
  for (const tool of Object.keys(record)) {
    if (defaultTool && tool !== defaultTool) continue;
    for (const level of Object.keys(record[tool])) {
      if (defaultLevel && level !== defaultLevel) continue;
      for (const installPath of Object.keys(record[tool][level])) {
        const skills = record[tool][level][installPath]?.skills || [];
        if (skills.length > 0) {
          locations.push({ tool: tool as AITool, level: level as InstallLevel, installPath, skills });
        }
      }
    }
  }

  if (pluginNames.length === 0) {
    return { targets: locations };
  }

  // Match like findSkill/findPlugin do: case/whitespace-insensitive against
  // the (lowercase) recorded skill ids.
  const targets: SkillRefreshTarget[] = [];
  for (const requestedName of pluginNames) {
    const normalized = requestedName.trim().toLowerCase();
    const matched = locations
      .filter((loc) => loc.skills.includes(normalized))
      .map((loc) => ({ ...loc, skills: [normalized] }));
    targets.push(...matched);
  }
  return { targets };
}

function legacyUpdateTarget(plugin: InstalledPlugin): UpdateTarget {
  const useLocal = boundaryErrors(plugin.tool, plugin.level).length > 0 &&
    findPlugin(plugin.id, { source: "skills" });
  return {
    pluginId: plugin.id,
    tool: plugin.tool,
    level: plugin.level,
    source: isMigratedPlugin(plugin.id) && !useLocal ? "cannbot" : "skills",
  };
}

export async function updateCommand(
  pluginNames: string[],
  options: { tool?: string; level?: string; yes?: boolean; offline?: boolean }
): Promise<void> {
  // Phase 1: ensureRepoAndScan (discover dynamic plugins + enrich metadata)
  // + cannbot dual-source discovery
  const repoManager = createRepositoryManager();
  const updateSpinner = createSpinner(t("update_updating") + "...");
  updateSpinner.start();

  let repoPath: string;
  try {
    repoPath = await repoManager.ensureRepoAndScan({ updateCwd: true, offline: options.offline });
    const commit = repoManager.getLastPullOutcome?.()?.commit || getCurrentCommit(repoPath);
    updateSpinner.succeed(t("repo_ready_with_commit").replace("{commit}", commit.slice(0, 7)));
  } catch (error) {
    updateSpinner.fail(t("repo_clone_failed")
      .replace("{error}", error instanceof Error ? error.message : t("error_unknown"))
      .replace("{url}", "")
      .replace("{dir}", ""));
    return;
  }
  await ensureCannbotDiscovery({ offline: options.offline });

  // Phase 2: scanInstalled (legacy manifests) + cannbot registry records
  const installed = scanInstalled();
  const cannbotInstalled = scanCannbotInstalled();

  let targets: UpdateTarget[] = [];
  const defaultTool = options.tool ? validateTool(options.tool) : undefined;
  const defaultLevel = options.level ? validateLevel(options.level) : undefined;
  const skillRefresh = collectSkillLocations(pluginNames, defaultTool, defaultLevel);

  if (pluginNames.length === 0) {
    if (installed.length === 0 && cannbotInstalled.length === 0 && skillRefresh.targets.length === 0) {
      logger.info(t("update_no_plugins"));
      logger.info(t("update_install_hint").replace("{cmd}", chalk.cyan("install-helper install <plugin>")));
      return;
    }
    targets = [
      ...installed.map(legacyUpdateTarget),
      ...cannbotInstalled.map((e) => ({ pluginId: e.id, tool: e.tool as AITool, level: "project" as InstallLevel, source: "cannbot" as const })),
    ];
  } else {
    for (const name of pluginNames) {
      // cannbot registry records win for same-name ids (migration policy);
      // legacy resolution must be source-scoped so a same-name cannbot
      // entry never shadows an installed legacy plugin
      const normalizedSkillName = name.trim().toLowerCase();
      const legacyPlugin = findPlugin(name, { source: "skills" });
      const anyPlugin = findPlugin(name);
      const cannbotMatches = cannbotInstalled.filter((e) => e.id === (anyPlugin?.id || name));

      if (cannbotMatches.length === 0 && !legacyPlugin && !anyPlugin
          && !skillRefresh.targets.some((loc) => loc.skills.includes(normalizedSkillName))) {
        logger.error(`${t("error_plugin_not_found")}: ${name}`);
        continue;
      }

      const legacyMatches = cannbotMatches.length === 0 && legacyPlugin
        ? installed.filter((p) => p.id === legacyPlugin.id)
        : [];

      const migratedLegacy = cannbotMatches.length === 0 && !legacyPlugin && isMigratedPlugin(name)
        ? installed.filter((p) => p.id === name)
        : [];

      const matches = [
        ...cannbotMatches.map((e) => ({ pluginId: e.id, tool: e.tool as AITool, level: "project" as InstallLevel, source: "cannbot" as const })),
        ...legacyMatches.map(legacyUpdateTarget),
        ...migratedLegacy.map((p) => ({ pluginId: p.id, tool: p.tool, level: p.level, source: "cannbot" as const })),
      ];

      if (matches.length > 0) {
        targets.push(...matches);
      } else if (!skillRefresh.targets.some((loc) => loc.skills.includes(normalizedSkillName))) {
        const displayName = cannbotMatches.length
          ? cannbotMatches[0].id
          : legacyPlugin?.displayName || anyPlugin?.displayName || name;
        logger.warn(`${displayName} ${t("error_not_installed")}, ${t("update_skipped")}`);
      }
    }
  }

  const uniqueTargets = new Map<string, UpdateTarget>();
  for (const target of targets) {
    const key = `${target.pluginId}:${target.tool}:${target.level}`;
    if (!uniqueTargets.has(key) || target.source === "cannbot") {
      uniqueTargets.set(key, target);
    }
  }
  targets = [...uniqueTargets.values()].filter((target) =>
    (!defaultTool || target.tool === defaultTool) && (!defaultLevel || target.level === defaultLevel)
  );

  if (targets.length === 0 && skillRefresh.targets.length === 0) {
    logger.info(t("update_no_plugins"));
    return;
  }

  // Refresh the managed cannbot installer when cannbot targets are present
  // (update implies pulling the latest bundled plugins).
  if (targets.some((target) => target.source === "cannbot")) {
    try {
      await ensureCannbotInstaller({ force: true });
    } catch (error) {
      logger.warn(
        t("cannbot_installer_failed").replace(
          "{error}",
          error instanceof Error ? error.message : t("error_unknown")
        )
      );
    }
  }

  // Phase 3: reinstall each target (source-scoped lookup so same-name
  // cannbot entries never override a legacy target's metadata or routing)
  const results = [];
  const total = targets.length;

  for (let i = 0; i < targets.length; i++) {
    const target = targets[i];
    const plugin = findPlugin(target.pluginId, { source: target.source });
    const displayName = plugin?.displayName || target.pluginId;
    const progress = `[${i + 1}/${total}]`;

    const pluginSpinner = createSpinner(`${progress} ${t("update_updating")} ${displayName}...`);
    pluginSpinner.start();

    const result = await installPluginRouted({
      pluginId: target.pluginId,
      tool: target.tool,
      level: target.level,
      repoPath,
      yes: options.yes,
      plugin,
      source: target.source,
    });

    if (result.success) {
      pluginSpinner.succeed(
        `${progress} ${displayName} — ${result.skillsCount} skills, ${result.agentsCount} agents`
      );
    } else {
      pluginSpinner.fail(
        `${progress} ${displayName} — ${result.errors.join(", ")}`
      );
    }
    for (const warning of result.warnings || []) {
      logger.warn(warning);
    }

    results.push(result);
  }

  // Phase 3b: refresh atomic skills (issue #1083). Symlink installs track the
  // cache checkout live, but copy installs (EPERM fallback) and stale or
  // broken links are frozen — reinstalling from the (just pulled) repo fixes
  // both and stamps the new sourceCommit into skills.json.
  if (skillRefresh.targets.length > 0) {
    const prevCwd = process.cwd();
    const head = getCurrentCommit(repoPath);
    try {
      for (const loc of skillRefresh.targets) {
        if (loc.level === "project") {
          if (!existsSync(loc.installPath)) {
            logger.warn(`${loc.installPath}: ${t("error_not_installed")}, ${t("update_skipped")}`);
            continue;
          }
          process.chdir(loc.installPath);
        }
        try {
          const live = getInstalledSkills(loc.tool, loc.level, loc.installPath, false)
            .filter((id) => loc.skills.includes(id));
          if (live.length === 0) continue;
          const skillResults = await installSkills(live, loc.tool, loc.level, repoPath);
          for (const r of skillResults) {
            if (r.success) {
              logger.success(
                t("update_skill_refreshed")
                  .replace("{skill}", r.skillId)
                  .replace("{commit}", head.slice(0, 7))
              );
            } else {
              logger.warn(`${r.skillId}: ${r.error}`);
            }
          }
        } finally {
          if (loc.level === "project") {
            process.chdir(prevCwd);
          }
        }
      }
    } finally {
      process.chdir(prevCwd);
    }
  }

  const summary = results.map((result, index) => {
    const source = targets[index]?.source;
    const plugin = source ? findPlugin(result.pluginId, { source }) : undefined;
    return {
      pluginId: result.pluginId,
      displayName: plugin?.displayName || result.pluginId,
      success: result.success,
      skillsCount: result.skillsCount,
      agentsCount: result.agentsCount,
    };
  });

  printInstallSummary(summary);

  logPullStatus(repoManager.getLastPullOutcome?.());

  logger.success(t("update_done"));
}
