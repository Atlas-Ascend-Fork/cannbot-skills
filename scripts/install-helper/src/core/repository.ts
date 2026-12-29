// ----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------------------------------------

import { existsSync, mkdirSync, readFileSync, rmSync } from "fs";
import { join, dirname, resolve } from "path";
import { fileURLToPath } from "url";
import { execa } from "execa";
import { parse as parseYaml } from "yaml";
import { getCannbotConfigDir, getCannbotRepoPath } from "../utils/paths.js";
import { atomicWriteFileSync } from "../utils/fs.js";
import { logger } from "../utils/logger.js";
import { t } from "../utils/i18n.js";
import {
  scanSkills,
  getCurrentCommit,
  getScanDirs,
  isSkillDomain,
  readScanCache,
  writeScanCache,
} from "./scanner.js";
import { initFromScan } from "./skill-registry.js";
import { mergeDynamicPlugins } from "./registry.js";
import { enrichPluginMetadata } from "./metadata-sync.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

function loadRepoUrl(): string {
  if (process.env.CANNBOT_REPO_URL) {
    return process.env.CANNBOT_REPO_URL;
  }
  const configPath = join(__dirname, "config", "repository.yaml");
  try {
    const config = parseYaml(readFileSync(configPath, "utf-8"));
    return config.repository?.url || "https://gitcode.com/cann/cannbot-skills.git";
  } catch {
    return "https://gitcode.com/cann/cannbot-skills.git";
  }
}

const REPO_URL = loadRepoUrl();

// Issue #1083: a skills-repo cache whose `git pull` keeps failing (firewall,
// flaky network) used to degrade into a single scrolling warn line while
// installs kept succeeding from the stale checkout. The pull outcome is now
// recorded (repo-pull-state.json) and surfaced as a prominent warning by the
// install/update commands; doctor reads the same state.
const PULL_ATTEMPTS = 2;

export type PullStatus = "updated" | "current" | "degraded" | "offline" | "external";

export interface PullOutcome {
  status: PullStatus;
  /** HEAD of the skills-repo checkout after updateRepo() ran. */
  commit: string;
  lastSuccessAt?: string;
  lastFailureAt?: string;
  /** The cache shares no history with the remote (early shallow clones,
   *  issue #1083 follow-up) — `git pull` can never reconcile it; the user
   *  must delete and re-clone the cache. */
  diverged?: boolean;
  /** Managed cache path, for the rebuild hint. */
  cachePath?: string;
}

interface RepoPullState {
  lastSuccessAt?: string;
  lastFailureAt?: string;
  lastError?: string;
  lastCommit?: string;
  diverged?: boolean;
}

function getPullStatePath(): string {
  return join(getCannbotConfigDir(), "repo-pull-state.json");
}

export function readPullState(): RepoPullState | null {
  try {
    return JSON.parse(readFileSync(getPullStatePath(), "utf-8"));
  } catch {
    return null;
  }
}

function writePullState(state: RepoPullState): void {
  // Pull-state is diagnostics only: a missing/readonly ~/.cannbot (cwd
  // checkout, CI container) must never fail the install/update flow —
  // same contract as writeScanCache (mkdir + swallow).
  try {
    const statePath = getPullStatePath();
    const stateDir = dirname(statePath);
    if (!existsSync(stateDir)) {
      mkdirSync(stateDir, { recursive: true });
    }
    atomicWriteFileSync(statePath, JSON.stringify(state, null, 2));
  } catch {
    // PR #1821 review follow-up: doctor reads exactly this file — a silent
    // write failure would break the diagnostics loop where it matters most.
    logger.warn(t("repo_pull_state_unpersisted"));
  }
}

/** git refusal texts (old and new git alike) that mean the cache can never
 *  fast-forward onto the remote — unrelated histories / divergent branches. */
const DIVERGED_PULL_RE = /unrelated histories|divergent branches|need to specify how to reconcile|not possible to fast-forward/i;

export function isDivergedPullError(errorText: string): boolean {
  return DIVERGED_PULL_RE.test(errorText);
}

/** Prominent end-of-command warning text for a degraded pull. Returns null
 * for every non-degraded outcome so callers can `if (text) logger.warn(text)`. */
export function formatPullWarning(outcome: PullOutcome | undefined): string | null {
  if (!outcome || outcome.status !== "degraded") {
    return null;
  }
  if (outcome.diverged) {
    return t("repo_pull_diverged")
      .replaceAll("{path}", outcome.cachePath || "~/.cannbot/repo")
      .replace("{commit}", outcome.commit.slice(0, 7));
  }
  return t("repo_pull_degraded")
    .replace("{commit}", outcome.commit.slice(0, 7))
    .replace("{cmd}", "install-helper doctor");
}

/** Shared command-level printer for the pull outcome (offline notice or the
 *  prominent degraded warning). Exported so every repo-touching command —
 *  install/update/list/info/init — prints the same status. */
export function logPullStatus(outcome: PullOutcome | undefined): void {
  const text = formatPullWarning(outcome);
  if (text) {
    logger.warn(text);
  } else if (outcome?.status === "offline") {
    logger.info(t("repo_offline_notice"));
  }
}

/** Re-throw helper: an --offline run with no local repo must abort the
 *  command with the explicit error instead of being swallowed by a catch. */
export function isOfflineNoCacheError(error: unknown): boolean {
  return Boolean(error) && (error as { code?: string }).code === "REPO_OFFLINE_NO_CACHE";
}

export class RepositoryManager {
  private repoPath: string | undefined;
  private managedCache = false;
  private cwdCheckout = false;
  private lastPullOutcome: PullOutcome | undefined;

  constructor(customPath?: string) {
    this.repoPath = customPath;
  }

  async ensureRepo(): Promise<string> {
    if (this.repoPath && this.isValidRepo(this.repoPath)) {
      return this.repoPath;
    }

    const cwd = process.cwd();
    if (this.isValidRepo(cwd)) {
      this.repoPath = cwd;
      this.managedCache = false;
      this.cwdCheckout = true;
      return cwd;
    }

    const envPath = process.env.CANNBOT_REPO_PATH;
    if (envPath && this.isValidRepo(envPath)) {
      this.repoPath = envPath;
      this.managedCache = false;
      return envPath;
    }

    const cachedPath = getCannbotRepoPath();
    if (this.isValidRepo(cachedPath)) {
      this.repoPath = cachedPath;
      this.managedCache = true;
      return cachedPath;
    }

    const clonedPath = await this.cloneRepo();
    this.managedCache = true;
    return clonedPath;
  }

  async ensureRepoAndScan(options: { updateCwd?: boolean; offline?: boolean } = {}): Promise<string> {
    // --offline promises "no network" — that includes the FIRST clone: with
    // no usable local checkout anywhere, fail fast with an explicit error
    // instead of a doomed 30s clone attempt (PR #1821 review follow-up).
    if (options.offline) {
      const cwd = process.cwd();
      const envPath = process.env.CANNBOT_REPO_PATH;
      const cachedPath = getCannbotRepoPath();
      const hasLocalRepo =
        (this.repoPath && this.isValidRepo(this.repoPath)) ||
        this.isValidRepo(cwd) ||
        (envPath && this.isValidRepo(envPath)) ||
        this.isValidRepo(cachedPath);
      if (!hasLocalRepo) {
        const error = new Error(t("repo_offline_no_cache")) as Error & { code: string };
        error.code = "REPO_OFFLINE_NO_CACHE";
        throw error;
      }
    }

    const repoPath = await this.ensureRepo();
    const resolvedRepoPath = resolve(repoPath);

    if (this.managedCache || (options.updateCwd && this.cwdCheckout)) {
      await this.updateRepo({ offline: options.offline });
    } else {
      this.lastPullOutcome = {
        status: "external",
        commit: getCurrentCommit(resolvedRepoPath),
      };
    }
    mergeDynamicPlugins(repoPath);
    enrichPluginMetadata(repoPath);

    // A cache keyed by an unresolved commit ("unknown") would hit forever —
    // "unknown" === "unknown" regardless of what actually changed (issue
    // #774). Never read or write the cache in that state.
    const repoCommit = getCurrentCommit(resolvedRepoPath);
    if (repoCommit !== "unknown") {
      const cache = readScanCache();
      if (cache && cache.repoPath === resolvedRepoPath && cache.repoCommit === repoCommit) {
        initFromScan(cache.skills);
        return repoPath;
      }
    }

    const skills = scanSkills(resolvedRepoPath);
    initFromScan(skills);

    if (repoCommit !== "unknown") {
      writeScanCache({
        skills,
        repoPath: resolvedRepoPath,
        repoCommit,
        timestamp: Date.now(),
      });
    }

    return repoPath;
  }

  async updateRepo(options: { offline?: boolean } = {}): Promise<PullOutcome> {
    const repoPath = await this.ensureRepo();
    const isManagedCache = resolve(repoPath) === resolve(getCannbotRepoPath());

    if (options.offline) {
      this.lastPullOutcome = { status: "offline", commit: getCurrentCommit(repoPath) };
      return this.lastPullOutcome;
    }

    // An explicit updateRepo() call always refreshes (a user checkout keeps
    // its own origin; only the managed cache gets re-pointed at the
    // configured URL). ensureRepoAndScan() decides whether to call this.
    // Re-point origin at the currently configured URL only for the managed
    // cache — CANNBOT_REPO_URL must govern refreshes too, not only the
    // first clone (firewall move scenario, mirrors the mainline cache fix
    // in cannbot-installer.ts). A user's own checkout (cwd / custom path /
    // CANNBOT_REPO_PATH) keeps its origin untouched.
    const before = getCurrentCommit(repoPath);
    let lastError = "";
    let pulled = false;
    for (let attempt = 0; attempt < PULL_ATTEMPTS; attempt++) {
      try {
        if (isManagedCache) {
          await execa(
            "git",
            ["remote", "set-url", "origin", "--", loadRepoUrl()],
            { cwd: repoPath, timeout: 30000 }
          );
        }
        await execa("git", ["pull", "--quiet"], { cwd: repoPath, timeout: 30000 });
        pulled = true;
        break;
      } catch (error) {
        lastError = error instanceof Error ? error.message : t("error_unknown");
      }
    }

    const after = getCurrentCommit(repoPath);
    if (pulled) {
      writePullState({ lastSuccessAt: new Date().toISOString(), lastCommit: after });
      this.lastPullOutcome = {
        status: after !== before ? "updated" : "current",
        commit: after,
        lastSuccessAt: new Date().toISOString(),
      };
      return this.lastPullOutcome;
    }

    logger.warn(t("repo_pull_failed"));
    const diverged = isDivergedPullError(lastError);
    writePullState({
      lastFailureAt: new Date().toISOString(),
      lastError,
      lastCommit: after,
      diverged,
    });
    this.lastPullOutcome = {
      status: "degraded",
      commit: after,
      lastFailureAt: new Date().toISOString(),
      diverged,
      cachePath: isManagedCache ? repoPath : getCannbotRepoPath(),
    };
    return this.lastPullOutcome;
  }

  getLastPullOutcome(): PullOutcome | undefined {
    return this.lastPullOutcome;
  }

  getRepoPath(): string {
    if (!this.repoPath) {
      throw new Error("Repository not initialized. Call ensureRepo() first.");
    }
    return this.repoPath;
  }

  private isValidRepo(path: string): boolean {
    if (!existsSync(path)) return false;
    const gitDir = join(path, ".git");
    if (!existsSync(gitDir)) return false;
    // Recognize the skills repository by its configured skill domains rather
    // than plugins-official/, which has been migrated to the cannbot repo.
    return getScanDirs().some((dir) => isSkillDomain(join(path, dir)));
  }

  private async cloneRepo(): Promise<string> {
    const configDir = getCannbotConfigDir();
    if (!existsSync(configDir)) {
      mkdirSync(configDir, { recursive: true });
    }

    const targetPath = getCannbotRepoPath();
    if (existsSync(targetPath)) {
      if (this.isValidRepo(targetPath)) {
        this.repoPath = targetPath;
        return targetPath;
      }
      rmSync(targetPath, { recursive: true, force: true });
    }

    try {
      logger.info(t("repo_cloning"));
      await execa(
        "git",
        ["clone", "--depth", "1", REPO_URL, targetPath],
        { timeout: 120000 }
      );
      this.repoPath = targetPath;
      return targetPath;
    } catch (error) {
      throw new Error(
        t("repo_clone_failed")
          .replace("{error}", error instanceof Error ? error.message : t("error_unknown"))
          .replace("{url}", REPO_URL)
          .replace("{dir}", targetPath)
      );
    }
  }
}

export function createRepositoryManager(customPath?: string): RepositoryManager {
  return new RepositoryManager(customPath);
}
