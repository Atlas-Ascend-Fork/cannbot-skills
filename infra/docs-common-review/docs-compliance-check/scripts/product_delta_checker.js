// SPDX-License-Identifier: CANN-2.0
/**
 * ProductDeltaChecker - 产品文档规范检查器（合并索引同步 + 索引规范）
 *
 * 子项②索引文件同步——产品文档增删文件时索引须同步修改（严重）
 * 子项③索引文件规范——多目录项链接同一 md（严重）；目录树嵌套超 5 级（提示）
 *
 * 依赖 comterms.md 判定产品文档范围，缺失时自动跳过不产误报。
 *
 * 用法：node product_delta_checker.js <仓库根目录> <结果JSON路径> [--base <git-ref>]
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const scope = require('./product_scope.js');
const { writeOk, writeError } = require('./intermediate_writer');

function initScope(repoRoot) {
  const comterms = scope.locateComterms(repoRoot);
  if (comterms) {
    const indexRefs = scope.parseComtermsIndexes(comterms);
    const indexFiles = scope.resolveLocalIndexFiles(indexRefs, repoRoot);
    return { available: indexFiles.length > 0, files: indexFiles };
  }
  return { available: false, files: [] };
}

// ============================================================
// 子项② 索引文件同步检查（来自 product_delta_checker.js）
// ============================================================
class IndexSyncChecker {
  constructor(repoRoot, baseRef, scopeInfo) {
    this.repoRoot = path.resolve(repoRoot);
    this.baseRef = baseRef || 'HEAD~1';
    this.errors = [];
    this.status = 'ok';
    this.failureMessage = '';
    this.scopeAvailable = scopeInfo.available;
    this.indexFiles = scopeInfo.files;
    this.suggestions = {
      index_not_updated_on_delete: '删除产品文档时须同步删除索引文件中对应的目录项',
      index_not_updated_on_add: '新增产品文档时须同步在索引文件中添加对应目录项'
    };
  }

  getChangedFiles() {
    let out;
    try {
      out = execFileSync('git', ['diff', '--name-status', this.baseRef, 'HEAD'], {
        cwd: this.repoRoot, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024
      });
    } catch (e) {
      this.diffError = 'git diff ' + this.baseRef + '...HEAD 失败: ' + String(e.message).split('\n')[0];
      console.error('[WARN] ' + this.diffError + '，索引同步检查判定为执行失败');
      return null;
    }
    const added = [], deleted = [];
    for (const line of out.split('\n')) {
      const m = line.trim().match(/^([ADR])\S*\s+(.+?)(?:\s+(.+))?$/);
      if (!m) continue;
      if (m[1] === 'A') added.push(m[2].split('\\').join('/'));
      else if (m[1] === 'D') deleted.push(m[2].split('\\').join('/'));
      else if (m[1] === 'R') {
        deleted.push(m[2].split('\\').join('/'));
        if (m[3]) added.push(m[3].split('\\').join('/'));
      }
    }
    return { added, deleted };
  }

  headLinksTo(targetRel) {
    const refs = [];
    for (const idxAbs of this.indexFiles) {
      const idxRel = path.relative(this.repoRoot, idxAbs).split('\\').join('/');
      for (const link of scope.extractMdLinks(scope.readAtRef(this.repoRoot, idxRel, null) || '', idxRel)) {
        if (link.target === targetRel) refs.push({ index: idxRel, line: link.line });
      }
    }
    return refs;
  }

  check() {
    if (!this.scopeAvailable) {
      this.status = 'skipped';
      console.error('[WARN] comterms.md 不可用，索引同步检查跳过');
      return;
    }
    const changed = this.getChangedFiles();
    if (changed === null) {
      this.status = 'failed';
      this.failureMessage = this.diffError || '';
      return;
    }
    const { added, deleted } = changed;
    const baseDocSet = scope.buildProductDocSet(this.repoRoot, this.indexFiles, this.baseRef);
    for (const rel of deleted) {
      if (!baseDocSet.has(rel)) continue;
      for (const ref of this.headLinksTo(rel)) {
        this.errors.push({
          type: 'index_not_updated_on_delete',
          message: '产品文档 ' + rel + ' 已删除，但索引文件 ' + ref.index + '（第 ' + ref.line + ' 行）仍链接该文件',
          line: ref.line,
          filePath: path.join(this.repoRoot, ref.index),
          snippet: (scope.readAtRef(this.repoRoot, ref.index, null) || '').split('\n')[ref.line - 1] || '',
          suggestion: this.suggestions.index_not_updated_on_delete
        });
      }
    }
    const headDocSet = scope.buildProductDocSet(this.repoRoot, this.indexFiles, null);
    const indexRelSet = new Set(this.indexFiles.map(p => path.relative(this.repoRoot, p).split('\\').join('/')));
    for (const rel of added) {
      if (headDocSet.has(rel) || indexRelSet.has(rel) || !rel.endsWith('.md')) continue;
      const dir = path.posix.dirname(rel);
      const sibling = Array.from(headDocSet.entries()).find(([t]) => path.posix.dirname(t) === dir);
      if (!sibling) continue;
      this.errors.push({
        type: 'index_not_updated_on_add',
        message: '新增文件 ' + rel + ' 所在目录 ' + dir + ' 下的文档属于产品文档范围，但该文件未被索引链接',
        line: sibling[1][0].line,
        filePath: path.join(this.repoRoot, sibling[1][0].index),
        snippet: '',
        suggestion: this.suggestions.index_not_updated_on_add
      });
    }
  }

  formatResults() {
    return this.errors.map(e => ({
      rule_group: '通用规则', rule_item: 'compliance-check', rule_type: '规范性',
      rule_name: '产品文档规范', snippet: (e.snippet || '').trim(),
      description: e.message, rule_level: '严重',
      file_name: path.basename(e.filePath || this.repoRoot),
      line_number: e.line.toString(),
      location: path.resolve(e.filePath || this.repoRoot).replace(/\\/g, '/') + ':' + e.line,
      suggestion: e.suggestion
    }));
  }
}

// ============================================================
// 子项③ 索引文件规范检查（来自 product_delta_checker.js）
// ============================================================
class IndexFileChecker {
  constructor(repoRoot, scopeInfo) {
    this.repoRoot = path.resolve(repoRoot);
    this.errors = [];
    this.scopeAvailable = scopeInfo.available;
    this.indexFiles = scopeInfo.files;
    this.suggestions = {
      duplicate_link: '索引文件中不允许多个目录项链接至同一个md文件，请合并或删除重复目录项',
      nesting_over_depth: '同一本手册中级联嵌套的子目录层级不超过5级，请压缩目录层级'
    };
  }

  check() {
    if (!this.scopeAvailable) {
      console.error('[WARN] comterms.md 不可用，索引规范检查跳过');
      return;
    }
    for (const idxAbs of this.indexFiles) {
      let content;
      try { content = fs.readFileSync(idxAbs, 'utf8'); } catch (e) { continue; }
      const idxRel = path.relative(this.repoRoot, idxAbs).split('\\').join('/');
      this.checkDuplicateLinks(idxRel, content);
      this.checkNestingDepth(idxRel, content);
    }
  }

  checkDuplicateLinks(idxRel, content) {
    const links = scope.extractMdLinks(content, idxRel);
    const groups = new Map();
    for (const link of links) {
      if (!groups.has(link.target)) groups.set(link.target, []);
      groups.get(link.target).push(link);
    }
    for (const [target, occs] of groups.entries()) {
      if (occs.length < 2) continue;
      for (const occ of occs.slice(1)) {
        this.errors.push({
          type: 'duplicate_link', ruleLevel: '严重',
          message: '索引文件 ' + idxRel + ' 中存在多个目录项链接至同一个md文件 ' + target
            + '（首次第 ' + occs[0].line + ' 行，本处第 ' + occ.line + ' 行重复）',
          line: occ.line, filePath: path.join(this.repoRoot, idxRel),
          snippet: content.split('\n')[occ.line - 1] || '',
          suggestion: this.suggestions.duplicate_link
        });
      }
    }
  }

  checkNestingDepth(idxRel, content) {
    const visited = new Set([path.resolve(this.repoRoot, idxRel)]);
    this.walkNesting(idxRel, content, 0, visited, idxRel, null);
  }

  walkNesting(idxRel, content, base, visited, chainPath, remoteCtx) {
    const lines = content.split('\n');
    const flags = scope.codeBlockFlags(lines);
    const stack = [];
    let maxLevel = base;
    const errFile = remoteCtx ? remoteCtx.url : path.join(this.repoRoot, idxRel);
    for (let i = 0; i < lines.length; i++) {
      if (flags[i]) continue;
      const item = lines[i].match(/^(\s*)[-*+]\s+(.*)$/);
      if (!item) continue;
      const indent = item[1].replace(/\t/g, '  ').length;
      const isSub = /name="sub_menu"/.test(item[2]);
      while (stack.length > 0 && stack[stack.length - 1].indent >= indent) stack.pop();
      const level = base + stack.length + 1;
      if (level > maxLevel) maxLevel = level;
      if (level > 5) {
        this.errors.push({
          type: 'nesting_over_depth', ruleLevel: '提示',
          message: '目录条目位于第 ' + level + ' 级，超过 5 级上限（链路 ' + chainPath + '）',
          line: i + 1, filePath: errFile, snippet: lines[i].trim(),
          suggestion: this.suggestions.nesting_over_depth
        });
      }
      stack.push({ indent, level });
      if (!isSub) continue;
      const linkM = item[2].match(/\]\(\s*([^)\s]+?\.md)(?:#[^)]*)?\s*\)/);
      if (!linkM) continue;
      let targetRel = linkM[1].split('#')[0];
      let childContent = null, childKey = null, childIdxRel = null, childRemoteCtx = null;
      if (/^https?:\/\//.test(targetRel)) {
        const cached = scope.fetchRemoteText(targetRel);
        if (!cached) { console.error('[WARN] 跨仓目录拉取失败: ' + targetRel); continue; }
        childContent = fs.readFileSync(cached, 'utf8');
        childKey = targetRel; childRemoteCtx = { url: targetRel };
      } else if (remoteCtx) {
        let childUrl;
        try { childUrl = new URL(targetRel, remoteCtx.url).toString(); } catch (e) { continue; }
        const cached = scope.fetchRemoteText(childUrl);
        if (!cached) { console.error('[WARN] 跨仓目录拉取失败: ' + childUrl); continue; }
        childContent = fs.readFileSync(cached, 'utf8');
        childKey = childUrl; childRemoteCtx = { url: childUrl };
      } else {
        const curDir = path.posix.dirname(idxRel);
        const stripped = targetRel.startsWith('/') ? targetRel.slice(1) : targetRel;
        const joined = curDir === '.' ? stripped : curDir + '/' + stripped;
        const localRel = path.posix.normalize(joined);
        const targetAbs = path.resolve(this.repoRoot, localRel);
        if (!fs.existsSync(targetAbs)) continue;
        childContent = fs.readFileSync(targetAbs, 'utf8');
        childKey = targetAbs; childIdxRel = localRel;
      }
      if (visited.has(childKey)) continue;
      visited.add(childKey);
      const childBase = level;
      const childRelArg = childRemoteCtx ? childKey : childIdxRel;
      const subChain = chainPath + ' -> ' + childKey;
      const subtreeMax = this.walkNesting(childRelArg, childContent, childBase, visited, subChain, childRemoteCtx);
      if (base === 0 && subtreeMax > 5 && level <= 5) {
        this.errors.push({
          type: 'mount_depth_overflow', ruleLevel: '提示',
          message: '该子目录条目挂载的目录文件（' + childKey + '）内嵌套层级达 ' + subtreeMax + ' 级，超过 5 级上限',
          line: i + 1, filePath: errFile, snippet: lines[i].trim(),
          suggestion: '该子目录挂载位置或其内部层级导致目录树深度超限，请调整挂载结构或压缩子目录内层级'
        });
      }
    }
    return maxLevel;
  }

  formatResults() {
    return this.errors.map(e => {
      const absPath = /^https?:\/\//.test(e.filePath) ? e.filePath : path.resolve(e.filePath || this.repoRoot);
      return {
        rule_group: '通用规则', rule_item: 'compliance-check', rule_type: '规范性',
        rule_name: '产品文档规范', snippet: (e.snippet || '').trim(),
        description: e.message, rule_level: e.ruleLevel,
        file_name: path.basename(e.filePath || this.repoRoot),
        line_number: e.line.toString(),
        location: absPath.replace(/\\/g, '/') + ':' + e.line,
        suggestion: e.suggestion || this.suggestions[e.type]
      };
    });
  }
}

// ============================================================
// 子项① 产品标签覆盖检查（来自 product_delta_checker.js A）
// ============================================================
class TagCoverageChecker {
  constructor(repoRoot, scopeInfo) {
    this.repoRoot = path.resolve(repoRoot);
    this.errors = [];
    this.scopeAvailable = scopeInfo.available;
    this.indexFiles = scopeInfo.files;
    this.config = scope.loadProductModelConfig();
    this.suggestions = {
      untagged_product_content: '产品文档中提及产品型号的产品定制点须用产品标签包裹'
    };
  }

  check() {
    if (!this.scopeAvailable) {
      console.error('[WARN] comterms.md 不可用，标签覆盖检查跳过');
      return;
    }
    const docSet = scope.buildProductDocSet(this.repoRoot, this.indexFiles, null);
    for (const [relPath] of docSet.entries()) {
      const absPath = path.join(this.repoRoot, relPath);
      this.checkUntaggedCoverage(absPath);
    }
  }

  checkUntaggedCoverage(filePath) {
    let content;
    try { content = fs.readFileSync(filePath, 'utf8'); } catch (e) { return; }
    const lines = content.split('\n');
    const masked = lines.map(l => l.replace(/\]\([^)\s]+(?:\s+"[^"]*")?\)/g, ']()'));
    const { insideTags } = scope.parseNpuTagSpans(lines);

    for (let i = 0; i < lines.length; i++) {
      if (insideTags.has(i) || !masked[i]) continue;
      const mentions = scope.scanModelMentions(masked[i], this.config);
      for (const mention of mentions) {
        const canonical = mention.canonical || this.canonicalOf(mention.match);
        const npu = canonical ? this.config.npu_mapping[canonical] : null;
        const npuHint = npu ? ('npu="' + npu + '"') : 'npu="<对应产品标签值>"';
        this.errors.push({
          type: 'untagged_product_content', ruleLevel: '一般',
          message: '产品文档中未打标内容提及产品型号"' + mention.match + '"，须用产品标签包裹'
            + '（<!-- ' + npuHint + ' idX --> ... <!-- end idX -->）',
          line: i + 1, filePath: filePath,
          snippet: lines[i].trim()
        });
      }
    }
  }

  canonicalOf(variant) {
    const hit = scope.scanModelVariants(variant, this.config);
    for (const h of hit) {
      const m = h.suggestion.match(/"([^"]+)"/);
      if (m && this.config.canonical.includes(m[1])) return m[1];
    }
    return null;
  }

  formatResults() {
    return this.errors.map(e => ({
      rule_group: '通用规则', rule_item: 'compliance-check', rule_type: '规范性',
      rule_name: '产品文档规范', snippet: (e.snippet || '').trim(),
      description: e.message, rule_level: e.ruleLevel,
      file_name: path.basename(e.filePath || this.repoRoot),
      line_number: e.line.toString(),
      location: path.resolve(e.filePath || this.repoRoot).replace(/\\/g, '/') + ':' + e.line,
      suggestion: e.suggestion || this.suggestions[e.type]
    }));
  }
}

// ============================================================
// 主入口：运行三个子检查，合并写入单个中间文件
// ============================================================
function main() {
  const argv = process.argv.slice(2);
  const positional = [];
  let baseRef = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--base') baseRef = argv[++i];
    else positional.push(argv[i]);
  }
  if (positional.length < 2) {
    console.log('用法: node product_delta_checker.js <仓库根目录> <结果JSON路径> [--base <git-ref>]');
    console.log('示例: node product_delta_checker.js . ./output/result.json --base origin/master');
    process.exit(1);
  }
  const repoRoot = path.resolve(path.normalize(positional[0]));
  const totalJsonPath = path.resolve(path.normalize(positional[1]));
  if (!fs.existsSync(repoRoot)) {
    console.log('错误: 仓库根目录不存在');
    process.exit(1);
  }
  const parentDir = path.dirname(totalJsonPath);
  if (!fs.existsSync(parentDir)) fs.mkdirSync(parentDir, { recursive: true });

  try {
    const scopeInfo = initScope(repoRoot);
    if (!scopeInfo.available) {
      console.log('⚠️ 产品文档规范检查跳过（comterms.md 不可用，无法判定产品文档范围）');
      writeOk(totalJsonPath, 'product_delta_checker', []);
      process.exit(0);
    }

    // 子项①标签覆盖
    const coverageChecker = new TagCoverageChecker(repoRoot, scopeInfo);
    coverageChecker.check();

    // 子项②索引同步
    const syncChecker = new IndexSyncChecker(repoRoot, baseRef, scopeInfo);
    syncChecker.check();
    if (syncChecker.status === 'failed') {
      writeError(totalJsonPath, 'product_delta_checker', syncChecker.failureMessage);
      console.log('❌ 索引同步检查执行失败：' + syncChecker.failureMessage);
      process.exit(1);
    }

    // 子项③索引规范
    const fileChecker = new IndexFileChecker(repoRoot, scopeInfo);
    fileChecker.check();

    // 合并检出
    const findings = [...coverageChecker.formatResults(),
      ...syncChecker.formatResults(), ...fileChecker.formatResults()];
    writeOk(totalJsonPath, 'product_delta_checker', findings);

    // 报告
    const covCount = coverageChecker.errors.length;
    const syncCount = syncChecker.errors.length;
    const fileCount = fileChecker.errors.length;
    const total = covCount + syncCount + fileCount;
    if (total === 0) {
      console.log('✅ 产品文档规范检查通过（标签覆盖 + 索引同步 + 索引规范），没有发现错误！');
    } else {
      console.log('❌ 发现 ' + total + ' 个产品文档规范问题（标签覆盖 ' + covCount
        + ' + 索引同步 ' + syncCount + ' + 索引规范 ' + fileCount + '）：\n');
      for (const e of coverageChecker.errors) {
        console.log('  [标签覆盖][' + path.basename(e.filePath) + ':' + e.line + '] ' + e.message);
      }
      for (const e of syncChecker.errors) {
        console.log('  [索引同步][' + path.basename(e.filePath) + ':' + e.line + '] ' + e.message);
      }
      for (const e of fileChecker.errors) {
        console.log('  [索引规范][' + e.ruleLevel + '][' + path.basename(e.filePath) + ':' + e.line + '] ' + e.message);
      }
      process.exit(1);
    }
  } catch (e) {
    writeError(totalJsonPath, 'product_delta_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) main();
module.exports = { IndexSyncChecker, IndexFileChecker };
