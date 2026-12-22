// SPDX-License-Identifier: CANN-2.0
/**
 * IndexFileChecker - 产品文档索引文件规范检查器
 *
 * 规则（对 specification/comterms.md 中链接的索引文件逐一检查）：
 * 1. 不允许多个目录项链接至同一个md文件（同一索引文件内同一目标 .md 出现多条目录项）——严重；
 * 2. 同一本手册中，级联嵌套的子目录层级不超过5级（目录文件中以 <a name="sub_menu"></a>
 *    标识的嵌套子目录算作一级）——提示。sub_menu 链接跨仓（https 绝对地址）时，
 *    经 raw 地址拉取远端目录文件继续追溯层级（层级跨仓延续，GitCode blob 地址自动
 *    转换为 raw.gitcode.com raw 地址，结果本地缓存）；拉取失败时跳过该分支并在 stderr 提示，
 *    不产出误报。
 *
 * 用法：node index_file_checker.js <仓库根目录> <结果JSON绝对路径> 
 * 参考：docs-compliance-check/scripts/caption_num_checker.js (脚本骨架对齐)
 */
const fs = require('fs');
const path = require('path');
const scope = require('./product_scope.js');

class IndexFileChecker {
  /**
   * @param {string} repoRoot     仓库根目录
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   */
  constructor(repoRoot, totalJsonPath) {
    this.repoRoot = path.resolve(repoRoot);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.scopeAvailable = false;
    this.indexFiles = [];
    this.suggestions = {
      duplicate_link: '索引文件中不允许多个目录项链接至同一个md文件，请合并或删除重复目录项',
      nesting_over_depth: '同一本手册中级联嵌套的子目录层级不超过5级，请压缩目录层级'
    };
    const comterms = scope.locateComterms(this.repoRoot);
    if (comterms) {
      const indexRefs = scope.parseComtermsIndexes(comterms);
      this.indexFiles = scope.resolveLocalIndexFiles(indexRefs, this.repoRoot);
      this.scopeAvailable = this.indexFiles.length > 0;
    }
  }

  check() {
    if (!this.scopeAvailable) {
      console.error('[WARN] 未找到 specification/comterms.md 或其中未链接本仓索引文件，无法确定索引文件范围，索引文件规范检查跳过');
      return;
    }
    for (const idxAbs of this.indexFiles) {
      let content;
      try {
        content = fs.readFileSync(idxAbs, 'utf8');
      } catch (e) {
        continue;
      }
      const idxRel = path.relative(this.repoRoot, idxAbs).split('\\').join('/');
      this.checkDuplicateLinks(idxRel, content);
      this.checkNestingDepth(idxRel, content);
    }
  }

  /**
   * 检查多个目录项链接至同一个md文件（同一索引内同一目标出现 >= 2 次，严重）
   * @param {string} idxRel
   * @param {string} content
   */
  checkDuplicateLinks(idxRel, content) {
    const links = scope.extractMdLinks(content, idxRel);
    const groups = new Map();
    for (const link of links) {
      if (!groups.has(link.target)) {
        groups.set(link.target, []);
      }
      groups.get(link.target).push(link);
    }
    for (const [target, occurrences] of groups.entries()) {
      if (occurrences.length < 2) {
        continue;
      }
      const firstLine = occurrences[0].line;
      for (const occ of occurrences.slice(1)) {
        this.errors.push({
          type: 'duplicate_link',
          ruleLevel: '严重',
          message: '索引文件 ' + idxRel + ' 中存在多个目录项链接至同一个md文件 ' + target +
            '（首次出现在第 ' + firstLine + ' 行，本处为第 ' + occ.line + ' 行重复出现）',
          line: occ.line,
          filePath: path.join(this.repoRoot, idxRel),
          snippet: content.split('\n')[occ.line - 1] || '',
          suggestion: this.suggestions.duplicate_link
        });
      }
    }
  }

  /**
   * 检查目录树深度：条目所在层级按目录树深度计算——顶层条目为第 1 级，缩进子项逐级 +1；
   * <a name="sub_menu"></a> 标识表示该条目为子目录，须递归展开其链接的目录文件统计层级
   * （子文件顶层条目 = 链接条目层级 + 1），层级跨文件延续，超过 5 级报提示。
   * @param {string} idxRel 索引文件仓库相对路径
   * @param {string} content 索引文件内容
   */
  checkNestingDepth(idxRel, content) {
    const visited = new Set([path.resolve(this.repoRoot, idxRel)]);
    this.walkNesting(idxRel, content, 0, visited, idxRel, null);
  }

  /**
   * 递归检查单个目录文件的条目层级
   * @param {string} idxRel 当前目录文件仓库相对路径（远端文件时为其 URL，仅用于链路描述）
   * @param {string} content 当前文件内容
   * @param {number} base 链接进当前文件的条目层级（根索引为 0）
   * @param {Set<string>} visited 已访问文件标识集合（本地绝对路径或远端 URL，防环）
   * @param {string} chainPath 链路描述
   * @param {object|null} remoteCtx 远端文件上下文（null 表示本地文件）：{ url: 当前文件 URL }
   */
  walkNesting(idxRel, content, base, visited, chainPath, remoteCtx) {
    const lines = content.split('\n');
    const flags = scope.codeBlockFlags(lines);
    // tier = 缩进层级（文件内顶层为 0），条目层级 = base + tier + 1
    const stack = [];
    let maxLevel = base;
    const errFile = remoteCtx ? remoteCtx.url : path.join(this.repoRoot, idxRel);
    for (let i = 0; i < lines.length; i++) {
      if (flags[i]) {
        continue;
      }
      const item = lines[i].match(/^(\s*)[-*+]\s+(.*)$/);
      if (!item) {
        continue;
      }
      const indent = item[1].replace(/\t/g, '  ').length;
      const isSub = /name="sub_menu"/.test(item[2]);
      while (stack.length > 0 && stack[stack.length - 1].indent >= indent) {
        stack.pop();
      }
      const level = base + stack.length + 1;
      if (level > maxLevel) {
        maxLevel = level;
      }
      if (level > 5) {
        this.errors.push({
          type: 'nesting_over_depth',
          ruleLevel: '提示',
          message: '目录条目位于第 ' + level + ' 级，超过 5 级上限（层级按目录树深度跨文件累计，链路 ' + chainPath + '）',
          line: i + 1,
          filePath: errFile,
          snippet: lines[i].trim(),
          suggestion: this.suggestions.nesting_over_depth
        });
      }
      stack.push({ indent: indent, level: level });
      // sub_menu 标识表示该条目为子目录：递归展开其链接的目录文件，层级跨文件延续；
      // 未标记条目视为内容页，不展开
      if (!isSub) {
        continue;
      }
      const linkM = item[2].match(/\]\(\s*([^)\s]+?\.md)(?:#[^)]*)?\s*\)/);
      if (!linkM) {
        continue;
      }
      let targetRel = linkM[1].split('#')[0];
      let childContent = null;
      let childKey = null;       // visited 标识与链路/挂载提示中的目标描述
      let childIdxRel = null;    // 本地子文件的仓库相对路径（远端子文件为 null）
      let childRemoteCtx = null; // 子文件为远端文件时非 null：{ url: 子文件 URL }
      if (/^https?:\/\//.test(targetRel)) {
        // 跨仓子目录：经 raw 地址拉取远端目录文件继续追溯（拉取失败跳过该分支，不产出误报）
        const cached = scope.fetchRemoteText(targetRel);
        if (!cached) {
          console.error('[WARN] 跨仓目录文件拉取失败，跳过该分支的层级追溯: ' + targetRel);
          continue;
        }
        childContent = fs.readFileSync(cached, 'utf8');
        childKey = targetRel;
        childRemoteCtx = { url: targetRel };
      } else if (remoteCtx) {
        // 远端文件内的相对链接：按 URL 语义解析（path.posix.normalize 会破坏 scheme 后的 //，不可用）
        let childUrl;
        try {
          childUrl = new URL(targetRel, remoteCtx.url).toString();
        } catch (e) {
          continue;
        }
        const cached = scope.fetchRemoteText(childUrl);
        if (!cached) {
          console.error('[WARN] 跨仓目录文件拉取失败，跳过该分支的层级追溯: ' + childUrl);
          continue;
        }
        childContent = fs.readFileSync(cached, 'utf8');
        childKey = childUrl;
        childRemoteCtx = { url: childUrl };
      } else {
        const curDir = path.posix.dirname(idxRel);
        const localRel = path.posix.normalize(targetRel.startsWith('/') ? targetRel.slice(1) : (curDir === '.' ? targetRel : curDir + '/' + targetRel));
        const targetAbs = path.resolve(this.repoRoot, localRel);
        if (!fs.existsSync(targetAbs)) {
          continue;
        }
        childContent = fs.readFileSync(targetAbs, 'utf8');
        childKey = targetAbs;
        childIdxRel = localRel;
      }
      if (visited.has(childKey)) {
        continue;
      }
      visited.add(childKey);
      const childBase = level; // 子目录文件顶层条目 = 链接条目层级 + 1
      const childRelArg = childRemoteCtx ? childKey : childIdxRel;
      const subtreeMax = this.walkNesting(childRelArg, childContent, childBase, visited, chainPath + ' -> ' + childKey, childRemoteCtx);
      // 挂载点提示：仅对根索引（base==0）的挂载条目同步报一条，避免链路上重复刷屏
      if (base === 0 && subtreeMax > 5 && level <= 5) {
        this.errors.push({
          type: 'mount_depth_overflow',
          ruleLevel: '提示',
          message: '该子目录条目挂载的目录文件（' + childKey + '）内嵌套层级达 ' + subtreeMax +
            ' 级，超过 5 级上限（层级按目录树深度跨文件累计）',
          line: i + 1,
          filePath: errFile,
          snippet: lines[i].trim(),
          suggestion: '该子目录挂载位置或其内部层级导致目录树深度超限，请调整挂载结构或压缩子目录内层级'
        });
      }
    }
    return maxLevel;
  }

  writeResults() {
    const results = this.formatResults();
    // 无论是否有问题都落盘：零问题时写入 []（或保持既有内容），
    // 保证"检查成功"与"结果文件存在"一致，聚合方不至将清洁文档误判为 skipped
    const parentDir = path.dirname(this.totalJsonPath);
    if (!fs.existsSync(parentDir)) {
      fs.mkdirSync(parentDir, { recursive: true });
    }
    let existingResults = [];
    if (fs.existsSync(this.totalJsonPath)) {
      const fileContent = fs.readFileSync(this.totalJsonPath, 'utf8').trim();
      if (fileContent) {
        try {
          existingResults = JSON.parse(fileContent);
        } catch (e) {
          existingResults = [];
        }
      }
    }
    fs.writeFileSync(this.totalJsonPath, JSON.stringify([...existingResults, ...results], null, 2), 'utf8');
  }

  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.repoRoot;
      const fileName = path.basename(filePath);
      // 远端文件错误以 URL 定位，不做 path.resolve（避免破坏 scheme 后的 //）
      const absolutePath = /^https?:\/\//.test(filePath) ? filePath : path.resolve(filePath);
      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '索引文件规范检查',
        snippet: (error.snippet || '').trim(),
        description: error.message,
        rule_level: error.ruleLevel,
        file_name: fileName,
        line_number: error.line.toString(),
        location: String(absolutePath).replace(/\\/g, '/') + ':' + error.line,
        suggestion: error.suggestion || this.suggestions[error.type]
      };
    });
  }

  printReport() {
    if (!this.scopeAvailable) {
      console.log('⚠️ 索引文件规范检查跳过（无法确定索引文件范围）');
      return;
    }
    if (this.errors.length === 0) {
      console.log('✅ 索引文件规范检查通过，没有发现错误！');
      return;
    }
    console.log('❌ 发现 ' + this.errors.length + ' 个索引文件规范问题：\n');
    this.errors.forEach(error => {
      console.log('  [' + error.ruleLevel + '][' + path.basename(error.filePath) + ':' + error.line + '] ' + error.message);
      console.log('    建议: ' + error.suggestion);
    });
    console.log('\n结果已写入: ' + this.totalJsonPath);
  }
}

function parseArgs(argv) {
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    positional.push(argv[i]);
  }
  return { positional: positional, options: {} };
}

function main() {
  const { positional, options } = parseArgs(process.argv.slice(2));
  if (positional.length < 2) {
    console.log('用法: node index_file_checker.js <仓库根目录> <结果JSON绝对路径>');
    console.log('示例: node index_file_checker.js . ./output/total_result.json');
    process.exit(1);
  }

  const repoRoot = path.resolve(path.normalize(positional[0]));
  const totalJsonPath = path.resolve(path.normalize(positional[1]));

  if (!fs.existsSync(repoRoot)) {
    console.log('错误: 仓库根目录 ' + positional[0] + ' 不存在');
    process.exit(1);
  }

  const parentDir = path.dirname(totalJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const checker = new IndexFileChecker(repoRoot, totalJsonPath);
  checker.check();
  checker.writeResults();
  checker.printReport();

  if (checker.errors.length > 0) {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { IndexFileChecker };
