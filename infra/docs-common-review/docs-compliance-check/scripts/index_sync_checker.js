// SPDX-License-Identifier: CANN-2.0
/**
 * IndexSyncChecker - 产品文档增删文件时索引文件同步修改检查器
 *
 * 规则：对于产品文档（判定依据：文件被 specification/comterms.md 中链接的索引文件直接链接）：
 * - 删除某文件：须同步修改链接该文件的索引文件（删除对应目录项）；
 * - 新增某文件：若其所在目录下同类文档属于产品文档范围，须同步将该文件加入索引文件。
 *
 * 变更范围来自 git diff：git diff --name-status <base> HEAD（--base 缺省为 HEAD~1，
 * PR 检视场景建议传目标分支远端 ref，如 origin/master）。
 *
 * 用法：node index_sync_checker.js <仓库根目录> <结果JSON绝对路径> [--base <git-ref>]
 * 参考：docs-compliance-check/scripts/caption_num_checker.js (脚本骨架对齐)
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const scope = require('./product_scope.js');

class IndexSyncChecker {
  /**
   * @param {string} repoRoot     仓库根目录
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   * @param {string} baseRef      git diff 基准 ref（缺省 HEAD~1）
   */
  constructor(repoRoot, totalJsonPath, baseRef) {
    this.repoRoot = path.resolve(repoRoot);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.baseRef = baseRef || 'HEAD~1';
    this.errors = [];
    this.status = 'ok';
    this.failureMessage = '';
    this.scopeAvailable = false;
    this.indexFiles = [];
    this.suggestions = {
      index_not_updated_on_delete: '删除产品文档时须同步删除索引文件中对应的目录项',
      index_not_updated_on_add: '新增产品文档时须同步在索引文件中添加对应目录项'
    };
    const comterms = scope.locateComterms(this.repoRoot);
    if (comterms) {
      const indexRefs = scope.parseComtermsIndexes(comterms);
      this.indexFiles = scope.resolveLocalIndexFiles(indexRefs, this.repoRoot);
      this.scopeAvailable = this.indexFiles.length > 0;
    }
  }

  /**
   * 获取 git diff 变更文件列表
   * @returns {{added: string[], deleted: string[]} | null} 失败时返回 null（status 置为 failed）
   */
  getChangedFiles() {
    let out;
    try {
      // execFileSync 数组传参，不经 shell（防注入）；失败按显式失败语义处理而非崩溃/假通过
      out = execFileSync('git', ['diff', '--name-status', this.baseRef, 'HEAD'], {
        cwd: this.repoRoot, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024
      });
    } catch (e) {
      this.diffError = 'git diff ' + this.baseRef + '...HEAD 失败（浅克隆/base ref 不存在或未 fetch？）: ' + String(e.message).split('\n')[0];
      console.error('[WARN] ' + this.diffError + '，索引同步检查判定为执行失败');
      return null;
    }
    const added = [];
    const deleted = [];
    for (const line of out.split('\n')) {
      const m = line.trim().match(/^([ADR])\S*\s+(.+?)(?:\s+(.+))?$/);
      if (!m) {
        continue;
      }
      const status = m[1];
      if (status === 'A') {
        added.push(m[2].split('\\').join('/'));
      } else if (status === 'D') {
        deleted.push(m[2].split('\\').join('/'));
      } else if (status === 'R') {
        // 重命名视为删除旧文件 + 新增新文件
        deleted.push(m[2].split('\\').join('/'));
        if (m[3]) {
          added.push(m[3].split('\\').join('/'));
        }
      }
    }
    return { added: added, deleted: deleted };
  }

  /**
   * 收集 HEAD 状态下所有产品索引文件中对目标文件的链接
   * @param {string} targetRel 仓库相对路径
   * @returns {Array<{index: string, line: number}>}
   */
  headLinksTo(targetRel) {
    const refs = [];
    for (const idxAbs of this.indexFiles) {
      const idxRel = path.relative(this.repoRoot, idxAbs).split('\\').join('/');
      for (const link of scope.extractMdLinks(scope.readAtRef(this.repoRoot, idxRel, null) || '', idxRel)) {
        if (link.target === targetRel) {
          refs.push({ index: idxRel, line: link.line });
        }
      }
    }
    return refs;
  }

  check() {
    if (!this.scopeAvailable) {
      this.status = 'skipped';
      console.error('[WARN] 未找到 specification/comterms.md 或其中未链接本仓索引文件，无法判定产品文档范围，索引同步检查跳过');
      return;
    }
    const changed = this.getChangedFiles();
    if (changed === null) {
      // diff 失败属执行失败而非通过：显式落盘失败状态并按门禁非零退出
      this.status = 'failed';
      this.failureMessage = this.diffError || '';
      return;
    }
    const { added, deleted } = changed;

    // 删除检查：base 状态下的产品文档被删除后，索引文件仍链接该文件
    const baseDocSet = scope.buildProductDocSet(this.repoRoot, this.indexFiles, this.baseRef);
    for (const rel of deleted) {
      if (!baseDocSet.has(rel)) {
        continue;
      }
      const remaining = this.headLinksTo(rel);
      for (const ref of remaining) {
        this.errors.push({
          type: 'index_not_updated_on_delete',
          message: '产品文档 ' + rel + ' 已删除，但索引文件 ' + ref.index + '（第 ' + ref.line + ' 行）仍链接该文件，索引未同步修改',
          line: ref.line,
          filePath: path.join(this.repoRoot, ref.index),
          snippet: (scope.readAtRef(this.repoRoot, ref.index, null) || '').split('\n')[ref.line - 1] || '',
          suggestion: '请在索引文件 ' + ref.index + ' 中删除指向 ' + rel + ' 的目录项'
        });
      }
    }

    // 新增检查：所在目录同类文档属于产品文档范围时，新增文件须被索引链接
    const headDocSet = scope.buildProductDocSet(this.repoRoot, this.indexFiles, null);
    const indexRelSet = new Set(this.indexFiles.map(p => path.relative(this.repoRoot, p).split('\\').join('/')));
    for (const rel of added) {
      if (headDocSet.has(rel) || indexRelSet.has(rel) || !rel.endsWith('.md')) {
        continue;
      }
      const dir = path.posix.dirname(rel);
      const siblingIsProductDoc = Array.from(headDocSet.keys()).some(target => path.posix.dirname(target) === dir);
      if (!siblingIsProductDoc) {
        continue;
      }
      const siblingIndex = Array.from(headDocSet.entries())
        .find(([target]) => path.posix.dirname(target) === dir)[1][0];
      this.errors.push({
        type: 'index_not_updated_on_add',
        message: '新增文件 ' + rel + ' 所在目录 ' + dir + ' 下的文档属于产品文档范围（由索引 ' +
          siblingIndex.index + ' 链接），但该文件未被任何产品索引文件链接，索引未同步修改',
        line: siblingIndex.line,
        filePath: path.join(this.repoRoot, siblingIndex.index),
        snippet: '',
        suggestion: '请在索引文件 ' + siblingIndex.index + ' 中按目录层级为 ' + rel + ' 添加目录项'
      });
    }
  }

  writeResults() {
    const results = this.formatResults();
    // 执行失败时落盘显式失败条目，聚合方不会将失败误判为通过/跳过
    if (this.status === 'failed') {
      results.push({
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '索引文件同步检查',
        snippet: '',
        description: '索引同步检查执行失败：' + this.failureMessage + '。变更范围不可得，本步骤未实际执行。',
        rule_level: '严重',
        file_name: path.basename(this.repoRoot),
        line_number: '0',
        location: this.repoRoot.replace(/\\/g, '/'),
        suggestion: '请显式传 --base 目标分支远端 ref（如 origin/master），或修正仓库克隆深度后重试'
      });
    }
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
      const absolutePath = path.resolve(filePath);
      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '索引文件同步检查',
        snippet: (error.snippet || '').trim(),
        description: error.message,
        rule_level: '严重',
        file_name: fileName,
        line_number: error.line.toString(),
        location: absolutePath.replace(/\\/g, '/') + ':' + error.line,
        suggestion: error.suggestion || this.suggestions[error.type]
      };
    });
  }

  printReport() {
    if (this.status === 'failed') {
      console.log('❌ 索引同步检查执行失败：' + this.failureMessage);
      console.log('\n失败状态已写入: ' + this.totalJsonPath);
      return;
    }
    if (!this.scopeAvailable) {
      console.log('⚠️ 索引同步检查跳过（无法判定产品文档范围）');
      return;
    }
    if (this.errors.length === 0) {
      console.log('✅ 索引文件同步检查通过，没有发现错误！');
      return;
    }
    console.log('❌ 发现 ' + this.errors.length + ' 个索引未同步问题：\n');
    this.errors.forEach(error => {
      console.log('  [' + path.basename(error.filePath) + ':' + error.line + '] ' + error.message);
      console.log('    建议: ' + error.suggestion);
    });
    console.log('\n结果已写入: ' + this.totalJsonPath);
  }
}

function parseArgs(argv) {
  const positional = [];
  const options = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--base') {
      options.base = argv[++i];
    } else {
      positional.push(arg);
    }
  }
  return { positional: positional, options: options };
}

function main() {
  const { positional, options } = parseArgs(process.argv.slice(2));
  if (positional.length < 2) {
    console.log('用法: node index_sync_checker.js <仓库根目录> <结果JSON绝对路径> [--base <git-ref>]');
    console.log('示例: node index_sync_checker.js . ./output/total_result.json --base origin/master');
    process.exit(1);
  }

  const repoRoot = path.resolve(path.normalize(positional[0]));
  const totalJsonPath = path.resolve(path.normalize(positional[1]));

  if (!fs.existsSync(path.join(repoRoot, '.git'))) {
    console.log('错误: ' + repoRoot + ' 不是 git 仓库根目录');
    process.exit(1);
  }

  const parentDir = path.dirname(totalJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const checker = new IndexSyncChecker(repoRoot, totalJsonPath, options.base);
  checker.check();
  checker.writeResults();
  checker.printReport();

  if (checker.errors.length > 0 || checker.status === 'failed') {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { IndexSyncChecker };
