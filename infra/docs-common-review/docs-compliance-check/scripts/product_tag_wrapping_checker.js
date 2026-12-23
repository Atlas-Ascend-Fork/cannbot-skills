// SPDX-License-Identifier: CANN-2.0
/**
 * ProductTagWrappingChecker - 产品定制点标签覆盖检查器
 *
 * 规则（cann/docs specification/document_writing_specs.md "产品标签使用规范"）：
 * 对于产品文档（判定依据：文件被 specification/comterms.md 中链接的索引文件直接链接），
 * 当内容提及某产品型号（即产品定制点）时，须使用 HTML 注释标签隔离产品差异：
 *   <!-- npu="950" id1 -->
 *   - 对于Ascend 950PR&950DT系列产品，xxx。
 *   <!-- end id1 -->
 *
 * 检查逻辑：在未被 npu 标签块覆盖的正文区域扫描产品型号提及（规范命名与变体均计入），
 * 检出即报告；以下区域豁免：
 * - "产品支持情况"章节（产品支持矩阵本身，非定制点）
 * - 围栏代码块、行内代码、HTML 注释（含 npu 标签行）、链接 URL
 *
 * 用法：node product_tag_wrapping_checker.js <md文件或目录绝对路径> <结果JSON绝对路径> <仓名>
 *       [--root <仓库根目录>]
 * 仓名用于 comterms.md 索引解析（与 tag_checker.js 一致）；comterms 自动解析（本仓
 * specification/comterms.md → cann/docs 远端分支匹配 → master 兜底），不可用时无法判定
 * 产品文档范围，子检查 A 跳过并在 stderr 提示；子检查 B（取值一致性，双向）不依赖 comterms，始终执行。
 * 参考：docs-compliance-check/scripts/caption_num_checker.js (脚本骨架对齐)
 */
const fs = require('fs');
const path = require('path');
const scope = require('./product_scope.js');

class ProductTagWrappingChecker {
  /**
   * @param {string} inputPath     Markdown 文件/文件夹路径
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   * @param {string} repoName      仓名（comterms.md 索引解析的匹配依据，优先于目录名推导）
   * @param {string|undefined} repoRoot 仓库根目录（默认取 inputPath 向上寻找 specification/comterms.md 的目录）
   */
  constructor(inputPath, totalJsonPath, repoName, repoRoot) {
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.repoName = repoName;
    this.config = scope.loadProductModelConfig();
    this.errors = [];
    this.excludeList = [];
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.productDocSet = null; // Map relPath -> [{index, line}]
    this.suggestions = {
      untagged_product_content: '产品定制点内容须使用 npu 产品标签包裹'
    };
    // 解析产品文档范围
    const root = repoRoot || this.findRepoRoot(this.inputPath);
    this.repoRoot = root;
    this.productScopeAvailable = false;
    if (root) {
      const comterms = scope.locateComterms(root);
      if (comterms) {
        const indexRefs = scope.parseComtermsIndexes(comterms);
        // 仓名以调用方显式传入的 repoName 为准（目录名仅兜底），与 tag_checker 口径一致
        const localIndexes = scope.resolveLocalIndexFiles(indexRefs, root, repoName);
        if (localIndexes.length > 0) {
          this.productDocSet = scope.buildProductDocSet(root, localIndexes, null);
          this.productScopeAvailable = true;
        } else {
          console.error('[WARN] comterms.md（' + comterms + '）中未链接仓名为 "' + repoName + '" 的索引文件，产品文档范围不可判定');
        }
      }
    }
  }

  /**
   * 从文件路径向上查找仓库根目录（以存在 specification/comterms.md 为准）
   * @param {string} filePath
   * @returns {string|null}
   */
  findRepoRoot(filePath) {
    let dir = path.dirname(path.resolve(filePath));
    for (let i = 0; i < 6; i++) {
      if (fs.existsSync(path.join(dir, 'specification', 'comterms.md'))) {
        return dir;
      }
      const parent = path.dirname(dir);
      if (parent === dir) {
        break;
      }
      dir = parent;
    }
    return null;
  }

  /**
   * 判断文件是否属于产品文档范围
   * @param {string} filePath
   * @returns {boolean}
   */
  isProductDoc(filePath) {
    if (!this.productScopeAvailable || !this.productDocSet) {
      return false;
    }
    const rel = path.relative(this.repoRoot, filePath).split('\\').join('/');
    return this.productDocSet.has(rel);
  }

  checkFile() {
    let mdFiles = [];
    const stat = fs.statSync(this.inputPath);
    if (stat.isFile()) {
      mdFiles = [this.inputPath];
    } else if (stat.isDirectory()) {
      mdFiles = scope.listMdFiles(this.inputPath);
      this.loadExcludeList();
      mdFiles = mdFiles.filter(filePath => !this.excludeList.includes(path.basename(filePath)));
    }

    if (!this.productScopeAvailable) {
      console.error('[WARN] 未找到 specification/comterms.md 或其中未链接本仓索引文件，产品文档范围不可判定');
    }

    this.errors = [];
    // 子检查 A：未打标覆盖（仅产品文档，依赖 comterms.md 产品范围判定）
    if (this.productScopeAvailable) {
      mdFiles.forEach(filePath => {
        if (this.isProductDoc(filePath)) {
          this.checkUntaggedCoverage(filePath);
        }
      });
    }
    // 子检查 B：取值一致性（全部文档，不依赖产品文档范围）
    mdFiles.forEach(filePath => this.checkTagValueConsistency(filePath));
    this.writeResults();
  }

  /**
   * 子检查 A：未打标覆盖检查（仅产品文档）——未打标正文提及产品型号报一般
   * @param {string} filePath
   */
  checkUntaggedCoverage(filePath) {
    let content;
    try {
      content = fs.readFileSync(filePath, 'utf8');
    } catch (e) {
      return;
    }
    const lines = content.split('\n');
    const masked = lines.map(l => l.replace(/\]\([^)\s]+(?:\s+"[^"]*")?\)/g, ']()'));
    const { insideTags } = scope.parseNpuTagSpans(lines);
    const codeFlags = scope.codeBlockFlags(lines);

    for (let i = 0; i < lines.length; i++) {
      if (insideTags.has(i) || !masked[i]) {
        continue;
      }
      const mentions = scope.scanModelMentions(masked[i], this.config);
      for (const mention of mentions) {
        const canonical = mention.canonical || this.canonicalOf(mention.match);
        const npu = canonical ? this.config.npu_mapping[canonical] : null;
        const npuHint = npu ? ('npu="' + npu + '"') : 'npu="<对应产品标签值>"';
        this.errors.push({
          level: '一般',
          ruleName: '产品标签覆盖检查',
          errorType: 'untagged_product_content',
          line: i + 1,
          filePath: filePath,
          snippet: lines[i].trim(),
          matchText: mention.match,
          message: '产品文档中未打标内容提及产品型号"' + mention.match + '"，属于产品定制点内容，须使用 npu 产品标签包裹（如 <!-- ' + npuHint + ' idX --> ... <!-- end idX -->）',
          suggestion: '在该内容前后增加产品标签块：\n<!-- ' + npuHint + ' idX -->\n' + lines[i].trim() + '\n<!-- end idX -->\n其中 idX 为文件内唯一ID'
        });
      }
    }
  }

  /**
   * 子检查 B：取值一致性检查（全部文档）——双向校验：
   * 正向：已打标块内产品提及对应的取值，须包含于最近一层标签的 npu 取值列表
   * （嵌套取最内层），缺失报严重；
   * 反向：标签取值列表中的每个取值，块内须有映射到该取值的产品型号提及（块内存在
   * 产品型号提及但该取值无对应型号时报一般），用于检出标签与型号不匹配（标签冗余取值）
   * @param {string} filePath
   */
  checkTagValueConsistency(filePath) {
    let content;
    try {
      content = fs.readFileSync(filePath, 'utf8');
    } catch (e) {
      return;
    }
    const lines = content.split('\n');
    const { npuByLine, closedBlocks } = scope.parseNpuTagSpans(lines);

    // 正向：块内型号 → 取值须包含于标签列表（原有逻辑）
    for (let i = 0; i < lines.length; i++) {
      if (!npuByLine.has(i)) {
        continue;
      }
      if (/<!--\s*npu\s*=|<!--\s*end\s/.test(lines[i])) {
        continue; // 标签标记行本身不扫描
      }
      const npuList = String(npuByLine.get(i)).split(',').map(s => s.trim()).filter(Boolean);
      const mentions = scope.scanModelMentions(lines[i], this.config);
      for (const mention of mentions) {
        const canonical = mention.canonical || this.canonicalOf(mention.match);
        const required = canonical ? this.config.npu_mapping[canonical] : null;
        if (!required || npuList.includes(required)) {
          continue;
        }
        this.errors.push({
          level: '严重',
          ruleName: '产品标签取值一致性检查',
          errorType: 'tag_value_mismatch',
          line: i + 1,
          filePath: filePath,
          snippet: lines[i].trim(),
          matchText: mention.match,
          message: '标签块 npu="' + npuByLine.get(i) + '" 未包含块内产品"' + mention.match +
            '"对应的取值"' + required + '"，按产品标签取值一致性要求须覆盖',
          suggestion: '将该取值补入最近一层标签：npu="' + npuByLine.get(i) + ',' + required +
            '"（idX 保持不变），或确认该产品行是否误写/应移出本标签块'
        });
      }
    }

    // 反向：标签取值 → 块内须有对应产品型号（新增，报一般）
    for (const blk of closedBlocks) {
      const npuList = String(blk.npu).split(',').map(s => s.trim()).filter(Boolean);
      if (npuList.length === 0) {
        continue;
      }
      const claimed = new Set();
      let hasMention = false;
      for (let j = blk.startLine; j <= blk.endLine; j++) {
        if (j === blk.startLine || j === blk.endLine) {
          continue; // 标签标记行本身不扫描
        }
        const mentions = scope.scanModelMentions(lines[j], this.config);
        for (const mention of mentions) {
          hasMention = true;
          const canonical = mention.canonical || this.canonicalOf(mention.match);
          const val = canonical ? this.config.npu_mapping[canonical] : null;
          if (val && npuList.includes(val)) {
            claimed.add(val);
          }
        }
      }
      if (!hasMention) {
        continue; // 块内无任何产品型号提及（如"支持"类通用块）→ 不判定，避免误报
      }
      const missing = npuList.filter(v => !claimed.has(v));
      for (const v of missing) {
        const names = this.namesForNpu(v);
        this.errors.push({
          level: '一般',
          ruleName: '产品标签取值一致性检查',
          errorType: 'tag_value_uncovered',
          line: blk.startLine + 1,
          filePath: filePath,
          snippet: lines[blk.startLine].trim(),
          matchText: 'npu="' + blk.npu + '"',
          message: '标签块取值"' + v + '"在块内无对应产品型号，标签取值与块内产品不匹配（id=' + blk.id +
            '，npu="' + blk.npu + '"' + (names ? ('；该取值映射的产品型号：' + names.join('、')) : '') + '）',
          suggestion: '若本标签块无需覆盖该取值对应产品，请从 npu 列表中移除该取值（如 npu="' +
            npuList.filter(x => x !== v).join(',') + '"）；若需覆盖，请在块内补充该取值对应产品型号的产品行'
        });
      }
    }
  }

  /**
   * 反查 npu_mapping：取值 → 映射到该取值的规范命名列表
   * @param {string} value npu 标签取值
   * @returns {string[]}
   */
  namesForNpu(value) {
    const names = [];
    for (const [canonical, val] of Object.entries(this.config.npu_mapping)) {
      const values = String(val).split(',').map(s => s.trim());
      if (values.includes(value)) {
        names.push(canonical);
      }
    }
    return names;
  }

  loadExcludeList() {
    try {
      if (fs.existsSync(this.excludeFilePath)) {
        this.excludeList = JSON.parse(fs.readFileSync(this.excludeFilePath, 'utf8'));
      }
    } catch (e) {
      this.excludeList = [];
    }
  }

  /**
   * 由变体文本推断最接近的规范命名
   * @param {string} variant
   * @returns {string|null}
   */
  canonicalOf(variant) {
    const hit = scope.scanModelVariants(variant, this.config);
    for (const h of hit) {
      const m = h.suggestion.match(/"([^"]+)"/);
      if (m && this.config.canonical.includes(m[1])) {
        return m[1];
      }
    }
    return null;
  }

  writeResults() {
    const results = this.formatResults();
    {
      // 零问题时也落盘（写入/保持 []），保证聚合方不将本检查误判为未执行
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
  }

  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: error.ruleName || '产品标签覆盖检查',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: error.level || '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: absolutePath.replace(/\\/g, '/') + ':' + error.line,
        suggestion: error.suggestion || this.suggestions.untagged_product_content
      };
    });
  }

  printReport() {
    if (!this.productScopeAvailable) {
      console.log('⚠️ 产品标签覆盖检查跳过（无法判定产品文档范围）');
      return;
    }
    if (this.errors.length === 0) {
      console.log('✅ 产品标签覆盖检查通过，没有发现错误！');
      return;
    }
    console.log('❌ 发现 ' + this.errors.length + ' 个产品定制点未打标问题：\n');
    this.errors.forEach(error => {
      console.log('  [' + path.basename(error.filePath) + ':' + error.line + '] ' + error.message.split('，')[0]);
      console.log('    命中: ' + error.matchText);
    });
    console.log('\n结果已写入: ' + this.totalJsonPath);
  }
}

function parseArgs(argv) {
  const positional = [];
  const options = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--root') {
      options.root = argv[++i];
    } else {
      positional.push(arg);
    }
  }
  return { positional: positional, options: options };
}

function main() {
  const { positional, options } = parseArgs(process.argv.slice(2));
  if (positional.length < 3) {
    console.log('用法: node product_tag_wrapping_checker.js <md文件或目录绝对路径> <结果JSON绝对路径> <仓名> [--root <仓库根目录>]');
    console.log('示例: node product_tag_wrapping_checker.js ./docs/zh/api ./output/total_result.json pypto --root .');
    process.exit(1);
  }

  const inputPath = positional[0];
  const totalJsonPath = positional[1];
  const repoName = positional[2];

  // G.NOD.02: 规范化路径，防范目录遍历
  const normalizedInput = path.resolve(path.normalize(inputPath));
  const normalizedJsonPath = path.resolve(path.normalize(totalJsonPath));

  if (normalizedInput.includes('..') || normalizedJsonPath.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }

  if (!fs.existsSync(normalizedInput)) {
    console.log('错误: 输入路径 ' + inputPath + ' 不存在');
    process.exit(1);
  }

  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const checker = new ProductTagWrappingChecker(
    normalizedInput, normalizedJsonPath, repoName, options.root);
  checker.checkFile();
  checker.printReport();

  if (checker.errors.length > 0) {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { ProductTagWrappingChecker };
