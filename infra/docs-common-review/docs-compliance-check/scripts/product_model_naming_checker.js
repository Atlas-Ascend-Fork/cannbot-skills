// SPDX-License-Identifier: CANN-2.0
/**
 * ProductModelNamingChecker - 产品型号命名合规检查器
 *
 * 规则（cann/docs specification/document_writing_specs.md "产品型号命名规范"）：
 * 文档中出现的产品型号须使用规范命名全称（见 references/npus.json canonical 列表），
 * 不允许使用任何变体，如：Ascend 950、950PR系列、Ascend 950PR、Atlas A3系列、A2系列产品、
 * Ascend950（无空格）、950PR & 950DT（&两侧加空格）、Ascend 950PR/950DT系列产品 等。
 *
 * 扫描策略：先移除规范命名全文（严格形式），再以宽松检测器捕获残留的产品型号类 token，
 * 残留即变体；围栏代码块、HTML 注释（含 npu 标签）、行内代码、链接 URL 不参与扫描。
 *
 * 用法：node product_model_naming_checker.js <md文件或目录绝对路径> <结果JSON绝对路径>
 * 参考：docs-compliance-check/scripts/caption_num_checker.js (脚本骨架对齐)
 */
const fs = require('fs');
const path = require('path');
const scope = require('./product_scope.js');

class ProductModelNamingChecker {
  /**
   * @param {string} inputPath     Markdown 文件/文件夹路径
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   */
  constructor(inputPath, totalJsonPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.config = scope.loadProductModelConfig();
    this.errors = [];
    this.excludeList = [];
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.suggestions = {
      model_variant: '文档中的产品型号须使用规范命名全称，不允许使用任何变体'
    };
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

    this.errors = [];
    mdFiles.forEach(filePath => this.checkNaming(filePath));
    this.writeResults();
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
   * 对单个文件执行产品型号命名检查
   * @param {string} filePath
   */
  checkNaming(filePath) {
    let content;
    try {
      content = fs.readFileSync(filePath, 'utf8');
    } catch (e) {
      return; // 单文件读取失败，跳过该文件继续检查
    }
    const lines = content.split('\n');
    const masked = scope.maskProtectedRegions(lines);

    // 逐行定位变体（保持行号与行内多命中独立报告）
    for (let i = 0; i < lines.length; i++) {
      if (!masked[i]) {
        continue;
      }
      const hits = scope.scanModelVariants(masked[i], this.config);
      for (const hit of hits) {
        this.errors.push({
          line: i + 1,
          filePath: filePath,
          snippet: lines[i].trim(),
          matchText: hit.match,
          message: '产品型号命名不合规："' + hit.match + '" 不是规范命名，' +
            '产品型号须使用规范全称且不允许使用任何变体（如 Ascend 950、950PR系列、Ascend 950PR、' +
            'Atlas A3系列、A2系列产品、Ascend950、950PR & 950DT、Ascend 950PR/950DT系列产品 等）',
          suggestion: hit.suggestion
        });
      }
    }
  }

  /**
   * 结果汇总输出 — 仅当发现问题时合并追加到总JSON文件（与既有脚本约定一致）
   */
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
        rule_name: '产品型号命名合规检查',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: absolutePath.replace(/\\/g, '/') + ':' + error.line,
        suggestion: error.suggestion || this.suggestions.model_variant
      };
    });
  }

  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 产品型号命名合规检查通过，没有发现错误！');
      return;
    }
    console.log('❌ 发现 ' + this.errors.length + ' 个产品型号命名不合规问题：\n');
    this.errors.forEach(error => {
      console.log('  [' + path.basename(error.filePath) + ':' + error.line + '] ' + error.message);
      console.log('    命中: ' + error.matchText);
      console.log('    建议: ' + error.suggestion);
    });
    console.log('\n结果已写入: ' + this.totalJsonPath);
  }
}

function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.log('用法: node product_model_naming_checker.js <md文件或目录绝对路径> <结果JSON绝对路径>');
    console.log('示例: node product_model_naming_checker.js ./README.md ./output/total_result.json');
    process.exit(1);
  }

  const inputPath = args[0];
  const totalJsonPath = args[1];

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

  const checker = new ProductModelNamingChecker(normalizedInput, normalizedJsonPath);
  checker.checkFile();
  checker.printReport();

  if (checker.errors.length > 0) {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { ProductModelNamingChecker };
