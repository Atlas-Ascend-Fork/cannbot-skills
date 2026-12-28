// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { writeOk, writeError } = require('./intermediate_writer');

/**
 * CatalogNumChecker - 章节规范检查器
 *
 * 检查 Markdown 文档内容中标题层级、标题序号与空章节问题：
 * 1. 标题层级不超过 4 层（即最多 ####）：
 *    出现 #####（5级）、######（6级）标题为违规
 * 2. 标题手工序号检查（依据《文档写作规范》"标题"：标题中不能手工添加序号）：
 *    如 "## 1. 安装CANN" 应改为 "## 安装CANN"、"## 1、安装" 应去掉 "1、"、
 *    "### 2.1.3 概述" 应去掉 "2.1.3"
 * 3. 空章节检查：章节标题下无任何内容且无子章节判定为空章节（仅有子章节的
 *    容器型章节不算空章节；代码块计为内容，HTML 注释不计为内容）
 *
 * 参考：markdown-punctuation-quality-checker/scripts/path_checker.js (PathChecker)
 */
class CatalogNumChecker {
  /**
   * @param {string} inputPath    Markdown 文件/文件夹路径
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   */
  constructor(inputPath, totalJsonPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
    this.suggestions = {
      heading_level_exceeded: '文档内目录层级不能超过4层',
      heading_manual_numbering: '标题中不能手工添加序号，请删除序号（如将"## 1. 安装CANN"改为"## 安装CANN"）',
      empty_section: '章节内容不能为空，请补充章节内容，或删除该空章节标题（仅有子章节的容器型章节不算空章节）'
    };
  }

  /**
   * 主入口：执行完整检查流程
   * 对应 delta-spec.md 4.2.1 执行流程步骤1-8
   * @returns {Array} 检查结果数组
   */
  checkFile() {
    // 步骤3-4: 路径类型识别与文件收集
    let mdFiles = [];
    const stat = fs.statSync(this.inputPath);
    if (stat.isFile()) {
      mdFiles = [this.inputPath];
    } else if (stat.isDirectory()) {
      mdFiles = this.getMdFiles(this.inputPath);
      this.loadExcludeList();
      // 按文件名排除白名单文件
      mdFiles = mdFiles.filter(filePath => {
        const fileName = path.basename(filePath);
        return !this.excludeList.includes(fileName);
      });
    }

    // 步骤5: 逐文件检查
    this.errors = [];
    mdFiles.forEach(filePath => {
      this.checkCatalogNum(filePath);
    });

    // 步骤6: 结果落盘 — 单写者中间文件（状态信封＋原子发布）
    // 零检出也写入 findings:[]，"文件存在"即"检查完成"；异常感知由合并器基于文件系统事实执行
    const results = this.formatResults();
    writeOk(this.totalJsonPath, 'section_checker', results);

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 参考：path_checker.js getMdFiles
   * @param {string} dirPath
   * @returns {string[]}
   */
  getMdFiles(dirPath) {
    const mdFiles = [];
    const entries = fs.readdirSync(dirPath, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = path.join(dirPath, entry.name);
      if (entry.isDirectory()) {
        mdFiles.push(...this.getMdFiles(fullPath));
      } else if (entry.isFile() && entry.name.endsWith('.md')) {
        mdFiles.push(path.resolve(fullPath));
      }
    }
    return mdFiles;
  }

  /**
   * 加载排除文件列表
   * 读取 assets/exclude-files.json，异常时跳过排除逻辑
   */
  loadExcludeList() {
    const excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    try {
      if (fs.existsSync(excludeFilePath)) {
        this.excludeList = JSON.parse(fs.readFileSync(excludeFilePath, 'utf8'));
      }
    } catch (e) {
      // exclude-files.json 不存在或格式错误，跳过排除逻辑
      this.excludeList = [];
    }
  }

  /**
   * 对单个文件执行标题层级检查
   * 读取文件内容，识别代码段状态（``` 围栏），对非代码段内容逐行执行 checkHeadingLevel
   * @param {string} filePath
   */
  checkCatalogNum(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');

      let inCodeBlock = false;

      lines.forEach((line, lineNum) => {
        // 检测代码段围栏标记（``` 或 ~~~）
        const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/);
        if (fenceMatch) {
          inCodeBlock = !inCodeBlock;
          return;
        }

        // 代码段内的 # 内容跳过检查
        if (inCodeBlock) {
          return;
        }

        this.checkHeadingLevel(line, lineNum + 1, filePath);
      });

      // 空章节检查（独立状态机：识别代码块、HTML 注释与子章节）
      this.checkEmptySections(lines, filePath);
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查
    }
  }

  /**
   * 检查标题行层级与手工序号
   * 检测行是否为 ATX 标题（行首最多3个空格 + # + 空格），统计 # 数量，若超过4则记录问题（层级规则）；
   * 标题文本以序号开头（如 "## 1. 安装"、"## 1、安装"、"### 2.1.3 概述"）则记录手工序号问题
   * 对应 delta-spec.md 4.3 标题层级检查规则 + Scenario 1-4, 12-14
   * @param {string} line
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkHeadingLevel(line, lineNum, filePath) {
    // 识别 ATX 标题：行首最多3个空格，然后1-6个#，然后空格或行尾
    // 参考 CommonMark 规范：https://spec.commonmark.org/0.30/#atx-headings
    const headingRe = /^ {0,3}(#{1,6})(\s|$)/;
    const match = line.match(headingRe);
    if (!match) {
      return;
    }

    const hashCount = match[1].length;

    // 层级超过4层（即 ##### 或 ######）为违规
    if (hashCount > 4) {
      this.errors.push({
        type: 'heading_level_exceeded',
        message: `目录层级超过4层，最多允许4级（####）`,
        line: lineNum,
        filePath: filePath,
        headingSnippet: line.trim()
      });
    }

    // 标题手工序号检查：依据《文档写作规范》"标题"——标题中不能手工添加序号
    // 匹配序号形式：数字+点（1.）、数字+顿号（1、）、数字+全角点（1．）、多级序号（2.1.3）
    const manualNumberingRe = /^ {0,3}#{1,6}\s+\d+((\.\d+)+|[\.、．])/;
    if (manualNumberingRe.test(line)) {
      this.errors.push({
        type: 'heading_manual_numbering',
        message: '标题"' + line.trim() + '"手工添加了序号，请删除标题开头的序号',
        line: lineNum,
        filePath: filePath,
        headingSnippet: line.trim()
      });
    }
  }

  /**
   * 空章节检查：章节标题下无任何内容且无子章节判定为空章节
   * 判定口径：
   * - 章节区域 = 标题行之后，至下一个任意级别标题（代码块外的标题）或文件末尾
   * - 区域内存在可见内容（正文/列表/表格/代码块/图片等非空行）→ 非空
   * - 区域内出现更深级别标题（子章节）→ 容器型章节，非空
   * - HTML 注释（含产品 npu 标签）不计为可见内容；代码块整体计为内容
   * - 代码块内的 # 行不识别为标题
   * @param {string[]} lines  文件全部行
   * @param {string} filePath
   */
  checkEmptySections(lines, filePath) {
    const headingRe = /^ {0,3}(#{1,6})(\s|$)/;
    let inCodeBlock = false;
    let codeFence = null;
    let inHtmlComment = false;
    let current = null; // 当前未闭合章节：{ line, level, snippet, hasContent, hasChild }

    const finalizeSection = (section) => {
      if (section && !section.hasContent && !section.hasChild) {
        this.errors.push({
          type: 'empty_section',
          message: '章节"' + section.snippet + '"内容为空：标题下无任何内容且无子章节',
          line: section.line,
          filePath: filePath,
          headingSnippet: section.snippet
        });
      }
    };

    lines.forEach((line, index) => {
      const trimmed = line.trim();

      // 代码块内：仅识别闭合围栏（字符类型一致且长度不小于开始标记），其余行为内容（开始围栏已标记）
      if (inCodeBlock) {
        const closeMatch = trimmed.match(/^(`{3,}|~{3,})/);
        if (closeMatch && closeMatch[1][0] === codeFence[0] && closeMatch[1].length >= codeFence.length) {
          inCodeBlock = false;
          codeFence = null;
        }
        return;
      }

      // 代码块开始围栏：计为当前章节的内容
      const fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
      if (fenceMatch && !inHtmlComment) {
        inCodeBlock = true;
        codeFence = fenceMatch[1];
        if (current) current.hasContent = true;
        return;
      }

      // HTML 注释不计为可见内容（含产品 npu 标签），跨行注释跟踪其开闭
      if (inHtmlComment) {
        if (trimmed.includes('-->')) {
          inHtmlComment = false;
          const tail = trimmed.split('-->').pop().trim();
          if (tail && current) current.hasContent = true;
        }
        return;
      }
      if (trimmed.startsWith('<!--')) {
        const endIdx = trimmed.indexOf('-->');
        if (endIdx === -1) {
          inHtmlComment = true;
        } else {
          const tail = trimmed.slice(endIdx + 3).trim();
          if (tail && current) current.hasContent = true;
        }
        return;
      }

      // 空行不构成内容
      if (trimmed === '') return;

      // 标题：关闭上一个章节（更深级别标记为容器型章节），开启新章节
      const match = line.match(headingRe);
      if (match) {
        if (current) {
          if (match[1].length > current.level) current.hasChild = true;
          finalizeSection(current);
        }
        current = { line: index + 1, level: match[1].length, snippet: trimmed, hasContent: false, hasChild: false };
        return;
      }

      // 可见内容
      if (current) current.hasContent = true;
    });

    finalizeSection(current);
  }

  /**
   * 格式化输出结果
   * 对应 delta-spec.md 4.2.1 输出格式
   * 参考：path_checker.js formatResults
   * @returns {Array}
   */
  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const location = `${absolutePath.replace(/\\/g, "/")}:${error.line}`;
      // 层级与手工序号统一归 "章节规范"（对应 references/rules.md 第 2 节）

      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '章节规范',
        snippet: error.headingSnippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '请检查标题层级是否超过4层'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md 6.1.7 日志设计
   * 参考：path_checker.js printReport
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 目录层级检查通过，没有发现错误！');
      return;
    }

    console.log(`❌ 发现 ${this.errors.length} 个错误：\n`);

    const groupedErrors = {};
    this.errors.forEach(error => {
      if (!groupedErrors[error.type]) {
        groupedErrors[error.type] = [];
      }
      groupedErrors[error.type].push(error);
    });

    Object.keys(groupedErrors).forEach(type => {
      console.log(`【${type}】`);
      groupedErrors[type].forEach(error => {
        const fileName = path.basename(error.filePath || this.inputPath);
        console.log(`  - ${fileName} 第 ${error.line} 行: ${error.message}`);
      });
      console.log('');
    });

    const resultFile = this.totalJsonPath;
    console.log(`检查结果已保存到: ${resultFile}`);
  }
}

/**
 * CLI 入口函数
 * 对应 delta-design.md 6.1.5 API接口设计
 * 调用方式：node section_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>
 */
function main() {
  const args = process.argv.slice(2);

  if (args.length < 2) {
    console.log('使用方法: node section_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>');
    console.log('示例: node section_checker.js ./docs ./output/total_result.json');
    console.log('示例: node section_checker.js ./README.md ./output/total_result.json');
    process.exit(1);
  }

  const inputPath = args[0];
  const totalJsonPath = args[1];

  // G.NOD.02: 规范化路径，防范目录遍历
  const normalizedInput = path.resolve(path.normalize(inputPath));
  const normalizedJsonPath = path.resolve(path.normalize(totalJsonPath));

  // G.NOD.02: 校验规范化后路径不含 .. 防止目录遍历
  if (normalizedInput.includes('..') || normalizedJsonPath.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }

  // 步骤1: 参数校验 - 输入路径必须存在
  if (!fs.existsSync(normalizedInput)) {
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  // 确保总JSON文件的父目录存在
  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  try {
    const checker = new CatalogNumChecker(normalizedInput, normalizedJsonPath);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    writeError(normalizedJsonPath, 'section_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { CatalogNumChecker };
