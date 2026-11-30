// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * FormulaChecker - 公式格式检查器
 *
 * 依据《文档写作规范》"内容元素规范·公式"：
 * 1. 行内公式：前后使用 $ 包裹
 * 2. 块级公式：前后使用 $$ 包裹，且 $$ 单独成行
 *
 * 检查规则：
 * 规则1（块级公式定界）：块级公式围栏行须为单独成行的 $$；
 *   公式块之外出现 $$（如单行 $$x$$、行内混写 $$）→ 报"$$ 须单独成行"
 * 规则2（块级公式闭合）：文件结束时公式块未闭合 → 报"$$ 未闭合"
 * 规则3（行内公式闭合）：疑似行内公式的 $ 未成对出现（数量为奇数且 $ 后内容
 *   具公式特征：紧跟字母/反斜杠/^/_，或数字后接字母）→ 报"$ 未成对"。
 *   仅在数量为奇数时报告（偶数个 $ 无法区分成对公式与两个货币符号，保守不报），
 *   货币符号 $100（后跟纯数字）不触发。
 *
 * 例外（不检查）：代码块（``` 围栏）、行内代码、Markdown 删除线（~~...~~）、
 * HTML 标签、Markdown 链接 URL、裸 URL、公式块内部内容行
 *
 * 参考：markdown-punctuation-quality-checker/scripts/miss_space_checker.js (MissSpaceChecker)
 *       docs-compliance-check/scripts/null_cell_checker.js (NullCellChecker，本技能脚本骨架对齐)
 */
class FormulaChecker {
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
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.suggestions = {
      block_not_alone: '块级公式的定界符 $$ 须单独成行，请将公式内容置于成对的 $$ 行之间',
      block_unclosed: '块级公式定界符 $$ 未闭合，请补充闭合的 $$ 行',
      inline_unclosed: '行内公式前后使用 $ 包裹，请补充闭合的 $'
    };
  }

  /**
   * 主入口：执行完整检查流程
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
      this.checkFormula(filePath);
    });

    // 步骤6: 结果汇总输出 — 仅当发现问题时合并追加到总JSON文件
    const results = this.formatResults();
    if (results.length > 0) {
      // 确保总JSON文件的父目录存在
      const parentDir = path.dirname(this.totalJsonPath);
      if (!fs.existsSync(parentDir)) {
        fs.mkdirSync(parentDir, { recursive: true });
      }

      // 读取总JSON文件：文件存在且非空 → 解析为数组；否则从空数组开始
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

      // 合并：追加本次检查结果
      const merged = [...existingResults, ...results];
      fs.writeFileSync(this.totalJsonPath, JSON.stringify(merged, null, 2), 'utf8');
    }

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 参考：miss_space_checker.js getMdFiles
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
    try {
      if (fs.existsSync(this.excludeFilePath)) {
        this.excludeList = JSON.parse(fs.readFileSync(this.excludeFilePath, 'utf8'));
      }
    } catch (e) {
      // exclude-files.json 不存在或格式错误，跳过排除逻辑
      this.excludeList = [];
    }
  }

  /**
   * 识别代码段状态
   * 遍历所有行，通过 ``` 标记切换代码段状态
   * 参考：miss_space_checker.js isInCodeBlock（DD-003 围栏标记状态机）
   * @param {string[]} lines
   * @returns {boolean[]} 每行是否在代码段内的布尔数组（与 lines 等长）
   */
  isInCodeBlock(lines) {
    const flags = new Array(lines.length).fill(false);
    let inCodeBlock = false;
    for (let i = 0; i < lines.length; i++) {
      const trimmed = lines[i].trim();
      if (trimmed.startsWith('```')) {
        inCodeBlock = !inCodeBlock;
        flags[i] = true; // 围栏标记行本身属于代码段
        continue;
      }
      flags[i] = inCodeBlock;
    }
    return flags;
  }

  /**
   * 移除行内代码段（反引号包裹内容）
   * @param {string} text
   * @returns {string}
   */
  extractInlineCode(text) {
    return text.replace(/`[^`]*`/g, '');
  }

  /**
   * 移除 Markdown 删除线 ~~text~~（含未闭合的 ~~ 序列）
   * @param {string} text
   * @returns {string}
   */
  extractStrikethrough(text) {
    let result = text.replace(/~~[\s\S]*?~~/g, '');
    result = result.replace(/~{2,}/g, '');
    return result;
  }

  /**
   * 移除 HTML 标签
   * @param {string} text
   * @returns {string}
   */
  extractHtmlTags(text) {
    return text.replace(/\/?[a-zA-Z][^>]*>/g, '');
  }

  /**
   * 移除 Markdown 链接 URL 和裸 URL（保留链接文本）
   * @param {string} text
   * @returns {string}
   */
  extractMarkdownLinks(text) {
    let result = text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
    result = result.replace(/https?:\/\/[^\s)"']+/g, '');
    return result;
  }

  /**
   * 对单个文件执行公式格式检查
   * 状态机：代码块（``` 围栏）与块级公式块（单独成行的 $$ 围栏）均整体跳过；
   * 公式块之外出现 $$ → 报定界符未单独成行；文件结束公式块未闭合 → 报未闭合；
   * 其余行执行行内公式 $ 成对检查
   * @param {string} filePath
   */
  checkFormula(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      const codeBlockFlags = this.isInCodeBlock(lines);

      let inFormulaBlock = false;
      let formulaOpenLine = 0;

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 跳过代码段（含围栏标记行）
        if (codeBlockFlags[index]) return;

        const trimmed = line.trim();

        // 规则2 状态机：单独成行的 $$ 为块级公式围栏
        if (trimmed === '$$') {
          if (!inFormulaBlock) {
            inFormulaBlock = true;
            formulaOpenLine = lineNum;
          } else {
            inFormulaBlock = false;
          }
          return;
        }

        // 公式块内部内容行：跳过
        if (inFormulaBlock) return;

        // 规则1：公式块之外出现 $$（如单行 $$x$$、行内混写）→ 定界符未单独成行
        // 先移除行内代码/删除线/HTML 标签/链接 URL，避免正文中以行内代码形式引用 `$$` 语法的误报
        const checkText = this.extractMarkdownLinks(this.extractHtmlTags(this.extractStrikethrough(this.extractInlineCode(line))));
        if (checkText.includes('$$')) {
          this.errors.push({
            type: 'block_not_alone',
            message: '块级公式定界符 $$ 须单独成行（行内混写 $$ 视为块级公式格式错误）',
            line: lineNum,
            filePath: filePath,
            snippet: trimmed
          });
          return;
        }

        // 规则3：行内公式 $ 成对检查
        this.checkInlineFormula(line, lineNum, filePath);
      });

      // 文件结束公式块未闭合
      if (inFormulaBlock) {
        this.errors.push({
          type: 'block_unclosed',
          message: '块级公式定界符 $$ 未闭合',
          line: formulaOpenLine,
          filePath: filePath,
          snippet: '$$'
        });
      }
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 规则3：行内公式闭合检查
   * 预处理（移除行内代码/删除线/HTML 标签/链接 URL）后统计单个 $ 的数量：
   * 数量为奇数且 $ 后内容具公式特征（紧跟字母/反斜杠/^/_，或数字后接字母）→ 报未成对。
   * 货币符号 $100（$ 后为纯数字）不触发；偶数个 $ 无法区分成对公式与货币，保守不报
   * @param {string} line
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkInlineFormula(line, lineNum, filePath) {
    let text = this.extractInlineCode(line);
    text = this.extractStrikethrough(text);
    text = this.extractHtmlTags(text);
    text = this.extractMarkdownLinks(text);

    // 公式特征：$ 紧跟字母/反斜杠/^/_，或 $ 后数字再接字母（如 $2x$）
    const formulaLike = /\$[a-zA-Z\\^_]|\$\d+[a-zA-Z]/.test(text);
    if (!formulaLike) return;

    const dollarCount = (text.match(/\$/g) || []).length;
    if (dollarCount % 2 !== 0) {
      this.errors.push({
        type: 'inline_unclosed',
        message: '行内公式定界符 $ 未成对',
        line: lineNum,
        filePath: filePath,
        snippet: line.trim()
      });
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构（11字段），生成 location 字段
   * @returns {Array}
   */
  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const location = `${absolutePath.replace(/\\/g, "/")}:${error.line}`;

      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '公式格式检查',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '请按规范使用公式定界符'
      };
    });
  }

  /**
   * 输出检查报告
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 公式格式检查通过，没有发现错误！');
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
        console.log(`  - ${fileName} 第 ${error.line} 行: ${error.message} (${error.snippet})`);
      });
      console.log('');
    });

    const resultFile = this.totalJsonPath;
    console.log(`检查结果已保存到: ${resultFile}`);
  }
}

/**
 * CLI 入口函数
 * 调用方式：node formula_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>
 */
function main() {
  const args = process.argv.slice(2);

  // 步骤1: 参数校验
  if (args.length < 2) {
    console.log('使用方法: node formula_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>');
    console.log('示例: node formula_checker.js ./docs ./output/total_result.json');
    console.log('示例: node formula_checker.js ./README.md ./output/total_result.json');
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

  // 步骤1: 输入路径必须存在
  if (!fs.existsSync(normalizedInput)) {
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  // 确保总JSON文件的父目录存在
  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const checker = new FormulaChecker(normalizedInput, normalizedJsonPath);
  checker.checkFile();
  checker.printReport();

  if (checker.errors.length > 0) {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { FormulaChecker };
