// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { writeOk, writeError } = require('./intermediate_writer');

/**
 * NullCellChecker - 表格空单元格与列数检查器
 *
 * 检查 Markdown 文档中表格单元格的空值与列数问题：
 * 规则1: Markdown 表格按 `|` 分隔的单元格是否为空或仅含空格（跳过表格分隔行）
 * 规则2: HTML 表格 `<td>` 和 `<th>` 元素的文本内容是否为空或仅含空格
 * 规则3: Markdown 表格列数超过 9 列（依据《文档写作规范》"表格"：表格列数不能超过9列；
 *         每个表格仅报首行（表头行）一次，避免逐行重复报告）
 * 规则4: HTML 表格单个 `<tr>` 行的单元格数超过 9 列
 *
 * 不检查代码段（```围栏代码块）内的表格。
 *
 * 参考：markdown-punctuation-quality-checker/scripts/excess_space_checker.js (ExcessSpaceChecker)
 */
class NullCellChecker {
  /**
   * @param {string} inputPath     Markdown 文件/文件夹路径
   * @param {string} totalJsonPath 检查结果总JSON文件绝对路径
   */
  constructor(inputPath, totalJsonPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
    // 排除文件列表路径，可被测试覆盖以验证异常处理
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.suggestions = {
      markdown_empty_cell: '表格单元格不能为空',
      html_empty_cell: '表格单元格不能为空',
      markdown_column_exceeded: '表格列数不能超过9列，建议拆分表格或重构内容',
      html_column_exceeded: '表格列数不能超过9列，建议拆分表格或重构内容',
      md_backtick: 'HTML 表格内 Markdown 语法不被解析，行内代码请改用 <code> 标签（代码块请移出表格）',
      md_emphasis: 'HTML 表格内 Markdown 语法不被解析，强调请改用 <em>/<strong> 标签',
      md_list: 'HTML 表格内 Markdown 语法不被解析，列表请改用 <ul>/<ol>/<li> 标签',
      md_link: 'HTML 表格内 Markdown 语法不被解析，链接/图片请改用 <a href="...">/<img src="..."> 标签',
      md_alert: '提示块标记在 HTML 表格内不会被渲染成提示框，请移出表格或改用等效 HTML 结构',
      md_blockquote: '引用块在 HTML 表格内不会被渲染，请移出表格或改用等效 HTML 结构',
      md_formula: 'HTML 表格内 $ 公式是否解析取决于平台实现，请确认平台支持，否则改用 MathML 或平台公式嵌入方式'
    };
    // HTML 表格内 Markdown 语法混用检测模式（<table> 属块级 HTML，内部 MD 语法不被解析）
    this.mdSyntaxPatterns = [
      // 反引号：成对代码跨度（`code`）合并为一条，孤立反引号（会破坏列分隔）单报
      { type: 'md_backtick', pattern: /`(?:[^`\n]*`)?/g, desc: '反引号（行内代码/代码块语法）' },
      // 星号强调：排除词内星号（M*N*K、2*3*4 等乘法/通配写法不是强调语法）
      { type: 'md_emphasis', pattern: /(?<![A-Za-z0-9_])\*[^*\s][^*]*\*(?![A-Za-z0-9_])/g, desc: '星号强调（*斜体*/**粗体**）' },
      { type: 'md_list', pattern: /^[ \t]*[-*][ \t]+\S|^[ \t]*\d+\.[ \t]+\S/gm, desc: '列表标记（- /* /数字.）' },
      { type: 'md_link', pattern: /!?\[[^\]\n]*\]\([^)\n]*\)/g, desc: '链接/图片语法（[text](url)/![alt](url)）' },
      { type: 'md_alert', pattern: /\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]/gi, desc: '提示块标记（[!NOTE] 等）' },
      { type: 'md_blockquote', pattern: /^[ \t]*>[ \t]+\S/gm, desc: '引用块标记（>）' },
      // 公式定界符：内容首尾不得为空格（排除 "$5 to $10" 价格区间类文本）
      { type: 'md_formula', pattern: /\$\$[^$\n]+?\$\$|\$(?:[^\s$][^$\n]*[^\s$\n]|[^\s$])\$/g, desc: '公式定界符（$...$）' }
    ];
  }

  /**
   * 主入口：执行完整检查流程
   * 对应 delta-spec.md UC004 基本操作流程 8 步
   * @returns {Array} 检查结果数组
   */
  checkFile() {
    // 步骤3-5: 路径类型识别与文件收集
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

    // 步骤6: 逐文件检查
    this.errors = [];
    mdFiles.forEach(filePath => {
      this.checkNullCell(filePath);
    });

    // 步骤7-8: 结果落盘 — 单写者中间文件（状态信封＋原子发布）
    // 零检出也写入 findings:[]，"文件存在"即"检查完成"；异常感知由合并器基于文件系统事实执行
    const results = this.formatResults();
    writeOk(this.totalJsonPath, 'table_checker', results);

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 参考：excess_space_checker.js getMdFiles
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
   * 对应 delta-spec.md Scenario 12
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
   * 对单个文件执行空单元格检查
   * 读取文件内容，识别代码段状态，将代码段内行替换为空行（保持总行数不变），
   * 对非代码段内容执行 Markdown 表格逐行检查和 HTML 表格全文检查
   * 对应 delta-spec.md Scenario 13（单文件读取失败跳过）、Scenario 14（代码段内表格不检查）
   * @param {string} filePath
   */
  checkNullCell(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      let inCodeBlock = false;
      // 上一有效行是否为 Markdown 表格行（含分隔行），用于识别表格首行（表头行）
      let wasTableLine = false;

      // 构建去除代码段后的完整文本（代码段内行替换为空行，保持行数不变）
      // 用于 HTML 表格全文正则匹配，支持跨行 <td>/<th> 元素
      const processedLines = [];

      lines.forEach((line, index) => {
        const lineNum = index + 1;
        const trimmed = line.trim();

        // 识别代码段状态（``` 围栏标记状态机）
        if (trimmed.startsWith('```')) {
          inCodeBlock = !inCodeBlock;
          processedLines.push(''); // 围栏标记行替换为空行
          wasTableLine = false; // 代码块中断表格连续性
          return;
        }

        // 跳过代码段内行（Scenario 14）— 替换为空行保持行号一致
        if (inCodeBlock) {
          processedLines.push('');
          wasTableLine = false; // 代码块中断表格连续性
          return;
        }

        // 对非代码段内容执行 Markdown 表格检查（逐行）
        this.checkMarkdownTable(line, lineNum, filePath, wasTableLine);
        wasTableLine = this.isMarkdownTableRow(line) || this.isTableSeparatorLine(line);

        // 保留非代码段行用于 HTML 表格全文检查
        processedLines.push(line);
      });

    // 对完整文本执行 HTML 表格检查（支持多行 <td>/<th> 元素）
    const fullText = processedLines.join('\n');
    this.checkHtmlTable(fullText, filePath);
    this.checkHtmlTableMarkdownSyntax(fullText, filePath);
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件（Scenario 13）
    }
  }

  /**
   * 判断是否为表格分隔行
   * 检测行是否匹配 `|---|---|` 格式的分隔行
   * 对应 delta-spec.md Scenario 3
   * @param {string} line
   * @returns {boolean}
   */
  isTableSeparatorLine(line) {
    const trimmed = line.trim();
    if (!trimmed.startsWith('|')) return false;
    // 分隔行格式：|---|---| 或 |:--|:-:|:--| 等
    // 标准分隔行只含 |、-、:、空格
    const content = trimmed.replace(/[|:\-\s]/g, '');
    return content === '' && trimmed.includes('-') && trimmed.includes('|');
  }

  /**
   * 判断是否为 Markdown 表格行
   * 检测行是否以 `|` 开头且不是分隔行
   * @param {string} line
   * @returns {boolean}
   */
  isMarkdownTableRow(line) {
    const trimmed = line.trim();
    if (!trimmed.startsWith('|')) return false;
    if (this.isTableSeparatorLine(line)) return false;
    return true;
  }

  /**
   * 规则1+规则3：Markdown 表格空单元格与列数检查
   * 检测行是否为表格行，跳过分隔行，按 `|` 分隔单元格，
   * 检查每个单元格是否为空或仅含空格（规则1）；
   * 表格首行（表头行）列数超过 9 列时报告一次（规则3，依据《文档写作规范》"表格"）
   * 对应 delta-spec.md 规则1、Scenario 1/2/3
   * @param {string} line
   * @param {number} lineNum
   * @param {string} filePath
   * @param {boolean} wasTableLine 上一有效行是否为表格行（用于识别表格首行）
   */
  checkMarkdownTable(line, lineNum, filePath, wasTableLine) {
    if (!this.isMarkdownTableRow(line)) return;

    // 按竖线分隔单元格
    // 行首和行尾的 | 分隔出首尾空字符串，需要正确处理
    const trimmed = line.trim();
    // 去除行首和行尾的 |
    const innerContent = trimmed.replace(/^\|/, '').replace(/\|$/, '');
    const cells = innerContent.split(/(?<!\\)\|/g);

    // 规则3：列数超限检查——仅表格首行（表头行）报告一次，避免逐行重复报告
    if (!wasTableLine && cells.length > 9) {
      this.errors.push({
        type: 'markdown_column_exceeded',
        message: '表格列数超过9列（当前 ' + cells.length + ' 列），表格列数不能超过9列',
        line: lineNum,
        filePath: filePath,
        snippet: trimmed
      });
    }

    cells.forEach((cell, index) => {
      const cellTrimmed = cell.trim();
      if (cellTrimmed === '') {
        // 空单元格或仅含空格的单元格（列号参与描述便于定位）
        this.errors.push({
          type: 'markdown_empty_cell',
          message: 'Markdown 表格第' + (index + 1) + '列单元格为空',
          line: lineNum,
          filePath: filePath,
          snippet: line.trim()
        });
      }
    });
  }

  /**
   * 规则2：HTML 表格空 td/th 元素检查
   * 对全文执行正则匹配（支持跨行 <td>/<th> 元素），提取内容后剥离 HTML 标签，
   * 检查文本内容是否为空或仅含空格
   * 对应 delta-spec.md 规则2、Scenario 4/5/6
   * @param {string} text  完整文本（代码段行已替换为空行）
   * @param {string} filePath
   */
  checkHtmlTable(text, filePath) {
    // 匹配 <td>和</td> 之间的内容（[\s\S] 支持跨行匹配）
    const tdRegex = /<td[^>]*>([\s\S]*?)<\/td>/gi;
    const thRegex = /<th[^>]*>([\s\S]*?)<\/th>/gi;

    let match;
    while ((match = tdRegex.exec(text)) !== null) {
      const content = match[1];
      // 剥离嵌套 HTML 标签后检查文本内容是否为空
      const textContent = content.replace(/<[^>]*>/g, '');
      if (textContent.trim() === '') {
        // 通过 match.index 计算行号（统计 match 之前的 \n 数量 + 1）
        const lineNum = text.substring(0, match.index).split('\n').length;
        // snippet 取匹配内容的第一行（避免多行 snippet 过长）
        const snippet = match[0].split('\n')[0];
        this.errors.push({
          type: 'html_empty_cell',
          message: 'HTML 表格<td>单元格内容为空',
          line: lineNum,
          filePath: filePath,
          snippet: snippet
        });
      }
    }

    while ((match = thRegex.exec(text)) !== null) {
      const content = match[1];
      const textContent = content.replace(/<[^>]*>/g, '');
      if (textContent.trim() === '') {
        const lineNum = text.substring(0, match.index).split('\n').length;
        const snippet = match[0].split('\n')[0];
        this.errors.push({
          type: 'html_empty_cell',
          message: 'HTML 表格<th>表头单元格内容为空',
          line: lineNum,
          filePath: filePath,
          snippet: snippet
        });
      }
    }

    // 规则4：HTML 表格列数检查——统计每个 <tr> 行的单元格数（<td>/<th> 数量）
    // 依据《文档写作规范》"表格"：表格列数不能超过9列；每个 <tr> 行报告一次
    const trRegex = /<tr[^>]*>([\s\S]*?)<\/tr>/gi;
    let trMatch;
    while ((trMatch = trRegex.exec(text)) !== null) {
      const cellCount = (trMatch[1].match(/<(?:td|th)\b/gi) || []).length;
      if (cellCount > 9) {
        const lineNum = text.substring(0, trMatch.index).split('\n').length;
        const snippet = trMatch[0].split('\n')[0];
        this.errors.push({
          type: 'html_column_exceeded',
          message: '表格列数超过9列（当前 ' + cellCount + ' 列），表格列数不能超过9列',
          line: lineNum,
          filePath: filePath,
          snippet: snippet
        });
      }
    }
  }

  /**
   * 规则5：HTML 表格内 Markdown 语法混用检查
   * <table> 属块级 HTML，多数解析器不处理其内部的 Markdown 语法——写了会
   * 原样显示（反引号/星号/链接标记）或破坏表格结构（孤立反引号致列分隔错位）。
   * 单元格内应使用 HTML 等效标签（<code>/<strong>/<em>/<ul>/<ol>/<li>/<a>/<img>）。
   * 实现要点：HTML 标签掩码为等长空白（保留换行与列偏移），只扫描文本内容——
   * 既避免属性值误判，又使行首列表/引用标记在单行单元格（<td>- item</td>）中可判。
   * @param {string} text  完整文本（代码段行已替换为空行）
   * @param {string} filePath
   */
  checkHtmlTableMarkdownSyntax(text, filePath) {
    const tableRegex = /<table[^>]*>([\s\S]*?)<\/table>/gi;
    let tableMatch;
    while ((tableMatch = tableRegex.exec(text)) !== null) {
      const region = tableMatch[1];
      const regionOffset = tableMatch.index + tableMatch[0].indexOf(region);
      // 掩码 HTML 标签为等长空白（换行保留），保持区域内的行结构与列偏移
      const maskedRegion = region.replace(/<[^>]*>/g, (tag) => tag.replace(/[^\n]/g, ' '));

      for (const p of this.mdSyntaxPatterns) {
        p.pattern.lastIndex = 0;
        let m;
        while ((m = p.pattern.exec(maskedRegion)) !== null) {
          const absolute = regionOffset + m.index;
          const lineNum = text.substring(0, absolute).split('\n').length;
          this.errors.push({
            type: p.type,
            message: p.desc + '（HTML 表格内 Markdown 语法不被解析，会原样显示或破坏表格结构）',
            line: lineNum,
            filePath: filePath,
            snippet: m[0].split('\n')[0]
          });
        }
      }
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构（11字段），生成 location 字段
   * 对应 delta-spec.md UC004 输出格式、delta-design.md DD-005
   * @returns {Array}
   */
  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const location = `${absolutePath.replace(/\\/g, "/")}:${error.line}`;
      // 空单元格与列数超限统一归 "table规范"（对应 references/rules.md 第 2 节）

      return {
        rule_group: '通用规则',
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: 'table规范',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '表格单元格不能为空，请填写内容'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md 6.1.7 日志设计
   */
  printReport() {
    const resultFile = this.totalJsonPath;

    if (this.errors.length === 0) {
      console.log('✅ 表格空单元格检查通过，没有发现错误！');
      console.log(`检查结果已保存到: ${resultFile}`);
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

    console.log(`检查结果已保存到: ${resultFile}`);
  }
}

/**
 * CLI 入口函数
 * 对应 delta-design.md 6.1.5 API接口设计、delta-spec.md Scenario 9
 * 调用方式：node table_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>
 */
function main() {
  const args = process.argv.slice(2);

  // 步骤1: 参数校验（Scenario 9）
  if (args.length < 2) {
    console.log('使用方法: node table_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>');
    console.log('示例: node table_checker.js ./docs ./output/total_result.json');
    console.log('示例: node table_checker.js ./README.md ./output/total_result.json');
    process.exit(1);
  }

  const inputPath = args[0];
  const totalJsonPath = args[1];

  // G.NOD.02: 规范化路径，防范目录遍历
  const normalizedInput = path.resolve(path.normalize(inputPath));
  const normalizedTotalJson = path.resolve(path.normalize(totalJsonPath));

  // G.NOD.02: 校验规范化后路径不含 .. 防止目录遍历
  if (normalizedInput.includes('..') || normalizedTotalJson.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }

  // 步骤1: 输入路径必须存在
  if (!fs.existsSync(normalizedInput)) {
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  // 确保总JSON文件的父目录存在
  const parentDir = path.dirname(normalizedTotalJson);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  try {
    const checker = new NullCellChecker(normalizedInput, normalizedTotalJson);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    writeError(normalizedTotalJson, 'table_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { NullCellChecker };
