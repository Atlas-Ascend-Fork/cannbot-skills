// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { appendOk, writeError } = require('./intermediate_writer');

/**
 * PairPunctuationChecker - 成对标点符号完整性检查器
 *
 * 检查 Markdown 文档内容中成对标点符号是否只写了一半：
 * 1. 检查 10 类成对标点符号：() [] （）《》【】 "" '' <> {}
 * 2. 栈式匹配：开始符号入栈，结束符号与栈顶匹配
 * 3. 计数法：直双引号 " 每行出现奇数次则不匹配
 * 4. 例外场景：编号格式、围栏代码块内容行（整体不检查，代码括号语法由 docs-compliance-check
 *    的 code_lint.js 跨行整体栈承接）、行内代码、取值范围、HTML标签、HTML注释（<!-- ... -->，
 *    含行首开启的跨行注释）、引用标记、连续恰好三个尖括号、版本号约束（>=9.1.0 等比较符+版本号结构串）
 *
 * 参考：markdown-punctuation-quality-checker/scripts/miss_punctuation_checker.js (MissPunctuationChecker)
 *       markdown-punctuation-quality-checker/scripts/path_checker.js (PathChecker)
 */
class PairPunctuationChecker {
  /**
   * 构造函数：初始化检查器
   * 对应 delta-design.md §6.1.2 constructor 方法说明
   * @param {string} inputPath - 输入路径（文件或文件夹）
   * @param {string} totalJsonPath - 检查结果总JSON文件绝对路径
   */
  constructor(inputPath, totalJsonPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
    this.fileLinesMap = {};
    this.suggestions = {
      mismatch_open: '成对标点符号缺少配对的结束符号，请补充',
      mismatch_close: '成对标点符号缺少配对的开始符号，请补充',
      mismatch_straight_quote: '双引号不成对出现，请补充配对的引号'
    };

    // 成对标点符号映射表（开始符号 → 结束符号），9类栈式匹配标点
    this.pairs = {
      '(': ')',           // 英文小括号 (U+0028 / U+0029)
      '[': ']',           // 英文中括号 (U+005B / U+005D)
      '（': '）',         // 中文小括号 (U+FF08 / U+FF09)
      '《': '》',         // 中文书名号 (U+300A / U+300B)
      '【': '】',         // 中文方括号 (U+3010 / U+3011)
      '\u201C': '\u201D', // 弯双引号 (U+201C / U+201D)
      '\u2018': '\u2019', // 弯单引号 (U+2018 / U+2019)
      '<': '>',           // 英文尖括号 (U+003C / U+003E)
      '「': '」',
      '『': '』',
      '〖': '〗',
      '`': '`',
      '{': '}'            // 大括号 (U+007B / U+007D)
    };

    // 开闭符号相同的成对标点（使用计数法）
    this.sameCharPairs = ['"']; // 仅直双引号 (U+0022)
  }

  /**
   * 主入口：执行完整检查流程
   * 对应 delta-spec.md UC004 基本操作流程（步骤1~8）
   * 对应 delta-design.md §6.1.2 checkFile 方法说明
   * @returns {Array} 检查结果数组
   */
  checkFile() {
    // 步骤2-3: 路径类型识别与文件收集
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

    // 步骤4: 逐文件检查
    this.errors = [];
    this.fileLinesMap = {};
    mdFiles.forEach(filePath => {
      this.checkPairPunctuation(filePath);
    });

    // 步骤5: 结果汇总输出 — 单写者中间文件（状态信封＋原子发布＋累积语义，零检出也落盘）
    const results = this.formatResults();
    appendOk(this.totalJsonPath, 'pair_punctuation_checker', results);

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 对应 delta-spec.md UC004 步骤4"文件夹模式"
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
   * 对应 delta-spec.md UC004 排除文件机制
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
   * 识别代码段状态
   * 遍历所有行，通过 ``` 标记切换代码段状态
   * 对应 delta-design.md DD-005（``` 围栏标记状态机）
   * @param {string[]} lines
   * @returns {boolean[]} 每行是否在代码段内的布尔数组（与 lines 等长）
   */
  isInFrontMatter(lines) {
    const flags = new Array(lines.length).fill(false);
    if (lines.length === 0 || lines[0].trim() !== '---') {
      return flags;
    }
    flags[0] = true;
    for (let i = 1; i < lines.length; i++) {
      flags[i] = true;
      const t = lines[i].trim();
      if (t === '---' || t === '...') {
        break;
      }
    }
    return flags;
  }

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
   * 判断是否处于公式块（$$ ... $$，可跨行；同一行内闭合的 $$...$$ 自成一块）
   * 公式内的 < > ( ) 等属数学语法，不按正文标点配对规则检查
   * @param {string[]} lines
   * @returns {boolean[]}
   */
  isInMathBlock(lines) {
    const flags = new Array(lines.length).fill(false);
    let inMath = false;
    for (let i = 0; i < lines.length; i++) {
      const t = lines[i].trim();
      if (/^\$\$/.test(t)) {
        if (!inMath && /\$\$\s*$/.test(t.slice(2))) { flags[i] = true; continue; }
        inMath = !inMath;
        flags[i] = true;
        continue;
      }
      flags[i] = inMath;
    }
    return flags;
  }

  /**
   * 预处理行内容，标记例外场景
   * 依次调用 removeInlineCode、removeHtmlTags、removeBlockquoteMarker、removeRangePatterns
   * 对应 delta-design.md §6.1.2 preprocessLine 方法说明
   * 返回预处理后的行（保留原始行用于 snippet 提取）
   * @param {string} line
   * @returns {string}
   */
  preprocessLine(line) {
    let processed = line;
    processed = this.removeTripleAngleBrackets(processed);
    processed = this.removeInlineCode(processed);
    processed = this.removeInlineMath(processed);
    processed = this.removeHtmlComments(processed);
    processed = this.removeHtmlTags(processed);
    processed = this.removeBlockquoteMarker(processed);
    processed = this.removeRangePatterns(processed);
    processed = this.removeVersionConstraints(processed);
    return processed;
  }

  /**
   * 移除版本号约束表达式
   * 匹配比较符号（>=、<=、>、<）后紧跟版本号（x.y[.z] 多段数字，如 >=9.1.0、<2.0）的结构串，
   * 替换为等长空格以保持位置对齐（与 miss_space_checker 版本约束豁免口径一致）
   * 依据：版本约束中的尖括号为比较语义而非成对标点，纳入配对检查会误报
   * "结束符号">"缺少配对的开始符号"；单数字（如 >-20）非版本号不豁免
   * @param {string} line
   * @returns {string}
   */
  removeVersionConstraints(line) {
    return line.replace(/(>=|<=|>|<)(\d+(?:\.\d+)+)/g, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 移除连续恰好三个尖括号
   * 匹配恰好 3 个 < 或 >（前后不含同类尖括号），替换为等长占位符
   * 超过 3 个（4个及以上）的连续尖括号不匹配，仍需检查
   * 对应 delta-spec.md UC004 例外场景"连续恰好三个尖括号"
   * @param {string} line
   * @returns {string}
   */
  removeTripleAngleBrackets(line) {
    return line.replace(/(?<!<)<{3}(?!<)|(?<!>)>{3}(?!>)/g, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 移除行内代码段
   * 匹配反引号包裹的内容（`[^`]+`），替换为等长占位符以保持位置对齐
   * 对应 delta-spec.md UC004 例外场景"行内代码"
   * @param {string} line
   * @returns {string}
   */
  removeInlineCode(line) {
    return line.replace(/`[^`]+`/g, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 移除 HTML 标签
   * 匹配 <[^<>]+> 格式的 HTML 标签，替换为等长占位符
   * 使用 [^<>] 而非 [^>] 避免尖括号嵌套场景下贪婪匹配消费多余 <
   * 对应 delta-spec.md UC004 例外场景"HTML标签"
   * @param {string} line
   * @returns {string}
   */
  removeHtmlTags(line) {
    return line.replace(/<[^<>]+>/g, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 移除行内公式（$...$、$$...$$、\(...\)）
   * 有定界符的数学内容按数学解释：其中的 ( ) [ ] < > 是数学语法而非行文标点，
   * 替换为等长空格以保持位置对齐（跨行 $$ 公式块已由 isInMathBlock 整体跳过）
   * @param {string} line
   * @returns {string}
   */
  removeInlineMath(line) {
    // 快速路径：行内没有公式定界符时直接返回，避免对每一行都启动正则扫描
    if (line.indexOf('$') === -1 && line.indexOf('\\(') === -1) return line;
    return line
      .replace(/\$\$[\s\S]*?\$\$/g, (match) => ' '.repeat(match.length))
      .replace(/\$[^$\n]+\$/g, (match) => ' '.repeat(match.length))
      .replace(/\\\([\s\S]*?\\\)/g, (match) => ' '.repeat(match.length));
  }

  /**
   * 查找行中"未闭合"的 <!-- 起始下标：跳过同一行内成对的 <!-- ... -->，返回其后仍未闭合的 <!-- 位置；无则返回 -1
   * 行中开启的跨行注释（如"正文 <!-- 注释开始"换行后闭合）若不识别，注释内的括号会被当作正文检查
   * @param {string} line
   * @returns {number}
   */
  findUnclosedCommentOpen(line) {
    if (line.indexOf('<!--') === -1) return -1;
    let rest = line;
    let offset = 0;
    for (;;) {
      const open = rest.indexOf('<!--');
      if (open === -1) return -1;
      const close = rest.indexOf('-->', open + 4);
      if (close === -1) return offset + open;
      offset += close + 3;
      rest = rest.slice(close + 3);
    }
  }

  /**
   * 移除单行 HTML 注释 <!-- ... -->
   * 非贪婪匹配 <!-- 到 -->，替换为等长空格以保持位置对齐（与 excess_punctuation_checker 口径一致）
   * 仅处理同一行内成对的注释；跨行注释由 checkPairPunctuation 的逐行状态机跳过
   * 在 removeInlineCode 之后调用，确保行内代码中的 <!-- --> 不被误处理
   * 依据：注释定界符中的 <、> 为标记语法，纳入尖括号配对检查会误报"成对标点符号不完整"
   * @param {string} line
   * @returns {string}
   */
  removeHtmlComments(line) {
    return line.replace(/<!--.*?-->/g, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 判断是否为 HTML 注释标签行
   * 行首（trim 后）以 <!-- 开头视为注释标签行，整行跳过（标记语法中的尖括号不参与配对检查）
   * @param {string} line
   * @returns {boolean}
   */
  isHtmlCommentTag(line) {
    return line.trim().startsWith('<!--');
  }

  /**
   * 判断行内 HTML 注释是否已闭合
   * 行首 <!-- 且本行含 --> 为单行闭合注释；未闭合则由调用方进入跨行注释状态
   * @param {string} line
   * @returns {boolean} true = 本行闭合（单行注释），false = 未闭合（跨行注释开启行）
   */
  isHtmlCommentClosed(line) {
    return line.includes('-->');
  }

  /**
   * 移除行首引用标记
   * 匹配 ^\s*>+ 格式的引用标记，替换为等长占位符
   * 对应 delta-spec.md UC004 例外场景"引用标记"
   * @param {string} line
   * @returns {string}
   */
  removeBlockquoteMarker(line) {
    return line.replace(/^(\s*>+)/, (match) => {
      return ' '.repeat(match.length);
    });
  }

  /**
   * 移除取值范围表示法（替换为等长占位符以保持位置对齐）
   * 对应 delta-spec.md UC004 例外场景"取值范围混合括号"
   * - 同类型括号的数值取值范围：[\[\(]\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*[\]\)]（支持负数）
   * - 混用括号的取值范围（左闭右开 [0, N)、左开右闭 (0, N]）：边界可为数值、标识符或描述文字
   *   （如 [0, varRef首维大小)），内容须含逗号分隔且不含其他括号
   * @param {string} line
   * @returns {string}
   */
  removeRangePatterns(line) {
    const blank = (match) => ' '.repeat(match.length);
    // 混用括号的两条正则：内部字符类显式排除右侧定界符并配合贪婪量词，实现线性扫描；
    // 懒惰量词 + 排除类在含多个 [ ( 的长行上会反复回溯。
    // 快速路径：只有同时出现左定界符、右定界符与逗号的行才可能匹配，其余行直接跳过
    let result = line.replace(/[\[\(]\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*[\]\)]/g, blank);
    if (line.indexOf(',') !== -1 || line.indexOf('\uFF0C') !== -1) {
      if (line.indexOf('[') !== -1 && line.indexOf(')') !== -1) {
        result = result.replace(/\[\s*[^\[\](){},\uFF0C]*[,\uFF0C][^\[\](){})]*\)/g, blank);
      }
      if (line.indexOf('(') !== -1 && line.indexOf(']') !== -1) {
        result = result.replace(/\(\s*[^\[\](){},\uFF0C]*[,\uFF0C][^\[\](){}\]]*\]/g, blank);
      }
    }
    return result;
  }

  /**
   * 判断行是否疑似代码片段（正文裸写场景）
   * 识别 C/C++ 等代码的高置信特征：作用域符 ::、流/移位运算符 << 与 >>、成员访问 ->
   * 命中时按代码内容引导报错（建议用行内代码或代码块呈现），而非按行文标点配对引导
   * @param {string} line
   * @returns {boolean}
   */
  looksLikeCodeSnippet(line) {
    return /::|<<|>>|->/.test(line);
  }

  /**
   * 判断尖括号是否为比较运算符（<=、>=、a < b、i<n、|x| > 0、x>0）而非成对尖括号
   * HTML 标签已在预处理中剥离，正文中剩余的 < > 多为数学比较：
   * - 后跟 = 一定是比较运算符
   * - 后跟数字一定是比较运算符（x>0、i<3）
   * - 左侧为空白/数字/右括号/竖线且右侧为空白或行尾：比较运算符（a > b、|x| > 0、k < len）
   * - < 后紧跟字母且本行后续没有可配对的 >：比较运算符（如"i<n，不满足时"）
   * <param>、<dtype> 这类占位符写法（< 后紧跟字母且本行有配对的 >、> 前紧邻字母且后接空白）
   * 仍按成对尖括号处理；a<b 且 c>d 这类写法会互相配对，同样不报出
   * @param {string} line
   * @param {number} i
   * @returns {boolean}
   */
  isComparisonOperator(line, i) {
    const ch = line[i];
    if (ch !== '<' && ch !== '>') return false;
    if (line[i + 1] === '=') return true;
    const prev = i > 0 ? line[i - 1] : ' ';
    const next = i + 1 < line.length ? line[i + 1] : ' ';
    const boundary = /\s|[|\d)\]]/;
    if (ch === '>') {
      if (/[0-9=(]/.test(next)) return true;
      if (boundary.test(prev) && (next === ' ' || next === '')) return true;
      // 紧跟在字母/数字/右括号后的 >（c>d），且本行前面没有可配对的 < → 比较运算符
      return /[A-Za-z0-9_)\]|]/.test(prev) && line.lastIndexOf('<', i) === -1;
    }
    if (/[0-9]/.test(next)) return true;
    if (next === ' ' && boundary.test(prev)) return true;
    if (/[A-Za-z_]/.test(next)) {
      // 紧跟在字母/数字/右括号后的 <（i<n、m<n），且本行后面没有可配对的 > → 比较运算符；
      // 作为独立记号开头的 <（前面是空白或括号，如 <param）仍按尖括号处理，未闭合时照常报出
      return /[A-Za-z0-9_)\]|]/.test(prev) && line.indexOf('>', i + 1) === -1;
    }
    return false;
  }

  /**
   * 栈式扫描成对标点符号（正文行，按行独立扫描，行末残余报告为不匹配；
   * 代码块内容行已在 checkPairPunctuation 整体跳过，由 code_lint.js 承接）
   * 对应 delta-spec.md UC004 匹配算法、delta-design.md DD-003
   * @param {string} line - 预处理后的行
   * @param {number} lineNum - 行号
   * @param {string} filePath - 文件路径
   */
  scanPairs(line, lineNum, filePath) {
    // 维护当前行的栈（按行独立扫描，行末残余报告为不匹配）
    const stack = [];
    const openSymbols = Object.keys(this.pairs);
    const closeToOpen = {};
    for (const open in this.pairs) {
      closeToOpen[this.pairs[open]] = open;
    }
    const closeSymbols = Object.keys(closeToOpen);

    // 统计直引号出现次数（直双引号 U+0022、直单引号 U+0027）
    const straightQuoteCounts = {};
    this.sameCharPairs.forEach(c => straightQuoteCounts[c] = 0);

    // 疑似代码片段（::、<<、>>、-> 特征）：按代码内容引导报错而非按行文标点引导
    const codeLike = this.looksLikeCodeSnippet(line);

    for (let i = 0; i < line.length; i++) {
      const char = line[i];

      // 直引号计数法（不参与栈式匹配）
      if (this.sameCharPairs.includes(char)) {
        straightQuoteCounts[char]++;
        continue;
      }

      // 比较运算符（<=、>=、a < b、|x| > 0）不是成对尖括号，跳过
      if (this.isComparisonOperator(line, i)) {
        continue;
      }

      // 开始符号：入栈
      if (openSymbols.includes(char)) {
        stack.push({ symbol: char, position: i, lineNum: lineNum });
        continue;
      }

      // 结束符号：尝试与栈顶匹配
      if (closeSymbols.includes(char)) {
        const expectedOpen = closeToOpen[char];
        if (stack.length > 0) {
          const top = stack[stack.length - 1];
          if (top.symbol === expectedOpen) {
            // 匹配成功：出栈
            stack.pop();
          } else {
            // 匹配失败：检查编号格式例外
            if (!this.isNumberingFormat(line, i, char)) {
              // 不匹配的结束符号
              this.errors.push({
                type: 'mismatch_close',
                symbol: char,
                message: codeLike
                  ? `疑似代码内容：结束符号 "${char}" 缺少配对的开始符号`
                  : `结束符号 "${char}" 缺少配对的开始符号`,
                line: lineNum,
                filePath: filePath,
                snippet: this.extractSnippet(line, i, char),
                suggestion: codeLike
                  ? '正文中出现代码片段，建议用行内代码（反引号）或代码块呈现，包裹后此类报错自动消除'
                  : undefined
              });
            }
            // 如果是编号格式，跳过不报告
          }
        } else {
          // 栈空：检查编号格式例外
          if (!this.isNumberingFormat(line, i, char)) {
            this.errors.push({
              type: 'mismatch_close',
              symbol: char,
              message: codeLike
                ? `疑似代码内容：结束符号 "${char}" 缺少配对的开始符号`
                : `结束符号 "${char}" 缺少配对的开始符号`,
              line: lineNum,
              filePath: filePath,
              snippet: this.extractSnippet(line, i, char),
              suggestion: codeLike
                ? '正文中出现代码片段，建议用行内代码（反引号）或代码块呈现，包裹后此类报错自动消除'
                : undefined
            });
          }
        }
      }
    }

    // 行末：栈中剩余的开始符号报告为不匹配
    while (stack.length > 0) {
      const item = stack.pop();
      this.errors.push({
        type: 'mismatch_open',
        symbol: item.symbol,
        message: codeLike
          ? `疑似代码内容：开始符号 "${item.symbol}" 缺少配对的结束符号`
          : `开始符号 "${item.symbol}" 缺少配对的结束符号`,
        line: lineNum,
        filePath: filePath,
        snippet: this.extractSnippet(line, item.position, item.symbol),
        suggestion: codeLike
          ? '正文中出现代码片段，建议用行内代码（反引号）或代码块呈现，包裹后此类报错自动消除'
          : undefined
      });
    }

    // 直双引号奇数次：报告不匹配（代码块内容行已整体跳过，不在此列）
    if (straightQuoteCounts['"'] % 2 !== 0) {
      // 找到最后一个直双引号的位置
      let lastQuotePos = line.lastIndexOf('"');
      this.errors.push({
        type: 'mismatch_straight_quote',
        symbol: '"',
        message: '本行直双引号"出现' + straightQuoteCounts['"'] + '次（奇数）未成对，请修改',
        line: lineNum,
        filePath: filePath,
        snippet: this.extractSnippet(line, lastQuotePos, '"')
      });
    }
  }

  /**
   * 判断结束符号是否为编号格式
   * 检查结束符号前一个字符是否为数字，若是则判定为编号格式（返回 true，跳过该结束符号）
   * 对应 delta-spec.md UC004 Scenario 6 编号格式例外
   * @param {string} line - 预处理后的行
   * @param {number} pos - 结束符号位置
   * @param {string} char - 结束符号字符
   * @returns {boolean}
   */
  isNumberingFormat(line, pos, char) {
    if (pos <= 0) return false;
    const prevChar = line[pos - 1];
    return /\d/.test(prevChar);
  }

  /**
   * 提取不匹配标点符号的上下文片段
   * @param {string} line - 原始行
   * @param {number} pos - 不匹配符号位置
   * @param {string} char - 不匹配符号
   * @returns {string}
   */
  extractSnippet(line, pos, char) {
    const contextLen = 10; // 前后各取10个字符
    const start = Math.max(0, pos - contextLen);
    const end = Math.min(line.length, pos + char.length + contextLen);
    return line.substring(start, end);
  }

  /**
   * 对单个文件执行成对标点符号完整性检查
   * 读取文件内容，识别代码段状态，对非代码段行执行预处理和栈式扫描
   * 代码块内容行整体不检查（与其他 6 个标点脚本口径一致）：代码块内的括号属代码语法而非行文标点，
   * 其配对与格式问题由 docs-compliance-check 的 code_lint.js（跨行整体栈 + 字符串/注释掩码，
   * 仅查 () [] {}）承接——本脚本按行独立栈无法正确处理跨行函数签名等代码形态（误报源）
   * HTML 注释跳过口径：行首 <!-- 的单行闭合注释行直接跳过；未闭合时进入跨行注释状态，
   * 注释区间内的行（含闭合行 -->）全部跳过；行内嵌入的成对 <!-- ... --> 由 removeHtmlComments 移除
   * 对应 delta-design.md §6.1.2 checkPairPunctuation 方法说明
   * @param {string} filePath
   */
  checkPairPunctuation(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      this.fileLinesMap[filePath] = lines;

      const codeBlockFlags = this.isInCodeBlock(lines);
      const mathBlockFlags = this.isInMathBlock(lines);
      const frontMatterFlags = this.isInFrontMatter(lines);

      // 跨行 HTML 注释状态：行首 <!-- 开启且本行未闭合时置位，遇到含 --> 的行闭合
      let inHtmlComment = false;

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 跳过代码段内行（含围栏标记行）——代码内容整体不检查，由 code_lint.js 承接
        if (codeBlockFlags[index]) return;

        // 跳过公式块（$$ ... $$）
        if (mathBlockFlags[index]) return;

        // 跳过 YAML front matter 区间（文档元数据，非正文；口径见 rules.md 第 0 节）
        if (frontMatterFlags[index]) return;

        if (inHtmlComment) {
          // 跨行注释区间内：本行含 --> 则注释闭合，本行作为注释闭合行整体跳过
          if (this.isHtmlCommentClosed(line)) {
            inHtmlComment = false;
          }
          return;
        }

        // 跳过 HTML 注释标签行；行首 <!-- 且本行未闭合 → 进入跨行注释状态
        if (this.isHtmlCommentTag(line)) {
          if (!this.isHtmlCommentClosed(line)) {
            inHtmlComment = true;
          }
          return;
        }

        // 行中开启的跨行 HTML 注释：同一行成对注释之外仍有未闭合的 <!-- 时，其后的内容属注释，
        // 进入跨行注释状态；注释前的正文仍检查（行首开启的情况已在上面整体跳过）。
        // 须在行内代码/行内公式掩码之后查找：行内代码里的未配对 <!--（如"注释以 `<!--` 开头"）不是注释起点，
        // 否则会误入跨行注释状态，导致其后整份文档漏检（掩码等长，下标与原行一致）
        let checkLine = line;
        const unclosedOpen = this.findUnclosedCommentOpen(this.removeInlineMath(this.removeInlineCode(line)));
        if (unclosedOpen !== -1) {
          inHtmlComment = true;
          checkLine = line.slice(0, unclosedOpen);
          if (checkLine.trim() === '') return;
        }

        // 预处理：标记例外场景
        const processedLine = this.preprocessLine(checkLine);

        // 栈式扫描（正文行，按行独立栈）
        this.scanPairs(processedLine, lineNum, filePath);
      });
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构（11字段）
   * 对应 delta-spec.md UC004 输出格式、delta-design.md DD-006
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
        rule_item: 'punctuation-check',
        rule_type: '规范性',
        rule_name: '成对标点符号不完整',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: error.suggestion || this.suggestions[error.type] || '请检查标点符号是否成对'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md §6.1.7 日志设计
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 成对标点符号检查通过，没有发现错误！');
    } else {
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
    }

    const resultFile = this.totalJsonPath;
    console.log(`检查结果已保存到: ${resultFile}`);
  }
}

/**
 * CLI 入口函数
 * 对应 delta-design.md §6.1.5 API接口设计
 * 调用方式：node pair_punctuation_checker.js <Markdown文件/文件夹路径>
 *            <中间信封JSON文件绝对路径（<中间目录>/intermediate/pair_punctuation_checker.json）
 */
function main() {
  const args = process.argv.slice(2);

  // 参数校验：校验参数1和参数2是否存在
  if (args.length < 2) {
    console.log('使用方法: node pair_punctuation_checker.js <Markdown文件/文件夹路径> '
      + '<中间信封JSON文件绝对路径（<中间目录>/intermediate/pair_punctuation_checker.json）>');
    console.log('示例: node pair_punctuation_checker.js ./docs ./intermediate/pair_punctuation_checker.json');
    console.log('示例: node pair_punctuation_checker.js ./README.md ./intermediate/pair_punctuation_checker.json');
    process.exit(1);
  }

  const inputPath = args[0];
  const totalJsonPath = args[1];

  // G.NOD.02: 规范化路径，防范目录遍历
  const normalizedInput = path.resolve(path.normalize(inputPath));
  const normalizedJsonPath = path.resolve(path.normalize(totalJsonPath));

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
    const checker = new PairPunctuationChecker(normalizedInput, normalizedJsonPath);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    // 异常落信封（status=error），供合并器基于文件系统事实感知本来源失败
    writeError(normalizedJsonPath, 'pair_punctuation_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { PairPunctuationChecker };
