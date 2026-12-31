// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { appendOk, writeError } = require('./intermediate_writer');

/**
 * MissSpaceChecker - 缺少空格检查器
 *
 * 检查 Markdown 文档内容中缺少空格的问题：
 * 1. 英文标点邻接：英文标点符号（.,;:!?)直接与英文字母相邻且无空格（如 Hello,World）
 * 2. 英文与数字间：英文字母与数字相邻且无空格（如 IP112、12types）
 * 3. 数学符号前后：数学符号（= ≠ ≈ ÷ > < >= ≥ <= ≤ ~）前后缺少空格（如 a=b、x≥y）
 *
 * 例外（不检查）：回显内容、代码段（```围栏代码块）、命令行内容、行内代码（反引号包裹）、HTML 标签（<tag> 形式）、
 *   HTML 注释（<!-- ... -->，含行首开启的跨行注释）、Markdown 链接 URL、裸 URL、Markdown 删除线（~~text~~）、行内公式（$...$）、
 *   版本号约束（>=/<=/>/< 后紧跟 x.y[.z] 版本号，如 >=9.1.0）
 * 文件扩展名白名单：当 . 后为常见文件扩展名（如 sh、cpp、md）时跳过不报告
 *
 * 参考：markdown-punctuation-quality-checker/scripts/miss_punctuation_checker.js (MissPunctuationChecker)
 *       markdown-punctuation-quality-checker/scripts/path_checker.js (PathChecker)
 */
class MissSpaceChecker {
  /**
   * @param {string} inputPath  Markdown 文件/文件夹路径
   * @param {string} outputPath 检查结果总JSON文件路径
   */
  constructor(inputPath, outputPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.outputPath = path.resolve(outputPath);
    this.errors = [];
    this.excludeList = [];
    // 排除文件列表路径，可被测试覆盖以验证异常处理
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.suggestions = {
      punctuation_adjacency: '英文标点符号与英文字母之间应有一个空格，请补充',
      english_number: '英文与数字之间应有一个空格，请补充',
      math_symbol: '数学符号前后应各有一个空格，请补充'
    };
    // 文件扩展名白名单：当 . 后为常见文件扩展名时跳过不报告
    this.fileExtensions = new Set([
      'md', 'js', 'ts', 'cpp', 'c', 'h', 'py', 'json', 'html', 'css',
      'sh', 'log', 'png', 'jpg', 'jpeg', 'gif', 'svg', 'java', 'xml',
      'yaml', 'yml', 'txt', 'csv', 'bat', 'ps1', 'go', 'rs', 'rb',
      'php', 'sql', 'conf', 'cfg', 'ini', 'env', 'vue', 'jsx', 'tsx',
      'htm', 'doc', 'docx', 'xls', 'xlsx', 'ppt', 'pptx', 'exe',
      'drawio', 'excalidraw'
    ]);
  }

  /**
   * 主入口：执行完整检查流程
   * 对应 delta-spec.md 4.3 执行流程步骤1-6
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
      this.checkSpace(filePath);
    });

    // 步骤6: 结果汇总输出 — 单写者中间文件（状态信封＋原子发布＋累积语义，零检出也落盘）
    const results = this.formatResults();
    appendOk(this.outputPath, 'miss_space_checker', results);

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 参考：miss_punctuation_checker.js getMdFiles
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
   * 对应 delta-spec.md 4.3 排除文件机制、Scenario 12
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
   * 对应 delta-design.md DD-003（``` 围栏标记状态机）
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
   * 公式内的 < > , 等属数学语法，不按正文标点/空格规则检查
   * @param {string[]} lines
   * @returns {boolean[]}
   */
  isInMathBlock(lines) {
    const flags = new Array(lines.length).fill(false);
    let inMath = false;
    for (let i = 0; i < lines.length; i++) {
      const t = lines[i].trim();
      if (/^\$\$/.test(t)) {
        // 同一行闭合（$$...$$）：仅本行属于公式块，不改变块状态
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
   * 判断以点号连接的标识符是否为模块路径/包名/方法调用（如 tf.compat.v1.scatter_min、self.dim()、obj.method()）
   * 判定：点号分段数≥3，或任一分段含下划线或数字，或标识符后紧跟 "("（方法/函数调用）。
   * Hello.World 这类两段纯字母写法不算标识符
   * @param {string} token
   * @param {boolean} followedByParen 标识符后是否紧跟 "("
   * @returns {boolean}
   */
  isDottedIdentifier(token, followedByParen) {
    if (followedByParen) return true;
    const segs = token.split('.');
    return segs.length >= 3 || segs.some(s => /[_0-9]/.test(s));
  }

  /**
   * 判断是否为 HTML 注释标签行
   * 检测行是否为 `<!-- ... -->` 格式的注释标签行（含芯片标签/位置标签），标签属性（如 npu="950"）中的 = 为 HTML 语法而非数学比较，跳过不报
   * @param {string} line
   * @returns {boolean}
   */
  isHtmlCommentTag(line) {
    const trimmed = line.trim();
    // 匹配：<!-- ... --> 或含 <!-- 开头（跨行注释的第一行）
    return /^<!--[\s\S]*-->$/.test(trimmed) || trimmed.startsWith('<!--');
  }

  /**
   * 判断行首 HTML 注释是否已在本行闭合
   * 行首 <!-- 且本行含 --> 为单行闭合注释；未闭合则由调用方进入跨行注释状态
   * @param {string} line
   * @returns {boolean} true = 本行闭合（单行注释），false = 未闭合（跨行注释开启行）
   */
  isHtmlCommentClosed(line) {
    return line.includes('-->');
  }

  /**
   * 判断是否为回显/命令行
   * 检测行是否以 `$` 或 `#` 开头的命令行代码（代码段外的行内命令）
   * 对应 delta-spec.md Scenario 5、Scenario 6
   * @param {string} line
   * @returns {boolean}
   */
  isEchoOrCommand(line) {
    const trimmed = line.trim();
    if (trimmed === '') return false;
    return trimmed.startsWith('$') || trimmed.startsWith('#');
  }

  /**
   * 提取行内代码
   * 匹配成对反引号包裹的行内代码（`xxx`），等长替换为反引号占位符（与 excess_space_checker / excess_punctuation_checker 口径一致）
   * 不删除成空字符串：删除会改变字符邻接关系，行内代码两侧的内容直接相邻后可能拼出原文不存在的组合
   * （如 "参见`tf.nn.pad`." 删除后为 "参见."），也可能掩盖原文存在的相邻关系
   * 反引号不属于中文/英文/数字/空白/受检标点，各规则不会跨越它匹配；等长保证 match 位置与原行一致
   * 未闭合的反引号不匹配，原样返回
   * 对应 delta-design.md DD-004、delta-spec.md Scenario 6
   * @param {string} text
   * @returns {string} 行内代码替换为等长占位符后的文本
   */
  extractInlineCode(text) {
    return text.replace(/`[^`]*`/g, (match) => '`'.repeat(match.length));
  }

  /**
   * 解码 HTML 实体（如 &lt; &gt; &quot; &amp;）
   * 不解码时实体的结尾分号会被当作行文标点（如 "a &lt;= b" 被报"数学符号 = 前缺少空格"、"&lt;b" 被报"分号与字母相邻"）
   * 常见实体解码为对应字符参与既有规则；其余命名实体与数字实体替换为等长空格
   * @param {string} text
   * @returns {string}
   */
  decodeHtmlEntities(text) {
    const named = { '&lt;': '<', '&gt;': '>', '&quot;': '"', '&amp;': '&', '&apos;': "'", '&nbsp;': ' ' };
    return text.replace(/&[a-zA-Z][a-zA-Z0-9]*;|&#\d+;/g, (m) => named[m] !== undefined ? named[m] : ' '.repeat(m.length));
  }

  /**
   * 查找行中"未闭合"的 <!-- 起始下标：跳过同一行内成对的 <!-- ... -->，返回其后仍未闭合的 <!-- 位置；无则返回 -1
   * 行中开启的跨行注释（如"正文 <!-- 注释开始"换行后闭合）若不识别，注释内的内容会被当作正文检查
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
   * 移除行内 HTML 注释 <!-- ... -->
   * 非贪婪匹配 <!-- 到 -->，替换为等长空格以保持位置对齐（与 excess_punctuation_checker 口径一致）
   * 仅处理同一行内成对的注释；跨行注释由 checkSpace 的逐行状态机跳过
   * 在 extractInlineCode 之后调用，确保行内代码中的 <!-- --> 不被误处理
   * 依据：HTML 注释（如 <!-- end id9 -->）中的 <、> 为标记语法而非数学比较，
   * 纳入数学符号检查会误报"数学符号前后缺少空格"，故先整体移除
   * @param {string} text
   * @returns {string}
   */
  removeHtmlComments(text) {
    return text.replace(/<!--.*?-->/g, (match) => ' '.repeat(match.length));
  }

  /**
   * 移除 HTML 标签
   * 正则匹配 <...> 形式的 HTML 标签（如 <table>、<td>、<tr style="...">）并移除
   * 仅移除成对的尖括号包裹内容，不影响数学符号比较表达式（如 a < b、5 > 3）
   * 对应 delta-spec.md Scenario 16、delta-design.md DD-004
   * @param {string} text
   * @returns {string} 移除 HTML 标签后的文本
   */
  extractHtmlTags(text) {
    // 正则要求 < 后紧跟字母（HTML 标签名），排除 <=、>= 等数学比较符号被误删
    // 替换为一个空格而非空串：标签两侧的文字原本被标签隔开（如 "updates.<br>The"），删成空串会使
    // 句号与下一个单词直接相邻，被误判为"标点与字母相邻缺少空格"
    return text.replace(/<\/?[a-zA-Z][^>]*>/g, ' ');
  }

  /**
   * 移除 Markdown 链接 URL 和裸 URL
   * 正则1：Markdown 链接 [text](url) → 保留链接文本，移除 URL 部分
   * 正则2：裸 URL（http:// 或 https:// 开头）→ 移除
   * 对应 delta-spec.md Scenario 17
   * @param {string} text
   * @returns {string} 移除 URL 后的文本
   */
  extractMarkdownLinks(text) {
    // 正则1：Markdown 链接 [text](url) → 替换为 $1（保留链接文本）
    let result = text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
    // 正则2：裸 URL → 替换为空
    result = result.replace(/https?:\/\/[^\s)"']+/g, '');
    return result;
  }

  /**
   * 移除 Markdown 删除线 ~~text~~（含未闭合的 ~~ 序列）
   * 依据《文档写作规范》"空格"：~ 前后应加空格；但 ~~text~~ 为 Markdown 删除线语法，
   * 纳入数学符号检查会误报，故先整体移除（成对优先，未成对序列一并移除波浪号本身）
   * @param {string} text
   * @returns {string}
   */
  extractStrikethrough(text) {
    // 成对删除线：~~text~~ 整体移除
    let result = text.replace(/~~[\s\S]*?~~/g, '');
    // 未成对的 ~~ 序列（未闭合删除线）：移除波浪号本身，避免参与数学符号检查
    result = result.replace(/~{2,}/g, '');
    return result;
  }

  /**
   * 移除行内公式 $...$（成对定界的行内公式内容）
   * 依据《文档写作规范》"标点符号"：数学式等结构串整体保持半角，公式内容内的
   * = + - 等符号不参与正文空格检查（如 $ax^2+bx+c=0$ 不报"数学符号前后缺少空格"）
   * @param {string} text
   * @returns {string}
   */
  extractInlineFormulas(text) {
    // 快速路径：没有公式定界符时直接返回，避免对每一行都启动正则扫描
    if (text.indexOf('$') === -1 && text.indexOf('\\(') === -1) return text;
    // 等长空格占位（与配对/连续标点检查口径一致）：删除会使公式两侧的内容直接相邻
    return text
      .replace(/\$[^$\n]+\$/g, (match) => ' '.repeat(match.length))
      .replace(/\\\([\s\S]*?\\\)/g, (match) => ' '.repeat(match.length));
  }

  /**
   * 规则1：英文标点邻接检测
   * 正则检测英文标点（. , ; : ! ?）直接与英文字母相邻且无空格的情况（如 Hello,World、Hello.World）
   * 方案B：仅检测标点邻接，不检测驼峰命名边界（myVar 不报告）
   * 对应 delta-spec.md Scenario 1、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkEnglishPunctuationAdjacency(text, lineNum, filePath) {
    // 匹配：英文字母+ + 英文标点 + 英文字母+ （三者直接相邻，无空格）
    // 如 Hello,World → 匹配 "Hello,World"；Hello, World → 不匹配（逗号后有空格）
    // 以点号连接的模块路径/方法调用（如 tf.compat.v1.scatter_min、self.dim()）是单个标识符，其中的点号不是句读，先等长掩去
    const masked = text.replace(/[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+/g, (tok, offset, str) => {
      const followedByParen = /^\s*\(/.test(str.slice(offset + tok.length));
      return (tok.indexOf('.') !== -1 && this.isDottedIdentifier(tok, followedByParen)) ? ' '.repeat(tok.length) : tok;
    });
    const re = /[a-zA-Z]+[.,;:!?][a-zA-Z]+/g;
    let match;
    while ((match = re.exec(masked)) !== null) {
      const snippet = match[0];

      // 文件扩展名白名单：当匹配的标点为 . 时，检查 . 后的部分是否为常见文件扩展名
      // 如 env.sh → sh 在白名单中 → 跳过；Hello.World → World 不在白名单中 → 报告
      const dotIdx = snippet.indexOf('.');
      if (dotIdx !== -1) {
        const ext = snippet.substring(dotIdx + 1).toLowerCase();
        if (this.fileExtensions.has(ext)) {
          continue;
        }
      }

      // 标点符号参与描述，便于用户定位是哪个符号（如 Hello,World 中的 ","）
      const punctuation = snippet.replace(/[a-zA-Z]/g, '');
      this.errors.push({
        type: 'punctuation_adjacency',
        message: '英文标点符号"' + punctuation + '"与英文字母相邻缺少空格',
        line: lineNum,
        filePath: filePath,
        snippet: snippet
      });
    }
  }

  /**
   * 规则2：英文与数字间空格检测
   * 正则检测英文字母与数字相邻且无空格的情况（如 IP112、12types）
   * 对应 delta-spec.md Scenario 2、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkEnglishNumberSpacing(text, lineNum, filePath) {
    // 匹配字母与数字混合的 token（同时包含字母和数字即说明缺少空格）
    // 如 IP112 → 匹配 "IP112"；IP 112 → 分别为 "IP" 和 "112"，不匹配
    const tokenRe = /[a-zA-Z0-9]+/g;
    let match;
    while ((match = tokenRe.exec(text)) !== null) {
      const token = match[0];
      const hasLetter = /[a-zA-Z]/.test(token);
      const hasDigit = /\d/.test(token);
      if (hasLetter && hasDigit) {
        this.errors.push({
          type: 'english_number',
          message: '英文与数字连写"' + token + '"之间缺少空格',
          line: lineNum,
          filePath: filePath,
          snippet: token
        });
      }
    }
  }

  /**
   * 判断行是否疑似代码片段（正文裸写场景）
   * 识别 C/C++ 等代码的高置信特征：作用域符 ::、流/移位运算符 << 与 >>、成员访问 ->
   * 命中时按代码内容引导报错（建议用行内代码或代码块呈现），而非按数学符号空格引导
   * （与 pair_punctuation_checker 的 looksLikeCodeSnippet 口径一致）
   * @param {string} line
   * @returns {boolean}
   */
  looksLikeCodeSnippet(line) {
    return /::|<<|>>|->/.test(line);
  }

  /**
   * 规则3：数学符号前后空格检测
   * 正则检测数学符号（= ≠ ≈ ÷ > < >= ≥ <= ≤）前后缺少空格的情况（如 a=b、x≥y、5>3）
   * 对应 delta-spec.md Scenario 3、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkMathSymbolSpacing(text, lineNum, filePath) {
    // 数学符号（多字符优先匹配：>= 在 > 之前，<= 在 < 之前；~ 依据《文档写作规范》"空格"规则纳入）
    const symbolRe = /(>=|<=|≥|≤|≠|≈|÷|=|>|<|~)/g;
    // 疑似代码片段（::、<<、>>、-> 特征）：按代码内容引导报错而非按数学符号空格引导
    const codeLike = this.looksLikeCodeSnippet(text);
    let match;
    while ((match = symbolRe.exec(text)) !== null) {
      const symbol = match[0];
      const startIdx = match.index;
      const endIdx = startIdx + symbol.length;

      // 版本号结构串豁免：比较符号后紧跟版本号（如 >=9.1.0、<2.0、">=9.1.0"）时，
      // 属版本约束表达式而非数学运算（与取值范围/shape 等结构串整体半角的口径一致），不检查空格。
      // 仅豁免 >=、<=、>、< 四种比较符号；= 与 ~ 不豁免（行文语境更常见）；
      // 版本号须为多段数字（x.y / x.y.z 形式，至少一个点），单数字（如 >-20、2~8）不豁免
      if ((symbol === '>=' || symbol === '<=' || symbol === '>' || symbol === '<')
        && /^\d+(\.\d+)+/.test(text.substring(endIdx))) {
        continue;
      }

      // 检查符号前是否有空格（行首视为合规）
      const beforeChar = startIdx > 0 ? text[startIdx - 1] : '';
      const beforeOk = startIdx === 0 || beforeChar === ' ' || beforeChar === '\t';

      // 检查符号后是否有空格（行尾视为合规）
      const afterChar = endIdx < text.length ? text[endIdx] : '';
      const afterOk = endIdx === text.length || afterChar === ' ' || afterChar === '\t';

      if (!beforeOk || !afterOk) {
        // 扩展 snippet 到周围非空格字符（完整表达式片段）
        let snippetStart = startIdx;
        while (snippetStart > 0 && text[snippetStart - 1] !== ' ' && text[snippetStart - 1] !== '\t') {
          snippetStart--;
        }
        let snippetEnd = endIdx;
        while (snippetEnd < text.length && text[snippetEnd] !== ' ' && text[snippetEnd] !== '\t') {
          snippetEnd++;
        }
        const snippet = text.substring(snippetStart, snippetEnd);

        this.errors.push({
          type: 'math_symbol',
          message: codeLike
            ? '疑似代码内容：数学符号"' + symbol + '"前后缺少空格'
            : '数学符号"' + symbol + '"前后缺少空格',
          line: lineNum,
          filePath: filePath,
          snippet: snippet,
          suggestion: codeLike
            ? '正文中出现代码片段，建议用行内代码（反引号）或代码块呈现，包裹后此类报错自动消除'
            : undefined
        });

        // 跳过已报告的片段，避免相邻符号重复报告
        symbolRe.lastIndex = snippetEnd;
      }
    }
  }

  /**
   * 对单个文件执行空格检查
   * 读取文件内容，识别代码段状态，逐行跳过代码段和回显/命令行，
   * 提取行内代码后对剩余内容执行 3 条空格校验规则
   * HTML 注释跳过口径：行首 <!-- 的单行闭合注释行直接跳过；未闭合时进入跨行注释状态，
   * 注释区间内的行（含闭合行 -->）全部跳过；行内嵌入的成对 <!-- ... --> 由 removeHtmlComments 移除
   * 对应 delta-design.md 6.1.2 方法说明、delta-spec.md Scenario 13（单文件读取失败跳过）
   * @param {string} filePath
   */
  checkSpace(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      // 统一换行符：按 \n 切分会残留 \r
      const lines = content.split(/\r?\n/);
      const codeBlockFlags = this.isInCodeBlock(lines);
      const mathBlockFlags = this.isInMathBlock(lines);
      const frontMatterFlags = this.isInFrontMatter(lines);

      // 跨行 HTML 注释状态：行首 <!-- 开启且本行未闭合时置位，遇到含 --> 的行闭合
      let inHtmlComment = false;

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 跳过代码段内行（含围栏标记行）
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

        // 跳过 HTML 注释标签行（芯片标签/位置标签等，标签属性中的 = 不参与数学符号检查）；
        // 行首 <!-- 且本行未闭合 → 进入跨行注释状态
        if (this.isHtmlCommentTag(line)) {
          if (!this.isHtmlCommentClosed(line)) {
            inHtmlComment = true;
          }
          return;
        }

        // 跳过回显/命令行
        if (this.isEchoOrCommand(line)) return;

        // 行中开启的跨行 HTML 注释：同一行成对注释之外仍有未闭合的 <!-- 时，其后的内容属注释，
        // 进入跨行注释状态；注释前的正文仍检查（行首开启的情况已在上面整体跳过）。
        // 须在行内代码/行内公式掩码之后查找：行内代码里的未配对 <!--（如"注释以 `<!--` 开头"）不是注释起点，
        // 否则会误入跨行注释状态，导致其后整份文档漏检（掩码等长，下标与原行一致）
        let checkLine = line;
        const unclosedOpen = this.findUnclosedCommentOpen(this.extractInlineFormulas(this.extractInlineCode(line)));
        if (unclosedOpen !== -1) {
          inHtmlComment = true;
          checkLine = line.slice(0, unclosedOpen);
          if (checkLine.trim() === '') return;
        }

        // 提取并跳过行内代码（反引号包裹内容），解码 HTML 实体，移除行内 HTML 注释，移除 HTML 标签，移除 Markdown 链接 URL 和裸 URL，移除删除线 ~~...~~，移除行内公式 $...$
        const noCode = this.decodeHtmlEntities(this.extractInlineCode(checkLine));
        const noComment = this.removeHtmlComments(noCode);
        const noStrike = this.extractStrikethrough(noComment);
        const noFormula = this.extractInlineFormulas(noStrike);
        const noTags = this.extractHtmlTags(noFormula);
        const textToCheck = this.extractMarkdownLinks(noTags);

        // 执行 3 条空格校验规则
        this.checkEnglishPunctuationAdjacency(textToCheck, lineNum, filePath);
        // this.checkEnglishNumberSpacing(textToCheck, lineNum, filePath);  // 暂时注释：英文与数字间空格不检查
        this.checkMathSymbolSpacing(textToCheck, lineNum, filePath);
      });
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构，生成 location 字段
   * 对应 delta-spec.md 4.3 输出格式、delta-design.md DD-005
   * 参考：miss_punctuation_checker.js formatResults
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
        rule_name: '缺少空格',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: error.suggestion || this.suggestions[error.type] || '请检查空格'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md 6.1.7 日志设计
   * 参考：miss_punctuation_checker.js printReport
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 缺少空格检查通过，没有发现错误！');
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

    console.log(`检查结果已保存到: ${this.outputPath}`);
  }
}

/**
 * CLI 入口函数
 * 对应 delta-design.md 6.1.5 API接口设计、delta-spec.md Scenario 9
 * 调用方式：node miss_space_checker.js <Markdown文件/文件夹路径> <中间信封JSON文件路径（<中间目录>/intermediate/miss_space_checker.json）>
 */
function main() {
  const args = process.argv.slice(2);

  // 步骤1: 参数校验
  if (args.length < 2) {
    console.log('使用方法: node miss_space_checker.js <Markdown文件/文件夹路径> '
      + '<中间信封JSON文件路径（<中间目录>/intermediate/miss_space_checker.json）>');
    console.log('示例: node miss_space_checker.js ./docs ./intermediate/miss_space_checker.json');
    console.log('示例: node miss_space_checker.js ./README.md ./intermediate/miss_space_checker.json');
    process.exit(1);
  }

  const inputPath = args[0];
  const outputPath = args[1];

  // G.NOD.02: 规范化路径，防范目录遍历
  const normalizedInput = path.resolve(path.normalize(inputPath));
  const normalizedOutput = path.resolve(path.normalize(outputPath));

  // G.NOD.02: 校验规范化后路径不含 .. 防止目录遍历
  if (normalizedInput.includes('..') || normalizedOutput.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }

  // 步骤1: 输入路径必须存在
  if (!fs.existsSync(normalizedInput)) {
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  // 确保总JSON文件的父目录存在（Scenario 11）
  const outputDir = path.dirname(normalizedOutput);
  if (!fs.existsSync(outputDir)) {
    fs.mkdirSync(outputDir, { recursive: true });
  }

  try {
    const checker = new MissSpaceChecker(normalizedInput, normalizedOutput);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    // 异常落信封（status=error），供合并器基于文件系统事实感知本来源失败
    writeError(normalizedOutput, 'miss_space_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { MissSpaceChecker };
