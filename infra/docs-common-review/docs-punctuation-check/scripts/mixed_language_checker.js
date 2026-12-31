// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { writeError } = require('./intermediate_writer');

/**
 * MixedLanguageChecker - 中英文标点混用检查器（两阶段：脚本确定可机械判定的部分，其余交 LLM 判定）
 *
 * 阶段 1（脚本）node mixed_language_checker.js <输入> <候选信封.json>
 *   - 直接报出（不依赖判断）：全角数字（数字半角）；全角括号包裹的结构串（结构串半角）；
 *     含两个及以上英文功能词的分句（英文句子）中的全角标点（英文文档中不含汉字的分句同此）；
 *     中文分句里的英文省略号 "..."
 *   - 中文文档里不含汉字、也无英文功能词证据的分句（如参数表单元格"x（const aclTensor*）"）按文档主导
 *     语言先视为中文语境——仅在不会因此报出问题时直接采用；否则列入候选信封的 context_request，分两类：
 *       type=context    上述分句的语境会影响报出结果 → 其语境是中文还是英文
 *       type=punctuation 中文分句里按跳过规则（数字内部、时间/代码冒号、缩写点、章节号、扩展名、列表编号、
 *                       结构串、函数调用、成员访问、占位符、撇号）处理后仍存在的半角标点 → 是否可接受
 *                       （如"维度(shape)"这类模板写法）
 *   待判定分句按文本去重，同一写法只判一次
 * 阶段 2（LLM，见 SKILL.md 步骤 2.1.3.1）对每个待判定分句给出结论，以编号对应写入判定文件
 * 阶段 3（脚本）node mixed_language_checker.js <输入> <最终信封.json> --context=<判定文件.json>
 *   按结论完成检查：context 项判为英文语境 → 其中的全角标点报出，判为中文语境 → 其中（经跳过规则后的）
 *   半角标点报出；punctuation 项判为 wrong → 对应半角标点报出。未获结论或 unsure 的分句跳过并计数
 *
 * 跳过区域：代码块、行内代码、YAML front matter、HTML 注释/标签、链接 URL
 *
 * 参考：markdown-punctuation-quality-checker/scripts/miss_space_checker.js (MissSpaceChecker)
 *       markdown-punctuation-quality-checker/scripts/path_checker.js (PathChecker)
 */
class MixedLanguageChecker {
  /**
   * @param {string[]} inputPaths  Markdown 文件/文件夹路径数组
   * @param {string} outputPath    信封文件路径
   * @param {Map<number, {lang:string, verdict:string}>|null} contextLabels  阶段 3 的 LLM 判定（编号 → 结论）；阶段 1 传 null
   */
  constructor(inputPaths, outputPath, contextLabels) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPaths = inputPaths.map(p => path.resolve(p));
    this.outputPath = path.resolve(outputPath);
    this.contextLabels = contextLabels || null;
    this.errors = [];
    this.excludeList = [];
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    this.clauseSeq = 0;            // 待判定分句编号（按文本去重；阶段 1 与阶段 3 的遍历顺序一致，编号可对应）
    this.pendingByKey = new Map(); // 分句文本 → 编号
    this.contextRequest = [];      // 阶段 1 输出：待 LLM 判定的分句
    this.unresolvedClauses = 0;    // 阶段 3 统计：未获结论或 unsure 而跳过的分句数

    // 标点对照表：英文半角 → 中文全角（11 组）
    this.punctuationMap = {
      ',': '，',   // 逗号
      '.': '。',   // 句号（小数点除外）
      ':': '：',   // 冒号（时间冒号除外）
      ';': '；',   // 分号
      '?': '？',   // 问号
      '!': '！',   // 感叹号
      '(': '（',   // 圆括号
      ')': '）',
      '[': '【',   // 方括号
      ']': '】',
      '{': '｛',   // 花括号
      '}': '｝',
      '"': '\u201c\u201d',    // 直引号 → 弯引号（中文语境中）
      "'": '\u2018\u2019',    // 直单引号 → 弯单引号（中文语境中）
      '...': '……', // 省略号
    };

    // 反向对照表：中文全角 → 英文半角（用于检查英文语境中的全角标点）
    this.reversePunctuationMap = {};
    for (const [en, cn] of Object.entries(this.punctuationMap)) {
      for (const cnChar of [...cn]) {
        this.reversePunctuationMap[cnChar] = en;
      }
    }

    // 分句边界（中文句末与分句标点）
    this.clauseBoundaries = '。！？；：';
    this.cjkRe = /[\u4E00-\u9FFF]/;
    // 受检标点：分句不含受检标点时无需判定
    this.checkablePunct = new RegExp('[,.:;?!()\\[\\]{}"\''
      + Object.keys(this.reversePunctuationMap).join('').replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ']|\\.\\.\\.');

    // 缩写白名单（3.9 从严校验）
    this.abbreviations = [
      'e.g.', 'i.e.', 'vs.', 'Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.', 'etc.'
    ];

    this.suggestions = {
      comma: '中文段落中应使用中文全角逗号"，"，请修正',
      period: '中文段落句末应使用中文全角句号"。"，请修正',
      colon: '中文段落中应使用中文全角冒号"："，请修正',
      semicolon: '中文段落中应使用中文全角分号"；"，请修正',
      question: '中文段落中应使用中文全角问号"？"，请修正',
      exclamation: '中文段落中应使用中文全角感叹号"！"，请修正',
      parenthesis: '中文段落中应使用中文全角括号"（）"，请修正',
      bracket: '中文段落中应使用中文全角方括号"【】"，请修正',
      brace: '中文段落中应使用中文全角花括号"｛｝"，请修正',
      quote: '中文段落中应使用中文弯引号\u201c\u201d\u2018\u2019，请修正',
      ellipsis: '中文段落中应使用中文省略号"……"，请修正',
      en_comma: '英文片段中应使用英文半角逗号","，请修正',
      en_period: '英文片段中应使用英文半角句号"."，请修正',
      en_colon: '英文片段中应使用英文半角冒号":"，请修正',
      en_semicolon: '英文片段中应使用英文半角分号";"，请修正',
      en_question: '英文片段中应使用英文半角问号"?"，请修正',
      en_exclamation: '英文片段中应使用英文半角感叹号"!"，请修正',
      en_parenthesis: '英文片段中应使用英文半角括号"()"，请修正',
      en_bracket: '英文片段中应使用英文半角方括号"[]"，请修正',
      en_brace: '英文片段中应使用英文半角花括号"{}"，请修正',
      structured_fullwidth: '结构串应整体保持半角格式，请将全角括号与内部逗号改为半角（如 （0，100） 改为 (0, 100)）',
      fullwidth_digit: '数字应使用半角字符，请将全角数字０-９改为半角0-9'
    };
  }

  /**
   * 主入口：收集文件并执行检查
   * @returns {Array} 检查结果数组（阶段 1 为可直接确定的检出；阶段 3 为全部检出）
   */
  checkFile() {
    let mdFiles = [];
    for (const inputPath of this.inputPaths) {
      const stat = fs.statSync(inputPath);
      if (stat.isFile()) {
        mdFiles.push(inputPath);
      } else if (stat.isDirectory()) {
        this.loadExcludeList();
        mdFiles.push(...this.getMdFiles(inputPath).filter(fp => !this.excludeList.includes(path.basename(fp))));
      }
    }
    // 多路径重叠时去重，避免重复检出
    mdFiles = [...new Set(mdFiles.map(fp => path.resolve(fp)))];

    this.errors = [];
    this.clauseSeq = 0;
    this.pendingByKey = new Map();
    this.contextRequest = [];
    this.unresolvedClauses = 0;
    mdFiles.forEach(filePath => {
      this.checkFileContent(filePath);
    });

    const results = this.formatResults();
    if (this.contextLabels) {
      // 阶段 3：最终结果（合并器预期来源 mixed_language_verified）
      this.writeEnvelope({
        status: 'ok',
        worker: 'mixed_language_verified',
        findings: results,
        error: null,
        context_unresolved: this.unresolvedClauses,
      });
    } else {
      // 阶段 1：候选信封——findings 为可直接确定的检出；context_request 为待 LLM 判定的分句。
      // 本文件不在合并器预期来源清单内；待判定分句未经 LLM 判定前不产出任何混用检出
      this.writeEnvelope({
        status: 'ok',
        worker: 'mixed_language_checker',
        findings: results,
        error: null,
        context_request: this.contextRequest,
      });
    }
    return results;
  }

  /**
   * 写状态信封（原子发布：先写 .tmp 再 rename；覆盖写——两阶段均须对整个文档列表只调用一次）
   */
  writeEnvelope(envelope) {
    const target = path.resolve(this.outputPath);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    const tmpPath = target + '.tmp';
    fs.writeFileSync(tmpPath, JSON.stringify(envelope, null, 2), 'utf8');
    fs.renameSync(tmpPath, target);
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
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
   * 加载排除文件列表（assets/exclude-files.json，异常时跳过排除逻辑）
   */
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
   * Markdown 结构解析
   * 逐行状态机解析，标记每行区域类型，返回可检查文本（已剥离代码块、front matter、HTML 注释/标签、
   * 行内代码、链接 URL、表格分隔符、标题/列表/引用块语法标记）
   * @param {string[]} lines 文件行数组
   * @param {boolean} [maskInlineCode] 为 true 时行内代码不删除，而是等长替换为占位符 \uE000（供结构串半角检查使用：
   *   括注内含行内代码即为混合内容，不是"取值范围/shape/数学式"结构串）
   * @returns {Array<{lineNum:number,type:string,text:string}>}
   */
  parseMarkdownStructure(lines, maskInlineCode = false) {
    const result = [];
    let inCodeBlock = false;
    let inFrontMatter = false;
    let inMathBlock = false;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const lineNum = i + 1;
      let type = 'normal';
      let text = line;

      // 代码块状态机（围栏 ``` 标记）
      if (line.trim().startsWith('```')) {
        inCodeBlock = !inCodeBlock;
        result.push({ lineNum, type: 'codeBlock', text: '' });
        continue;
      }
      if (inCodeBlock) {
        result.push({ lineNum, type: 'codeBlock', text: '' });
        continue;
      }

      // 公式块状态机（$$ ... $$ 可跨行；公式内的括号、逗号等属数学语法，不按正文标点检查）
      if (/^\s*\$\$/.test(line)) {
        const opens = !inMathBlock;
        // 同一行内闭合的 $$...$$ 不改变块状态
        inMathBlock = opens ? !/\$\$\s*$/.test(line.trim().slice(2)) : false;
        result.push({ lineNum, type: 'mathBlock', text: '' });
        continue;
      }
      if (inMathBlock) {
        result.push({ lineNum, type: 'mathBlock', text: '' });
        continue;
      }

      // YAML front matter（文件开头 --- ... ---）
      if (i === 0 && line.trim() === '---') {
        inFrontMatter = true;
        result.push({ lineNum, type: 'frontMatter', text: '' });
        continue;
      }
      if (inFrontMatter) {
        if (line.trim() === '---' || line.trim() === '...') {
          inFrontMatter = false;
        }
        result.push({ lineNum, type: 'frontMatter', text: '' });
        continue;
      }

      // HTML 注释（<!-- -->）
      text = text.replace(/<!--[\s\S]*?-->/g, '');
      // HTML 标签（<br>, <img>, 等）
      text = text.replace(/<\/?[a-zA-Z][^>]*>/g, '');
      // GitHub 引用块告警标记（[!NOTE] 等）属语法标记，剥离后仅检查内容文本
      text = text.replace(/\[!(?:NOTE|TIP|CAUTION|WARNING|IMPORTANT)\]/gi, '');
      // 行内代码（反引号包裹内容）
      text = maskInlineCode
        ? text.replace(/`[^`]+`/g, (m) => '\uE000'.repeat(m.length))
        : text.replace(/`[^`]+`/g, '');
      // 行内公式（$...$）—— 数学语法不按正文标点检查
      text = text.replace(/\$[^$\n]+\$/g, '').replace(/\\\([\s\S]*?\\\)/g, '');
      // 图片 alt 文本：![alt](url) —— 保留 alt 文本（须先于链接处理）
      text = text.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
      // 链接 URL：[text](url) —— 跳过 URL 部分，保留 text
      text = text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');

      // 表格结构符（| --- |）—— 跳过结构符行
      if (/^\|[\s-:|]+\|?\s*$/.test(text.trim())) {
        result.push({ lineNum, type: 'tableSeparator', text: '' });
        continue;
      }
      // 表格单元格内容：剥离 | 分隔符，保留单元格内容
      if (text.trim().startsWith('|') && text.trim().endsWith('|')) {
        text = text.replace(/^\|/, '').replace(/\|$/, '').replace(/\|/g, ' ');
      }
      // 标题标记（#）—— 检查标题文本
      const headingMatch = text.match(/^(#{1,6})\s+(.*)$/);
      if (headingMatch) {
        text = headingMatch[2];
      }
      // 列表标记（-、*、1.）—— 检查列表项内容
      const unorderedListMatch = text.match(/^(\s*)([-*+])\s+(.*)$/);
      if (unorderedListMatch) {
        text = unorderedListMatch[3];
      }
      const orderedListMatch = text.match(/^(\s*)(\d+)\.\s+(.*)$/);
      if (orderedListMatch) {
        text = orderedListMatch[3];
      }
      // 引用块（>）—— 剥离 > 语法符后检查内容
      const blockquoteMatch = text.match(/^(\s*)>\s?(.*)$/);
      if (blockquoteMatch) {
        text = blockquoteMatch[2];
      }

      result.push({ lineNum, type, text });
    }

    return result;
  }

  // ============================================================
  // 分句切分
  // ============================================================

  /**
   * 按分句边界（。！？；：）切分一行可检查文本，边界字符归其前一个分句
   * @returns {Array<{start:number,end:number,text:string}>}（过滤掉空白分句）
   */
  splitClauses(text) {
    const clauses = [];
    let start = 0;
    for (let i = 0; i < text.length; i++) {
      if (this.clauseBoundaries.includes(text[i])) {
        clauses.push({ start, end: i + 1, text: text.substring(start, i + 1) });
        start = i + 1;
      }
    }
    if (start < text.length) {
      clauses.push({ start, end: text.length, text: text.substring(start) });
    }
    return clauses.filter(c => c.text.trim().length > 0);
  }

  /**
   * 文档主导语言：正文中汉字字符数不少于 20 → 中文文档；否则 → 英文文档。
   * 刻意偏向中文：中文文档可能以格式名、数据类型等表格为主，汉字占字符比例可以很低（如 aclnnNpuFormatCast.md），
   * 按比例判定会把它误判为英文文档，进而把其中不含汉字的单元格当成英文语境误报；
   * 反之，英文文档即使被误判为中文，其中真正的英文句子仍会因含英文功能词而被识别，不会产生误报。
   * 文档主导语言作为先验，用于修正局部歧义：中文文档里不含汉字的片段（如参数表单元格）默认按中文语境处理
   */
  detectDocumentLanguage(structure) {
    let cjk = 0;
    for (const l of structure) {
      if (l.type !== 'normal' || !l.text) continue;
      for (const ch of l.text) {
        if (this.cjkRe.test(ch)) cjk++;
      }
    }
    return cjk >= 20 ? 'chinese' : 'english';
  }

  /**
   * 英文功能词计数：英文语境须由片段自身的证据确定——含两个及以上英文功能词（the/of/and/is/must/not…）
   * 的片段才是英文句子；只由标识符、类型名、格式名组成的片段（如"x（const aclTensor*）"、"aclnnStatus："）
   * 不构成英文语境
   */
  countEnglishFunctionWords(text) {
    const re = /\b(the|of|and|or|is|are|was|were|be|been|being|not|no|for|with|to|in|on|at|by|from|as|that|this|these|those|it|its|if|then|when|must|should|can|cannot|will|shall|may|which|where|while|than|into|each|all|any|only|also|has|have|had|do|does|did)\b/gi;
    return (text.match(re) || []).length;
  }

  // ============================================================
  // 不依赖语境的跳过规则
  // ============================================================

  /** 标点两侧均为数字 → 半角（小数点、千分位逗号、版本号点） */
  isNumberInternalPunctuation(leftChar, rightChar) {
    return /\d/.test(leftChar) && /\d/.test(rightChar);
  }

  /** 时间冒号：\d{1,2}:\d{2} */
  isTimeColon(text, pos) {
    let leftStart = pos;
    for (let i = pos - 1; i >= 0; i--) {
      if (/\d/.test(text[i])) {
        leftStart = i;
      } else {
        break;
      }
    }
    let rightEnd = pos;
    for (let i = pos + 1; i < text.length; i++) {
      if (/\d/.test(text[i])) {
        rightEnd = i + 1;
      } else {
        break;
      }
    }
    const leftDigits = text.substring(leftStart, pos);
    const rightDigits = text.substring(pos + 1, rightEnd);
    return leftDigits.length >= 1 && leftDigits.length <= 2 && rightDigits.length === 2;
  }

  /** 缩写点（白名单内） */
  isAbbreviation(text, pos) {
    for (const abbr of this.abbreviations) {
      for (let start = Math.max(0, pos - abbr.length + 1); start <= pos; start++) {
        if (start + abbr.length > text.length) continue;
        if (text.substring(start, start + abbr.length) === abbr && pos >= start && pos < start + abbr.length) {
          return true;
        }
      }
    }
    return false;
  }

  /** 章节号：\d+\.\d+(\.\d+)* */
  isChapterNumber(text, pos) {
    let leftStart = pos;
    for (let i = pos - 1; i >= 0; i--) {
      if (/\d/.test(text[i])) {
        leftStart = i;
      } else if (text[i] === '.') {
        let hasDigitBefore = false;
        for (let j = i - 1; j >= 0; j--) {
          if (/\d/.test(text[j])) {
            leftStart = j;
            hasDigitBefore = true;
          } else {
            break;
          }
        }
        if (hasDigitBefore) {
          i = leftStart - 1;
          continue;
        }
        break;
      } else {
        break;
      }
    }
    let rightEnd = pos;
    for (let i = pos + 1; i < text.length; i++) {
      if (/\d/.test(text[i])) {
        rightEnd = i + 1;
      } else if (text[i] === '.') {
        let hasDigitAfter = false;
        for (let j = i + 1; j < text.length; j++) {
          if (/\d/.test(text[j])) {
            rightEnd = j + 1;
            hasDigitAfter = true;
          } else {
            break;
          }
        }
        if (hasDigitAfter) {
          i = rightEnd - 1;
          continue;
        }
        break;
      } else {
        break;
      }
    }
    return pos - leftStart >= 1 && rightEnd - pos - 1 >= 1;
  }

  /** 文件扩展名：\.\w{2,5}，点号前不是数字 */
  isFileExtension(text, pos) {
    const after = text[pos + 1];
    if (!after || !/[a-zA-Z]/.test(after)) return false;
    let extEnd = pos + 1;
    for (let i = pos + 1; i < text.length; i++) {
      if (/[a-zA-Z]/.test(text[i])) {
        extEnd = i + 1;
      } else {
        break;
      }
    }
    const ext = text.substring(pos + 1, extEnd);
    if (ext.length < 2 || ext.length > 5) return false;
    const before = text[pos - 1];
    if (before && /\d/.test(before)) return false;
    return true;
  }

  /** 列表编号：^\s*\d+\. */
  isListItemNumber(text, pos) {
    for (let i = pos - 1; i >= 0; i--) {
      if (/\d/.test(text[i]) || text[i] === ' ' || text[i] === '\t') continue;
      return false;
    }
    const after = text[pos + 1];
    return after === ' ' || after === '\t';
  }

  /**
   * 括号内容是否为结构串（取值范围、shape、数学式、代码、版本号等）：内容不含 CJK，仅由字母/数字/下划线/
   * 空白/常见半角符号组成，且含数字、逗号、下划线、等号或嵌套括号之一（纯英文短语注解不算结构串）
   */
  isStructuredContent(content) {
    if (!content || content.trim() === '') return false;
    if (this.cjkRe.test(content)) return false;
    if (!/^[\w\s,.\-+:;()\[\]{}<>=\/]*$/.test(content)) return false;
    return /[\d,_=()\[\]{}]/.test(content);
  }

  /** 内容（全角逗号已归一化）是否为"含分隔符的结构串"：必须含逗号/分号分隔且无 CJK 与其他中文标点 */
  isStructuredRange(content) {
    if (!content || content.trim() === '') return false;
    if (/[\u4e00-\u9fff]/.test(content)) return false;
    if (!/^[\w\s,;.\-+:;=()<>*\/]+$/.test(content)) return false;
    return /[,;]/.test(content);
  }

  /**
   * 从 openPos（开括号位置）起查找配对的闭括号位置（不越过 end）；找不到返回 -1
   */
  matchClose(text, openPos, open, close, end) {
    let depth = 0;
    for (let i = openPos; i < end; i++) {
      if (text[i] === open) depth++;
      else if (text[i] === close) {
        depth--;
        if (depth === 0) return i;
      }
    }
    return -1;
  }

  /**
   * 半角开括号是否属于"整体保持半角"的结构串/代码（取值范围、shape、函数调用、下标、占位符）
   * @returns {number} 闭括号位置；不属于时返回 -1
   */
  halfWidthGroupEnd(text, pos, end) {
    const open = text[pos];
    const close = { '(': ')', '[': ']', '{': '}' }[open];
    // 混用括号的取值范围（左闭右开 [0, N)、左开右闭 (0, N]）：闭括号为另一种类型，内容以逗号分隔，
    // 边界可为数值、标识符或描述文字（如 [0, varRef首维大小)）——整体保持半角
    const crossClose = open === '[' ? ')' : (open === '(' ? ']' : null);
    if (crossClose) {
      let j = pos + 1;
      while (j < end && text[j] !== close && text[j] !== crossClose && !'([{'.includes(text[j])) j++;
      if (j < end && text[j] === crossClose && /[,，]/.test(text.substring(pos + 1, j))) return j;
    }
    const closePos = this.matchClose(text, pos, open, close, end);
    if (closePos === -1) return -1;
    const content = text.substring(pos + 1, closePos);
    const before = pos > 0 ? text[pos - 1] : '';
    if (this.isStructuredContent(content)) return closePos;                      // (0, 100)、(batch, seq_len, dim)、[0, 1]
    if (/[A-Za-z0-9_]/.test(before)) return closePos;                             // len(perm)、numel(self)、x[0]
    if (open === '{' && before === '$') return closePos;                          // ${op_name}
    return -1;
  }

  /**
   * 全角开括号包裹的是"含分隔符的结构串"时，归"结构串半角"规则报告，本规则跳过整组
   * @returns {number} 闭括号位置；不属于时返回 -1
   */
  fullWidthGroupEnd(text, pos, end) {
    const openers = { '（': '）', '【': '】', '｛': '｝' };
    if (!openers[text[pos]]) return -1;
    const closePos = this.matchClose(text, pos, text[pos], openers[text[pos]], end);
    if (closePos === -1) return -1;
    const normalized = text.substring(pos + 1, closePos).replace(/，/g, ',').replace(/；/g, ';');
    return this.isStructuredRange(normalized) ? closePos : -1;
  }

  /**
   * 中文语境中的半角标点是否属于不检查的情形
   * @returns {number|boolean} 需跳过整组时返回闭括号位置；仅需跳过当前字符时返回 true；否则 false
   */
  skipHalfWidth(text, pos, start, end) {
    const char = text[pos];
    const left = pos > start ? text[pos - 1] : '';
    const right = pos + 1 < end ? text[pos + 1] : '';
    if (this.isNumberInternalPunctuation(left, right)) return true;
    switch (char) {
      case ':':
        if (this.isTimeColon(text, pos)) return true;
        // URL 协议（http://）与无空格的代码式冒号（key:value）
        if (right === '/' || (/[A-Za-z0-9]/.test(left) && /[A-Za-z0-9/]/.test(right))) return true;
        return false;
      case '.':
        if (this.isAbbreviation(text, pos) || this.isChapterNumber(text, pos)) return true;
        if (this.isFileExtension(text, pos) || this.isListItemNumber(text, pos)) return true;
        // 标识符之间的点：成员访问/路径（如 self.shape、torch.nn）
        if (/[A-Za-z0-9_]/.test(left) && /[A-Za-z0-9_]/.test(right)) return true;
        return false;
      case ',':
        // 无空格的代码式逗号（如 a,b）
        if (/[A-Za-z0-9]/.test(left) && /[A-Za-z0-9]/.test(right)) return true;
        return false;
      case '(':
      case '[':
      case '{': {
        const groupEnd = this.halfWidthGroupEnd(text, pos, end);
        return groupEnd !== -1 ? groupEnd : false;
      }
      case "'":
        // 字母之间的撇号（缩写/所有格，如 don't、Tensor's）
        return /[A-Za-z]/.test(left) && /[A-Za-z]/.test(right);
      default:
        return false;
    }
  }

  /** 位置 pos 处是否为英文省略号 "..." 的起点 */
  isEllipsisAt(text, pos) {
    return text[pos] === '.' && text[pos + 1] === '.' && text[pos + 2] === '.';
  }

  /**
   * 分句中经跳过规则处理后仍存在的半角受检标点位置（"..." 按省略号整体处理，返回其起始位置）
   * @returns {number[]}
   */
  residualHalfWidth(text, start, end) {
    const positions = [];
    for (let i = start; i < end; i++) {
      const char = text[i];
      if (char === '.' && text[i + 1] === '.' && text[i + 2] === '.' && i + 2 < end) {
        positions.push(i);
        i += 2;
        continue;
      }
      if (!this.punctuationMap[char]) continue;
      const skip = this.skipHalfWidth(text, i, start, end);
      if (skip === true) continue;
      if (typeof skip === 'number') {
        i = skip;
        continue;
      }
      positions.push(i);
    }
    return positions;
  }

  // ============================================================
  // 检查
  // ============================================================

  /**
   * 登记一个待 LLM 判定的分句（按分句文本去重：同一写法只判一次），返回其编号
   * @param {string} type "context" | "punctuation"
   */
  registerPending(type, clauseText, lineText, lineNum, filePath, punct) {
    const key = type + '\u0000' + clauseText.trim();
    if (!this.pendingByKey.has(key)) {
      this.pendingByKey.set(key, ++this.clauseSeq);
      this.contextRequest.push({
        id: this.pendingByKey.get(key),
        type,
        file: path.basename(filePath),
        line: lineNum,
        text: clauseText.trim(),
        context: lineText.trim().slice(0, 200),
        occurrences: 1,
        ...(punct ? { punctuation: punct } : {}),
      });
    } else {
      this.contextRequest.find(r => r.id === this.pendingByKey.get(key)).occurrences += 1;
    }
    return this.pendingByKey.get(key);
  }

  /** 取 LLM 对某编号分句的结论；阶段 3 之外的调用返回 null */
  labelOf(id) {
    if (!this.contextLabels) return null;
    return this.contextLabels.get(id) || null;
  }

  /**
   * 对单个文件执行检查
   */
  checkFileContent(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      // 统一换行符：按 \n 切分会残留 \r
      const lines = content.split(/\r?\n/);
      const structure = this.parseMarkdownStructure(lines);
      // 结构串半角检查使用"行内代码占位"版本：括注内含行内代码（如（`[...,ceil(D/64),2]`，FLOAT8_E8M0））属混合内容，不按结构串报告
      const structureMasked = this.parseMarkdownStructure(lines, true);
      const docLang = this.detectDocumentLanguage(structure);

      for (let idx = 0; idx < structure.length; idx++) {
        const line = structure[idx];
        if (line.type === 'codeBlock' || line.type === 'frontMatter' || line.type === 'tableSeparator' || line.type === 'mathBlock') continue;
        if (!line.text || line.text.trim().length === 0) continue;

        // 不依赖语境的检查
        this.checkFullWidthDigits(line.text, line.lineNum, filePath);
        this.checkStructuredFullWidth(structureMasked[idx].text, line.lineNum, filePath);

        for (const clause of this.splitClauses(line.text)) {
          if (!this.checkablePunct.test(clause.text)) continue;
          const hasCJK = this.cjkRe.test(clause.text);
          if (hasCJK) {
            this.processChineseClause(line, clause, filePath);
          } else if (docLang === 'english' || !/[A-Za-z]/.test(clause.text)) {
            // 英文文档中不含汉字的分句 → 英文语境；中文文档里无汉字也无英文字母的分句（纯数字/标点）→ 中文语境
            if (docLang === 'english') {
              this.reportFullWidthInEnglish(line.text, clause.start, clause.end, line.lineNum, filePath);
            } else {
              this.processChineseClause(line, clause, filePath);
            }
          } else {
            // 中文文档里不含汉字但含英文字母的分句：
            // 含两个及以上英文功能词 → 英文句子，按英文语境处理；
            // 否则按文档主导语言先视为中文语境（仅在不会因此报出任何问题时直接采用，见 processContextPending）
            if (this.countEnglishFunctionWords(clause.text) >= 2) {
              this.reportFullWidthInEnglish(line.text, clause.start, clause.end, line.lineNum, filePath);
            } else {
              this.processContextPending(line, clause, filePath);
            }
          }
        }
      }
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 中文语境分句：全角标点正确；"..." 直接报省略号问题；经跳过规则后仍存在的半角标点是否可接受交 LLM 判定
   */
  processChineseClause(line, clause, filePath) {
    const residual = this.residualHalfWidth(line.text, clause.start, clause.end);
    const ellipsis = residual.filter(p => this.isEllipsisAt(line.text, p));
    const halfWidth = residual.filter(p => !this.isEllipsisAt(line.text, p));
    for (const p of ellipsis) {
      this.reportEllipsis(line.text, p, line.lineNum, filePath);
    }
    if (halfWidth.length === 0) return;
    if (!this.contextLabels) {
      const punct = [...new Set(halfWidth.map(p => line.text[p]))];
      this.registerPending('punctuation', clause.text, line.text, line.lineNum, filePath, punct);
      this.unresolvedClauses++;
      return;
    }
    const id = this.registerPending('punctuation', clause.text, line.text, line.lineNum, filePath, []);
    const label = this.labelOf(id);
    if (!label || !['ok', 'wrong'].includes(label.verdict)) {
      this.unresolvedClauses++;
      return;
    }
    if (label.verdict === 'wrong') {
      this.reportHalfWidth(line.text, halfWidth, line.lineNum, filePath);
    }
  }

  /**
   * 中文文档里不含汉字、也无英文功能词证据的分句（如参数表单元格"x（const aclTensor*）"、"aclnnStatus："）：
   * - 按文档主导语言先视为中文语境；若这样处理不会报出任何问题（分句中没有经跳过规则后仍存在的
   *   半角标点与英文省略号），直接采用，无需 LLM
   * - 否则语境会影响报出结果 → 交 LLM 判定：判为英文语境 → 其中的全角标点报出；
   *   判为中文语境 → 其中（经跳过规则后的）半角标点与英文省略号报出
   */
  processContextPending(line, clause, filePath) {
    const residual = this.residualHalfWidth(line.text, clause.start, clause.end);
    if (residual.length === 0) return;
    if (!this.contextLabels) {
      this.registerPending('context', clause.text, line.text, line.lineNum, filePath);
      this.unresolvedClauses++;
      return;
    }
    const id = this.registerPending('context', clause.text, line.text, line.lineNum, filePath);
    const label = this.labelOf(id);
    if (!label || !['chinese', 'english'].includes(label.lang)) {
      this.unresolvedClauses++;
      return;
    }
    if (label.lang === 'english') {
      this.reportFullWidthInEnglish(line.text, clause.start, clause.end, line.lineNum, filePath);
    } else {
      const halfWidth = residual.filter(p => !this.isEllipsisAt(line.text, p));
      for (const p of residual.filter(p => this.isEllipsisAt(line.text, p))) {
        this.reportEllipsis(line.text, p, line.lineNum, filePath);
      }
      this.reportHalfWidth(line.text, halfWidth, line.lineNum, filePath);
    }
  }

  /**
   * 全角数字检查（数字应使用半角字符；连续全角数字合并为一处报告）
   */
  checkFullWidthDigits(text, lineNum, filePath) {
    for (let i = 0; i < text.length; i++) {
      if (text[i] >= '\uFF10' && text[i] <= '\uFF19') {
        let runEnd = i;
        while (runEnd < text.length && text[runEnd] >= '\uFF10' && text[runEnd] <= '\uFF19') {
          runEnd++;
        }
        this.errors.push({
          type: 'fullwidth_digit',
          message: '数字应使用半角字符（检测到全角数字"' + text.substring(i, runEnd) + '"）',
          line: lineNum,
          filePath: filePath,
          snippet: this.extractSnippet(text, i),
        });
        i = runEnd - 1;
      }
    }
  }

  /**
   * 结构串半角检查（主动方向）：全角括号包裹的"含分隔符的结构串"（如 （0，100））应整体改半角；
   * 普通中文括注（如"（约100）"、"（参见第3章）"）与纯数字括注不判。
   * text 为行内代码等长占位（\uE000）后的版本：括注内含行内代码（如（`[...,ceil(D/64),2]`，FLOAT8_E8M0））
   * 属混合内容，占位符不在结构串字符集内，自然不判
   */
  checkStructuredFullWidth(text, lineNum, filePath) {
    const openers = { '（': '）', '【': '】', '｛': '｝' };
    for (let i = 0; i < text.length; i++) {
      if (!openers[text[i]]) continue;
      const closePos = this.matchClose(text, i, text[i], openers[text[i]], text.length);
      // 嵌套开括号 → 非简单结构串，交由后续位置处理
      if (closePos === -1 || text.substring(i + 1, closePos).match(/[（【｛]/)) continue;
      const content = text.substring(i + 1, closePos);
      const normalized = content.replace(/，/g, ',').replace(/；/g, ';');
      if (this.isStructuredRange(normalized)) {
        // 展示时把行内代码占位符还原为可读形式
        const shown = content.replace(/\uE000+/g, '`…`');
        this.errors.push({
          type: 'structured_fullwidth',
          message: '结构串"' + text[i] + shown + text[closePos] + '"应整体保持半角格式（全角括号包裹的取值范围/shape/数学式，如（0，100）应为(0, 100)）',
          line: lineNum,
          filePath: filePath,
          snippet: this.extractSnippet(text, i).replace(/\uE000+/g, '`…`'),
        });
        i = closePos;
      }
    }
  }

  /**
   * 英文语境分句中的全角标点 → 应使用半角（结构串半角规则负责的整组除外）
   */
  reportFullWidthInEnglish(text, start, end, lineNum, filePath) {
    for (let i = start; i < end; i++) {
      const char = text[i];
      if (!this.reversePunctuationMap[char]) continue;
      const groupEnd = this.fullWidthGroupEnd(text, i, end);
      if (groupEnd !== -1) {
        i = groupEnd;
        continue;
      }
      const enChar = this.reversePunctuationMap[char];
      this.errors.push({
        type: 'en_' + this.getSuggestionKey(enChar),
        message: `英文片段中使用了中文全角"${char}"，应使用英文半角"${enChar}"`,
        line: lineNum,
        filePath: filePath,
        snippet: this.extractSnippet(text, i),
        actualChar: char,
        expectedChar: enChar,
      });
    }
  }

  /**
   * 中文语境分句中的半角标点 → 应使用对应全角
   * @param {number[]} positions residualHalfWidth 返回的半角标点位置（不含省略号）
   */
  reportHalfWidth(text, positions, lineNum, filePath) {
    for (const p of positions) {
      const char = text[p];
      const cnChar = this.punctuationMap[char];
      this.errors.push({
        type: this.getSuggestionKey(char),
        message: `中文段落中使用了英文半角"${char}"，应使用中文全角"${cnChar}"`,
        line: lineNum,
        filePath: filePath,
        snippet: this.extractSnippet(text, p),
        actualChar: char,
        expectedChar: cnChar,
      });
    }
  }

  /** 中文语境中的英文省略号 ... → 应为中文省略号 */
  reportEllipsis(text, pos, lineNum, filePath) {
    this.errors.push({
      type: 'ellipsis',
      message: '中文段落中应使用中文省略号"……"，不应使用英文"..."',
      line: lineNum,
      filePath: filePath,
      snippet: this.extractSnippet(text, pos),
      actualChar: '...',
      expectedChar: '……',
    });
  }

  /**
   * 获取建议 key
   */
  getSuggestionKey(char) {
    const keyMap = {
      ',': 'comma',
      '.': 'period',
      ':': 'colon',
      ';': 'semicolon',
      '?': 'question',
      '!': 'exclamation',
      '(': 'parenthesis',
      ')': 'parenthesis',
      '[': 'bracket',
      ']': 'bracket',
      '{': 'brace',
      '}': 'brace',
      '"': 'quote',
      "'": 'quote',
    };
    return keyMap[char] || 'punctuation';
  }

  /**
   * 提取问题片段：从标点位置前后各取若干字符作为 snippet
   */
  extractSnippet(text, pos) {
    const start = Math.max(0, pos - 10);
    const end = Math.min(text.length, pos + 11);
    return text.substring(start, end).trim();
  }

  /**
   * 格式化输出结果（统一 11 字段）
   */
  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPaths[0];
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const location = `${absolutePath.replace(/\\/g, "/")}:${error.line}`;

      return {
        rule_group: '通用规则',
        rule_item: 'punctuation-check',
        rule_type: '规范性',
        // 结构串半角、数字半角为独立规则名，其余类型归"中英文标点混用检查"
        rule_name: error.type === 'structured_fullwidth' ? '结构串半角'
          : (error.type === 'fullwidth_digit' ? '数字半角' : '中英文标点混用检查'),
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '一般',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '请检查标点使用'
      };
    });
  }

  /**
   * 输出检查报告
   */
  printReport() {
    const stage = this.contextLabels ? '阶段 3（按判定结果检查）' : '阶段 1（切分与分类）';
    if (this.errors.length > 0) {
      console.log(`❌ [${stage}] 发现 ${this.errors.length} 个问题：`);
      const groupedErrors = {};
      this.errors.forEach(error => {
        (groupedErrors[error.type] = groupedErrors[error.type] || []).push(error);
      });
      Object.keys(groupedErrors).forEach(type => {
        console.log(`【${type}】`);
        groupedErrors[type].forEach(error => {
          console.log(`  - ${path.basename(error.filePath || this.inputPaths[0])} 第 ${error.line} 行: ${error.message} (${error.snippet})`);
        });
      });
    } else {
      console.log(`✅ [${stage}] 可直接确定的问题：0 个`);
    }
    if (!this.contextLabels) {
      const ctx = this.contextRequest.filter(r => r.type === 'context').length;
      const pun = this.contextRequest.filter(r => r.type === 'punctuation').length;
      console.log(ctx + pun > 0
        ? `📋 待 LLM 判定：语境判定 ${ctx} 项、半角标点可接受性判定 ${pun} 项（已按分句文本去重，见信封 context_request）`
        : '📋 无需 LLM 判定的分句');
    } else if (this.unresolvedClauses > 0) {
      console.log(`⚠️ 未获 LLM 判定或判定为 unsure 而跳过的分句：${this.unresolvedClauses} 个`);
    }
    console.log(`结果已保存到: ${this.outputPath}`);
  }
}

/**
 * CLI 入口（两阶段，均须对整个文档列表只调用一次）
 *   阶段 1：node mixed_language_checker.js <Markdown文件/文件夹路径，多个用英文逗号分隔> <候选信封.json>
 *   阶段 3：node mixed_language_checker.js <同上> <最终信封.json> --context=<LLM判定.json>
 *   判定文件为 JSON 数组（或 {"labels": [...]}），每项 {"id": <分句编号>, ...}：
 *     context 类分句用 "lang": "chinese"|"english"；punctuation 类分句用 "verdict": "ok"|"wrong"；无法判定用 "unsure"
 *   兼容旧用法：第二个参数传目录时，信封落到该目录下的 mixed_language_checker.json
 * 退出码：0 = 无可直接确定的检出；1 = 有检出；2 = 执行异常（待判定分句的数量以信封 context_request 为准）
 */
function main() {
  const args = process.argv.slice(2);

  if (args.length < 2) {
    console.log('使用方法: node mixed_language_checker.js <Markdown文件/文件夹路径（多个用英文逗号分隔）> <信封文件路径> [--context=<LLM判定.json>]');
    console.log('示例: node mixed_language_checker.js ./docs ./intermediate/mixed_language_checker.json');
    console.log('示例: node mixed_language_checker.js ./docs ./intermediate/mixed_language_verified.json --context=./intermediate/mixed_language_context.json');
    process.exit(1);
  }

  // 解析 --context
  let contextPath = null;
  const positional = [];
  for (const arg of args) {
    if (arg.startsWith('--context=')) {
      contextPath = arg.slice('--context='.length).trim();
    } else if (arg === '--context') {
      contextPath = '';
    } else {
      positional.push(arg);
    }
  }
  if (positional.length < 2) {
    console.log('错误: 缺少输入路径或信封文件路径');
    process.exit(1);
  }
  const inputPaths = positional[0].split(',').map(s => s.trim()).filter(Boolean);
  const outputPath = positional[1];

  // G.NOD.02: 规范化路径并校验不含 ..
  const normalizedInputs = inputPaths.map(p => path.resolve(path.normalize(p)));
  const normalizedOutput = path.resolve(path.normalize(outputPath));
  if (normalizedInputs.some(p => p.includes('..')) || normalizedOutput.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }
  for (const p of normalizedInputs) {
    if (!fs.existsSync(p)) {
      console.log(`错误: 输入路径 ${p} 不存在`);
      process.exit(1);
    }
  }

  // 输出目标自适应：.json 结尾 → 信封文件路径；其他 → 落到其下 mixed_language_checker.json
  const envelopeTarget = /\.json$/i.test(normalizedOutput)
    ? normalizedOutput
    : path.join(normalizedOutput, 'mixed_language_checker.json');
  fs.mkdirSync(path.dirname(envelopeTarget), { recursive: true });

  // 读取 LLM 判定（阶段 3）
  let contextLabels = null;
  if (contextPath !== null) {
    try {
      if (!contextPath) {
        throw new Error('缺少 --context 文件路径');
      }
      const raw = JSON.parse(fs.readFileSync(path.resolve(contextPath), 'utf8').replace(/^\uFEFF/, ''));
      const list = Array.isArray(raw) ? raw : (Array.isArray(raw.labels) ? raw.labels : null);
      if (!list) {
        throw new Error('判定文件须为 JSON 数组或 {"labels": [...]} 结构');
      }
      contextLabels = new Map();
      for (const item of list) {
        if (item && typeof item.id !== 'undefined' && item.id !== null) {
          contextLabels.set(Number(item.id), {
            lang: item.lang ? String(item.lang).toLowerCase() : '',
            verdict: item.verdict ? String(item.verdict).toLowerCase() : '',
          });
        }
      }
    } catch (e) {
      // 判定文件不可用 → 阶段 3 无法执行，写 error 信封（按异常来源处理）
      writeError(envelopeTarget, 'mixed_language_verified', `LLM 判定文件读取失败: ${e.message}`);
      console.error(`检查执行异常：LLM 判定文件读取失败: ${e.message}`);
      process.exit(2);
    }
    // 判定为空是合法情况（文档中没有待判定分句时，LLM 写入空数组）；有待判定项而未获判定时在信封 context_unresolved 中体现
  }

  try {
    const checker = new MixedLanguageChecker(normalizedInputs, envelopeTarget, contextLabels);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    writeError(envelopeTarget, contextLabels ? 'mixed_language_verified' : 'mixed_language_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { MixedLanguageChecker };
