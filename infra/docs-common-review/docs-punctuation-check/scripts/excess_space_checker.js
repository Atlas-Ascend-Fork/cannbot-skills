// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { appendOk, writeError } = require('./intermediate_writer');

/**
 * ExcessSpaceChecker - 多余空格检查器
 *
 * 检查 Markdown 文档内容中多余空格的问题：
 * 1. 中文间空格：中文和中文之间不能有空格（如 `中文 中文`）
 * 2. 中英文间空格：中文和英文之间不能有空格，白名单产品名除外（如 `中文 English`）
 * 3. 中文数字间空格：中文与数字之间不能有空格（如 `为 16 核` 应为 `为16核`、`A3 训练` 应为 `A3训练`）
 * 4. 数值单位间空格：数值与单位之间不能有空格（如 `100 GB` 应为 `100GB`，单位词表判定，仅含中文的行）
 * 5. 中文标点左侧空格：中文标点符号左侧不允许有多余空格（如 `我知道 。`）
 * 6. 中文标点右侧空格：中文标点符号右侧不允许有空格（如 `我知道， 你不知道。`）
 * 7. 英文标点右侧空格：英文标点符号右侧空格不超过1个，末尾不允许有多余空格（如 `Static Check,  punctuation`、`Static Check. `）
 * 8. 快捷键空格：快捷键组合中"+"前后不留空格（如 `Ctrl + S` 应为 `Ctrl+S`），仅识别修饰键开头的组合链
 *
 * 依据《文档写作规范》"空格"：数值和单位、中文与英文、中文与数字之间均不加空格（如 50m、10kg、昇腾AI处理器、36ºC）。
 *
 * 例外（不检查）：代码段（```围栏代码块）、回显内容、命令行内容（以 `$` 或 `#` 开头的行）、行内代码（反引号包裹的内容）、
 * markdown 表格列分隔符"|"两侧的空格（规则5~8 邻接字符排除竖线：`| :--- |` 对齐冒号、`单元格。 |` 末尾标点属表格语法而非行文）
 *
 * 参考：markdown-punctuation-quality-checker/scripts/miss_space_checker.js (MissSpaceChecker)
 *       markdown-punctuation-quality-checker/scripts/excess_punctuation_checker.js (ExcessPunctuationChecker)
 */
class ExcessSpaceChecker {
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
    this.whitelist = [];
    // 排除文件列表路径，可被测试覆盖以验证异常处理
    this.excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    // 标点白名单路径，可被测试覆盖以验证异常处理
    this.whitelistFilePath = path.join(__dirname, '..', 'references', 'punctuation_whitelist.json');
    this.suggestions = {
      chinese_chinese_space: '中文之间不应有空格，请删除多余空格',
      chinese_english_space: '中英文之间不应有空格，请删除多余空格',
      chinese_digit_space: '中文与数字之间不应有空格，请删除多余空格',
      digit_unit_space: '数值与单位之间不应有空格，请删除多余空格（如 100GB 而非 100 GB）',
      chinese_punct_left_space: '中文标点符号左侧不应有空格，请删除多余空格',
      chinese_punct_right_space: '中文标点符号右侧不应有空格，请删除多余空格',
      english_punct_right_space: '英文标点符号右侧空格不超过1个，请删除多余空格',
      english_punct_left_space: '英文标点符号左侧不应有空格，请删除多余空格',
      shortcut_key_space: '快捷键组合中"+"前后不应有空格，请删除多余空格（如 Ctrl+S）'
    };
    // 加载产品名白名单（规则2使用，constructor 中加载便于单元测试直接调用方法）
    this.loadWhitelist();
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
      this.checkExcessSpace(filePath);
    });

    // 步骤6: 结果汇总输出 — 单写者中间文件（状态信封＋原子发布＋累积语义，零检出也落盘）
    const results = this.formatResults();
    appendOk(this.totalJsonPath, 'excess_space_checker', results);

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
   * 对应 delta-spec.md 4.3 排除文件机制、Scenario 19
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
   * 加载标点白名单
   * 读取 references/punctuation_whitelist.json 的 product_names 类别（产品名空格豁免），
   * 异常时白名单为空。文件为全技能通用的标点特殊情况豁免清单，
   * 后续标点类豁免可新增类别键并在对应脚本中消费
   * 对应 delta-spec.md 4.3 白名单匹配逻辑、delta-design.md DD-004
   */
  loadWhitelist() {
    try {
      if (fs.existsSync(this.whitelistFilePath)) {
        const data = JSON.parse(fs.readFileSync(this.whitelistFilePath, 'utf8'));
        this.whitelist = data.product_names || [];
      }
    } catch (e) {
      // punctuation_whitelist.json 不存在或格式错误，白名单为空
      this.whitelist = [];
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
   * 公式内的 < > , 等属数学语法，不按正文空格规则检查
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
   * 判断是否为回显/命令行
   * 检测行是否以 `$` 或 `#` 开头的命令行代码（代码段外的行内命令）
   * 对应 delta-spec.md Scenario 12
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
   * 提取反引号包裹的行内代码内容并跳过，返回行内代码等长掩码后的文本
   * 对应 delta-design.md DD-004、delta-spec.md Scenario 13
   * @param {string} text
   * @returns {string} 行内代码替换为等长占位符后的文本
   */
  extractInlineCode(text) {
    // 匹配成对的反引号包裹内容（`xxx`），等长替换为反引号占位符（与 excess_punctuation_checker 口径一致）。
    // 不能删成空字符串：行内代码前的合法空格会与其后的文字/标点直接相邻，产生原文不存在的误报
    // （如 "when `x < -1`." 会变成 "when ." 而报"英文标点左侧多余空格"，
    // "使用 `xxx` 实现" 会变成 "使用  实现" 而报"中文之间多余空格"）。
    // 反引号不属于中文/英文/数字/空白/受检标点，规则不会跨越它匹配；等长保证 match 位置与原行一致，
    // 报告片段可取原行真实文本。未闭合的反引号不匹配，原样返回
    // 行内公式（$...$ 与 \(...\)）同属"有定界符的数学内容"，按同一方式占位：
    // 公式内外的空格是排版需要，不是行文多余空格（如 "$k \le n$，正文" 曾被报"中英文之间多余空格"）
    return text
      .replace(/`[^`]*`/g, (match) => '`'.repeat(match.length))
      .replace(/\$\$[\s\S]*?\$\$/g, (match) => '`'.repeat(match.length))
      .replace(/\$[^$\n]+\$/g, (match) => '`'.repeat(match.length))
      .replace(/\\\([\s\S]*?\\\)/g, (match) => '`'.repeat(match.length));
  }

  /**
   * 提取问题片段（含上下文）
   * 从匹配位置前后各取10个字符作为上下文
   * @param {string} text 行内代码等长掩码后的文本（match 位置与原行一致）
   * @param {Array} match 正则匹配结果（match[0]为完整匹配，match.index为起始位置）
   * @returns {string} 含上下文的问题片段（取原行真实文本，含行内代码）
   */
  getSnippet(text, match) {
    const contextLen = 10;
    const source = (typeof this.originalLine === 'string' && this.originalLine.length === text.length)
      ? this.originalLine
      : text;
    const start = Math.max(0, match.index - contextLen);
    const end = Math.min(source.length, match.index + match[0].length + contextLen);
    return source.substring(start, end);
  }

  /**
   * 规则1：中文间空格检测
   * 正则检测中文字符与中文字符之间多余空格的情况（如 `中文 中文`）
   * 对应 delta-spec.md 4.3 规则1、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkChineseChineseSpace(text, lineNum, filePath) {
    // 匹配：中文字符 + 空格+ + 中文字符
    const re = /([\u4e00-\u9fff])(\s+)([\u4e00-\u9fff])/g;
    let match;
    while ((match = re.exec(text)) !== null) {
      this.errors.push({
        type: 'chinese_chinese_space',
        message: '中文之间多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }
  }

  /**
   * 规则2：中英文间空格检测
   * 正则检测中文字符与英文字符之间多余空格的情况（如 `中文 English`）
   * 检测到空格后触发 isWhitelisted 白名单匹配，未命中白名单时报告
   * 对应 delta-spec.md 4.3 规则2、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkChineseEnglishSpace(text, lineNum, filePath) {
    // 依据《文档写作规范》"空格"：数值和单位、中文与英文、中文与数字之间均不加空格
    // （如 50m、10kg、昇腾AI处理器、36ºC）。
    // 历史版本曾按旧需求豁宽数字场景（"100 个"判定为合理用法），规范收紧为紧凑口径后已按规范对齐。

    // 模式1：中文 + 空格+ + 英文字母（中英文之间不加空格）
    const re1 = /([\u4e00-\u9fff])(\s+)([a-zA-Z])/g;
    let match;
    while ((match = re1.exec(text)) !== null) {
      const spaceStart = match.index + match[1].length;
      const spaceEnd = spaceStart + match[2].length;
      const beforeText = text.substring(0, spaceStart);
      const afterText = text.substring(spaceEnd);

      if (!this.isWhitelisted(text, spaceStart, beforeText, afterText)) {
        this.errors.push({
          type: 'chinese_english_space',
          message: '中英文之间多余空格',
          line: lineNum,
          filePath: filePath,
          snippet: this.getSnippet(text, match)
        });
      }
    }

    // 模式2：英文字母 + 空格+ + 中文（中英文之间不加空格）
    const re2 = /([a-zA-Z])(\s+)([\u4e00-\u9fff])/g;
    while ((match = re2.exec(text)) !== null) {
      const spaceStart = match.index + match[1].length;
      const spaceEnd = spaceStart + match[2].length;
      const beforeText = text.substring(0, spaceStart);
      const afterText = text.substring(spaceEnd);

      if (!this.isWhitelisted(text, spaceStart, beforeText, afterText)) {
        this.errors.push({
          type: 'chinese_english_space',
          message: '中英文之间多余空格',
          line: lineNum,
          filePath: filePath,
          snippet: this.getSnippet(text, match)
        });
      }
    }

    // 模式3：中文 + 空格+ + 数字（中文与数字之间不加空格，如 "为 16 核" 应为 "为16核"）
    const re3 = /([\u4e00-\u9fff])(\s+)(\d)/g;
    while ((match = re3.exec(text)) !== null) {
      const spaceStart = match.index + match[1].length;
      const spaceEnd = spaceStart + match[2].length;
      const beforeText = text.substring(0, spaceStart);
      const afterText = text.substring(spaceEnd);

      if (!this.isWhitelisted(text, spaceStart, beforeText, afterText)) {
        this.errors.push({
          type: 'chinese_digit_space',
          message: '中文与数字之间多余空格',
          line: lineNum,
          filePath: filePath,
          snippet: this.getSnippet(text, match)
        });
      }
    }

    // 模式4：数字 + 空格+ + 中文（如 "16 核" 应为 "16核"、"A3 训练" 应为 "A3训练"）
    const re4 = /(\d)(\s+)([\u4e00-\u9fff])/g;
    while ((match = re4.exec(text)) !== null) {
      const spaceStart = match.index + match[1].length;
      const spaceEnd = spaceStart + match[2].length;
      const beforeText = text.substring(0, spaceStart);
      const afterText = text.substring(spaceEnd);

      if (!this.isWhitelisted(text, spaceStart, beforeText, afterText)) {
        this.errors.push({
          type: 'chinese_digit_space',
          message: '中文与数字之间多余空格',
          line: lineNum,
          filePath: filePath,
          snippet: this.getSnippet(text, match)
        });
      }
    }

    // 模式5：数值 + 空格+ + 单位符号（数值与单位之间不加空格，如 "100 GB" 应为 "100GB"）。
    // 仅单位词表命中才判定，避免 "图1 CI" 等编号+空格+普通单词的误报；
    // 仅作用于含中文的行（纯英文行按英文排版习惯不判）
    if (/[\u4e00-\u9fff]/.test(text)) {
      const unitAlt = 'm|s|g|ms|ns|us|ps|kg|km|cm|mm|nm|GB|KB|MB|TB|PB|EB'
        + '|Hz|kHz|MHz|GHz|THz|bps|Kbps|Mbps|Gbps';
      const re5 = new RegExp('(\\d)(\\s+)(' + unitAlt + ')\\b', 'gi');
      while ((match = re5.exec(text)) !== null) {
        const spaceStart = match.index + match[1].length;
        const spaceEnd = spaceStart + match[2].length;
        const beforeText = text.substring(0, spaceStart);
        const afterText = text.substring(spaceEnd);

        if (!this.isWhitelisted(text, spaceStart, beforeText, afterText)) {
          this.errors.push({
            type: 'digit_unit_space',
            message: '数值与单位"' + match[3] + '"之间多余空格',
            line: lineNum,
            filePath: filePath,
            snippet: this.getSnippet(text, match)
          });
        }
      }
    }
  }

  /**
   * 规则3：中文标点左侧空格检测
   * 正则检测中文标点符号左侧多余空格的情况（如 `我知道 。`）
   * 邻接字符排除竖线"|"：markdown 表格列分隔符属文档语法而非行文内容，
   * 表格行中 `| 中文标点` 的空格为列分隔语法（如 `| :--- |` 对齐冒号），不报
   * 对应 delta-spec.md 4.3 规则3、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkChinesePunctuationLeftSpace(text, lineNum, filePath) {
    // 中文标点符号集合
    const cnPunct = '，。；：！？、（）《》【】\u201C\u201D\u2018\u2019';
    // 匹配：非竖线非空格字符 + 空格+ + 中文标点（避免匹配行首缩进与表格列分隔符）
    const re = new RegExp('([^|\\s])(\\s+)([' + cnPunct + '])', 'g');
    let match;
    while ((match = re.exec(text)) !== null) {
      this.errors.push({
        type: 'chinese_punct_left_space',
        message: '中文标点符号"' + match[3] + '"左侧多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }
  }

  /**
   * 规则4：中文标点右侧空格检测
   * 正则检测中文标点符号右侧多余空格的情况（如 `我知道， 你不知道。`）
   * 对应 delta-spec.md 4.3 规则4、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkChinesePunctuationRightSpace(text, lineNum, filePath) {
    const cnPunct = '，。；：！？、（）《》【】\u201C\u201D\u2018\u2019';
    // 匹配：中文标点 + 空格+ + 非竖线非空格字符（竖线为表格列分隔符：单元格末尾标点后的
    // ` | ` 属表格语法而非行文空格错误，如 `对齐。 |`；行尾空格由其他规则处理）
    const re = new RegExp('([' + cnPunct + '])(\\s+)([^|\\s])', 'g');
    let match;
    while ((match = re.exec(text)) !== null) {
      const punctEnd = match.index + 1;
      const beforeText = text.substring(0, punctEnd);

      // 白名单边界豁免：当中文标点是白名单产品名的末尾字符时（如 SoC（TsnsC） 的 ）），
      // 标点后的空格属于产品名与右侧中文之间的空格，不报告（对应 delta-spec.md Scenario 5）
      let isExempted = false;
      for (const productName of this.whitelist) {
        if (beforeText.endsWith(productName)) {
          isExempted = true;
          break;
        }
      }

      if (!isExempted) {
        this.errors.push({
          type: 'chinese_punct_right_space',
          message: '中文标点符号"' + match[1] + '"右侧多余空格',
          line: lineNum,
          filePath: filePath,
          snippet: this.getSnippet(text, match)
        });
      }
    }
  }

  /**
   * 规则5：英文标点右侧空格检测
   * 正则检测英文标点符号右侧空格超过1个的情况（如 `Static Check,  punctuation`）
   * 以及英文标点符号右侧无字符但有多余空格的情况（如 `Static Check. `）
   * 对应 delta-spec.md 4.3 规则5、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkEnglishPunctuationRightSpace(text, lineNum, filePath) {
    const enPunct = ',.;:!?';
    // 情况1：英文标点 + 2个以上空格 + 非竖线非空格字符（竖线为表格列分隔符）
    const re1 = new RegExp('([' + enPunct + '])(\\s{2,})([^|\\s])', 'g');
    let match;
    while ((match = re1.exec(text)) !== null) {
      this.errors.push({
        type: 'english_punct_right_space',
        message: '英文标点符号"' + match[1] + '"右侧多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }

    // 情况1b：英文标点 + （行内代码占位符，每个反引号前至多一个空格）+ 2个以上空格 + 非竖线非空格字符
    // 行内代码不参与空格判定，但其后确实存在的连续空格仍应报出（如 "Check. `code`  Next"）；
    // 代码前后各一个空格的常规写法（如 "Check. `code` Next"）不报。
    // 占位符逐个反引号匹配且至少一个（` 而非 `+`）：连续反引号的切分方式唯一，避免嵌套量词的灾难性回溯；
    // 至少一个反引号使其与情况1（标点后直接跟多个空格）不重复
    const re1b = new RegExp('([' + enPunct + '])(?:\\s?`)+(\\s{2,})([^|\\s])', 'g');
    while ((match = re1b.exec(text)) !== null) {
      this.errors.push({
        type: 'english_punct_right_space',
        message: '英文标点符号"' + match[1] + '"右侧多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }

    // 情况2：英文标点 + 空格+ + 行尾（末尾多余空格）
    const re2 = new RegExp('([' + enPunct + '])(\\s+)$', 'g');
    while ((match = re2.exec(text)) !== null) {
      this.errors.push({
        type: 'english_punct_right_space',
        message: '英文标点符号"' + match[1] + '"末尾多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }
  }

  /**
   * 规则6：英文标点左侧空格检测
   * 正则检测英文标点符号左侧多余空格的情况（如 `tool .`）
   * 对应 delta-spec.md 4.3 规则6、delta-design.md DD-004
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkEnglishPunctuationLeftSpace(text, lineNum, filePath) {
    const enPunct = ',.;:!?';
    // 匹配：非竖线非空格字符 + 空格+ + 英文标点（竖线为表格列分隔符：`| :--- |` 的
    // 对齐冒号左侧空格属表格语法，如 `| :--- | :--- | :--- |`，不报）
    // 省略号排除：句点后紧跟两个及以上句点时属省略号 "..." 而非句末标点，其左侧空格不是多余空格
    // （如序列省略 "(x[0], x[1], ..., x[N-1])"、句尾省略 "The result is ..."；
    // 口径与 excess_punctuation_checker 把 "..." 视为省略号令牌一致）
    const re = new RegExp('([^|\\s])(\\s+)([' + enPunct + '])(?!\\.\\.)', 'g');
    let match;
    while ((match = re.exec(text)) !== null) {
      this.errors.push({
        type: 'english_punct_left_space',
        message: '英文标点符号"' + match[3] + '"左侧多余空格',
        line: lineNum,
        filePath: filePath,
        snippet: this.getSnippet(text, match)
      });
    }
  }

  /**
   * 白名单匹配（作用于中英文/中文数字/数值单位空格检查，即 checkChineseEnglishSpace 的全部模式）
   * 依据 references/punctuation_whitelist.json 的 product_names 类别，仅一类豁免：
   * - 空格位于产品名内部（如 "Ascend 910"、"Atlas 200I" 的内部空格）→ 豁免
   * - 产品名与中文之间的空格**不豁免**：《文档写作规范》"空格"紧凑口径要求中文与英文/数字之间
   *   不加空格（如 "Ascend 910 处理器" 应写为 "Ascend 910处理器"）
   * @param {string} text 行全文
   * @param {number} spaceIndex 空格起始索引
   * @param {string} beforeText 空格前的文本（保留签名兼容，当前逻辑不使用）
   * @param {string} afterText 空格后的文本（保留签名兼容，当前逻辑不使用）
   * @returns {boolean} true=豁免（不报告），false=不豁免（报告）
   */
  isWhitelisted(text, spaceIndex, beforeText, afterText) {
    for (const productName of this.whitelist) {
      // 空格位于产品名内部 → 豁免（产品名自身写法含空格，如 "Ascend 910"）
      let searchStart = 0;
      let idx;
      while ((idx = text.indexOf(productName, searchStart)) !== -1) {
        const productEnd = idx + productName.length;
        if (spaceIndex > idx && spaceIndex < productEnd) {
          return true; // 空格在产品名内部，豁免
        }
        searchStart = idx + 1;
      }
    }
    return false; // 未命中白名单或空格在产品名与中文之间，不豁免
  }

  /**
   * 规则7：快捷键组合空格检测
   * 依据《文档写作规范》"空格"：键盘组合快捷键在文本中出现时，"+"前后不留空格（如 Ctrl+S）。
   * 仅识别以修饰键开头的组合链（如 Ctrl + S、Shift + N、Alt + F4），
   * 避免将数学表达式 a + b、x + 1 误报为快捷键
   * @param {string} text
   * @param {number} lineNum
   * @param {string} filePath
   */
  checkShortcutKeySpacing(text, lineNum, filePath) {
    // 修饰键与常见键名词表（快捷键链的合法组成）
    const keyWord = 'Ctrl|CTRL|Control|Shift|SHIFT|Alt|ALT|Option|OPT|Fn|FN|Cmd|CMD'
      + '|Command|Win|WIN|Meta|Super|Esc|ESC|Enter|Tab|Space|Home|End|PgUp|PgDn'
      + '|PageUp|PageDown|Ins|Del|Delete|Backspace|PrtSc|PrintScreen';
    // 快捷键链：修饰键开头，+ 连接 1~4 个键名（键名可为词表词、F 功能键、短字母数字，或行内代码占位符——
    // 单个按键用行内代码包裹的写法，如 Ctrl + `S` + Shift；整条快捷键都在行内代码内的不涉及"+"两侧空格）
    const chainBody = '(?:\\s*\\+\\s*(?:' + keyWord + '|F\\d{1,2}|[A-Za-z0-9]{1,4}|`+))';
    const chainRe = new RegExp('\\b(?:' + keyWord + ')(' + chainBody + '){1,4}', 'g');
    let match;
    while ((match = chainRe.exec(text)) !== null) {
      const chain = match[0];
      // 链中任一"+"两侧出现空格 → 报告（每条链只报一次）；片段取原行对应真实文本（占位符还原为行内代码）
      if (/\s\+|\+\s/.test(chain)) {
        const source = (typeof this.originalLine === 'string' && this.originalLine.length === text.length)
          ? this.originalLine
          : text;
        this.errors.push({
          type: 'shortcut_key_space',
          message: '快捷键组合中"+"前后不应有空格',
          line: lineNum,
          filePath: filePath,
          snippet: source.substring(match.index, match.index + chain.length)
        });
      }
    }
  }

  /**
   * 对单个文件执行多余空格检查
   * 读取文件内容，识别代码段状态，逐行跳过代码段和回显/命令行，
   * 提取行内代码后对剩余内容执行 7 条多余空格校验规则
   * 对应 delta-design.md 6.1.2 方法说明、delta-spec.md Scenario 20（单文件读取失败跳过）
   * @param {string} filePath
   */
  checkExcessSpace(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split(/\r?\n/);
      const codeBlockFlags = this.isInCodeBlock(lines);
      const mathBlockFlags = this.isInMathBlock(lines);
      const frontMatterFlags = this.isInFrontMatter(lines);

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 跳过代码段内行（含围栏标记行）
        if (codeBlockFlags[index]) return;

        // 跳过公式块（$$ ... $$）
        if (mathBlockFlags[index]) return;

        // 跳过 YAML front matter 区间（文档元数据，非正文；口径见 rules.md 第 0 节）
        if (frontMatterFlags[index]) return;

        // 跳过回显/命令行
        if (this.isEchoOrCommand(line)) return;

        // 提取并跳过行内代码（反引号包裹内容等长掩码；记录原行供报告片段取真实文本）
        this.originalLine = line;
        const textToCheck = this.extractInlineCode(line);

        // 执行 7 条多余空格校验规则
        this.checkChineseChineseSpace(textToCheck, lineNum, filePath);
        this.checkChineseEnglishSpace(textToCheck, lineNum, filePath);
        this.checkChinesePunctuationLeftSpace(textToCheck, lineNum, filePath);
        this.checkChinesePunctuationRightSpace(textToCheck, lineNum, filePath);
        this.checkEnglishPunctuationRightSpace(textToCheck, lineNum, filePath);
        this.checkEnglishPunctuationLeftSpace(textToCheck, lineNum, filePath);
        this.checkShortcutKeySpacing(textToCheck, lineNum, filePath);
      });
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构，生成 location 字段
   * 对应 delta-spec.md 4.3 输出格式、delta-design.md DD-005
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
        // 快捷键空格为独立规则名（对应 references/rules.md 第 2 节"快捷键空格"），其余类型归"多余空格"
        rule_name: error.type === 'shortcut_key_space' ? '快捷键空格' : '多余空格',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '请检查空格'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md 6.1.7 日志设计
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 多余空格检查通过，没有发现错误！');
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
 * 对应 delta-design.md 6.1.5 API接口设计、delta-spec.md Scenario 16
 * 调用方式：node excess_space_checker.js <Markdown文件/文件夹路径> <中间信封JSON文件绝对路径（<中间目录>/intermediate/excess_space_checker.json）>
 */
function main() {
  const args = process.argv.slice(2);

  // 步骤1: 参数校验
  if (args.length < 2) {
    console.log('使用方法: node excess_space_checker.js <Markdown文件/文件夹路径> '
      + '<中间信封JSON文件绝对路径（<中间目录>/intermediate/excess_space_checker.json）>');
    console.log('示例: node excess_space_checker.js ./docs ./intermediate/excess_space_checker.json');
    console.log('示例: node excess_space_checker.js ./README.md ./intermediate/excess_space_checker.json');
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

  try {
    const checker = new ExcessSpaceChecker(normalizedInput, normalizedJsonPath);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    // 异常落信封（status=error），供合并器基于文件系统事实感知本来源失败
    writeError(normalizedJsonPath, 'excess_space_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { ExcessSpaceChecker };
