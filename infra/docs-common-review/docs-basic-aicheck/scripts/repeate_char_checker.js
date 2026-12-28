// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * RepeateCharChecker - 重复字/单词检查器
 *
 * 检查 Markdown 文档内容中中文重复字和英文重复词的问题：
 * 1. 中文重复字检测：使用正则 /([^\x01-\x80]+)\1/ 匹配非 ASCII 字符序列连续重复
 * 2. 英文重复词检测：使用正则 /\b([a-zA-Z]+)\s+\1\b/gi 匹配连续重复英文单词（大小写不敏感）
 * 3. 例外场景过滤：排除 "……"、"——" 两个字符串（按 @ 分割，与 Java 代码一致）
 * 4. 代码段（``` 围栏）内容不检查
 * 5. 本脚本仅产出**候选**（写入候选JSON文件），候选须经 SKILL.md 步骤 2.3.2 的 LLM 逐条复核
 *    （合法叠词/语法合法英文重复剔除，[REPEAT-VERIFY] 留痕），仅采纳项进入复核信封
 *    intermediate/repeat_char.json（零采纳也写空数组，由步骤 3 合并器单点合并入最终结果）
 *
 * 参考：markdown-punctuation-quality-checker/scripts/excess_punctuation_checker.js (ExcessPunctuationChecker)
 *       markdown-compliance-quality-checker/scripts/tag_checker.js (TagChecker, location 格式)
 */
class RepeateCharChecker {
  /**
   * 构造函数：初始化检查器
   * 对应 delta-design.md DD-001 constructor 方法说明
   * @param {string} inputPath - 输入路径（文件或文件夹）
   * @param {string} totalJsonPath - 候选JSON文件绝对路径（repeat_char_check_result.json，待 LLM 复核）
   */
  constructor(inputPath, totalJsonPath) {
    // G.NOD.02 安全规范：对外部输入路径进行规范化处理，防范目录遍历
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
    this.fileLinesMap = {};
    this.suggestions = {
      repeat_char: '存在重复的字/词，请删除重复的字/词'
    };

    // 中文重复字正则：匹配非 ASCII 字符序列连续重复
    this.chineseRegex = /([^\x01-\x80]+)\1/;

    // 英文重复词正则：大小写不敏感匹配连续重复英文单词
    this.englishRegex = /\b([a-zA-Z]+)\s+\1\b/gi;

    // 例外场景列表：仅保留"符号编码级事实"——省略号（U+2026×2）与破折号（U+2014×2）的
    // 连续是符号的固有形态，不存在"多打"的语义场景，零漏检风险
    // AA 叠词（渐渐/往往/偏偏等）**不做机器豁免**：其作为合法词形与作为真笔误的组成部分
    // 字面不可区分（如"偏偏差"——想写"偏差"多打"偏"，与合法行文"偏偏差一个人"同形），
    // 无条件豁免会漏检真错误——召回优先，合法性判定一律交 LLM 复核（SKILL.md 2.3.2 叠词条款）
    this.exceptions = ['……', '——'];
  }

  /**
   * 主入口：执行完整检查流程
   * 对应 delta-spec.md UC010 基本操作流程（步骤3~8）
   * 对应 delta-design.md DD-001 checkFile 方法说明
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
    this.fileLinesMap = {};
    mdFiles.forEach(filePath => {
      this.checkRepeatChar(filePath);
    });

    // 步骤6: 候选落盘 — 始终写入（零候选也写空数组，与"未执行"区分）；
    // 追加模式支持多路径调用（逗号分隔路径逐次调用同一脚本，候选不丢失）
    const results = this.formatResults();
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
          console.error('[WARN] 候选文件损坏，重建：' + e.message);
          existingResults = [];
        }
      }
    }
    const merged = [...existingResults, ...results];
    fs.writeFileSync(this.totalJsonPath, JSON.stringify(merged, null, 2), 'utf8');

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
   * 对应 delta-spec.md UC010 步骤4"文件夹模式"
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
   * 对应 delta-spec.md UC010 排除文件机制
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
   * 对应 delta-design.md DD-001（``` 围栏标记状态机）
   * @param {string[]} lines
   * @returns {boolean[]} 每行是否在代码段内的布尔数组（与 lines 等长）
   */
  isInCodeBlock(lines) {
  const flags = new Array(lines.length).fill(false);
  let inCodeBlock = false;
  let fenceChar = ''; // 当前开启围栏的字符：'' 或 '~'
  let fenceLen = 0;     // 当前开启围栏的长度
  let inHtmlPre = false; // HTML <pre> 代码块状态
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
     // 围栏识别：行首为 3 个及以上连续的  或 ~
     const fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
     if (fenceMatch) {
       // HTML <pre> 内的围栏不识别（避免状态冲突）
       if (!inHtmlPre) {
         const fence = fenceMatch[1];
         const char = fence[0];
         const len = fence.length;
           if (inCodeBlock) {
             // 闭合条件：同字符，且长度 >= 开围栏长度（符合 Markdown 规范）
             if (char === fenceChar && len >= fenceLen) {
               inCodeBlock = false;
               fenceChar = '';
               fenceLen = 0;
             }
             // 否则视为代码块内的普通行，不翻转状态
           } else {
             // 开启代码块，记录围栏字符与长度
             inCodeBlock = true;
             fenceChar = char;
             fenceLen = len;
           }
         flags[i] = true; // 围栏标记行本身属于代码段（保留原行为）
         continue;
       }
     }
     // HTML <pre> 代码块状态机
     if (!inCodeBlock) {
       if (/<pre[\s>]/i.test(trimmed) && !inHtmlPre) {
         inHtmlPre = true;
         flags[i] = true;
         continue;
       }
       if (inHtmlPre && /<\/pre>/i.test(trimmed)) {
         inHtmlPre = false;
         flags[i] = true;
         continue;
       }
       if (inHtmlPre) {
         flags[i] = true;
         continue;
       }
     }
      flags[i] = inCodeBlock || inHtmlPre;
    }
    return flags;
  }

  /**
   * 核心检查方法：对非代码段行执行中文重复字和英文重复词正则匹配
   * 对应 delta-spec.md UC010 规则说明、Scenario 1-4
   * 对应 delta-design.md DD-001 scanRepeatChar 方法说明
   * @param {string} line - 行内容
   * @param {number} lineNum - 行号
   * @param {string} filePath - 文件路径
   */
  scanRepeatChar(line, lineNum, filePath) {
    if (!line || line.length === 0) return;

    // 中文重复字检测：创建全局正则用于扫描所有匹配
    const zhRegex = new RegExp(this.chineseRegex.source, 'g');
    let match;
    while ((match = zhRegex.exec(line)) !== null) {
      const matchedText = match[0];
      if (!this.filterExceptions(matchedText)) {
        this.errors.push({
          type: 'repeat_char',
          message: '存在重复的字/词"' + matchedText + '"',
          line: lineNum,
          filePath: filePath,
          snippet: matchedText,
          match: matchedText
        });
      }
      // 避免零长度匹配导致死循环
      if (match.index === zhRegex.lastIndex) {
        zhRegex.lastIndex++;
      }
    }

    // 英文重复词检测：重置 lastIndex 后扫描
    this.englishRegex.lastIndex = 0;
    while ((match = this.englishRegex.exec(line)) !== null) {
      const matchedText = match[0];
      if (!this.filterExceptions(matchedText)) {
        this.errors.push({
          type: 'repeat_char',
          message: '存在重复的字/词"' + matchedText + '"',
          line: lineNum,
          filePath: filePath,
          snippet: matchedText,
          match: matchedText
        });
      }
      // 避免零长度匹配导致死循环
      if (match.index === this.englishRegex.lastIndex) {
        this.englishRegex.lastIndex++;
      }
    }
  }

  /**
   * 例外场景过滤：检查匹配文本是否在例外列表中
   * 对应 delta-spec.md UC010 规则说明3、Scenario 3-4
   * @param {string} matchedText - 匹配到的文本
   * @returns {boolean} true=例外场景（跳过不报告），false=非例外（报告为问题）
   */
  filterExceptions(matchedText) {
    return this.exceptions.includes(matchedText);
  }

  /**
   * 判断代码块内行是否为注释行
   * 匹配常见注释前缀：# // /* * -- 以及 <!--
   * @param {string} line
   * @returns {boolean}
   */
   isCommentLine(line) {
    // 行首注释
    if (/^\s*(#|\/\/|\/\*|\*+|--|<!--)/.test(line)) return true;
    // 行内注释：非空白内容后跟空格+# 或 //（排除 ${#...} 等模板语法）
    if (/\S\s+(#|\/\/)\s/.test(line)) return true;
    return false;
  }

  /**
   * 提取代码块内行的注释文本部分
   * 支持行首注释（前缀后全文本）和行内注释（# 或 // 后的文本）
   * @param {string} line
   * @returns {string} 提取后的注释文本
   */
  extractCommentText(line) {
    // 行首注释：匹配前缀后的所有文本
    const leadMatch = line.match(/^\s*(?:#|\/\/|\/\*+|\*+|--|<!--)\s?(.*)/);
    if (leadMatch && leadMatch[1]) return leadMatch[1];
    // 行内注释：匹配代码后 # 或 // 之后的文本
    const inlineMatch = line.match(/\S\s+(?:#|\/\/)\s+(.*)/);
    if (inlineMatch && inlineMatch[1]) return inlineMatch[1];
    return '';
  }

  /**
   * 对单个文件执行重复字/词检查
   * 读取文件内容，识别代码段状态：
   * - 非代码段行：全量扫描
   * - 代码段内注释行：仅扫描注释文本（第二遍，供 LLM 复核判定是否真实重复）
   * - 代码段内非注释行：跳过（代码内容不检查）
   * @param {string} filePath
   */
  checkRepeatChar(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      this.fileLinesMap[filePath] = lines;

      const codeBlockFlags = this.isInCodeBlock(lines);

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        if (codeBlockFlags[index]) {
          // 代码段内：仅检查注释行，非注释行（纯代码）跳过
          if (this.isCommentLine(line)) {
            const commentText = this.extractCommentText(line);
            if (commentText) {
              this.scanRepeatChar(commentText, lineNum, filePath);
            }
          }
          return;
        }
        // 对非代码段行执行全量扫描
        this.scanRepeatChar(line, lineNum, filePath);
      });
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查其他文件
    }
  }

  /**
   * 格式化输出结果
   * 将 errors 数组转换为指定的 JSON 结构（11字段）
   * 对应 delta-spec.md UC010 输出格式、delta-design.md DD-001 formatResults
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
        rule_item: 'AICheck',
        rule_type: '正确性',
        rule_name: '重复字/单词检查',
        snippet: error.snippet || '',
        description: error.message || '存在重复的字/词',
        rule_level: '严重',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: '请删除重复的字/词"' + (error.match || error.snippet || '') + '"中多余的一个'
      };
    });
  }

  /**
   * 输出检查报告
   * 对应 delta-design.md DD-001 日志设计
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 重复字/单词检查通过，没有发现错误！');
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

    console.log('重复字候选已保存到: ' + this.totalJsonPath + '（待 LLM 逐条复核）');
  }
}

/**
 * CLI 入口函数
 * 对应 delta-spec.md UC010 执行步骤1-6
 * 对应 delta-design.md DD-001 main 方法说明
 * 调用方式：node repeate_char_checker.js <Markdown文件/文件夹路径> <候选JSON文件绝对路径>
 */
function main() {
  const args = process.argv.slice(2);

  // 步骤1: 参数校验 - 校验参数1和参数2是否存在
  if (args.length < 2) {
    console.log('使用方法: node repeate_char_checker.js <Markdown文件/文件夹路径> <候选JSON文件绝对路径>');
    console.log('示例: node repeate_char_checker.js ./docs ./output/repeat_char_check_result.json');
    console.log('示例: node repeate_char_checker.js ./README.md ./output/repeat_char_check_result.json');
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

  // 确保候选JSON文件的父目录存在
  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  // 实例化检查器，执行检查
  const checker = new RepeateCharChecker(normalizedInput, normalizedJsonPath);
  checker.checkFile();
  checker.printReport();
  // 退出码语义与其他三个候选脚本统一：0=正常完成（候选有无由信封文件承载，不由退出码承载）；
  // 有候选时若 exit 1 会被执行者误判为"脚本调用失败"而误写 error 信封，丢弃全部候选
}

if (require.main === module) {
  main();
}

module.exports = { RepeateCharChecker };
