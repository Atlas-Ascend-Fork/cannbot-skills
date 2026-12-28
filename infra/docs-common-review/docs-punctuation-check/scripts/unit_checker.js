// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');
const { appendOk, writeError } = require('./intermediate_writer');

/**
 * UnitChecker - 单位符号检查器（脚本部分：缩写单位复数）
 *
 * 依据《文档写作规范》"单位符号"：缩写的单位符号不随数值变为复数（m、kg、s、GB 等物理/存储类单位），
 * 例如 10GBs、5kgs 应写为 10GB、5kg；全称单词按英文语法（10 Bytes 合法，10B 为缩写）。
 *
 * 检查规则：数字 + 缩写单位 + 复数 s（如 10GBs、5kgs、3cms）→ 报错
 *
 * 例外（不检查）：代码块（```围栏）、行内代码（反引号包裹）、HTML 标签、Markdown 链接 URL、裸 URL
 *
 * LLM 部分（SI 标准单位、中英文单位混用）由 SKILL.md 步骤 2.1.8 依据 references/rules.md 第 1 节执行，
 * 本脚本结果与其互补，任一来源检出的真实问题都保留（双源互补，禁止互相删除）。
 *
 * 参考：docs-punctuation-check/scripts/miss_space_checker.js (MissSpaceChecker)
 */
class UnitChecker {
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
      unit_plural: '缩写单位符号不随数值变为复数，请去掉复数形式的"s"（如 10GB 而非 10GBs）'
    };
    // 常见缩写单位（存储/速率/频率/时间/长度/重量），不区分大小写匹配
    this.unitPattern = 'GB|KB|MB|TB|PB|EB|GHz|MHz|kHz|THz|Gbps|Mbps|Kbps|ms|ns|us|ps'
      + '|kg|km|cm|mm|nm|GB/s|MB/s|KB/s|TB/s';
  }

  /**
   * 主入口：执行完整检查流程
   * @returns {Array} 检查结果数组
   */
  checkFile() {
    // 路径类型识别与文件收集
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

    // 逐文件检查
    this.errors = [];
    mdFiles.forEach(filePath => {
      this.checkUnit(filePath);
    });

    // 结果汇总输出 — 单写者中间文件（状态信封＋原子发布＋累积语义，零检出也落盘）
    const results = this.formatResults();
    appendOk(this.totalJsonPath, 'unit_checker', results);

    return results;

    return results;
  }

  /**
   * 递归遍历目录收集所有 .md 文件的绝对路径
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
        flags[i] = true;
        continue;
      }
      flags[i] = inCodeBlock;
    }
    return flags;
  }

  /**
   * 预处理行内容：移除行内代码、HTML 标签、Markdown 链接 URL 与裸 URL
   * @param {string} text
   * @returns {string}
   */
  preprocessLine(text) {
    let result = text.replace(/`[^`]*`/g, '');
    result = result.replace(/\/?[a-zA-Z][^>]*>/g, '');
    result = result.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
    result = result.replace(/https?:\/\/[^\s)"']+/g, '');
    return result;
  }

  /**
   * 对单个文件执行单位符号检查
   * @param {string} filePath
   */
  checkUnit(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      const codeBlockFlags = this.isInCodeBlock(lines);
      const frontMatterFlags = this.isInFrontMatter(lines);

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 跳过代码段（含围栏标记行）
        if (codeBlockFlags[index]) return;

        // 跳过 YAML front matter 区间（文档元数据，非正文；口径见 rules.md 第 0 节）
        if (frontMatterFlags[index]) return;

        const text = this.preprocessLine(line);

        // 数字 + 缩写单位 + 复数 s：如 10GBs、5kgs、3cms（单位后紧跟 s 且 s 为词尾）
        const re = new RegExp('(\\d+)\\s?(?:' + this.unitPattern + ')(?=s\\b)', 'gi');
        let match;
        while ((match = re.exec(text)) !== null) {
          // 单位符号参与描述，便于用户定位（如 10GBs 中的 "GB"）
          const unit = match[0].replace(/^\d+\s?/, '');
          this.errors.push({
            type: 'unit_plural',
            message: '缩写单位"' + unit + '"不随数值变为复数（"' + match[0] + 's"应为"' + match[0] + '"）',
            line: lineNum,
            filePath: filePath,
            snippet: match[0] + 's'
          });
        }
      });
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查
    }
  }

  /**
   * 格式化输出结果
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
        rule_name: '单位符号检查',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '缩写单位符号不随数值变为复数，请检查单位符号写法'
      };
    });
  }

  /**
   * 输出检查报告
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 单位符号检查通过，没有发现错误！');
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

    console.log(`检查结果已保存到: ${this.totalJsonPath}`);
  }
}

/**
 * CLI 入口函数
 * 调用方式：node unit_checker.js <Markdown文件/文件夹路径> <中间信封JSON文件绝对路径（<中间目录>/intermediate/unit_checker.json）>
 */
function main() {
  const args = process.argv.slice(2);

  if (args.length < 2) {
    console.log('使用方法: node unit_checker.js <Markdown文件/文件夹路径> '
      + '<中间信封JSON文件绝对路径（<中间目录>/intermediate/unit_checker.json）>');
    console.log('示例: node unit_checker.js ./docs ./intermediate/unit_checker.json');
    console.log('示例: node unit_checker.js ./README.md ./intermediate/unit_checker.json');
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

  if (!fs.existsSync(normalizedInput)) {
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  try {
    const checker = new UnitChecker(normalizedInput, normalizedJsonPath);
    checker.checkFile();
    checker.printReport();

    if (checker.errors.length > 0) {
      process.exit(1);
    }
  } catch (e) {
    // 异常落信封（status=error），供合并器基于文件系统事实感知本来源失败
    writeError(normalizedJsonPath, 'unit_checker', e.message || String(e));
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
  }
}

if (require.main === module) {
  main();
}

module.exports = { UnitChecker };
