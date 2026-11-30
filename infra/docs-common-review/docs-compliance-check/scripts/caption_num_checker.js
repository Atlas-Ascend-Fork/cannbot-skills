// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * CaptionNumChecker - 表图编号连续性检查器
 *
 * 规则：表格上方的表头文字描述（如"表 1 xxx"、"**表1** xxx"）与图片描述（如"图 1 xxx"）
 * 若带数字序号，单个 md 内同类编号须连续递增（间隔 1）；编号跳跃（如表 1 → 表 3）或
 * 顺序错乱/重复（如图 3 → 图 2）判定为问题。
 *
 * 检测逻辑：
 * 1. 表题：行首（允许加粗/缩进前缀）匹配"表+数字"，且其后最近的非空行是 Markdown 表格
 *    （| 开头）或 HTML 表格（<table）→ 记为表格编号
 * 2. 图题：行首匹配"图+数字"，且其前后最近的非空行含图片引用（![ 或 <img）→ 记为图片编号
 * 3. 逐对校验同类编号序列（表、图分别独立）：相邻编号差须为 1，否则报告
 *
 * 例外（不检查）：代码块（```围栏）内的行；非行首的引用表述（如"详见表 3"不以表/图开头，
 * 天然不匹配行首模式）。
 *
 * 参考：docs-compliance-check/scripts/null_cell_checker.js (脚本骨架对齐)
 */
class CaptionNumChecker {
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
      table_jump: '表格编号须连续递增（间隔1），请补齐缺失编号或重排编号',
      figure_jump: '图片编号须连续递增（间隔1），请补齐缺失编号或重排编号',
      table_disorder: '表格编号顺序错乱或重复，请按出现顺序重排编号',
      figure_disorder: '图片编号顺序错乱或重复，请按出现顺序重排编号'
    };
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
      mdFiles = mdFiles.filter(filePath => {
        const fileName = path.basename(filePath);
        return !this.excludeList.includes(fileName);
      });
    }

    // 逐文件检查
    this.errors = [];
    mdFiles.forEach(filePath => {
      this.checkCaptions(filePath);
    });

    // 结果汇总输出 — 仅当发现问题时合并追加到总JSON文件
    const results = this.formatResults();
    if (results.length > 0) {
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

      const merged = [...existingResults, ...results];
      fs.writeFileSync(this.totalJsonPath, JSON.stringify(merged, null, 2), 'utf8');
    }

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
   * 识别代码段状态（``` 围栏标记状态机）
   * @param {string[]} lines
   * @returns {boolean[]}
   */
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
   * 取指定行之后最近的非空行索引（最多向后查找 3 行，含自身后第 1~3 行）
   * @param {string[]} lines
   * @param {number} fromIndex 起始行索引（不含）
   * @returns {number} 非空行索引，无则返回 -1
   */
  nextNonBlank(lines, fromIndex) {
    for (let i = fromIndex + 1; i < lines.length && i <= fromIndex + 3; i++) {
      if (lines[i].trim() !== '') {
        return i;
      }
    }
    return -1;
  }

  /**
   * 取指定行之前最近的非空行索引（最多向前查找 3 行）
   * @param {string[]} lines
   * @param {number} fromIndex 起始行索引（不含）
   * @returns {number}
   */
  prevNonBlank(lines, fromIndex) {
    for (let i = fromIndex - 1; i >= 0 && i >= fromIndex - 3; i--) {
      if (lines[i].trim() !== '') {
        return i;
      }
    }
    return -1;
  }

  /**
   * 对单个文件执行表图编号连续性检查
   * @param {string} filePath
   */
  checkCaptions(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      const codeBlockFlags = this.isInCodeBlock(lines);

      const tableNums = []; // 表格编号序列 {num, lineIdx, line}
      const figureNums = []; // 图片编号序列

      for (let i = 0; i < lines.length; i++) {
        if (codeBlockFlags[i]) {
          continue;
        }
        const trimmed = lines[i].trim();
        // 行首匹配：可选加粗前缀 + 表/图 + 可选空白 + 数字（"表1 xxx"/"表 1：xxx"/"**图1** xxx"）
        const m = trimmed.match(/^(?:\*\*)?([表图])\s*(\d+)/);
        if (!m) {
          continue;
        }
        const kind = m[1];
        const num = parseInt(m[2], 10);
        if (kind === '表') {
          // 表题：其后最近非空行须是 Markdown 表格（| 开头）或 HTML 表格（<table）
          const next = this.nextNonBlank(lines, i);
          if (next !== -1) {
            const t = lines[next].trim();
            if (t.startsWith('|') || /<table/i.test(t)) {
              tableNums.push({ num: num, lineIdx: i, line: trimmed });
            }
          }
        } else {
          // 图题：其后或其前最近非空行须含图片引用（![ 或 <img）
          const next = this.nextNonBlank(lines, i);
          const prev = this.prevNonBlank(lines, i);
          const isImage =
            (next !== -1 && (/!\[/.test(lines[next]) || /<img/i.test(lines[next]))) ||
            (prev !== -1 && (/!\[/.test(lines[prev]) || /<img/i.test(lines[prev])));
          if (isImage) {
            figureNums.push({ num: num, lineIdx: i, line: trimmed });
          }
        }
      }

      // 序列校验：相邻编号差须为 1
      this.checkSequence(tableNums, 'table', filePath, lines);
      this.checkSequence(figureNums, 'figure', filePath, lines);
    } catch (e) {
      // 单文件读取失败，跳过该文件继续检查
    }
  }

  /**
   * 校验编号序列连续性并在违例处记录问题
   * @param {Array} nums 编号序列
   * @param {string} kind 'table' | 'figure'
   * @param {string} filePath
   * @param {string[]} lines
   */
  checkSequence(nums, kind, filePath, lines) {
    for (let i = 1; i < nums.length; i++) {
      const prev = nums[i - 1];
      const cur = nums[i];
      const label = kind === 'table' ? '表格' : '图片';
      if (cur.num > prev.num + 1) {
        // 跳跃：缺少 prev+1 ~ cur-1
        const missing =
          cur.num === prev.num + 2
            ? String(prev.num + 1)
            : (prev.num + 1) + '~' + (cur.num - 1);
        this.errors.push({
          type: kind + '_jump',
          message: label + '编号从 ' + prev.num + ' 跳至 ' + cur.num + '（缺少 ' + missing + '），编号须连续递增',
          line: cur.lineIdx + 1,
          filePath: filePath,
          snippet: cur.line
        });
      } else if (cur.num <= prev.num) {
        // 错乱或重复
        const issue = cur.num === prev.num ? '编号重复（' + cur.num + '）' : '编号顺序错乱（' + prev.num + ' 后出现 ' + cur.num + '）';
        this.errors.push({
          type: kind + '_disorder',
          message: label + issue + '，编号须按出现顺序连续递增',
          line: cur.lineIdx + 1,
          filePath: filePath,
          snippet: cur.line
        });
      }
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
        rule_item: 'compliance-check',
        rule_type: '规范性',
        rule_name: '表图编号连续',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: this.suggestions[error.type] || '编号须连续递增（间隔1）'
      };
    });
  }

  /**
   * 输出检查报告
   */
  printReport() {
    if (this.errors.length === 0) {
      console.log('✅ 表图编号连续性检查通过，没有发现错误！');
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
 * 调用方式：node caption_num_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>
 */
function main() {
  const args = process.argv.slice(2);

  if (args.length < 2) {
    console.log('使用方法: node caption_num_checker.js <Markdown文件/文件夹路径> <检查结果总JSON文件绝对路径>');
    console.log('示例: node caption_num_checker.js ./docs ./output/total_result.json');
    console.log('示例: node caption_num_checker.js ./README.md ./output/total_result.json');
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
    console.log(`错误: 输入路径 ${inputPath} 不存在`);
    process.exit(1);
  }

  const parentDir = path.dirname(normalizedJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const checker = new CaptionNumChecker(normalizedInput, normalizedJsonPath);
  checker.checkFile();
  checker.printReport();

  if (checker.errors.length > 0) {
    process.exit(1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { CaptionNumChecker };
