// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * UnusedVariableChecker - 代码段未使用变量候选扫描器
 *
 * 扫描 Markdown 文档中代码块（含围栏与 HTML <pre><code>）内的示例代码，
 * 检测声明后未再次引用的变量，产出候选供 LLM 复核（MIX-VERIFY 模式）。
 *
 * 检测逻辑：
 * 1. 识别代码块（围栏 ```/~~~ 与 HTML <pre><code>）
 * 2. 在代码块内匹配变量声明模式（Type name = / Type name{ / Type name; / auto name = ）
 * 3. 检查变量名是否在声明行之后有第二次出现
 * 4. 排除函数定义、模板参数、结构体成员、数组声明等非变量形态
 * 5. 声明行后有省略标记时跳过（省略部分可能引用该变量）
 *
 * 输出：11 字段统一 JSON（候选文件，由 SKILL.md 步骤 2.3.4 的 LLM 逐条复核后采纳）
 */
class UnusedVariableChecker {
  constructor(inputPath, totalJsonPath) {
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
    this.fileLinesMap = {};
  }

  checkFile() {
    let mdFiles = [];
    const stat = fs.statSync(this.inputPath);
    if (stat.isFile()) {
      mdFiles = [this.inputPath];
    } else if (stat.isDirectory()) {
      mdFiles = this.getMdFiles(this.inputPath);
      this.loadExcludeList();
      mdFiles = mdFiles.filter(fp => !this.excludeList.includes(path.basename(fp)));
    }
    this.errors = [];
    this.fileLinesMap = {};
    mdFiles.forEach(fp => this.checkUnusedVariables(fp));
    const results = this.formatResults();
    const parentDir = path.dirname(this.totalJsonPath);
    if (!fs.existsSync(parentDir)) { fs.mkdirSync(parentDir, { recursive: true }); }
    let existingResults = [];
    if (fs.existsSync(this.totalJsonPath)) {
      const fileContent = fs.readFileSync(this.totalJsonPath, 'utf8').trim();
      if (fileContent) {
        try {
          existingResults = JSON.parse(fileContent);
        } catch (e) {
          console.error('[WARN] 候选文件损坏，重建');
          existingResults = [];
        }
      }
    }
    const merged = [...existingResults, ...results];
    fs.writeFileSync(this.totalJsonPath, JSON.stringify(merged, null, 2), 'utf8');
    return results;
  }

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

  loadExcludeList() {
    const excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    try {
      if (fs.existsSync(excludeFilePath)) {
        this.excludeList = JSON.parse(fs.readFileSync(excludeFilePath, 'utf8'));
      }
    } catch (e) {
      this.excludeList = [];
    }
  }

  /**
   * 识别代码块状态（围栏 + HTML <pre>）
   */
  isInCodeBlock(lines) {
    const flags = new Array(lines.length).fill(false);
    let inCodeBlock = false;
    let fenceChar = '';
    let fenceLen = 0;
    let inHtmlPre = false;
    for (let i = 0; i < lines.length; i++) {
      const trimmed = lines[i].trim();
      const fenceMatch = trimmed.match(/^(`{3,}|~{3,})/);
      if (fenceMatch && !inHtmlPre) {
        const fence = fenceMatch[1];
        const char = fence[0];
        const len = fence.length;
        if (inCodeBlock) {
          if (char === fenceChar && len >= fenceLen) {
            inCodeBlock = false;
            fenceChar = '';
            fenceLen = 0;
          }
        } else {
          inCodeBlock = true;
          fenceChar = char;
          fenceLen = len;
        }
        flags[i] = true;
        continue;
      }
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
   * 判断代码块内行是否为注释行（行首或行内）
   */
  isCommentLine(line) {
    if (/^\s*(#|\/\/|\/\*|\*+|--|<!--)/.test(line)) return true;
    if (/\S\s+(#|\/\/)\s/.test(line)) return true;
    return false;
  }

  /**
   * 排除的函数签名/模板/结构体模式
   */
  isExcludedDeclaration(line) {
    // 函数定义（Type name(...) {）
    if (/\w+\s*\([^)]*\)\s*\{?\s*$/.test(line)) return true;
    // 模板参数默认值
    if (/template\s*</.test(line)) return true;
    // 结构体/类成员
    if (/^\s*(struct|class|enum|namespace)\s/.test(line)) return true;
    // 函数原型（以 ; 结尾的带括号声明）
    if (/\w+\s*\([^)]*\)\s*;\s*$/.test(line)) return true;
    // extern 声明
    if (/^\s*extern\s/.test(line)) return true;
    // __开头的编译器属性
    if (/^\s*__\w+__/.test(line)) return true;
    // 数组声明（含[]）：排除简单数组声明（如 uint8_t buf[N];），
    // 但 new 表达式（new X[n]）与带初始化的数组（Type name[] = ...）不在排除之列
    if (/\[\s*\w*\s*\]/.test(line) && !/new\s/.test(line.split('=')[0] || '')) {
      if (!/\w+\s*\[\s*\w*\s*\]\s*=/.test(line)) return true;
    }
    return false;
  }

  /**
   * 检查代码块内的代码段未使用变量
   */
  checkUnusedVariables(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      this.fileLinesMap[filePath] = lines;
      const codeBlockFlags = this.isInCodeBlock(lines);

      lines.forEach((line, index) => {
        const lineNum = index + 1;

        // 只检查代码块内行（非围栏标记行）
        if (!codeBlockFlags[index]) return;

        // 排除已知非变量形态
        if (this.isExcludedDeclaration(line)) return;

        // 匹配变量声明模式
        // 支持: Type name = / Type name{ / auto name = / Type name;
        const declRe = new RegExp(
          '^\\s*(?:const\\s+|constexpr\\s+|static\\s+|inline\\s+|alignas\\([^)]*\\)\\s+)*'
            + '([A-Za-z_][\\w:]*(?:<[^=]*>)?)\\s+([A-Za-z_]\\w*)\\s*(?:=|\\{|;)'
        );
        const declMatch = line.match(declRe);
        if (!declMatch) return;

        const name = declMatch[2];

        // 检查后续是否有引用（仅在代码块内检索——与"示例范围内"口径一致：
        // 正文 prose 提及变量名不算使用，示例内未使用即出候选交 LLM 复核；跨代码块引用仍算使用）
        let used = false;
        let elisionAfter = false;
        const re = new RegExp('\\b' + name + '\\b');
        for (let lj = index + 1; lj < lines.length; lj++) {
          if (!codeBlockFlags[lj]) continue;
          if (re.test(lines[lj])) { used = true; break; }
          // 省略标记检查（仅代码块内）
          if (/\.\.\.|省略|其余|类似/.test(lines[lj])) elisionAfter = true;
        }

        if (!used && !elisionAfter) {
          this.errors.push({
            type: 'unused_variable',
            message: `变量 "${name}" 声明后未再次引用`,
            line: lineNum,
            filePath: filePath,
            snippet: line.trim().substring(0, 80)
          });
        }
      });
    } catch (e) {
      // 单文件读取失败，跳过
    }
  }

  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const location = `${absolutePath.replace(/\\/g, "/")}:${error.line}`;
      return {
        rule_group: '通用规则',
        rule_item: 'AICheck',
        rule_type: '可读性',
        rule_name: '代码段可读性检查',
        snippet: error.snippet || '',
        description: error.message,
        rule_level: '提示',
        file_name: fileName,
        line_number: error.line.toString(),
        location: location,
        suggestion: `删除未使用的变量声明，或补充该变量的后续使用。`
      };
    });
  }
}

function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.log('使用方法: node unused_variable_checker.js <Markdown文件/文件夹路径> <候选JSON文件绝对路径>');
    process.exit(1);
  }
  const inputPath = path.resolve(path.normalize(args[0]));
  const totalJsonPath = path.resolve(path.normalize(args[1]));
  if (inputPath.includes('..') || totalJsonPath.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }
  if (!fs.existsSync(inputPath)) {
    console.log(`错误: 输入路径 ${args[0]} 不存在`);
    process.exit(1);
  }
  const parentDir = path.dirname(totalJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }
  const checker = new UnusedVariableChecker(inputPath, totalJsonPath);
  checker.checkFile();
    console.log(`代码段未使用变量候选: ${checker.errors.length} 条（待 LLM 逐条复核）`);
  console.log(`候选已保存到: ${totalJsonPath}`);
}

if (require.main === module) {
  main();
}

module.exports = { UnusedVariableChecker };
