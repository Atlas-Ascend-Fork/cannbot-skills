// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * CodeCommentChecker - 代码段注释充分性候选扫描器
 *
 * 两段式检查的 Stage 1（候选产出）：
 * 识别代码块（含围栏与 HTML <pre><code>），统计行数与注释行数，
 * ≥40 行且 0 注释行时产出候选，由 LLM 复核判定该代码块是否真的需要注释。
 *
 * 排除：text/plain/log 等输出类代码块（非可执行代码，不需要注释）
 */
class CodeCommentChecker {
  constructor(inputPath, totalJsonPath) {
    this.inputPath = path.resolve(inputPath);
    this.totalJsonPath = path.resolve(totalJsonPath);
    this.errors = [];
    this.excludeList = [];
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
    mdFiles.forEach(fp => this.checkCodeComments(fp));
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
   * 识别代码块（围栏 + HTML <pre>），返回每个代码块的信息
   * @returns {Array<{start:number, end:number, lang:string, lines:string[]}>}
   */
  extractCodeBlocks(lines) {
    const blocks = [];
    let inFence = false;
    let fenceStart = -1;
    let fenceLang = '';
    let fenceChar = '';
    let fenceLen = 0;
    let inHtmlPre = false;
    let htmlStart = -1;
    let currentBlock = [];

    for (let i = 0; i < lines.length; i++) {
      const trimmed = lines[i].trim();

      if (!inHtmlPre) {
        const fenceMatch = trimmed.match(/^(`{3,}|~{3,})(\w*)/);
        if (fenceMatch) {
          if (inFence) {
            // 闭合条件：同字符，且长度 >= 开围栏长度（符合 Markdown 规范；
            // 与 repeate_char_checker 围栏状态机口径一致，避免 ~~~ 块内的 ``` 行被误判闭合）
            if (fenceMatch[1][0] === fenceChar && fenceMatch[1].length >= fenceLen) {
              blocks.push({
                start: fenceStart,
                end: i,
                lang: fenceLang,
                lines: currentBlock.slice()
              });
              inFence = false;
              currentBlock = [];
            } else {
              // 字符或长度不满足闭合条件：视为代码块内的普通行
              currentBlock.push(lines[i]);
            }
          } else {
            // Open fence：记录围栏字符与长度，供闭合校验
            inFence = true;
            fenceStart = i;
            fenceLang = fenceMatch[2] || '';
            fenceChar = fenceMatch[1][0];
            fenceLen = fenceMatch[1].length;
            currentBlock = [];
          }
          continue;
        }
      }

      if (!inFence) {
        if (/<pre[\s>]/i.test(trimmed) && !inHtmlPre) {
          inHtmlPre = true;
          htmlStart = i;
          currentBlock = [];
          continue;
        }
        if (inHtmlPre && /<\/pre>/i.test(trimmed)) {
          blocks.push({
            start: htmlStart,
            end: i,
            lang: 'html',
            lines: currentBlock.slice()
          });
          inHtmlPre = false;
          currentBlock = [];
          continue;
        }
        if (inHtmlPre) {
          currentBlock.push(lines[i]);
          continue;
        }
      } else {
        currentBlock.push(lines[i]);
      }
    }
    return blocks;
  }

  /**
    * 判断行是否为注释行（行首注释或行内注释）
    * 与 repeate_char_checker / unused_variable_checker 的 isCommentLine 口径一致
    */
  isCommentLine(line) {
    // 行首注释
    if (/^\s*(#|\/\/|\/\*|\*+|--|<!--|\*)/.test(line)) return true;
    // 行内注释：非空白内容后跟空格 + # 或 //（排除 ${#...} 等模板语法）
    if (/\S\s+(#|\/\/)\s/.test(line)) return true;
    return false;
  }

  /**
   * 判断代码块语言是否为输出类（不需要注释）
   */
  isOutputBlock(lang) {
    const outputLangs = ['text', 'txt', 'plain', 'log', 'output', 'json', 'yaml', 'yml',
      'ini', 'cfg', 'conf', 'diff', ''];
    return outputLangs.includes(lang.toLowerCase());
  }

  checkCodeComments(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      const blocks = this.extractCodeBlocks(lines);

      for (const block of blocks) {
        // 排除输出类代码块
        if (this.isOutputBlock(block.lang)) continue;

        // 排除 HTML 表格（<table> 等，不是代码）
        if (block.lines.some(l => /<(table|tr|td|th)[\s>]/i.test(l))) continue;

        const codeLines = block.lines.filter(l => l.trim() !== '');
        const commentLines = codeLines.filter(l => this.isCommentLine(l));

        // 条件：≥40 行非空代码行 且 0 注释行
        if (codeLines.length >= 40 && commentLines.length === 0) {
          this.errors.push({
            type: 'code_no_comment',
            message: `代码块达到 ${codeLines.length} 行且完全无注释（语言: ${block.lang || '未标注'}）`,
            line: block.start + 1,
            filePath: filePath,
            snippet: `${block.lang || '未标注'}，${codeLines.length} 行无注释，起始于第 ${block.start + 1} 行`
          });
        }
      }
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
        suggestion: `请判断该代码块是否为自解释代码或标准模式：若存在非直觉逻辑、关键步骤或复杂流程，建议补充注释说明。`
      };
    });
  }
}

function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.log('使用方法: node code_comment_checker.js <Markdown文件/文件夹路径> <候选JSON文件绝对路径>');
    process.exit(1);
  }
  const inputPath = path.resolve(path.normalize(args[0]));
  const totalJsonPath = path.resolve(path.normalize(args[1]));
  if (!fs.existsSync(inputPath)) {
    console.log(`错误: 输入路径 ${args[0]} 不存在`);
    process.exit(1);
  }
  const parentDir = path.dirname(totalJsonPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }
  const checker = new CodeCommentChecker(inputPath, totalJsonPath);
  checker.checkFile();
  console.log(`代码段注释候选: ${checker.errors.length} 条（待 LLM 判定是否需要注释）`);
  console.log(`候选已保存到: ${totalJsonPath}`);
}

if (require.main === module) {
  main();
}

module.exports = { CodeCommentChecker };
