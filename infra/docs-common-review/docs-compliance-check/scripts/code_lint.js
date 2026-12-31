#!/usr/bin/env node
// SPDX-License-Identifier: CANN-2.0
/**
 * Markdown 代码格式校验工具 (Node.js 版)
 *
 * 从 Markdown 文档中提取 ``` 包裹的代码块，识别语言（Python/C++/Shell），
 * 对每个代码块执行格式规则检查（只查格式不查逻辑），输出 JSON 格式的问题报告。
 *
 * 用法:
 *   node code_lint.js <Markdown文件或文件夹路径，多个用英文逗号分隔> <候选JSON文件绝对路径>
 *
 * 参数:
 *   第一个参数: Markdown 文件路径或文件夹路径；多个路径用英文逗号分隔，一次调用处理完全部输入
 *   第二个参数: 候选JSON文件的绝对路径（覆盖写：每次调用整体重写该文件——因此一次运行只调用一次，
 *               逐文件多次调用会丢失先前文件的候选）。本脚本为两段式检查的候选产出阶段：
 *               输出的是待 LLM 逐条复核的候选，不是最终结果
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { writeOk, writeError } = require('./intermediate_writer');

// ============================================================
// 辅助函数
// ============================================================

/**
 * 获取行首空白字符
 */
function getLeadingWhitespace(line) {
    return line.slice(0, line.length - line.replace(/^\s+/, '').length);
}

/**
 * 代码行分析器（单一状态机，一次遍历产出三类结果，下标 = 行号-1）：
 * 1. skip[i]：缩进单位检查的豁免行——续行（对齐列合法，PEP 8 续行规则）与数据行
 *    （Python 括号内隐式续行 / 反斜杠续行 / C++ 最内层未闭合括号为 ( 或 [ 时的表达式中途换行——
 *    其中的 ; 属宏实参不是语句终结；{ } 内仅初始化列表中途换行豁免，语句体与注释行之后的代码照常检查）
 * 2. dataLine[i]：行首处于多行数据结构内部（Python 三引号字符串、C++ 块注释与
 *    原始字符串 R"(...)"、Shell heredoc）——行内容是数据本身；Python 交互式示例中
 *    `>>>` 命令行之后的解释器回显行同按数据处理
 * 3. masked[i]：代码视图行——字符串与注释内容替换为等长空格（列号保真），
 *    供行内 token 间距规则与括号配对规则使用：字符串/注释/heredoc 内容中的
 *    , = ; : ( ) 等不再被当代码检查（消除"帮助文本/块注释/heredoc 内容误报"）
 * 4. stringLine[i]：行首处于多行字符串数据内部（Python 三引号字符串、C++ 原始字符串
 *    R"(...)"、Shell heredoc）——行内容是逐字数据；块注释不算（注释仍是作者书写的文本）。
 *    纯事实类规则（行宽/行尾空白/Tab/空行）据此跳过数据行，避免把输出样例当代码报格式问题
 */
let _analysisCache = null;

function analyzeCodeLines(code, lang) {
    if (_analysisCache && _analysisCache.code === code && _analysisCache.lang === lang) {
        return _analysisCache.result;
    }
    const lines = code.split('\n');
    const n = lines.length;
    const skip = new Array(n).fill(false);
    const dataLine = new Array(n).fill(false);
    const stringLine = new Array(n).fill(false);
    const masked = new Array(n).fill('');

    let depth = 0;                // 未闭合括号深度（仅代码部分，跨行累计）
    const bracketStack = [];      // 未闭合括号栈（栈顶＝当前最内层括号；不匹配的闭合括号不弹栈，交括号配对规则报告）
    let lastCodeChar = '';        // 最近一次代码字符（跨行累计，跳过空行）
    let inTriple = null;          // Python 三引号字符串（'"""' 或 "'''"）
    let inBlockComment = false;   // C++ /* */ 块注释
    let inRawString = false;      // C++ 原始字符串 R"(...)"
    let rawEnd = '';              // 原始字符串结束序列（')' + delimiter + '"'）
    let inHeredoc = false;        // Shell heredoc 数据态（下一行起为输出数据）
    let heredocTerm = '';        // heredoc 结束定界符
    let inArith = false;         // Shell $(( )) 算术上下文（其中的 << 是左移，不是 heredoc）
    let arithBase = 0;           // 进入 $(( 前的括号深度基准
    let tripleStart = 0;        // 各未闭合结构的起始行（相对代码块行号），供 EOF 显性诊断
    let blockCommentStart = 0;
    let rawStart = 0;
    let heredocStart = 0;
    let maskFixes = 0;           // 掩码列号保真自愈次数（不变量破坏计数；selftest 断言为 0）
    let awaitingOutput = false;  // Python 交互式示例：已出现 >>> 命令行，其后的非提示符行是解释器回显

    for (let i = 0; i < n; i++) {
        const line = lines[i];

        // —— Shell heredoc 数据行：整行为输出数据，仅识别结束定界符行 ——
        if (lang === 'shell' && inHeredoc) {
            if (new RegExp('^\\t*' + heredocTerm + '[ \\t]*$').test(line)) {
                inHeredoc = false;   // 定界符行本身无待查 token，同样按数据处理
            }
            skip[i] = true;
            dataLine[i] = true;
            stringLine[i] = true;
            masked[i] = ' '.repeat(line.length);
            continue;
        }

        // —— Python 交互式示例：>>> 命令行（及 ... 续行提示）之后、下一个提示符之前的非提示符行
        //    是解释器回显（如 tensor([ 1.,  2., ...]) 的列对齐），按数据行处理，不参与任何代码规则；
        //    提示符本身（>>> / ...）不是代码，在代码视图中遮盖，避免 "... " 被当作 ". 后多余空格" ——
        let promptLen = 0;
        if (lang === 'python' && inTriple === null && !inBlockComment && !inRawString) {
            const pm = /^\s*(>>>|\.\.\.)(\s|$)/.exec(line);
            if (pm) {
                promptLen = pm[0].length;
                if (/^\s*>>>/.test(line)) {
                    awaitingOutput = true;
                }
            } else if (awaitingOutput) {
                skip[i] = true;
                dataLine[i] = true;
                stringLine[i] = true;
                masked[i] = ' '.repeat(line.length);
                continue;
            }
        }

        const startsInData = inTriple !== null || inBlockComment || inRawString;
        stringLine[i] = inTriple !== null || inRawString;
        let isContinuation = false;
        const innermost = bracketStack.length > 0 ? bracketStack[bracketStack.length - 1] : '';
        if (!startsInData) {
            if (lastCodeChar === '\\') {
                isContinuation = true;              // 反斜杠显式续行
            } else if (lang === 'python' && depth > 0) {
                isContinuation = true;              // 括号内隐式续行（PEP 8 对齐续行）
            } else if (lang === 'cpp' && (innermost === '(' || innermost === '['
                || (innermost === '{' && ';{}'.indexOf(lastCodeChar) === -1))) {
                isContinuation = true;              // ( ) [ ] 内表达式未终结（其中 ; 属宏实参/for 头，不是语句终结）；{ } 内仅初始化列表中途换行（以 , 或运算符收尾）算续行，语句体以 ; { } 收尾照常检查
            }
        }
        skip[i] = startsInData || isContinuation || promptLen > 0;   // 交互式提示符行的缩进不构成代码层级
        dataLine[i] = startsInData;

        let m = '';                // 本行代码视图（字符串/注释内容 → 等长空格）
        let j = 0;
        while (j < line.length) {
            const ch = line[j];

            // —— Python 交互式提示符（>>> / ...）：不是代码，等长遮盖 ——
            if (j < promptLen) {
                m += ' ';
                j += 1;
                continue;
            }

            // —— 多行结构内部：内容掩码为空格，定界标记保留原字符（防止掩码空格与真实空格连缀）——
            if (inTriple !== null) {
                if (line.startsWith(inTriple, j)) {
                    inTriple = null; m += line.substr(j, 3); j += 3;
                } else { m += ' '; j += 1; }
                continue;
            }
            if (inBlockComment) {
                if (ch === '*' && line[j + 1] === '/') {
                    inBlockComment = false; m += '*/'; j += 2;
                } else { m += ' '; j += 1; }
                continue;
            }
            if (inRawString) {
                if (line.startsWith(rawEnd, j)) {
                    inRawString = false; m += rawEnd; j += rawEnd.length;
                } else { m += ' '; j += 1; }
                continue;
            }

            // —— 行注释：注释标记保留，内容掩码为空格（Shell 仅词首 # 是注释，排除 ${#var}）——
            const isLineComment =
                (lang === 'python' && ch === '#') ||
                (lang === 'shell' && ch === '#' && (j === 0 || /\s/.test(line[j - 1]))) ||
                (lang === 'cpp' && ch === '/' && line[j + 1] === '/');
            if (isLineComment) {
                const markerLen = (lang === 'cpp') ? 2 : 1;
                m += line.substr(j, markerLen);
                m += ' '.repeat(line.length - j - markerLen);
                break;
            }

            // —— 语言专属结构（定界标记保留原字符）——
            if (lang === 'python') {
                if ((ch === '"' && line.startsWith('"""', j)) || (ch === "'" && line.startsWith("'''", j))) {
                    inTriple = line.substr(j, 3); tripleStart = i + 1; m += inTriple; j += 3; continue;
                }
            } else if (lang === 'cpp') {
                if (ch === '/' && line[j + 1] === '*') {
                    inBlockComment = true; blockCommentStart = i + 1; m += '/*'; j += 2; continue;
                }
                const prevChar = j > 0 ? line[j - 1] : '';
                if ((ch === 'R' || ch === 'r') && line[j + 1] === '"' && !/[A-Za-z0-9_]/.test(prevChar)) {
                    const rm = /^R"([^(\s\\]*)\(/.exec(line.slice(j));
                    if (rm) {
                        rawEnd = ')' + rm[1] + '"'; inRawString = true;
                        rawStart = i + 1; m += rm[0]; j += rm[0].length; continue;
                    }
                }
            } else if (lang === 'shell') {
                // heredoc 检测：<< / <<- 后跟可选引号定界符（<<< herestring 除外；
                // $(( )) 算术上下文内的 << 是左移运算符，不判 heredoc）
                if (ch === '<' && line[j + 1] === '<' && line[j + 2] !== '<' && !inArith) {
                    const hm = /^<<-?\s*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1/.exec(line.slice(j));
                    if (hm) {
                        heredocTerm = hm[2]; inHeredoc = true;
                        heredocStart = i + 1; m += hm[0]; j += hm[0].length; continue;
                    }
                }
            }

            // —— 单行字符串字面量：引号保留原字符、内容掩码为空格（处理转义；shell 单引号内无转义）——
            if (ch === '"' || ch === "'") {
                const quote = ch;
                const hasEscape = !(lang === 'shell' && quote === "'");
                m += quote; j += 1;
                while (j < line.length) {
                    if (hasEscape && line[j] === '\\') { m += '  '; j += 2; continue; }
                    if (line[j] === quote) { m += quote; j += 1; break; }
                    m += ' ';
                    j += 1;
                }
                continue;
            }

            // —— 代码字符：括号统计 ——
            if (lang === 'shell' && ch === '$' && line.startsWith('$((', j)) {
                inArith = true;          // 算术展开：其内的 << 是左移运算符，不判 heredoc
                arithBase = depth;
            }
            if (ch === '(' || ch === '[' || ch === '{') {
                depth += 1;
                bracketStack.push(ch);
            } else if (ch === ')' || ch === ']' || ch === '}') {
                depth = Math.max(0, depth - 1);
                const idx = bracketStack.lastIndexOf({ ')': '(', ']': '[', '}': '{' }[ch]);
                if (idx !== -1) {
                    bracketStack.length = idx;
                }
                if (inArith && depth <= arithBase) inArith = false;
            }
            if (!/\s/.test(ch)) {
                lastCodeChar = ch;                  // 空白不算代码字符：注释行的前导空格/行尾空白不得顶掉已有的 { ; } 或 \
            }
            m += ch;
            j += 1;
        }

        if (m.length !== line.length) {
            // 不变量自愈：掩码列号保真（selftest 断言 maskFixes===0，正常路径永不触发）
            maskFixes += 1;
            m = m.length < line.length ? m.padEnd(line.length, ' ') : m.slice(0, line.length);
        }
        masked[i] = m;
    }

    // —— EOF 仍未闭合的结构：显性诊断（防止静默吞掉后续检查）——
    const unclosed = [];
    if (inTriple !== null) unclosed.push({ type: '三引号字符串', startLine: tripleStart });
    if (inBlockComment) unclosed.push({ type: '块注释', startLine: blockCommentStart });
    if (inRawString) unclosed.push({ type: '原始字符串', startLine: rawStart });
    if (inHeredoc) unclosed.push({ type: `heredoc（定界符 "${heredocTerm}"）`, startLine: heredocStart });

    const result = { skip, dataLine, stringLine, masked, unclosed, maskFixes };
    _analysisCache = { code, lang, result };
    return result;
}

/**
 * 统计字符出现次数（等价于 Python str.count）
 */
function countChar(str, ch) {
    return str.split(ch).length - 1;
}

// ============================================================
// 数据结构
// ============================================================

class Issue {
    constructor(line, column, rule, message, severity, source, suggestion = null) {
        this.line = line;
        this.column = column;
        this.rule = rule;
        this.message = message;
        this.severity = severity;
        this.source = source;
        this.suggestion = suggestion;
    }
}

class CodeBlock {
    constructor(language, rawLang, code, startLine, blockIndex) {
        this.language = language;
        this.raw_lang = rawLang;
        this.code = code;
        this.start_line = startLine;
        this.block_index = blockIndex;
        this.issues = [];
    }
}

// ============================================================
// Markdown 解析器
// ============================================================

class MarkdownParser {
    constructor() {
        this.LANG_MAP = {
            'python': 'python', 'py': 'python', 'python3': 'python',
            'cpp': 'cpp', 'c++': 'cpp', 'c': 'cpp', 'cxx': 'cpp', 'hpp': 'cpp', 'cc': 'cpp',
            'bash': 'shell', 'sh': 'shell', 'shell': 'shell', 'zsh': 'shell',
            'cmake': 'cmake', 'makefile': 'makefile', 'make': 'makefile',
            'java': 'java',
            'javascript': 'javascript', 'js': 'javascript',
            'typescript': 'typescript', 'ts': 'typescript',
            'go': 'go', 'golang': 'go',
            'rust': 'rust', 'rs': 'rust',
        };
    }

    parse(content) {
        const blocks = [];
        const lines = content.split('\n');
        // 围栏行：最多 3 个前导空格（CommonMark 缩进围栏，列表项/提示块内的代码块常见——
        // 不识别带缩进的闭合围栏会使代码块一直延伸到下一个行首围栏，把其后的正文/HTML 当成代码检查），
        // 3 个及以上反引号，后接可选语言标注
        const fencePattern = /^ {0,3}(`{3,})(\S*)\s*$/;
        let blockIndex = 0;
        let i = 0;
        while (i < lines.length) {
            const open = fencePattern.exec(lines[i]);
            if (open) {
                const langTag = open[2].toLowerCase();
                const start = i + 2;  // 1-based 行号，代码内容从下一行开始
                // 围栏缩进：渲染时内容行会去掉与开围栏等长的前导空格（CommonMark），
                // 列表项内的代码块整块带缩进，不去掉会把顶层语句误判为缩进错误
                const fenceIndent = /^ */.exec(lines[i])[0].length;
                // 找结束围栏：不带语言标注，且反引号数不少于开围栏（带语言标注的围栏行按 CommonMark 属代码块内容）
                const codeLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    const close = fencePattern.exec(lines[j]);
                    if (close && close[2] === '' && close[1].length >= open[1].length) {
                        break;
                    }
                    const lineIndent = /^ */.exec(lines[j])[0].length;
                    codeLines.push(lines[j].substring(Math.min(fenceIndent, lineIndent)));
                    j++;
                }

                if (j < lines.length) {  // 找到结束 ```
                    const lang = this.LANG_MAP[langTag];
                    if (lang) {
                        blockIndex++;
                        blocks.push(new CodeBlock(
                            lang,
                            langTag,
                            codeLines.join('\n'),
                            start,
                            blockIndex,
                        ));
                    }
                    i = j + 1;
                } else {
                    // 没有找到结束 ```，代码块未闭合
                    i = j;
                }
            } else {
                i++;
            }
        }
        return blocks;
    }
}

// ============================================================
// 规则基类
// ============================================================

class RuleBase {
    constructor() {
        this.name = '';
        this.severity = 'warning';
    }

    check(code, lang = '') {
        throw new Error('NotImplemented');
    }
}

// ============================================================
// 通用规则（所有语言都执行）
// ============================================================

class TrailingWhitespaceRule extends RuleBase {
    constructor() {
        super();
        this.name = 'trailing-whitespace';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // 多行字符串/heredoc 内容是逐字数据，行尾空白不是格式问题
            }
            const stripped = line.replace(/[ \t]+$/, '');
            if (line !== stripped) {
                issues.push(new Issue(
                    lineNum, stripped.length + 1,
                    this.name, '行尾有多余空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class TabMixedSpaceRule extends RuleBase {
    constructor() {
        super();
        this.name = 'tab-mixed-space';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // 数据行的行首空白是数据
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t') && leading.includes(' ')) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name, '行首 Tab 和空格混用',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class LineTooLongRule extends RuleBase {
    constructor(limits = null) {
        super();
        this.name = 'line-too-long';
        // 各语言行宽上限（按语言可差异化调整；未列出的语言用 default）
        this.limits = limits || {
            'python': 120,
            'cpp': 120,
            'shell': 120,
            'default': 120,
        };
    }

    getLimit(lang) {
        return this.limits[lang] ?? this.limits['default'];
    }

    check(code, lang = '') {
        const issues = [];
        const limit = this.getLimit(lang);
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // 多行字符串/heredoc 内容（如输出样例）的长度不是代码行宽问题
            }
            if (line.length > limit) {
                issues.push(new Issue(
                    lineNum, limit + 1,
                    this.name,
                    `行长度 ${line.length} 超过 ${limit} 字符（${lang || 'default'}）`,
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class BracketMismatchRule extends RuleBase {
    constructor() {
        super();
        this.name = 'bracket-mismatch';
        this.severity = 'error';
    }

    check(code, lang = '') {
        const issues = [];
        // 代码视图：字符串/注释/heredoc 内容已掩码为等长空格（列号与行号均保真，
        // 修复旧清洗的两个缺陷：# 在字符串内被误当注释截断；三引号压缩跨行导致行号漂移）
        const analysis = analyzeCodeLines(code, lang);
        const cleaned = analysis.masked.join('\n');
        const pairs = { '(': ')', '[': ']', '{': '}' };
        const opens = new Set(['(', '[', '{']);
        const closes = new Set([')', ']', '}']);
        const stack = [];  // [char, line, col]

        const lines = cleaned.split('\n');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            for (let col = 0; col < line.length; col++) {
                const ch = line[col];
                const colNum = col + 1;
                if (opens.has(ch)) {
                    stack.push([ch, lineNum, colNum]);
                } else if (closes.has(ch)) {
                    if (stack.length > 0) {
                        const [topCh, topLine, topCol] = stack[stack.length - 1];
                        if (pairs[topCh] === ch) {
                            stack.pop();
                        } else {
                            issues.push(new Issue(
                                lineNum, colNum,
                                this.name,
                                `括号不匹配: 期望 "${pairs[topCh]}" 但遇到 "${ch}"`,
                                this.severity, line,
                            ));
                            stack.pop();
                        }
                    } else {
                        issues.push(new Issue(
                            lineNum, colNum,
                            this.name,
                            `多余的闭合括号 "${ch}"，无对应开括号`,
                            this.severity, line,
                        ));
                    }
                }
            }
        }

        for (const [ch, lineNum, col] of stack) {
            issues.push(new Issue(
                lineNum, col,
                this.name,
                `未闭合的括号 "${ch}"`,
                this.severity, '',
            ));
        }
        return issues;
    }
}

class ConsecutiveBlankLinesRule extends RuleBase {
    constructor() {
        super();
        this.name = 'consecutive-blank-lines';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        let blankCount = 0;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            // 多行字符串/heredoc 内的空行是数据，不计入连续空行
            if (line.trim() === '' && !stringLine[i]) {
                blankCount++;
            } else {
                if (blankCount > 2) {
                    issues.push(new Issue(
                        lineNum - blankCount, 0,
                        this.name,
                        `连续 ${blankCount} 个空行（建议不超过 2 个）`,
                        this.severity, '',
                    ));
                }
                blankCount = 0;
            }
        }
        if (blankCount > 2) {
            issues.push(new Issue(
                lines.length - blankCount + 1, 0,
                this.name,
                `连续 ${blankCount} 个空行（建议不超过 2 个）`,
                this.severity, '',
            ));
        }
        return issues;
    }
}

class UnclosedStructureRule extends RuleBase {
    constructor() {
        super();
        this.name = 'unclosed-structure';
        this.severity = 'error';
    }

    check(code, lang = '') {
        const issues = [];
        const analysis = analyzeCodeLines(code, lang);
        for (const u of analysis.unclosed) {
            issues.push(new Issue(
                u.startLine, 1,
                this.name,
                `未闭合的${u.type}（起始于第 ${u.startLine} 行）——其后内容被按数据跳过、相关检查未执行；请修复未闭合结构后重查`,
                this.severity, '',
            ));
        }
        return issues;
    }
}

// ============================================================
// Python 专属规则
// ============================================================

class PyIndentNot4SpaceRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-indent-not-4-space';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const skip = analyzeCodeLines(code, 'python').skip;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (skip[i]) {
                continue;  // 续行（对齐列合法）或三引号字符串内容行（空格是数据），行首空格不构成缩进层级
            }
            if (line.trim() === '') {
                continue;
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t')) {
                continue;  // Tab 单独处理
            }
            const spaces = leading.length;
            if (spaces > 0 && spaces % 4 !== 0) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name,
                    `缩进 ${spaces} 个空格，不是 4 的倍数（PEP 8）`,
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyTabIndentationRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-tab-indentation';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // 数据行的行首空白是数据
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t')) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name,
                    '使用 Tab 缩进（PEP 8 建议使用 4 个空格）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyMultipleStatementsRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-multiple-statements';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行：分号是数据不是语句分隔
            }
            const cleaned = analysis.masked[i];
            // 排除 for 循环
            if (/^\s*for\s/.test(cleaned)) {
                continue;
            }
            // 检查分号后是否有非空字符
            for (const m of cleaned.matchAll(/;\s*\S/g)) {
                const col = m.index + 1;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '同行多个语句（使用分号分隔）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyMissingSpaceAfterCommaRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-missing-space-after-comma';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行：逗号是数据
            }
            const cleaned = analysis.masked[i];
            // 查找逗号后紧跟非空格字符（排除 )、]、} 与行尾——行尾尾随逗号为合法风格）
            for (const m of cleaned.matchAll(/,(?![\s)\]\}]|$)/g)) {
                const col = m.index + 2;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '逗号后缺少空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyMissingSpaceAfterColonRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-missing-space-after-colon';
        this.KEYWORDS = new Set([
            'def', 'if', 'elif', 'for', 'while', 'class',
            'else', 'try', 'except', 'finally', 'with',
        ]);
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行：冒号与关键字均是数据
            }
            const cleaned = analysis.masked[i];
            // 检查是否包含关键字
            const words = [...cleaned.matchAll(/\b(\w+)\b/g)].map(m => m[1]);
            const hasKeyword = words.some(w => this.KEYWORDS.has(w));
            if (!hasKeyword) {
                continue;
            }
            // 找最后一个冒号（代码视图：字符串/注释中的冒号已掩码）
            const colonIdx = cleaned.lastIndexOf(':');
            if (colonIdx === -1) {
                continue;
            }
            // 冒号后面有非空格字符
            if (colonIdx < line.length - 1 && !/\s/.test(line[colonIdx + 1])) {
                issues.push(new Issue(
                    lineNum, colonIdx + 2,
                    this.name,
                    '冒号后缺少空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyExtraSpaceBeforeParenRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-extra-space-before-paren';
        this.KEYWORDS = new Set([
            'if', 'for', 'while', 'def', 'class', 'with', 'elif',
            'return', 'print', 'assert',
        ]);
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行
            }
            const cleaned = analysis.masked[i];
            for (const m of cleaned.matchAll(/\b(\w+)\s+\(/g)) {
                const word = m[1];
                if (!this.KEYWORDS.has(word)) {
                    const col = m.index + word.length + 1;
                    issues.push(new Issue(
                        lineNum, col,
                        this.name,
                        '函数调用括号前有多余空格',
                        this.severity, line,
                    ));
                }
            }
        }
        return issues;
    }
}

class PyExtraSpaceAfterAssignmentRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-extra-space-after-assignment';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 查找 = 后面有多个连续空格（排除 ==, !=, <=, >=, +=, -= 等）
            for (const m of cleaned.matchAll(/(?<![=!<>+\-*/%&|^])=(?![=])/g)) {
                const afterPos = m.index + m[0].length;
                if (afterPos < cleaned.length) {
                    const rest = cleaned.slice(afterPos);
                    if (rest.startsWith('  ')) {
                        const col = afterPos + 1;
                        issues.push(new Issue(
                            lineNum, col,
                            this.name,
                            '赋值运算符 = 后面有多个连续空格',
                            this.severity, line,
                        ));
                    }
                }
            }
        }
        return issues;
    }
}

class PySpaceAfterDotRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-space-after-dot';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 查找 . 后面紧跟空格再跟标识符
            for (const m of cleaned.matchAll(/\.\s+\w/g)) {
                const col = m.index + 2;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '属性访问时 . 后面有多余空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyMultipleSpacesAfterCommaRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-multiple-spaces-after-comma';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行：对齐排版是数据
            }
            const cleaned = analysis.masked[i];
            // 查找逗号后有2个或更多空格
            for (const m of cleaned.matchAll(/,\s{2,}/g)) {
                const col = m.index + 2;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '逗号后有多个连续空格（应该只有一个空格）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class PyMissingSpaceBeforeAssignmentRule extends RuleBase {
    constructor() {
        super();
        this.name = 'py-missing-space-before-assignment';
    }

    check(code, lang = '') {
        const issues = [];
        let baseDepth = 0;  // 前面行累积的括号深度
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'python');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 三引号字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 查找 = 前面没有空格（排除 ==, !=, <=, >=, +=, -= 等）
            for (const m of cleaned.matchAll(/(?<![=!<>+\-*/%&|^])=(?![=])/g)) {
                // 计算到 = 位置为止的括号深度（当前行前缀 + 前面行累积）
                const prefix = cleaned.slice(0, m.index);
                const lineDepth = (countChar(prefix, '(') - countChar(prefix, ')')
                    + countChar(prefix, '[') - countChar(prefix, ']')
                    + countChar(prefix, '{') - countChar(prefix, '}'));
                if (baseDepth + lineDepth > 0) {
                    continue;  // 在括号内，可能是关键字参数，跳过
                }
                const beforePos = m.index - 1;
                if (beforePos >= 0) {
                    const charBefore = cleaned[beforePos];
                    if (charBefore !== ' ') {
                        const col = m.index + 1;
                        issues.push(new Issue(
                            lineNum, col,
                            this.name,
                            '赋值运算符 = 前缺少空格',
                            this.severity, line,
                        ));
                    }
                }
            }
            // 更新基础深度
            baseDepth += (countChar(cleaned, '(') - countChar(cleaned, ')')
                + countChar(cleaned, '[') - countChar(cleaned, ']')
                + countChar(cleaned, '{') - countChar(cleaned, '}'));
            if (baseDepth < 0) {
                baseDepth = 0;
            }
        }
        return issues;
    }
}

// ============================================================
// C++ 专属规则
// ============================================================

class CppTabIndentationRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-tab-indentation';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // 数据行的行首空白是数据
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t')) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name,
                    '使用 Tab 缩进（建议统一使用空格）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class CppSpaceInParenRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-space-in-paren';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 块注释/原始字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 左括号后紧跟空格再跟非空格
            for (const m of cleaned.matchAll(/\(\s+\S/g)) {
                const col = m.index + 1;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '左括号后有多余空格',
                    this.severity, line,
                ));
            }
            // 非空格后紧跟空格再跟右括号
            for (const m of cleaned.matchAll(/\S\s+\)/g)) {
                const col = m.index + 1;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '右括号前有多余空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class CppExtraSpaceAroundOperatorRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-space-around-operator';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 块注释/原始字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 检查 = 周围缺少空格（排除 ==, !=, <=, >=, +=, -= 等）
            for (const m of cleaned.matchAll(/(?<![=!<>+\-*/%&|^])=(?![=])/g)) {
                const col = m.index + 1;
                // 检查前后是否有空格
                const before = m.index > 0 ? cleaned[m.index - 1] : ' ';
                const after = m.index + 1 < cleaned.length ? cleaned[m.index + 1] : ' ';
                if (before !== ' ' || after !== ' ') {
                    issues.push(new Issue(
                        lineNum, col,
                        this.name,
                        '赋值运算符 = 周围缺少空格',
                        this.severity, line,
                    ));
                }
            }
        }
        return issues;
    }
}

class CppExtraSpaceAfterAssignmentRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-extra-space-after-assignment';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 块注释/原始字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 查找 = 后面有多个连续空格（排除 ==, !=, <=, >=, +=, -= 等）
            for (const m of cleaned.matchAll(/(?<![=!<>+\-*/%&|^])=(?![=])/g)) {
                const afterPos = m.index + m[0].length;
                if (afterPos < cleaned.length) {
                    const rest = cleaned.slice(afterPos);
                    if (rest.startsWith('  ')) {
                        const col = afterPos + 1;
                        issues.push(new Issue(
                            lineNum, col,
                            this.name,
                            '赋值运算符 = 后面有多个连续空格',
                            this.severity, line,
                        ));
                    }
                }
            }
        }
        return issues;
    }
}

class CppSpaceAfterDotRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-space-after-dot';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 块注释/原始字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 查找 . 后面紧跟空格再跟标识符（排除浮点数如 3.14 和省略号 ...）
            for (const m of cleaned.matchAll(/(?<![\d.])\.\s+\w/g)) {
                const col = m.index + 2;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '成员访问 . 后面有多余空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class CppSpaceInArrowOperatorRule extends RuleBase {
    constructor() {
        super();
        this.name = 'cpp-space-in-arrow-operator';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // 块注释/原始字符串内容行
            }
            const cleaned = analysis.masked[i];
            // 检测 - 和 > 之间有空格（破坏了 -> 运算符）
            for (const m of cleaned.matchAll(/(?<![-])-\s+>(?![-])/g)) {
                const col = m.index + 1;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '箭头运算符 -> 中间有多余空格',
                    this.severity, line,
                ));
            }
            // 检测 -> 后面有 2+ 个空格
            for (const m of cleaned.matchAll(/->\s{2,}\S/g)) {
                const col = m.index + 3;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '箭头运算符 -> 后面有多个连续空格',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

// ============================================================
// C++ 缩进单位推断（意图级判定：缩进须为本块缩进单位的倍数，而非写死 4 空格）
// ============================================================

const DEFAULT_CPP_INDENT_UNITS = [4, 2];
let _cppIndentUnits = null;

/**
 * cpp 缩进单位候选（降序，首项为无法推断时的默认约定）：
 * 读 references/code-lint-config.json 的 indent_units.cpp，缺失或损坏时用内置默认。
 */
function loadCppIndentUnits() {
    if (_cppIndentUnits) {
        return _cppIndentUnits;
    }
    const configPath = path.join(__dirname, '..', 'references', 'code-lint-config.json');
    try {
        if (fs.existsSync(configPath)) {
            const units = JSON.parse(fs.readFileSync(configPath, 'utf8')).indent_units.cpp;
            if (Array.isArray(units) && units.length > 0 && units.every(u => Number.isInteger(u) && u > 0)) {
                _cppIndentUnits = [...units].sort((a, b) => b - a);
                return _cppIndentUnits;
            }
        }
    } catch (e) {
        console.error(`警告: ${configPath} 解析失败，cpp 缩进单位按内置默认 [${DEFAULT_CPP_INDENT_UNITS}] 执行: ${e.message}`);
    }
    _cppIndentUnits = DEFAULT_CPP_INDENT_UNITS;
    return _cppIndentUnits;
}

/**
 * 第 i 行之前（不含）最近的代码字符及其所在行缩进（基于代码视图：字符串/注释内容已掩码，
 * 行尾 "//" 注释标记不算代码字符）；其前无代码字符时返回 null
 */
function findPrevCodeLine(masked, i) {
    for (let k = i - 1; k >= 0; k--) {
        const t = masked[k].replace(/\/\/\s*$/, '').trimEnd();
        if (t.length > 0) {
            return { char: t[t.length - 1], indent: masked[k].length - masked[k].trimStart().length };
        }
    }
    return null;
}

/**
 * 推断代码块的缩进单位：统计各"开括号行之后首个代码行"相对开括号行的缩进增量，
 * 取候选单位中命中最多者（并列取较大者）；无有效增量时取候选首项。
 */
function inferCppIndentUnit(lines, skip, masked, candidates) {
    const counts = new Map();
    for (let i = 0; i < lines.length; i++) {
        if (skip[i]) {
            continue;
        }
        const leading = getLeadingWhitespace(lines[i]);
        if (leading.includes('\t') || leading.length === 0 || lines[i].trim() === '') {
            continue;
        }
        const prev = findPrevCodeLine(masked, i);
        if (prev && prev.char === '{') {
            const step = leading.length - prev.indent;
            if (step > 0) {
                counts.set(step, (counts.get(step) || 0) + 1);
            }
        }
    }
    let unit = candidates[0];
    let best = 0;
    for (const c of candidates) {
        const n = counts.get(c) || 0;
        if (n > best) {
            best = n;
            unit = c;
        }
    }
    return unit;
}

class CppIndentInconsistentRule extends RuleBase {
    constructor(candidates) {
        super();
        this.name = 'cpp-indent-inconsistent';
        this.candidates = candidates;
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'cpp');
        const skip = analysis.skip;
        const unit = inferCppIndentUnit(lines, skip, analysis.masked, this.candidates);
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (skip[i]) {
                continue;  // 续行（对齐列合法）、块注释或原始字符串内容行，行首空格不构成缩进层级
            }
            if (line.trim() === '') {
                continue;
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t')) {
                continue;  // Tab 单独处理
            }
            const spaces = leading.length;
            if (spaces > 0 && spaces % unit !== 0) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name,
                    `缩进 ${spaces} 个空格，不是本块缩进单位 ${unit} 的倍数`,
                    this.severity, line,
                    `调整为 ${unit} 的倍数（本块缩进单位按块内开括号后的缩进增量推断）`,
                ));
            }
        }
        return issues;
    }
}

// ============================================================
// Shell 专属规则
// ============================================================

class ShSpaceAroundPipeRule extends RuleBase {
    constructor() {
        super();
        this.name = 'sh-space-around-pipe';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'shell');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // heredoc 内容行：管道符是输出数据
            }
            const cleaned = analysis.masked[i];
            // 查找 | 前面或后面缺少空格（排除 ||）
            for (const m of cleaned.matchAll(/(?<!\|)\|(?!\|)/g)) {
                const col = m.index + 1;
                const before = m.index > 0 ? cleaned[m.index - 1] : ' ';
                const after = m.index + 1 < cleaned.length ? cleaned[m.index + 1] : ' ';
                if (before !== ' ' || after !== ' ') {
                    issues.push(new Issue(
                        lineNum, col,
                        this.name,
                        '管道符 | 周围缺少空格',
                        this.severity, line,
                    ));
                }
            }
        }
        return issues;
    }
}

class ShTabIndentationRule extends RuleBase {
    constructor() {
        super();
        this.name = 'sh-tab-indentation';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const stringLine = analyzeCodeLines(code, lang).stringLine;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (stringLine[i]) {
                continue;  // heredoc 内容行的行首空白是数据
            }
            const leading = getLeadingWhitespace(line);
            if (leading.includes('\t')) {
                issues.push(new Issue(
                    lineNum, 1,
                    this.name,
                    '使用 Tab 缩进（建议统一使用空格）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

class ShSpaceAroundRedirectRule extends RuleBase {
    constructor() {
        super();
        this.name = 'sh-space-around-redirect';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'shell');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // heredoc 内容行：> 是输出数据
            }
            const cleaned = analysis.masked[i];
            // 检查 > 前面缺少空格（排除 >>, 2>, 1> 等变体）
            for (const m of cleaned.matchAll(/(?<![<>0-9])>(?![>])/g)) {
                const col = m.index + 1;
                const before = m.index > 0 ? cleaned[m.index - 1] : ' ';
                const after = m.index + 1 < cleaned.length ? cleaned[m.index + 1] : ' ';
                if (before !== ' ' || after !== ' ') {
                    issues.push(new Issue(
                        lineNum, col,
                        this.name,
                        '重定向符 > 周围缺少空格',
                        this.severity, line,
                    ));
                }
            }
        }
        return issues;
    }
}

class ShMultipleSpacesRule extends RuleBase {
    constructor() {
        super();
        this.name = 'sh-multiple-spaces';
    }

    check(code, lang = '') {
        const issues = [];
        const lines = code.split('\n');
        const analysis = analyzeCodeLines(code, 'shell');
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            const lineNum = i + 1;
            if (analysis.dataLine[i]) {
                continue;  // heredoc 内容行：对齐空格是输出数据
            }
            const cleaned = analysis.masked[i];
            // 去除行首空白（缩进不在此规则检查范围）
            const leadingLen = cleaned.length - cleaned.replace(/^\s+/, '').length;
            const stripped = cleaned.replace(/^\s+/, '');
            // 查找 2+ 个连续空格（在非空白字符之间）
            for (const m of stripped.matchAll(/\S\s{2,}\S/g)) {
                const col = leadingLen + m.index + 2;
                issues.push(new Issue(
                    lineNum, col,
                    this.name,
                    '单词间有多个连续空格（应该只有一个空格）',
                    this.severity, line,
                ));
            }
        }
        return issues;
    }
}

// ============================================================
// Linter 调度器
// ============================================================

class Linter {
    constructor(lineLimits = null, langFilter = null) {
        this.line_limits = lineLimits;
        this.lang_filter = langFilter ? new Set(langFilter) : null;

        // 通用规则（所有语言都执行）
        this.common_rules = [
            new TrailingWhitespaceRule(),
            new TabMixedSpaceRule(),
            new LineTooLongRule(lineLimits),
            new BracketMismatchRule(),
            new ConsecutiveBlankLinesRule(),
            new UnclosedStructureRule(),
        ];

        // 语言专属规则
        this.lang_rules = {
            'python': [
                new PyIndentNot4SpaceRule(),
                new PyTabIndentationRule(),
                new PyMultipleStatementsRule(),
                new PyMissingSpaceAfterCommaRule(),
                new PyMissingSpaceAfterColonRule(),
                new PyExtraSpaceBeforeParenRule(),
                new PyExtraSpaceAfterAssignmentRule(),
                new PySpaceAfterDotRule(),
                new PyMultipleSpacesAfterCommaRule(),
                new PyMissingSpaceBeforeAssignmentRule(),
            ],
            'cpp': [
                new CppTabIndentationRule(),
                new CppIndentInconsistentRule(loadCppIndentUnits()),
                new CppSpaceInParenRule(),
                new CppExtraSpaceAroundOperatorRule(),
                new CppExtraSpaceAfterAssignmentRule(),
                new CppSpaceAfterDotRule(),
                new CppSpaceInArrowOperatorRule(),
            ],
            'shell': [
                new ShSpaceAroundPipeRule(),
                new ShTabIndentationRule(),
                new ShSpaceAroundRedirectRule(),
                new ShMultipleSpacesRule(),
            ],
        };
    }

    lint(blocks) {
        for (const block of blocks) {
            if (this.lang_filter && !this.lang_filter.has(block.language)) {
                continue;
            }
            const rules = this.common_rules.concat(this.lang_rules[block.language] || []);
            for (const rule of rules) {
                const issues = rule.check(block.code, block.language);
                // 将代码块内相对行号转换为 Markdown 文档绝对行号
                for (const issue of issues) {
                    issue.line = block.start_line + issue.line - 1;
                }
                block.issues.push(...issues);
            }
            // 按行号排序
            block.issues.sort((a, b) => a.line - b.line || a.column - b.column);
        }
        return blocks;
    }

    toJson(blocks, filepath) {
        let totalIssues = 0;
        for (const b of blocks) {
            totalIssues += b.issues.length;
        }
        const blocksChecked = blocks.filter(
            b => !this.lang_filter || this.lang_filter.has(b.language)
        ).length;
        return {
            file: filepath,
            total_issues: totalIssues,
            blocks_checked: blocksChecked,
            blocks: blocks
                .filter(b => !this.lang_filter || this.lang_filter.has(b.language))
                .map(b => ({
                    language: b.language,
                    block_index: b.block_index,
                    start_line: b.start_line,
                    issue_count: b.issues.length,
                    issues: b.issues.map(iss => ({
                        line: iss.line,
                        column: iss.column,
                        rule: iss.rule,
                        message: iss.message,
                        severity: iss.severity,
                        source: iss.source,
                    })),
                })),
        };
    }
}

// ============================================================
// 纯事实类规则（判定只依赖本行字符，不依赖代码语义）
// ============================================================

// 这些规则的候选直接采纳、不经 LLM 逐条复核（SKILL.md 步骤 2.10.2）；
// 语义依赖类规则（缩进/括号/空格风格）的候选 review_required 为 true
const FACT_ONLY_RULES = new Set([
    'trailing-whitespace',
    'tab-mixed-space',
    'line-too-long',
    'consecutive-blank-lines',
    'py-tab-indentation',
    'cpp-tab-indentation',
    'sh-tab-indentation',
]);

// ============================================================
// 辅助函数：递归遍历目录收集所有 .md 文件
// ============================================================

function getMdFiles(dirPath) {
    const mdFiles = [];
    const entries = fs.readdirSync(dirPath, { withFileTypes: true });
    for (const entry of entries) {
        const fullPath = path.join(dirPath, entry.name);
        if (entry.isDirectory()) {
            mdFiles.push(...getMdFiles(fullPath));
        } else if (entry.isFile() && entry.name.endsWith('.md')) {
            mdFiles.push(path.resolve(fullPath));
        }
    }
    return mdFiles;
}

// ============================================================
// CLI 入口
// ============================================================

/**
 * 状态机金丝雀自检：语料回放（误报归零/真违规精确命中）＋掩码列号保真不变量断言。
 * 改动 analyzeCodeLines 后必须跑通：node code_lint.js --selftest
 */
function runSelftest() {
    const corpusPath = path.join(__dirname, 'selftest_corpus.json');
    if (!fs.existsSync(corpusPath)) {
        console.error(`错误: selftest 语料文件缺失 ${corpusPath}`);
        process.exit(1);
    }
    let cases;
    try {
        cases = JSON.parse(fs.readFileSync(corpusPath, 'utf8'));
    } catch (e) {
        console.error(`错误: selftest 语料解析失败: ${e.message}`);
        process.exit(1);
    }
    let failed = 0;
    for (const c of cases) {
        const parser = new MarkdownParser();
        const blocks = parser.parse(c.markdown);
        const linter = new Linter(null, null);
        linter.lint(blocks);
        const actual = [];
        for (const b of blocks) {
            for (const iss of b.issues) actual.push(`${iss.rule}@${iss.line}`);
        }
        // 不变量断言：掩码列号保真（maskFixes 必须为 0）
        let maskFixes = 0;
        for (const b of blocks) {
            maskFixes += analyzeCodeLines(b.code, b.language).maskFixes;
        }
        const expected = (c.expect || []).map(e => `${e.rule}@${e.line}`);
        const norm = a => [...a].sort().join('|');
        if (maskFixes === 0 && norm(actual) === norm(expected)) {
            console.log(`  [PASS] ${c.name}`);
        } else {
            failed += 1;
            console.log(`  [FAIL] ${c.name}`);
            console.log(`      期望: ${JSON.stringify(expected)}`);
            console.log(`      实际: ${JSON.stringify(actual)}`);
            if (maskFixes > 0) console.log(`      掩码不变量破坏: ${maskFixes} 处（已由自愈兜底，但状态机存在列号 bug）`);
        }
    }
    if (failed === 0) {
        console.log(`selftest 通过: ${cases.length}/${cases.length}`);
        process.exit(0);
    }
    console.log(`selftest 失败: ${failed}/${cases.length}`);
    process.exit(1);
}

function main() {
    const argv = process.argv.slice(2);

    if (argv[0] === '--selftest') {
        runSelftest();
        return;
    }

    // 第一步：参数校验
    if (argv.length < 2) {
        console.error('错误: 请提供两个参数: <Markdown文件或文件夹路径> <检查结果总JSON文件绝对路径>');
        console.error('用法: node code_lint.js <Markdown文件或文件夹路径> <检查结果总JSON文件绝对路径>');
        process.exit(1);
    }

    const inputPaths = argv[0].split(',').map(s => s.trim()).filter(Boolean);
    const totalJsonPath = argv[1];

    if (inputPaths.length === 0) {
        console.error('错误: 未提供任何 Markdown 文件或文件夹路径');
        process.exit(1);
    }

    // 校验输入路径是否存在（任一路径不存在即整体报错，避免只检查了部分输入）
    for (const p of inputPaths) {
        if (!fs.existsSync(p)) {
            console.error(`错误: 路径不存在: ${p}`);
            process.exit(1);
        }
    }

    // 读取 exclude-files.json 排除白名单文件（仅对目录输入生效）
    const excludeFilePath = path.join(__dirname, '..', 'assets', 'exclude-files.json');
    let excludeList = [];
    try {
        if (fs.existsSync(excludeFilePath)) {
            excludeList = JSON.parse(fs.readFileSync(excludeFilePath, 'utf8'));
        }
    } catch (e) {
        // 无法读取排除列表，跳过排除逻辑
    }

    // 第二步：路径识别与检查（文件直接加入；目录递归提取所有 .md 文件并过滤白名单）
    let mdFiles = [];
    for (const inputPath of inputPaths) {
        if (fs.statSync(inputPath).isDirectory()) {
            mdFiles.push(...getMdFiles(inputPath).filter(fp => !excludeList.includes(path.basename(fp))));
        } else {
            mdFiles.push(path.resolve(inputPath));
        }
    }
    // 多路径重叠（如同时传入目录及其下的文件）时去重，避免重复检出
    mdFiles = [...new Set(mdFiles)];

    // 2.3 汇总所有问题到统一集合
    const allResults = [];

    for (const filePath of mdFiles) {
        // 读取文件（统一换行符）
        let content;
        try {
            content = fs.readFileSync(filePath, 'utf-8').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
        } catch (e) {
            console.error(`错误: 读取文件失败: ${filePath} - ${e.message}`);
            continue;
        }

        // 解析 Markdown
        const mdParser = new MarkdownParser();
        const blocks = mdParser.parse(content);

        if (blocks.length === 0) {
            continue;
        }

        // 校验
        const linter = new Linter(null, null);  // 行宽上限用 LineTooLongRule 内置默认值（当前各语言统一 120）
        linter.lint(blocks);

        // 收集问题并转换为新格式
        const absolutePath = path.resolve(filePath);
        const fileName = path.basename(filePath);

        for (const block of blocks) {
            for (const issue of block.issues) {
                allResults.push({
                    rule_group: '通用规则',
                    rule_item: 'compliance-check',
                    rule_type: '规范性',
                    rule_name: '代码块格式检查',
                    snippet: issue.source,
                    description: issue.message,
                    rule_level: '提示',
                    file_name: fileName,
                    line_number: String(issue.line),
                    location: `${absolutePath.replace(/\\/g, "/")}:${issue.line}`,
                    suggestion: issue.suggestion || issue.message,
                    // 以下两个字段仅供复核使用，不属于统一 11 字段结果，合并时不进入最终结果
                    rule: issue.rule,
                    review_required: !FACT_ONLY_RULES.has(issue.rule),
                });
            }
        }
    }

    // 第三步：候选落盘 — 覆盖写（状态信封＋原子发布）；零候选也写入 findings:[]
    writeOk(path.resolve(totalJsonPath), 'code_lint', allResults);

    if (allResults.length > 0) {
        console.error(`候选产出完成，发现 ${allResults.length} 个代码块格式候选（待 LLM 逐条复核），已写入 ${totalJsonPath}`);
        process.exit(1);
    } else {
        console.error('候选产出完成，未发现代码块格式候选');
        process.exit(0);
    }
}

try {
    main();
} catch (e) {
    const totalJsonArg = process.argv.slice(2)[1];
    if (totalJsonArg) {
        writeError(path.resolve(totalJsonArg), 'code_lint', e.message || String(e));
    }
    console.error(`检查执行异常：${e.message}`);
    process.exit(2);
}
