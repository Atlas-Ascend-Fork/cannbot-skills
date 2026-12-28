// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * RedundancyCandidateChecker - 内容冗余候选对扫描器（三层漏斗的第 1~2 层）
 *
 * 依据 references/rules.md「内容冗余性检查」15 个子项的检查对象，先做零 LLM 成本
 * 的结构指纹粗筛，仅把高疑配对交 LLM 复核（SKILL.md 步骤 2.3.8）：
 *
 * 第 1 层（元素切分与特征提取，按元素类型）：
 * - 段落/标题/NOTE 段：字符 4-gram 集 ∪ 词 bigram 集
 * - 表格（MD/HTML）：列名 token 集 + 单元格文本特征
 * - 列表：列表项文本特征
 * - 代码段：代码文本特征；代码注释单独成元素
 *
 * 第 2 层（两两廉价比对，单文档元素数 ≤数百，直接 O(n²) 集合运算）：
 * - 同类元素对（子项 1~4、7、8）与跨类元素对（子项 9~15）：特征 Jaccard
 *   ≥ CANDIDATE_THRESHOLD(0.3) 产出候选——该门槛是召回导向的粗筛，
 *   不构成规则的判定阈值（同类 ≥80%、跨类 ≥70% 由复核层执行）
 * - 子项 5（语句冗余）：两处连续 80 个字符完全一致（确定性直判）
 * - 子项 6（参数冗余）：同一参数名在 ≥2 个不同元素出现（确定性直判）
 *
 * 第 3 层（LLM 复核，[REDUNDANCY-VERIFY] 留痕）见 SKILL.md 2.3.8。
 *
 * 输出：11 字段统一 JSON 候选文件（合并追加式写入，由 LLM 逐条复核后采纳）
 */

// 候选门槛：召回导向的粗筛阈值（非规则判定阈值，判定见 rules.md 条文）
const CANDIDATE_THRESHOLD = 0.3;
// 每文件候选对上限（防止病态文档候选爆炸；超限按分值截断并在控制台提示）
const MAX_CANDIDATES_PER_FILE = 100;
// 子项 5：连续完全一致的字符数（与 rules.md 条文一致）
const WINDOW_LEN = 80;
// 80 字符窗口内非空白字符下限（避免纯空白/稀疏窗口误命中）
const MIN_WINDOW_NONSPACE = 30;
// 元素特征集最小规模（过小的元素不参与两两比对；完全相同文本走直判通道）
const MIN_FEATURE_SIZE = 6;
// 参数名识别停用词（降低常见专有名词噪音；小写比对）
const IDENTIFIER_STOPWORDS = [
  'markdown', 'javascript', 'typescript', 'python', 'windows', 'linux',
  'github', 'gitcode', 'gitee', 'http', 'https', 'json', 'yaml', 'xml',
  'html', 'readme', 'quickstart', 'overview', 'ascendc', 'ascend',
  'cann', 'npu', 'hbm', 'opengauss', 'mindstudio', 'tensorflow', 'pytorch'
];
// 元素类型中文名（输出描述用）
const TYPE_LABELS = {
  heading: '标题', paragraph: '段落', table: '表格', list: '列表',
  code: '代码段', note: 'NOTE 段', codecomment: '代码注释'
};
// 同类元素对 → 子项号（rules.md 内容冗余性检查 一、同类元素冗余 1~8）
const SAME_TYPE_SUBITEM = {
  heading: 1, paragraph: 2, table: 3, list: 4, code: 7, note: 8
};
// 跨类元素对 → 子项号（rules.md 内容冗余性检查 二、跨类元素冗余 9~15）
const CROSS_TYPE_PAIRS = [
  ['table', 'list', 9], ['table', 'code', 10], ['list', 'note', 11],
  ['list', 'codecomment', 12], ['paragraph', 'list', 13],
  ['paragraph', 'codecomment', 14], ['paragraph', 'note', 15]
];

class RedundancyCandidateChecker {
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
    mdFiles.forEach(fp => this.checkRedundancy(fp));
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
   * 识别代码块状态（围栏 + HTML <pre>），口径同 unused_variable_checker.js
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

  /* ---------------- 文本归一化与特征 ---------------- */

  normalizeText(text) {
    return text.toLowerCase()
      .replace(/[^0-9a-z\u4e00-\u9fff\u3040-\u30ff]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  buildFeatures(norm) {
    const feat = new Set();
    const noSpace = norm.replace(/ /g, '');
    for (let i = 0; i + 4 <= noSpace.length; i++) {
      feat.add(noSpace.slice(i, i + 4));
    }
    const toks = norm.split(' ').filter(Boolean);
    for (let i = 0; i + 2 <= toks.length; i++) {
      feat.add(toks[i] + ' ' + toks[i + 1]);
    }
    return feat;
  }

  tokenSet(norm) {
    return new Set(norm.split(' ').filter(Boolean));
  }

  jaccard(setA, setB) {
    if (!setA || !setB || setA.size === 0 || setB.size === 0) return 0;
    let inter = 0;
    const [small, large] = setA.size <= setB.size ? [setA, setB] : [setB, setA];
    for (const x of small) { if (large.has(x)) inter++; }
    return inter / (setA.size + setB.size - inter);
  }

  makeElement(type, line, rawText, colText) {
    const norm = this.normalizeText(rawText);
    return {
      type: type,
      line: line,
      raw: rawText,
      norm: norm,
      feat: this.buildFeatures(norm),
      colSet: colText ? this.tokenSet(this.normalizeText(colText)) : null
    };
  }

  /* ---------------- 元素切分 ---------------- */

  isMdTableRow(line) {
    const t = line.trim();
    return t.startsWith('|') && t.endsWith('|') && t.length >= 3;
  }

  splitMdRow(line) {
    return line.trim().replace(/^\|/, '').replace(/\|$/, '')
      .split('|').map(c => c.trim().replace(/[*`]/g, '').trim())
      .filter(c => c.length > 0);
  }

  isListLine(line) {
    return /^\s*([-*+]|\d+\.)\s+/.test(line);
  }

  isHeadingLine(line) {
    return /^#{1,6}\s+/.test(line.trim());
  }

  isNoteLine(line) {
    return /^\s*>/.test(line);
  }

  isCodeComment(line) {
    if (/^\s*(#|\/\/|\/\*|\*+|--|<!--)/.test(line)) return true;
    if (/\S\s\/\/\s/.test(line)) return true;
    return false;
  }

  stripCommentMarks(line) {
    return line.replace(/^\s*(#|\/\/+|\/\*+|\*+|--|<!--)\s*/, '')
      .replace(/\s*\/\/.*$/, '').trim();
  }

  extractElements(lines, codeFlags) {
    const elements = [];
    const n = lines.length;
    let i = 0;
    while (i < n) {
      const line = lines[i];

      // 代码块（围栏与 <pre>，含标记行）
      if (codeFlags[i]) {
        let j = i;
        const block = [];
        while (j < n && codeFlags[j]) { block.push(lines[j]); j++; }
        const body = [];
        let startLine = null;
        for (let k = 0; k < block.length; k++) {
          const bt = block[k].trim();
          if (/^(`{3,}|~{3,})/.test(bt)) continue;
          if (/^<\/?pre/i.test(bt) || /^<\/?code/i.test(bt)) continue;
          if (startLine === null) startLine = i + k + 1;
          body.push(block[k]);
        }
        if (startLine === null) startLine = i + 1;
        if (body.length > 0) {
          const codeText = body.join('\n');
          elements.push(this.makeElement('code', startLine, codeText));
          const comments = body
            .filter(l => this.isCodeComment(l))
            .map(l => this.stripCommentMarks(l))
            .filter(t => t.length > 0)
            .join(' ');
          if (this.normalizeText(comments).length >= 10) {
            elements.push(this.makeElement('codecomment', startLine, comments));
          }
        }
        i = j;
        continue;
      }

      const t = line.trim();

      // 标题
      if (this.isHeadingLine(line)) {
        elements.push(this.makeElement('heading', i + 1, t.replace(/^#+\s*/, '')));
        i++;
        continue;
      }

      // MD 表格（连续表格行）
      if (this.isMdTableRow(line)) {
        let j = i;
        const rows = [];
        while (j < n && !codeFlags[j] && this.isMdTableRow(lines[j])) {
          rows.push(this.splitMdRow(lines[j]));
          j++;
        }
        if (rows.length > 0) {
          const colText = rows[0].join(' ');
          const cellText = rows.map(r => r.join(' ')).join(' ');
          elements.push(this.makeElement('table', i + 1, cellText, colText));
        }
        i = j;
        continue;
      }

      // HTML 表格（<table> 到 </table>，可跨行）
      if (/<table[\s>]/i.test(t)) {
        let j = i;
        const block = [];
        let closed = false;
        while (j < n) {
          block.push(lines[j]);
          if (/<\/table>/i.test(lines[j])) { closed = true; j++; break; }
          j++;
        }
        if (!closed) j = n;
        const joined = block.join('\n');
        const cells = [];
        const cellRe = /<(?:th|td)[^>]*>([\s\S]*?)<\/(?:th|td)>/gi;
        let m;
        while ((m = cellRe.exec(joined)) !== null) {
          cells.push(m[1].replace(/<[^>]*>/g, '').trim());
        }
        if (cells.length > 0) {
          let firstRowCellCount = cells.length;
          const trMatch = joined.match(/<tr[\s>][\s\S]*?<\/tr>/i);
          if (trMatch) {
            firstRowCellCount = (trMatch[0].match(/<(?:th|td)[\s>]/gi) || []).length || cells.length;
          }
          const colText = cells.slice(0, Math.max(firstRowCellCount, 1)).join(' ');
          elements.push(this.makeElement('table', i + 1, cells.join(' '), colText));
        }
        i = j;
        continue;
      }

      // 列表（连续列表行）
      if (this.isListLine(line)) {
        let j = i;
        const items = [];
        while (j < n && !codeFlags[j] && this.isListLine(lines[j])) {
          items.push(lines[j].replace(/^\s*([-*+]|\d+\.)\s+/, '').trim());
          j++;
        }
        if (items.length > 0) {
          elements.push(this.makeElement('list', i + 1, items.join('\n')));
        }
        i = j;
        continue;
      }

      // NOTE 段（连续引用行）
      if (this.isNoteLine(line)) {
        let j = i;
        const texts = [];
        while (j < n && !codeFlags[j] && this.isNoteLine(lines[j])) {
          texts.push(lines[j].replace(/^\s*>\s?/, '').trim());
          j++;
        }
        elements.push(this.makeElement('note', i + 1, texts.join('\n')));
        i = j;
        continue;
      }

      // 空行
      if (t === '') { i++; continue; }

      // 段落（连续普通文本行）
      let j = i;
      const para = [];
      while (j < n && !codeFlags[j] && lines[j].trim() !== ''
        && !this.isHeadingLine(lines[j]) && !this.isMdTableRow(lines[j])
        && !this.isListLine(lines[j]) && !this.isNoteLine(lines[j])
        && !/<table[\s>]/i.test(lines[j].trim())) {
        para.push(lines[j]);
        j++;
      }
      if (para.length > 0) {
        elements.push(this.makeElement('paragraph', i + 1, para.join(' ')));
      }
      i = Math.max(j, i + 1);
    }
    return elements;
  }

  /* ---------------- 候选判定 ---------------- */

  pushCandidate(out, sub, eA, eB, score, filePath, note) {
    out.push({
      type: 'redundancy_candidate',
      sub_item: sub,
      element_a: { type: eA.type, line: eA.line },
      element_b: { type: eB.type, line: eB.line },
      score: score,
      snippet_a: eA.raw.trim().replace(/\s+/g, ' ').slice(0, 60),
      snippet_b: eB.raw.trim().replace(/\s+/g, ' ').slice(0, 60),
      note: note || '',
      filePath: filePath
    });
  }

  comparePairs(elements, out, filePath) {
    // 完全相同文本直判（同类元素，短元素也参与）
    // 同类两两比对
    for (const type of Object.keys(SAME_TYPE_SUBITEM)) {
      const idxs = elements.map((e, idx) => e.type === type ? idx : -1).filter(x => x >= 0);
      for (let a = 0; a < idxs.length; a++) {
        for (let b = a + 1; b < idxs.length; b++) {
          const eA = elements[idxs[a]];
          const eB = elements[idxs[b]];
          const sub = SAME_TYPE_SUBITEM[type];
          const rawA = eA.raw.trim();
          const rawB = eB.raw.trim();
          // 完全相同文本直判：标题放宽长度门槛（短标题重复是子项1核心场景），其余类型要求 >10 字符
          const minDupLen = type === 'heading' ? 2 : 10;
          if (rawA.length >= minDupLen && rawA === rawB) {
            this.pushCandidate(out, sub, eA, eB, 1.0, filePath);
            continue;
          }
          if (eA.feat.size < MIN_FEATURE_SIZE || eB.feat.size < MIN_FEATURE_SIZE) continue;
          let sim = this.jaccard(eA.feat, eB.feat);
          if (type === 'table' && eA.colSet && eB.colSet) {
            sim = Math.max(sim, this.jaccard(eA.colSet, eB.colSet));
          }
          if (sim >= CANDIDATE_THRESHOLD) {
            this.pushCandidate(out, sub, eA, eB, sim, filePath);
          }
        }
      }
    }
    // 跨类两两比对
    for (const [typeA, typeB, sub] of CROSS_TYPE_PAIRS) {
      const idxA = elements.map((e, idx) => e.type === typeA ? idx : -1).filter(x => x >= 0);
      const idxB = elements.map((e, idx) => e.type === typeB ? idx : -1).filter(x => x >= 0);
      for (const ia of idxA) {
        for (const ib of idxB) {
          const eA = elements[ia];
          const eB = elements[ib];
          if (eA.feat.size < MIN_FEATURE_SIZE || eB.feat.size < MIN_FEATURE_SIZE) continue;
          const sim = this.jaccard(eA.feat, eB.feat);
          if (sim >= CANDIDATE_THRESHOLD) {
            this.pushCandidate(out, sub, eA, eB, sim, filePath);
          }
        }
      }
    }
  }

  /**
   * 子项 5：两处连续 80 个字符完全一致（确定性直判）
   * - 范围：仅结构化元素（表格/列表/代码块/NOTE 段），贴合条文"表格、列表、
   *   代码块、NOTE 段等结构化元素内"；段落/标题不扫——段落级重复由同类元素
   *   Jaccard 通道（子项 2）兜底，不丢召回
   * - "两处"含同一元素内两处（如同一列表内两个逐字相同的长列表项、同一表格
   *   内两行相同单元格）：按元素对去重，同元素内命中仅产一条候选
   */
  checkExactWindows(elements, out, filePath) {
    const firstSeen = new Map();
    const emitted = new Set();
    elements.forEach((e, idx) => {
      if (e.type === 'paragraph' || e.type === 'heading') return;
      const text = e.raw.replace(/\r/g, '');
      const maxWin = text.length - WINDOW_LEN;
      if (maxWin < 0) return;
      for (let i = 0; i <= maxWin; i++) {
        const w = text.slice(i, i + WINDOW_LEN);
        let nonspace = 0;
        for (const ch of w) { if (ch !== ' ' && ch !== '\n' && ch !== '\t') nonspace++; }
        if (nonspace < MIN_WINDOW_NONSPACE) continue;
        if (!firstSeen.has(w)) {
          firstSeen.set(w, { idx: idx, pos: i });
        } else {
          const f = firstSeen.get(w);
          if (f.idx !== idx || f.pos !== i) {
            const key = Math.min(f.idx, idx) + '|' + Math.max(f.idx, idx);
            if (!emitted.has(key)) {
              emitted.add(key);
              const sameElement = f.idx === idx;
              this.pushCandidate(out, 5, elements[f.idx], e, 1.0, filePath,
                sameElement ? '同元素内两处' : '');
            }
          }
        }
      }
    });
  }

  /**
   * 子项 6：同一参数名在 ≥2 个不同元素出现（确定性直判）
   */
  looksLikeIdentifier(tok) {
    if (tok.length < 4) return false;
    if (tok.includes('_')) return true;
    if (/[a-z][A-Z]/.test(tok)) return true;
    if (/^[A-Z][A-Z0-9]+$/.test(tok) && tok.length >= 4) return true;
    return false;
  }

  checkParameters(elements, out, filePath) {
    const pool = new Map();
    elements.forEach((e, idx) => {
      if (e.type === 'code') return; // 代码内标识符不参与（规则排除范围 3）
      const toks = e.raw.match(/[A-Za-z_][A-Za-z0-9_]+/g) || [];
      for (const tok of toks) {
        if (IDENTIFIER_STOPWORDS.includes(tok.toLowerCase())) continue;
        if (!this.looksLikeIdentifier(tok)) continue;
        if (!pool.has(tok)) pool.set(tok, []);
        pool.get(tok).push({ idx: idx, line: e.line, ctx: e.raw.trim().slice(0, 60) });
      }
    });
    pool.forEach((occ, name) => {
      const distinct = new Set(occ.map(o => o.idx));
      if (distinct.size >= 2) {
        const first = occ[0];
        const second = occ.find(o => o.idx !== first.idx);
        const eA = { type: elements[first.idx].type, line: first.line, raw: first.ctx };
        const eB = { type: elements[second.idx].type, line: second.line, raw: second.ctx };
        out.push({
          type: 'redundancy_candidate',
          sub_item: 6,
          element_a: { type: eA.type, line: eA.line },
          element_b: { type: eB.type, line: eB.line },
          score: 1.0,
          snippet_a: '参数名: ' + name,
          snippet_b: '参数名: ' + name,
          filePath: filePath
        });
      }
    });
  }

  checkRedundancy(filePath) {
    try {
      const content = fs.readFileSync(filePath, 'utf8');
      const lines = content.split('\n');
      const codeFlags = this.isInCodeBlock(lines);
      const elements = this.extractElements(lines, codeFlags);
      const out = [];
      this.comparePairs(elements, out, filePath);
      this.checkExactWindows(elements, out, filePath);
      this.checkParameters(elements, out, filePath);
      out.sort((a, b) => b.score - a.score);
      if (out.length > MAX_CANDIDATES_PER_FILE) {
        console.log(`提示: ${path.basename(filePath)} 冗余候选 ${out.length} 条，`
          + `按分值截断为前 ${MAX_CANDIDATES_PER_FILE} 条（截断部分不进入复核）`);
        out.length = MAX_CANDIDATES_PER_FILE;
      }
      out.forEach(c => this.errors.push(c));
    } catch (e) {
      // 单文件读取失败，跳过
    }
  }

  formatResults() {
    return this.errors.map(error => {
      const filePath = error.filePath || this.inputPath;
      const fileName = path.basename(filePath);
      const absolutePath = path.resolve(filePath);
      const ea = error.element_a;
      const eb = error.element_b;
      const labelA = TYPE_LABELS[ea.type] || ea.type;
      const labelB = TYPE_LABELS[eb.type] || eb.type;
      const lineA = ea.line;
      const location = `${absolutePath.replace(/\\/g, "/")}:${lineA}`;
      const isCross = error.sub_item >= 9;
      return {
        rule_group: '通用规则',
        rule_item: 'AICheck',
        rule_type: '可读性',
        rule_name: '内容冗余性检查',
        snippet: `${labelA}(L${ea.line}) × ${labelB}(L${eb.line}) `
          + `重叠度${Number(error.score).toFixed(2)}：${error.snippet_a} | ${error.snippet_b}`.slice(0, 200),
        description: `内容冗余候选（子项${error.sub_item}）：${labelA}(L${ea.line}) 与 ${labelB}(L${eb.line}) 疑似冗余，`
          + `结构指纹粗筛重叠度 ${Number(error.score).toFixed(2)}；按条文复核判定`
          + `（${isCross ? '跨类元素信息重叠度≥70%' : '同类元素信息重叠度≥80%'}，子项5为连续80字符完全一致）`
          + `${error.note ? '；' + error.note : ''}`,
        rule_level: '一般',
        file_name: fileName,
        line_number: lineA.toString(),
        location: location,
        suggestion: '待复核：按"内容冗余性检查"条文判定，确认冗余后建议合并或删除重复内容；不同角度/深度的说明、摘要/扩展关系、有明确目的的重复应剔除。'
      };
    });
  }
}

function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.log('使用方法: node redundancy_candidate_checker.js <Markdown文件/文件夹路径> <候选JSON文件绝对路径>');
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
  const checker = new RedundancyCandidateChecker(inputPath, totalJsonPath);
  checker.checkFile();
  console.log(`内容冗余候选对: ${checker.errors.length} 条（待 LLM 逐条复核）`);
  console.log(`候选已保存到: ${totalJsonPath}`);
}

if (require.main === module) {
  main();
}

module.exports = { RedundancyCandidateChecker };
