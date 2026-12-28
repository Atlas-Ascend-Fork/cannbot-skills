// SPDX-License-Identifier: CANN-2.0
/**
 * product_scope.js - 产品文档范围与产品型号扫描共享库
 *
 * 供以下检查脚本复用：
 * - product_model_naming_checker.js（产品型号命名合规检查）
 * - product_delta_checker.js（产品定制点标签覆盖检查）
 * - product_delta_checker.js（增删文件索引同步检查）
 * - product_delta_checker.js（索引文件规范检查）
 *
 * 产品文档判定依据（cann/docs specification/comterms.md）：
 * comterms.md 中链接到的 md 文件即"产品文档索引文件"；被这些索引文件直接链接到的
 * md 文件属于产品文档范围，需执行产品文档专属检查项。
 *
 * 产品型号命名数据源：references/npus.json（权威来源为 cann/docs
 * specification/document_writing_specs.md 的"产品型号命名规范"与"产品标签使用规范"）。
 */
const fs = require('fs');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const { execFileSync } = require('child_process');

const CONFIG_PATH = path.join(__dirname, '..', 'references', 'npus.json');

/**
 * 读取产品型号命名配置（references/npus.json）
 * @returns {object} {canonical, npu_mapping, source}
 */
function loadProductModelConfig() {
  return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8').replace(/^\uFEFF/, ''));
}

/**
 * 递归遍历目录收集所有 .md 文件绝对路径
 * @param {string} dirPath
 * @returns {string[]}
 */
function listMdFiles(dirPath) {
  const mdFiles = [];
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      mdFiles.push(...listMdFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith('.md')) {
      mdFiles.push(path.resolve(fullPath));
    }
  }
  return mdFiles;
}

/**
 * 识别 ``` 围栏代码块行（与 caption_num_checker.js 状态机一致）
 * @param {string[]} lines
 * @returns {boolean[]} 每行是否处于代码块内
 */
function codeBlockFlags(lines) {
  const flags = new Array(lines.length).fill(false);
  let inCode = false;
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t.startsWith('```') || t.startsWith('~~~')) {
      inCode = !inCode;
      flags[i] = true;
      continue;
    }
    flags[i] = inCode;
  }
  return flags;
}

/**
 * 掩护不应参与产品型号扫描的区域，返回逐行掩码后的文本数组（保持行数与行号对应）：
 * - 围栏代码块整块
 * - HTML 注释（<!-- ... -->，含 npu 标签本身）
 * - 行内代码 `...`
 * - Markdown 链接的 URL 部分 [text](url)
 * @param {string[]} lines
 * @returns {string[]}
 */
function maskProtectedRegions(lines) {
  const flags = codeBlockFlags(lines);
  return lines.map((line, i) => {
    if (flags[i]) {
      return '';
    }
    let out = line;
    out = out.replace(/<!--[\s\S]*?-->/g, ' ');
    out = out.replace(/`[^`]*`/g, ' ');
    out = out.replace(/\]\(([^)\s]+(?:\s+"[^"]*")?)\)/g, '](' + ' ');
    return out;
  });
}

/**
 * 构建产品型号变体检测器（宽松匹配，先移除规范命名再扫描残留变体）
 * @param {object} config loadProductModelConfig() 结果
 * @returns {Array<{re: RegExp, family: string, suggest: Function}>}
 */
// 传值上下文判定：命中点之前的同行为参数/命令传值形态时不检查（按代码实际，不要求产品命名）
const VALUE_CTX = [
  /[=]\s*$/,                                      // 赋值：soc=Ascend950、soc_version = Ascend950
  /(?:^|\s)--?[A-Za-z][\w-]*\s*$/,              // CLI 参数：-s Ascend950、--soc Ascend950
  /(如|例如|取值|默认值|默认为|配置为|设置为|指定为|指定|传值|传入|示例)[：:（(]?\s*$/ // 传值/示例引导词
];

/**
 * 判定命中点是否处于参数/命令传值上下文（按代码实际，不要求产品命名）
 * @param {string} text 当前行文本
 * @param {number} index 命中起始位置
 * @returns {boolean}
 */
function inValueContext(text, index) {
  const before = text.slice(0, index);
  return VALUE_CTX.some(re => re.test(before));
}

function buildVariantDetectors(config) {
  // Ascend 数字 -> 规范全称的反查表（joint=PR&DT 全称，pr/dt=拆分规范名）：由 npu_mapping 动态派生，
  // 避免与 npu_mapping 维护重复的逆映射数据
  const alias = {};
  for (const [canonical] of Object.entries(config.npu_mapping || {})) {
    if (!/^Ascend/i.test(canonical)) {
      continue;
    }
    const num = (canonical.match(/\d{3,4}/) || [''])[0];
    if (!num) {
      continue;
    }
    alias[num] = alias[num] || {};
    if (canonical.includes('&')) {
      alias[num].joint = canonical;
    } else if (/PR/.test(canonical)) {
      alias[num].pr = canonical;
    } else if (/DT/.test(canonical)) {
      alias[num].dt = canonical;
    }
  }
  const genericSuggest = () => '请按 cann/docs 文档写作规范"产品型号命名规范"使用规范产品型号全称';
  const ascendSuggest = (m) => {
    const num = (m.match(/\d{3,4}/) || [''])[0];
    const a = alias[num] || {};
    const hasPR = /PR/.test(m);
    const hasDT = /DT/.test(m);
    const target = (hasPR && !hasDT && a.pr) || (hasDT && !hasPR && a.dt) || a.joint;
    return target ? ('请使用规范命名"' + target + '"') : genericSuggest(m);
  };
  const atlasFamilySuggest = (m) => {
    if (/A3/.test(m)) return '请使用规范命名"Atlas A3系列产品"';
    if (/A2/.test(m) && /200I\s*\/\s*500/.test(m)) return '请使用规范命名"Atlas 200I/500 A2推理产品"';
    if (/A2/.test(m)) return '请使用规范命名"Atlas A2系列产品"';
    if (/推理/.test(m)) return '请使用规范命名"Atlas推理系列产品"';
    if (/训练/.test(m)) return '请使用规范命名"Atlas训练系列产品"';
    return genericSuggest(m);
  };
  const kirinSuggest = (m) => {
    const norm = m.replace(/\s+/g, '').toUpperCase();
    if (/X90/.test(norm)) return '请使用规范命名"KirinX90处理器系列产品"';
    if (/9020/.test(norm)) return '请使用规范命名"Kirin9020处理器系列产品"';
    if (/9030/.test(norm)) return '请使用规范命名"Kirin9030处理器系列产品"';
    if (/9050/.test(norm)) return '请使用规范命名"Kirin9050处理器系列产品"';
    const dev = norm.match(/DEV0*(\d{1,3})/);
    if (dev) return '请使用规范命名"KirinDev' + dev[1].padStart(4, '0') + '处理器系列产品"';
    return genericSuggest(m);
  };
  return [
    // Ascend 家族：Ascend950 / Ascend 950PR / Ascend 950PR/950DT 等（规范命名已先行移除）
    { re: /\bAscend\s*\d{3,4}(?:\s*(?:PR|DT|B|P))*(?:\s*(?:&|\/)\s*\d{3,4}(?:\s*(?:PR|DT|B|P))*)?(?:\s*系列)?(?:产品)?/gi,
      family: 'Ascend', suggest: ascendSuggest },
    // 裸数字 + PR/DT 组合（如 950PR系列、950PR & 950DT）
    { re: /\b\d{3,4}\s*(?:PR|DT|B|P)\s*&\s*\d{3,4}\s*(?:PR|DT|B|P)\b/gi, family: 'Ascend', suggest: ascendSuggest },
    { re: /\b\d{3,4}(?:PR|DT|B|P)系列(?:产品)?/g, family: 'Ascend', suggest: ascendSuggest },
    // Atlas 家族
    { re: /\bAtlas\s*A\d\b(?!\s*系列)/g, family: 'Atlas', suggest: atlasFamilySuggest },
    { re: /\bAtlas\s*A\d\s*系列(?!产品)/g, family: 'Atlas', suggest: atlasFamilySuggest },
    { re: /\bAtlas\s*200I\s*\/\s*500\s*A2(?!\s*推理产品)/g, family: 'Atlas', suggest: atlasFamilySuggest },
    { re: /\bAtlas\s*(?:推理|训练)(?:\s*系列)?(?:\s*产品)?/g, family: 'Atlas', suggest: atlasFamilySuggest },
    { re: /\bAtlas\s*\d{3,4}[A-Za-z0-9]*\s*系列(?:产品)?/g, family: 'Atlas', suggest: atlasFamilySuggest },
    // 裸 A2/A3 系列（如"A2系列产品"）
    { re: /\bA[23]系列(?:产品)?/g, family: 'Atlas', suggest: atlasFamilySuggest },
    // Kirin / 麒麟
    { re: /\bKirin\s*(?:X90|9\d{3}|Dev0{3}\d)\b[^，。；、）)\s]*(?:\s*系列)?(?:\s*产品)?/gi,
      family: 'Kirin', suggest: kirinSuggest },
    { re: /麒麟\s*(?:X90|9\d{3}|Dev0{3}\d)/g, family: 'Kirin', suggest: kirinSuggest },
    // IPV350 / 5162A
    { re: /\bIPV\s*350\b/gi, family: 'IPV350', suggest: () => '请使用规范命名"IPV350"' },
    { re: /\b5162A\b/g, family: 'Hisilicon5162A', suggest: () => '请使用规范命名"Hisilicon5162A"' }
  ];
}

/**
 * 规范命名 -> 严格正则：字母数字保持原样；空格必须存在（规范命名含空格，无空格属变体）；
 * & / 等符号严格原样匹配（"950PR & 950DT"等符号两侧加空格的形式属变体，须留给宽松检测器捕获）
 * @param {string} canonical
 * @returns {string}
 */
function canonicalToPattern(canonical) {
  let out = '';
  for (const ch of canonical) {
    if (/[A-Za-z0-9]/.test(ch)) {
      out += ch;
    } else if (ch === ' ') {
      out += ' +';
    } else {
      out += ch.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }
  }
  return out;
}

/**
 * 扫描产品型号命名变体：先移除规范命名全文，再对残留的产品型号类 token 报变体。
 * 文本须已过 maskProtectedRegions（代码块/注释/行内码/链接URL不参与）。
 * @param {string} maskedText 掩码后的全文文本
 * @param {object} config 产品型号配置
 * @returns {Array<{match: string, suggestion: string}>}
 */
function scanModelVariants(maskedText, config) {
  let text = maskedText;
  // 移除规范命名（严格形式），避免规范命名本身被宽松检测器误报
  for (const canonical of config.canonical) {
    text = text.replace(new RegExp(canonicalToPattern(canonical), 'g'), ' ');
  }
  const hits = [];
  for (const det of buildVariantDetectors(config)) {
    det.re.lastIndex = 0;
    let m;
    const spanMask = [];
    while ((m = det.re.exec(text)) !== null) {
      const raw = m[0].trim();
      if (!raw || spanMask.some(s => m.index < s.end && m.index + m[0].length > s.start)) {
        continue;
      }
      if (inValueContext(text, m.index)) {
        continue; // 参数/命令传值上下文不检查
      }
      spanMask.push({ start: m.index, end: m.index + m[0].length });
      hits.push({ match: raw, suggestion: det.suggest(raw) });
    }
    // 将已命中区间替换为等长空格，避免后续检测器对同一 span 重复报告
    for (const span of spanMask.reverse()) {
      text = text.slice(0, span.start) + ' '.repeat(span.end - span.start) + text.slice(span.end);
    }
  }
  return hits;
}

/**
 * 扫描全部产品型号提及（规范命名 + 变体），用于产品标签覆盖检查。
 * @param {string} maskedText 掩码后的文本
 * @param {object} config 产品型号配置
 * @returns {Array<{match: string, canonical: string|null, suggestion: string}>}
 */
function scanModelMentions(maskedText, config) {
  const mentions = [];
  const seen = [];
  for (const canonical of config.canonical) {
    let idx = maskedText.indexOf(canonical);
    while (idx !== -1) {
      mentions.push({ match: canonical, canonical: canonical, index: idx, suggestion: null });
      idx = maskedText.indexOf(canonical, idx + canonical.length);
    }
  }
  let text = maskedText;
  for (const canonical of config.canonical) {
    text = text.replace(new RegExp(canonicalToPattern(canonical), 'g'), ' ');
  }
  for (const det of buildVariantDetectors(config)) {
    det.re.lastIndex = 0;
    let m;
    const spanMask = [];
    while ((m = det.re.exec(text)) !== null) {
      const raw = m[0].trim();
      if (!raw || spanMask.some(s => m.index < s.end && m.index + m[0].length > s.start)) {
        continue;
      }
      spanMask.push({ start: m.index, end: m.index + m[0].length });
      mentions.push({ match: raw, canonical: null, index: -1, suggestion: det.suggest(raw) });
    }
    for (const span of spanMask.reverse()) {
      text = text.slice(0, span.start) + ' '.repeat(span.end - span.start) + text.slice(span.end);
    }
  }
  return mentions;
}

/**
 * 解析 npu 产品标签块覆盖的行区间（支持嵌套）。
 * 识别行内出现的 <!-- npu="..." idX --> 与 <!-- end idX -->；同一行同时含开始与结束视为自闭合单行块。
 * @param {string[]} lines
 * @returns {{insideTags: Set<number>, tagStack: Array, malformed: Array<{line: number, text: string}>}}
 *          insideTags 为处于任一标签块内的 0 基行号集合（含标签行本身）
 */
function parseNpuTagSpans(lines) {
  const startRe = /<!--\s*npu\s*=\s*"([^"]*)"\s+(id\d+)\s*-->/i;
  const endRe = /<!--\s*end\s+(id\d+)\s*-->/i;
  const inside = new Set();
  const npuByLine = new Map(); // 行号 -> 最近一层【已正确闭合】标签块的 npu 取值串
  const stack = [];
  const closedBlocks = []; // {npu, id, startLine, endLine} 仅记录正确闭合的标签块
  const malformed = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const events = [];
    let sm;
    const startGlobal = new RegExp(startRe.source, 'gi');
    while ((sm = startGlobal.exec(line)) !== null) {
      events.push({ kind: 'start', id: sm[2], npu: sm[1], pos: sm.index });
    }
    const endGlobal = new RegExp(endRe.source, 'gi');
    while ((sm = endGlobal.exec(line)) !== null) {
      events.push({ kind: 'end', id: sm[1], pos: sm.index });
    }
    events.sort((a, b) => a.pos - b.pos);
    for (const ev of events) {
      if (ev.kind === 'start') {
        stack.push({ id: ev.id, npu: ev.npu, startLine: i });
      } else {
        const top = stack[stack.length - 1];
        if (!top || top.id !== ev.id) {
          malformed.push({ line: i + 1, text: line.trim() });
        } else {
          closedBlocks.push({ npu: top.npu, id: top.id, startLine: top.startLine, endLine: i });
          stack.pop();
        }
      }
    }
    if (stack.length) {
      inside.add(i); // 未闭合块的覆盖范围仍计入 insideTags（结构性缺陷已由 tag_checker 单独报告）
    }
    if (events.length) {
      inside.add(i);
    }
  }
  // 未闭合标签：残余范围计入 insideTags（不参与取值一致性，避免歧义外溢）
  for (const open of stack) {
    for (let j = open.startLine; j < lines.length; j++) {
      inside.add(j);
    }
    malformed.push({ line: open.startLine + 1, text: 'npu="' + open.id + '" 未闭合' });
  }
  // npuByLine 仅由【已闭合】标签块填充：每行取包含它的最内层闭合块（startLine 最大者）
  const byLineBlocks = new Map();
  for (const blk of closedBlocks) {
    for (let j = blk.startLine; j <= blk.endLine; j++) {
      const cur = byLineBlocks.get(j);
      if (!cur || blk.startLine >= cur.startLine) {
        byLineBlocks.set(j, blk);
      }
    }
  }
  for (const [j, blk] of byLineBlocks) {
    npuByLine.set(j, blk.npu);
  }
  return { insideTags: inside, npuByLine: npuByLine, closedBlocks: closedBlocks, stack: stack, malformed: malformed };
}

/**
 * 解析 comterms.md 中的产品文档索引文件引用
 * @param {string} comtermsPath specification/comterms.md 路径
 * @returns {Array<{repo: string, ref: string, filePath: string, url: string}>}
 */
function parseComtermsIndexes(comtermsPath) {
  const content = fs.readFileSync(comtermsPath, 'utf8');
  const refs = [];
  const linkRe = /\[[^\]]*\]\(\s*(https?:\/\/[^)\s]+?\.md)\s*\)/g;
  let m;
  while ((m = linkRe.exec(content)) !== null) {
    const url = m[1];
    const parsed = url.match(/^https?:\/\/[^/]+\/([^/]+)\/([^/]+)\/(?:blob|tree)\/([^/]+)\/(.+\.md)$/);
    if (parsed) {
      refs.push({ repo: parsed[2], ref: parsed[3], filePath: parsed[4], url: url });
    }
  }
  return refs;
}

/**
 * 从 comterms 解析结果中筛出当前仓库的索引文件本地路径
 * @param {Array} indexRefs parseComtermsIndexes 结果
 * @param {string} repoRoot 仓库根目录
 * @returns {string[]} 本地存在的索引文件绝对路径列表
 */
function resolveLocalIndexFiles(indexRefs, repoRoot, repoName) {
  // 仓名匹配优先使用调用方显式传入的仓名，目录名仅作兜底（检出目录名与仓名不一致时仍可判定）
  const name = repoName || path.basename(path.resolve(repoRoot));
  const locals = [];
  for (const ref of indexRefs) {
    if (ref.repo !== name) {
      continue;
    }
    const local = path.resolve(repoRoot, ref.filePath);
    if (fs.existsSync(local)) {
      locals.push(local);
    }
  }
  return locals;
}

/**
 * 在指定 git ref（或工作区）读取文件内容
 * @param {string} repoRoot
 * @param {string} filePath 仓库内相对路径
 * @param {string|null} gitRef null 表示工作区
 * @returns {string|null}
 */
const REF_RE = /^[0-9A-Za-z._~^\/-]+$/; // git ref 字符白名单（不含 shell 元字符）

function readAtRef(repoRoot, filePath, gitRef) {
  try {
    if (gitRef) {
      if (!REF_RE.test(gitRef)) {
        return null; // 非法 ref（含 shell 元字符）按缺失处理
      }
      return execFileSync('git', ['show', gitRef + ':' + filePath], {
        cwd: repoRoot, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024
      });
    }
    const abs = path.resolve(repoRoot, filePath);
    if (!fs.existsSync(abs)) {
      return null;
    }
    return fs.readFileSync(abs, 'utf8');
  } catch (e) {
    return null;
  }
}

/**
 * 从 md 内容提取指向仓库内 .md 的链接目标（相对/绝对均可），归一化为仓库相对 POSIX 路径
 * @param {string} content
 * @param {string} indexRelPath 链接所在文件的仓库相对路径（用于解析相对链接）
 * @returns {Array<{target: string, line: number, raw: string}>}
 */
function extractMdLinks(content, indexRelPath) {
  const lines = content.split('\n');
  const flags = codeBlockFlags(lines);
  const links = [];
  const indexDir = path.posix.dirname(indexRelPath.split('\\').join('/'));
  const linkRe = /\[[^\]]*\]\(\s*([^)\s]+?)(?:\s+"[^"]*")?\s*\)/g;
  for (let i = 0; i < lines.length; i++) {
    if (flags[i]) {
      continue;
    }
    let m;
    linkRe.lastIndex = 0;
    while ((m = linkRe.exec(lines[i])) !== null) {
      const raw = m[1];
      if (/^https?:\/\//.test(raw)) {
        const parsed = raw.match(/^https?:\/\/[^/]+\/([^/]+)\/([^/]+)\/(?:blob|tree)\/([^/]+)\/(.+?\.md)(#.*)?$/);
        if (parsed) {
          links.push({ target: parsed[4], line: i + 1, raw: raw });
        }
        continue;
      }
      const noAnchor = raw.split('#')[0];
      if (!noAnchor.endsWith('.md')) {
        continue;
      }
      let rel = noAnchor;
      if (rel.startsWith('/')) {
        rel = rel.slice(1);
      } else {
        rel = path.posix.normalize(indexDir === '.' ? rel : indexDir + '/' + rel);
      }
      links.push({ target: rel.split('\\').join('/'), line: i + 1, raw: raw });
    }
  }
  return links;
}

/**
 * 构建产品文档集合：被产品索引文件直接链接到的 md 文件
 * @param {string} repoRoot
 * @param {string[]} localIndexPaths 索引文件本地绝对路径（工作区存在）
 * @param {string|null} baseRef 读取索引内容所用 git ref（null=工作区）
 * @returns {Map<string, Array<{index: string, line: number}>>} 仓库相对路径 -> 引用列表
 */
function buildProductDocSet(repoRoot, localIndexPaths, baseRef) {
  const docSet = new Map();
  for (const idxAbs of localIndexPaths) {
    const idxRel = path.relative(repoRoot, idxAbs).split('\\').join('/');
    const content = readAtRef(repoRoot, idxRel, baseRef);
    if (!content) {
      continue;
    }
    for (const link of extractMdLinks(content, idxRel)) {
      if (!docSet.has(link.target)) {
        docSet.set(link.target, []);
      }
      docSet.get(link.target).push({ index: idxRel, line: link.line });
    }
  }
  return docSet;
}

/**
 * 将 GitCode blob/tree 页面地址转换为 raw 原文地址；raw.gitcode.com 等可直接访问的地址原样返回
 * @param {string} url
 * @returns {string}
 */
function toRawUrl(url) {
  const m = String(url).match(/^https?:\/\/gitcode\.com\/([^/]+)\/([^/]+)\/(?:blob|tree)\/([^/]+)\/(.+)$/);
  if (m) {
    return 'https://raw.gitcode.com/' + m[1] + '/' + m[2] + '/raw/' + m[3] + '/' + m[4];
  }
  return url;
}

/**
 * 拉取远端文本文件（GitCode raw 地址等）到本地缓存并返回缓存文件路径。
 * blob/tree 页面地址自动转换为 raw 地址；缓存 TTL 内复用（同一批检查内只拉取一次）。
 * 拉取失败或返回 HTML 页面（非文本内容）时输出 WARN 并返回 null，调用方按"获取失败"降级处理。
 * @param {string} url 远端文件地址
 * @param {number} [ttlMs] 缓存有效期毫秒数（默认 10 分钟）
 * @returns {string|null} 本地缓存文件路径；失败返回 null
 */
function fetchRemoteText(url, ttlMs) {
  const ttl = ttlMs || 10 * 60 * 1000;
  const cacheKey = crypto.createHash('sha1').update(String(url)).digest('hex').slice(0, 20);
  const cacheDir = path.join(os.tmpdir(), 'docs-compliance-cache');
  const cachePath = path.join(cacheDir, 'remote-' + cacheKey + '.md');
  try {
    if (fs.existsSync(cachePath) && Date.now() - fs.statSync(cachePath).mtimeMs < ttl) {
      return cachePath;
    }
  } catch (e) { /* 缓存状态异常时重新拉取 */ }
  const rawUrl = toRawUrl(url);
  try {
    fs.mkdirSync(cacheDir, { recursive: true });
    const curlArgs = ['-fsSL', '--connect-timeout', '10', '--max-time', '30', rawUrl, '-o', cachePath];
    execFileSync('curl', curlArgs, { stdio: 'pipe' });
    const head = fs.readFileSync(cachePath, 'utf8').slice(0, 300);
    if (/^\s*<(!DOCTYPE|html)/i.test(head)) {
      console.error('[WARN] 远端返回 HTML 页面而非文本内容，按获取失败处理: ' + rawUrl);
      return null;
    }
    return cachePath;
  } catch (e) {
    console.error('[WARN] 远端文件拉取失败（网络不可达或 URL 无效），按获取失败处理: ' + rawUrl);
    return null;
  }
}

/**
 * cann/docs 仓 specification/comterms.md 的远端地址模板（产品文档范围默认远端数据源）。
 * {ref} 为分支/标签名；gitcode blob/raw 地址由 fetchRemoteText 自动转换。
 */
const COMTERMS_REMOTE_TEMPLATE = 'https://raw.gitcode.com/cann/docs/raw/{ref}/specification/comterms.md';

/**
 * 获取仓库当前分支名（短格式）；非 git 仓或 detached HEAD 时返回 null
 * @param {string} repoRoot
 * @returns {string|null}
 */
function currentBranch(repoRoot) {
  try {
    const out = execFileSync('git', ['-C', repoRoot, 'symbolic-ref', '--short', '-q', 'HEAD'],
      { encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] }).trim();
    return out || null;
  } catch (e) {
    return null;
  }
}

/**
 * 定位 comterms.md，解析优先级：
 * ① <repoRoot>/specification/comterms.md 本地文件（cann/docs 仓自身即命中此分支）
 * ② 自动远端获取：按当前仓分支名匹配 cann/docs specification/comterms.md（raw/<分支>），
 *    分支不存在（404/HTML）时降级 master；拉取失败按缺失降级返回 null（调用方跳过相关检查）
 * @param {string} repoRoot
 * @returns {string|null} comterms.md 本地路径（远端拉取时为缓存文件路径）；不可用时返回 null
 */
function locateComterms(repoRoot) {
  const local = path.join(path.resolve(repoRoot), 'specification', 'comterms.md');
  if (fs.existsSync(local)) {
    return local;
  }
  const branch = currentBranch(repoRoot);
  if (branch) {
    const branchUrl = COMTERMS_REMOTE_TEMPLATE.replace('{ref}', encodeURIComponent(branch));
    const fetched = fetchRemoteText(branchUrl);
    if (fetched) {
      console.error('[INFO] comterms.md 远端获取成功（分支匹配）: ' + branchUrl);
      return fetched;
    }
    console.error('[WARN] cann/docs 仓分支 ' + branch + ' 不存在 specification/comterms.md，降级读取 master 分支');
  }
  const masterUrl = COMTERMS_REMOTE_TEMPLATE.replace('{ref}', 'master');
  const fetched = fetchRemoteText(masterUrl);
  if (fetched) {
    console.error('[INFO] comterms.md 远端获取成功（master 兜底）: ' + masterUrl);
    return fetched;
  }
  console.error('[WARN] comterms.md 自动获取失败（本地缺失且 cann/docs 远端不可达），产品文档范围不可判定');
  return null;
}

module.exports = {
  loadProductModelConfig,
  canonicalToPattern,
  listMdFiles,
  codeBlockFlags,
  maskProtectedRegions,
  buildVariantDetectors,
  scanModelVariants,
  scanModelMentions,
  parseNpuTagSpans,
  parseComtermsIndexes,
  resolveLocalIndexFiles,
  locateComterms,
  fetchRemoteText,
  readAtRef,
  extractMdLinks,
  buildProductDocSet
};
