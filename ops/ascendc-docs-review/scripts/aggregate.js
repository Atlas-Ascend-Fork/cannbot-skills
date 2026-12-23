// SPDX-License-Identifier: CANN-2.0
/**
 * ascendc-docs-review 家族 hub 聚合脚本（hub 自有，无子 skill 依赖）。
 *
 * 职责：读取 <workspace>/docs-review/ 下各子 skill 分项结果，确定性聚合为统一汇总 JSON
 * （可选导出 csv/md，与 JSON 同目录同名异扩展名）。同输入产出逐字节一致（评测可复现）：
 * 文件按目录名排序读取，details 按固定键排序（文件名 → 行号 → 资料类型 → 规则/检查 ID → 描述），
 * 不写入任何时间戳等动态数据。
 *
 * 用法：
 *   node aggregate.js --workspace <output目录> --mode <模式串> [选项]
 *
 * 选项：
 *   --pr-number <n>          PR 编号（提供即视为 PR-review-mode，写 pr 字段）
 *   --pr-url <url>           PR 链接
 *   --pr-head <sha>          PR head commit
 *   --pr-base <ref>          diff 基线（默认 remotes/origin/master）
 *   --result-name <name>     汇总 JSON 文件名（默认：PR 模式 pr_<n>-docs-review-result.json；
 *                            多选模式 docs-review-result.json）
 *   --request-types <a,b>    用户请求的资料类型（readme/aclnn/torch/regop_comment/index），
 *                            hub 派发路径必传：给出的类型若无任何分项结果（子 skill 未调起
 *                            或未产出文件），按 fail 登记并在 stderr 输出错误日志
 *   --timing <目录>          计时目录（默认 <workspace>/timing，文件名=单元名，内容一行"单元名 毫秒数"）
 *   --failed-file <路径>     失败清单（默认 <workspace>/failed_checks.json，每项 {"unit","reason"}）
 *   --skipped-file <路径>    文件级跳过清单（默认 <workspace>/docs-review/skipped.json，每项 {"path","reason"}）
 *   --format csv,md          额外导出格式
 *
 * 异常显性化（禁止以 pass 冒充异常结果）：分项结果 JSON 解析失败/结构异常、result 保留
 * pending（子 skill 执行未完成）、result 字段异常、result=fail 但无明细、--request-types
 * 给出但类型无结果（未调起）——一律按 fail 计入对应 doc_reviews 条目并在 skipped 记录
 * 固定原因；详细错误（含文件路径与修复建议）同步输出到 stderr。JSON 内只写固定文案，
 * 动态报错详情仅走 stderr，保证同输入产出逐字节一致。
 *
 * 输入布局（与 SKILL.md"输出与产物管理"一致）：
 *   <workspace>/docs-review/readme|aclnn|torch/<被检文档名>-qc-result.json   {"result","details","skipped"}
 *   <workspace>/docs-review/regop-comment/<文件名>-findings.json             同上（已映射八字段）
 *   <workspace>/docs-review/index/index-findings.json                        hub 配套索引核对结果
 *   <workspace>/docs-review/skipped.json                                     [{"path","reason"}]
 *   <workspace>/failed_checks.json                                           [{"unit","reason"}]
 *   <workspace>/timing/<单元名>.txt
 */

'use strict';

const fs = require('fs');
const path = require('path');

// ---------- 参数解析 ----------

function parseArgs(argv) {
  const args = { format: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => (i + 1 < argv.length ? argv[++i] : undefined);
    switch (a) {
      case '--workspace': args.workspace = next(); break;
      case '--mode': args.mode = next(); break;
      case '--pr-number': args.prNumber = next(); break;
      case '--pr-url': args.prUrl = next(); break;
      case '--pr-head': args.prHead = next(); break;
      case '--pr-base': args.prBase = next(); break;
      case '--result-name': args.resultName = next(); break;
      case '--request-types': args.requestTypes = next(); break;
      case '--timing': args.timing = next(); break;
      case '--failed-file': args.failedFile = next(); break;
      case '--skipped-file': args.skippedFile = next(); break;
      case '--format': args.format = (next() || '').split(',').map(s => s.trim()).filter(Boolean); break;
      case '--help': case '-h': args.help = true; break;
      default:
        console.error(`未知参数: ${a}（--help 查看用法）`);
        process.exit(2);
    }
  }
  return args;
}

// ---------- 常量 ----------

// 工作区子目录 → doc_type / sub_skill（目录名固定，保证确定性）
const DOC_TYPE_DIRS = [
  { dir: 'readme', docType: 'readme', subSkill: 'docs-readme-review' },
  { dir: 'aclnn', docType: 'aclnn', subSkill: 'docs-aclnn-api-review' },
  { dir: 'torch', docType: 'torch', subSkill: 'docs-torch-api-review' },
  { dir: 'regop-comment', docType: 'regop_comment', subSkill: 'docs-regop-comment-review' },
  { dir: 'index', docType: 'index', subSkill: 'ascendc-docs-review' },
];

// 失败清单 unit → doc_type 归属关键词（按序首个命中；不命中记 failed_units）
const UNIT_KEYWORDS = [
  ['readme', 'readme'], ['aclnn', 'aclnn'], ['torch', 'torch'],
  ['regop', 'regop_comment'], ['index', 'index'],
];

const EIGHT_FIELDS = [
  'rule_name', 'rule_type', 'file_name', 'line_number',
  'snippet', 'description', 'suggestion', 'rule_level',
];

// ---------- 工具 ----------

function readJsonIfExists(p) {
  if (!fs.existsSync(p)) return null;
  try {
    return JSON.parse(fs.readFileSync(p, 'utf8'));
  } catch (e) {
    console.error(`警告：JSON 解析失败 ${p}（${e.message}），该文件跳过`);
    return null;
  }
}

function normLine(v) {
  if (typeof v === 'number') return v;
  if (typeof v === 'string' && v.trim() !== '' && !isNaN(Number(v))) return Number(v);
  return -1; // 无行号排在最前（与"行号缺失"语义一致，且保证排序稳定）
}

// 八字段规整：缺失字段补默认值，行号数值化，字段顺序固定
function normDetail(d, docType) {
  const o = {};
  for (const f of EIGHT_FIELDS) {
    if (f === 'line_number') o[f] = normLine(d[f]);
    else o[f] = d[f] === undefined || d[f] === null ? '' : String(d[f]);
  }
  o._docType = docType; // 排序用，输出前剔除
  return o;
}

// 排序键：文件名 → 行号 → 资料类型 → 规则/检查 ID → 描述
function detailSortKey(d) {
  return [d.file_name, d.line_number, d._docType, d.rule_name, d.description];
}

function cmpDetails(a, b) {
  const ka = detailSortKey(a), kb = detailSortKey(b);
  for (let i = 0; i < ka.length; i++) {
    const va = ka[i], vb = kb[i];
    if (va < vb) return -1;
    if (va > vb) return 1;
  }
  return 0;
}

function stripSortField(d) {
  const o = {};
  for (const f of EIGHT_FIELDS) o[f] = d[f];
  return o;
}

function attrUnitToDocType(unit) {
  const u = String(unit).toLowerCase();
  for (const [kw, docType] of UNIT_KEYWORDS) {
    if (u.includes(kw)) return docType;
  }
  return null;
}

// 计时文件：文件名=单元名，内容一行"单元名 毫秒数"
function loadTiming(timingDir) {
  const map = new Map(); // subSkill/docType 关键词 → 累计毫秒
  if (!timingDir || !fs.existsSync(timingDir)) return map;
  for (const f of fs.readdirSync(timingDir).sort()) {
    if (!f.endsWith('.txt')) continue;
    const content = fs.readFileSync(path.join(timingDir, f), 'utf8').trim();
    const m = content.match(/^(\S+)\s+(\d+)$/);
    if (!m) continue;
    const unit = m[1].toLowerCase();
    const ms = Number(m[2]);
    const key = UNIT_KEYWORDS.find(([kw]) => unit.includes(kw));
    if (key) {
      const k = key[1];
      map.set(k, (map.get(k) || 0) + ms);
    }
  }
  return map;
}

// ---------- 聚合 ----------

// 读取并校验单个分项结果文件：解析失败/结构异常记 fail 原因并显性报错，返回 null 表示不可用
function readItemResult(fp, f, docType, subSkill, skipped) {
  let data;
  try {
    data = JSON.parse(fs.readFileSync(fp, 'utf8'));
  } catch (e) {
    console.error(
      `[aggregate] 错误：分项结果 JSON 解析失败 ${fp}（${e.message}）` +
        `——该文件按 fail 计入 ${docType}，请检查子 skill ${subSkill} 是否中途写坏文件`
    );
    skipped.push({ reason: '分项结果 JSON 解析失败（文件损坏或未写完）', path: f });
    return null;
  }
  if (data === null || typeof data !== 'object' || Array.isArray(data)) {
    console.error(
      `[aggregate] 错误：分项结果 JSON 结构异常 ${fp}` +
        `（应为对象，实际为 ${Array.isArray(data) ? '数组' : String(data)}）——该文件按 fail 计入 ${docType}`
    );
    skipped.push({ reason: '分项结果 JSON 结构异常（非对象）', path: f });
    return null;
  }
  return data;
}

// result 字段显性校验：pending 占位（执行未完成）/异常值/fail 无明细，一律 fail 且给出可读原因
// ctx 携带报错上下文：{ file, stem, docType, subSkill }
function checkResultField(data, ctx, d, s, skipped) {
  const r = data.result;
  if (r === 'pending') {
    console.error(
      `[aggregate] 错误：${ctx.docType} 分项结果 ${ctx.file} 仍为 pending 占位` +
        `——子 skill ${ctx.subSkill} 执行未完成、未回填最终结果，按 fail 计入，建议重派该子 skill`
    );
    skipped.push({ reason: '子 skill 执行未完成（结果保留 pending 未回填）', path: ctx.stem });
    return false;
  }
  if (r !== 'pass' && r !== 'fail') {
    console.error(
      `[aggregate] 错误：${ctx.docType} 分项结果 ${ctx.file} 的 result 字段异常：${String(r)}` +
        `（合法值 pass/fail）——按 fail 计入`
    );
    skipped.push({ reason: `分项结果 result 字段异常（${String(r)}）`, path: ctx.stem });
    return false;
  }
  if (r === 'fail' && d.length === 0 && s.length === 0) {
    console.error(
      `[aggregate] 警告：${ctx.docType} 分项结果 ${ctx.file} 报告 fail 但未给出任何问题明细` +
        `——按 fail 计入，请人工核查子 skill ${ctx.subSkill} 的输出`
    );
    skipped.push({ reason: '子 skill 报告 fail 但未给出问题明细（结果可疑）', path: ctx.stem });
    return false;
  }
  return true;
}

// 收集单个 doc_type 目录的分项结果；目录存在且有结果文件时必登记条目（即使全部解析失败也不静默吞掉）
function collectDocType(typeDir, docType, subSkill) {
  const files = fs.readdirSync(typeDir).filter(f => f.endsWith('.json')).sort();
  if (files.length === 0) return null;
  const details = [];
  const skipped = [];
  const docFiles = new Set();
  let allPass = true;
  let parsed = 0;
  for (const f of files) {
    const fp = path.join(typeDir, f);
    const stem = f.replace(/-qc-result\.json$|-findings\.json$|\.json$/, '');
    const data = readItemResult(fp, f, docType, subSkill, skipped);
    if (data === null) {
      allPass = false;
      continue;
    }
    parsed++;
    docFiles.add(stem);
    const d = Array.isArray(data.details) ? data.details : [];
    for (const item of d) details.push(normDetail(item, docType));
    const s = Array.isArray(data.skipped) ? data.skipped : [];
    for (const item of s) {
      if (item && typeof item === 'object') {
        skipped.push({
          reason: String(item.reason || item.category || ''),
          path: String(item.path || stem),
        });
      } else {
        skipped.push({ reason: String(item), path: stem });
      }
    }
    const msgCtx = { file: f, stem, docType, subSkill };
    if (!checkResultField(data, msgCtx, d, s, skipped)) allPass = false;
    if (d.length > 0 || s.length > 0) allPass = false;
  }
  return {
    parsed,
    entry: {
      doc_type: docType,
      sub_skill: subSkill,
      files: [...docFiles].sort(),
      result: allPass ? 'pass' : 'fail',
      details: details.sort(cmpDetails).map(stripSortField),
      skipped,
    },
  };
}

// 失败清单归属：可归属资料类型的失败追加到对应条目（记 fail），无条目的新建
function applyFailedChecks(docReviews, failedChecks) {
  for (const fc of failedChecks) {
    if (!fc || !fc.unit) continue;
    const docType = attrUnitToDocType(fc.unit);
    if (!docType) continue;
    const reason = String(fc.reason || '');
    const entry = docReviews.find(e => e.doc_type === docType);
    if (entry) {
      entry.skipped.push({ reason: `执行失败：${reason}`, path: entry.files[0] || '' });
      entry.result = 'fail';
    } else {
      docReviews.push({
        doc_type: docType,
        sub_skill: (DOC_TYPE_DIRS.find(d => d.docType === docType) || {}).subSkill,
        files: [],
        result: 'fail',
        details: [],
        skipped: [{ reason: `执行失败：${reason}`, path: '' }],
      });
    }
  }
}

// 请求类型未调起检测：--request-types 给出但该类型无任何分项结果 → 显性报错并按 fail 登记
function addMissingRequestedTypes(docReviews, requested) {
  const missingTypes = requested.filter(t => !docReviews.some(e => e.doc_type === t));
  for (const t of missingTypes) {
    const meta = DOC_TYPE_DIRS.find(d => d.docType === t);
    if (!meta) {
      console.error(
        `[aggregate] 错误：请求的资料类型 ${t} 不在已支持列表（readme/aclnn/torch/regop_comment/index）` +
          `——已按 fail 登记，请核对 --request-types 取值`
      );
    } else {
      console.error(
        `[aggregate] 错误：请求的资料类型 ${t} 无任何分项结果` +
          `（子 skill ${meta.subSkill} 未调起或未产出结果文件）——已按 fail 登记并计入汇总`
      );
    }
    docReviews.push({
      doc_type: t,
      sub_skill: meta ? meta.subSkill : '',
      files: [],
      result: 'fail',
      details: [],
      skipped: [{ reason: '子 skill 未调起或未产出任何分项结果文件', path: '' }],
    });
  }
}

// 汇总对象（键序固定 = schema 字段序）
function buildSummary(args, docReviews, failedChecks, topSkipped) {
  const summary = { mode: args.mode };
  if (args.prNumber) {
    summary.pr = {
      number: Number(args.prNumber),
      url: args.prUrl || '',
      head: args.prHead || '',
      base: args.prBase || 'remotes/origin/master',
    };
  }
  // result 判定：doc_reviews 全 pass；failed_units 为空（未调起/无结果/异常类型已登记为 fail 条目）
  const failedUnits = failedChecks
    .filter(fc => fc && fc.unit && attrUnitToDocType(fc.unit) === null)
    .map(fc => ({ unit: String(fc.unit), reason: String(fc.reason || '') }));
  summary.result =
    docReviews.every(e => e.result === 'pass') && failedUnits.length === 0 ? 'pass' : 'fail';
  summary.doc_reviews = docReviews;
  if (failedUnits.length > 0) summary.failed_units = failedUnits; // 可选字段：有才存在
  summary.skipped = topSkipped;
  return summary;
}

function aggregate(args) {
  const workspace = args.workspace;
  if (!workspace || !args.mode) {
    console.error('必须提供 --workspace 与 --mode（--help 查看用法）');
    process.exit(2);
  }
  const docsDir = path.join(workspace, 'docs-review');
  if (!fs.existsSync(docsDir)) {
    console.error(`错误：工作区分项结果目录不存在 ${docsDir}——无输入禁止产出空汇总`);
    process.exit(1);
  }

  // 1. 逐 doc_type 收集分项结果（异常显性化，禁止静默跳过或以 pass 冒充）
  const docReviews = [];
  let inputCount = 0;
  for (const { dir, docType, subSkill } of DOC_TYPE_DIRS) {
    const typeDir = path.join(docsDir, dir);
    if (!fs.existsSync(typeDir)) continue;
    const collected = collectDocType(typeDir, docType, subSkill);
    if (!collected) continue;
    inputCount += collected.parsed;
    docReviews.push(collected.entry);
  }
  if (inputCount === 0) {
    console.error('错误：docs-review/ 下未读到任何有效分项结果 JSON——无输入禁止产出空汇总');
    process.exit(1);
  }

  // 2. 失败清单归属
  const failedFile = args.failedFile || path.join(workspace, 'failed_checks.json');
  const failedChecks = readJsonIfExists(failedFile) || [];
  applyFailedChecks(docReviews, failedChecks);

  // 2.5 请求类型未调起检测
  const requested = (args.requestTypes || '').split(',').map(s => s.trim()).filter(Boolean);
  addMissingRequestedTypes(docReviews, requested);

  // 3. 计时
  const timingMap = loadTiming(args.timing || path.join(workspace, 'timing'));
  for (const e of docReviews) {
    const ms = timingMap.get(e.doc_type);
    if (ms !== undefined) e.timing_ms = ms;
  }

  // 4. 顶层 skipped（文件级排除）
  const skippedFile = args.skippedFile || path.join(docsDir, 'skipped.json');
  const topSkipped = readJsonIfExists(skippedFile) || [];

  // 5. 汇总
  return buildSummary(args, docReviews, failedChecks, topSkipped);
}

// ---------- 导出 ----------

function csvEscape(v) {
  const s = String(v === undefined || v === null ? '' : v);
  if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
  return s;
}

function toCsv(summary) {
  const header = [
    'doc_type', 'sub_skill', 'file_name', 'line_number',
    'rule_name', 'rule_type', 'rule_level', 'description', 'suggestion',
  ];
  const lines = [header.join(',')];
  for (const e of summary.doc_reviews) {
    for (const d of e.details) {
      const row = [
        e.doc_type, e.sub_skill, d.file_name, d.line_number,
        d.rule_name, d.rule_type, d.rule_level, d.description, d.suggestion,
      ];
      lines.push(row.map(csvEscape).join(','));
    }
  }
  return lines.join('\n') + '\n';
}

function toMd(summary) {
  const out = [];
  out.push(`# 算子资料质检汇总报告（${summary.mode}）`);
  out.push('');
  out.push(`**result**：${summary.result}`);
  out.push('');
  out.push('## 概览');
  out.push('');
  out.push('| 资料类型 | 子 skill | 文件 | result | 问题数 | 跳过 | 耗时(ms) |');
  out.push('| --- | --- | --- | --- | --- | --- | --- |');
  for (const e of summary.doc_reviews) {
    const overviewRow =
      `| ${e.doc_type} | ${e.sub_skill} | ${(e.files || []).join('、') || '-'} ` +
      `| ${e.result} | ${e.details.length} | ${e.skipped.length} ` +
      `| ${e.timing_ms !== undefined ? e.timing_ms : '-'} |`;
    out.push(overviewRow);
  }
  for (const e of summary.doc_reviews) {
    if (e.details.length === 0 && e.skipped.length === 0) continue;
    out.push('');
    out.push(`## ${e.doc_type}（${e.sub_skill}）`);
    if (e.details.length > 0) {
      out.push('');
      out.push('| # | 文件:行 | 规则 | 类别 | 级别 | 描述 | 建议 |');
      out.push('| --- | --- | --- | --- | --- | --- | --- |');
      e.details.forEach((d, i) => {
        const detailRow =
          `| ${i + 1} | ${d.file_name}:${d.line_number < 0 ? '-' : d.line_number} ` +
          `| ${d.rule_name} | ${d.rule_type} | ${d.rule_level} ` +
          `| ${String(d.description).replace(/\|/g, '\\|')} ` +
          `| ${String(d.suggestion).replace(/\|/g, '\\|')} |`;
        out.push(detailRow);
      });
    }
    if (e.skipped.length > 0) {
      out.push('');
      out.push('**skipped**：');
      for (const s of e.skipped) out.push(`- ${s.path || '-'}：${s.reason}`);
    }
  }
  if (summary.failed_units && summary.failed_units.length > 0) {
    out.push('');
    out.push('## 失败单元');
    for (const f of summary.failed_units) out.push(`- ${f.unit}：${f.reason}`);
  }
  if (summary.skipped.length > 0) {
    out.push('');
    out.push('## 文件级跳过');
    for (const s of summary.skipped) out.push(`- ${s.path}：${s.reason}`);
  }
  out.push('');
  return out.join('\n');
}

// ---------- 主流程 ----------

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.error(fs.readFileSync(__filename, 'utf8').split("*/")[0].split('/**')[1]);
    process.exit(0);
  }
  const summary = aggregate(args);
  const resultName =
    args.resultName ||
    (args.prNumber ? `pr_${args.prNumber}-docs-review-result.json` : 'docs-review-result.json');
  const resultPath = path.join(args.workspace, resultName);
  fs.writeFileSync(resultPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  console.log(`汇总 JSON：${resultPath}（result=${summary.result}，doc_reviews=${summary.doc_reviews.length}）`);
  for (const fmt of args.format) {
    if (fmt === 'csv') {
      const p = resultPath.replace(/\.json$/, '.csv');
      fs.writeFileSync(p, toCsv(summary), 'utf8');
      console.log(`CSV 导出：${p}`);
    } else if (fmt === 'md') {
      const p = resultPath.replace(/\.json$/, '.md');
      fs.writeFileSync(p, toMd(summary), 'utf8');
      console.log(`MD 导出：${p}`);
    } else {
      console.error(`忽略未知导出格式：${fmt}（仅支持 csv/md）`);
    }
  }
}

main();
