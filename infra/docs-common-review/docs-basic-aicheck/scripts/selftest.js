// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');

/**
 * selftest.js — docs-basic-aicheck 脚本链路自测（候选器行为契约固化）
 *
 * 覆盖本轮修复的行为契约（改动候选脚本/merge 前后必跑）：
 *  T1  repeate_char：有候选时 exit 0（退出码与其他候选脚本统一，候选有无由信封承载）
 *  T2  repeate_char：真重复出候选（为为/the the）且 description 带具体内容
 *  T3  repeate_char：符号豁免（……、—— 不出候选）
 *  T4  code_comment：~~~ 围栏块内的 ``` 行不误判闭合（块边界正确）
 *  T5  code_comment：行内注释识别（仅含行内注释的块不出"无注释"候选）
 *  T6  code_comment：无注释代码块出候选
 *  T7  unused_variable：数组声明排除（uint8_t buf[N]; 不出候选）
 *  T8  unused_variable：块内检索（prose 提及变量名不算使用）
 *  T9  merge：信封双命名容错（.js.json 命中备用名且结果纳入）
 *
 * 用法: node selftest.js
 * 退出码: 0 = 全部通过；1 = 存在失败用例
 */

const SCRIPTS = __dirname;
let passed = 0;
let failed = 0;

function runAllowFail(cmd, args, opts = {}) {
  try {
    return { stdout: execFileSync(cmd, args, { encoding: 'utf8', ...opts }), code: 0 };
  } catch (e) {
    return { stdout: String(e.stdout || ''), code: e.status == null ? -1 : e.status };
  }
}

function t(name, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ai-selftest-'));
  try {
    fn(dir);
    passed++;
    console.log(`PASS  ${name}`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}`);
    console.log(`      ${e.message.split('\n')[0]}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function findingsOf(jsonFile) {
  const j = JSON.parse(fs.readFileSync(jsonFile, 'utf8'));
  return Array.isArray(j) ? j : (j.findings || []);
}

const node = process.execNode || process.execPath;

t('T1 repeate_char：有候选时 exit 0', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, '这是是测试。\n');
  const out = path.join(dir, 'rc.json');
  const r = runAllowFail(node, [path.join(SCRIPTS, 'repeate_char_checker.js'), md, out]);
  assert(r.code === 0, '有候选应 exit 0（候选由信封承载），实际 ' + r.code);
  assert(findingsOf(out).length === 1, '应有 1 条候选');
});

t('T2 repeate_char：真重复出候选且描述带内容', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, '这是为为错的文档。\n\nresult: the the value.\n');
  const out = path.join(dir, 'rc.json');
  runAllowFail(node, [path.join(SCRIPTS, 'repeate_char_checker.js'), md, out]);
  const fs_ = findingsOf(out);
  const descs = JSON.stringify(fs_.map(f => f.description));
  assert(fs_.some(f => f.description.includes('"为为"')), '候选应含"为为"且 description 带内容: ' + descs);
  assert(fs_.some(f => f.description.includes('the the')), '候选应含 the the: ' + descs);
});

t('T3 repeate_char：符号豁免（……、——）', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, '未完待续……这是——强调。\n');
  const out = path.join(dir, 'rc.json');
  runAllowFail(node, [path.join(SCRIPTS, 'repeate_char_checker.js'), md, out]);
  assert(findingsOf(out).length === 0, '……与—— 不应出候选');
});

t('T4 code_comment：~~~块内```行不误判闭合', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '~~~cpp',
    'int used_line_a = 1;',
    '// 块内出现三反引号行（伪围栏）',
    '```',
    'int used_line_b = 2;',
    '~~~',
  ].join('\n') + '\n');
  const out = path.join(dir, 'cc.json');
  const r = runAllowFail(node, [path.join(SCRIPTS, 'code_comment_checker.js'), md, out]);
  // 块内含注释行（// 行）→ 不应出"无注释"候选；若围栏被误闭合，```后的行会被当正文错切
  assert(findingsOf(out).length === 0, '~~~ 块内 ``` 行不应导致边界错切（期望 0 候选）');
});

t('T5 code_comment：行内注释识别', (dir) => {
  const md = path.join(dir, 'doc.md');
  const code = ['```cpp'];
  for (let i = 0; i < 16; i++) code.push('int v' + i + ' = calc(); // 行内注释算有注释');
  code.push('```');
  fs.writeFileSync(md, code.join('\n') + '\n');
  const out = path.join(dir, 'cc.json');
  runAllowFail(node, [path.join(SCRIPTS, 'code_comment_checker.js'), md, out]);
  assert(findingsOf(out).length === 0, '仅含行内注释的 16+ 行块不应出"无注释"候选');
});

t('T6 code_comment：无注释代码块出候选（≥40行阈值）', (dir) => {
  const md = path.join(dir, 'doc.md');
  const code = ['```cpp'];
  for (let i = 0; i < 40; i++) code.push('int v' + i + ' = calc();');
  code.push('```');
  fs.writeFileSync(md, code.join('\n') + '\n');
  const out = path.join(dir, 'cc.json');
  runAllowFail(node, [path.join(SCRIPTS, 'code_comment_checker.js'), md, out]);
  const fs_ = findingsOf(out);
  assert(fs_.length === 1, '40 行无注释块应出 1 条候选（阈值 ≥40），实际 ' + fs_.length);
});

t('T7 unused_variable：数组声明排除', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, ['```cpp', 'uint8_t buf[256];', 'consume(buf);', '```'].join('\n') + '\n');
  const out = path.join(dir, 'uv.json');
  runAllowFail(node, [path.join(SCRIPTS, 'unused_variable_checker.js'), md, out]);
  assert(findingsOf(out).length === 0, '数组声明 uint8_t buf[256]; 不应出候选（已使用亦然）');
});

t('T8 unused_variable：块内检索（prose提及不算使用）', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '上文说明：变量 unused_var 仅在示例中声明。',
    '',
    '```cpp',
    'int unused_var = 0;',
    'int used_var = 1;',
    'consume(used_var);',
    '```',
  ].join('\n') + '\n');
  const out = path.join(dir, 'uv.json');
  runAllowFail(node, [path.join(SCRIPTS, 'unused_variable_checker.js'), md, out]);
  const fs_ = findingsOf(out);
  const names = fs_.map(f => (f.description || '').match(/"([^"]+)"/) ? (f.description.match(/"([^"]+)"/)[1]) : '');
  assert(names.includes('unused_var'), 'prose 提及不算使用，unused_var 应出候选: ' + JSON.stringify(names));
  assert(!names.includes('used_var'), '代码块内使用的 used_var 不应出候选');
});

t('T9 merge：信封双命名容错', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  const sample = JSON.stringify({
    rule_group: '通用规则', rule_item: 'AICheck', rule_type: '正确性',
    rule_name: '重复字/单词检查', snippet: '是是', description: '存在重复的字/词"是是"',
    rule_level: '严重', file_name: 'a.md', line_number: '1', location: '/a.md:1', suggestion: '请删除',
  });
  // 1 个备用名 + 其余规范名（aicheck 5 来源）
  const rcEnvelope = { status: 'ok', worker: 'repeat_char', findings: [JSON.parse(sample)], error: null };
  fs.writeFileSync(path.join(inter, 'repeat_char.js.json'), JSON.stringify(rcEnvelope));
  for (const wk of ['unused_variable', 'code_comment', 'redundancy']) {
    const emptyEnvelope = { status: 'ok', worker: wk, findings: [], error: null };
    fs.writeFileSync(path.join(inter, wk + '.json'), JSON.stringify(emptyEnvelope));
  }
  const finalJson = path.join(dir, 'final.json');
  const r = runAllowFail(node, [path.join(SCRIPTS, 'merge_results.js'), inter, finalJson]);
  assert(r.stdout.includes('命中备用名 repeat_char.js.json'), '应输出备用名告警: ' + r.stdout);
  const merged = JSON.parse(fs.readFileSync(finalJson, 'utf8'));
  assert(merged.length === 1, '备用名信封的 1 条应纳入，实际 ' + merged.length);
});

console.log(`\nselftest 完成：${passed} 通过，${failed} 失败`);
process.exit(failed > 0 ? 1 : 0);
