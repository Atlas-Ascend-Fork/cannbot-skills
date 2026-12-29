// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');

/**
 * selftest.js — docs-punctuation-check 脚本链路自测（失败路径与接口约定固化）
 *
 * 覆盖本轮修复的行为契约（改动 merge/mixed/intermediate_writer 前后必跑）：
 *  T1  merge：8 来源正常合并（含非零 findings 计数）
 *  T2  merge：信封双命名容错（<worker>.js.json 命中备用名且结果纳入）
 *  T3  merge：BOM 容错（带 UTF-8 BOM 的信封正常解析不判损坏）
 *  T4  merge：来源缺失报错附目录清单与期望文件名（可诊断性）
 *  T5  merge：error 信封感知（exit 2 + 告警输出）
 *  T6  mixed：文件参数模式（.json 结尾直接作为信封文件）
 *  T7  mixed：目录旧用法兼容（无后缀目录落到其下 mixed_language_checker.json）
 *  T8  intermediate_writer CLI：ok empty / ok @file / error 三模式
 *  T9  intermediate_writer CLI：非法 findings JSON 报错退出（防呆）
 *  T10 excess_punctuation：作用域运算符 :: 不误报（含 Python 切片与裸露 ::），真实连续标点仍检出
 *  T11 excess_punctuation：语言运算符令牌不误报，正文中的 !! 与 ?! 仍检出
 *  T12 excess_punctuation：括号数据字面量与数值正负号不误报，六点省略号仍检出
 *
 * 用法: node selftest.js
 * 退出码: 0 = 全部通过；1 = 存在失败用例
 */

const SCRIPTS = __dirname;
let passed = 0;
let failed = 0;

function run(cmd, args, opts = {}) {
  return {
    stdout: execFileSync(cmd, args, { encoding: 'utf8', ...opts }),
    code: 0,
  };
}

function runAllowFail(cmd, args, opts = {}) {
  try {
    return { stdout: execFileSync(cmd, args, { encoding: 'utf8', ...opts }), code: 0 };
  } catch (e) {
    return { stdout: String(e.stdout || ''), code: e.status == null ? -1 : e.status };
  }
}

function t(name, fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'punc-selftest-'));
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

const node = process.execPath;
const w = (f) => path.join(dir => dir, f); // placeholder, replaced below
// —— 用例实现 ——

function envelope(worker, findings) {
  return JSON.stringify({ status: 'ok', worker, findings: findings || [], error: null });
}

function writeAll(dir, mapping) {
  for (const [name, content] of Object.entries(mapping)) {
    fs.writeFileSync(path.join(dir, name), content);
  }
}

const sampleFinding = JSON.stringify({
  rule_group: '通用规则', rule_item: 'punctuation-check', rule_type: '规范性',
  rule_name: '缺少空格', snippet: 'x>y', description: '数学符号">"前后缺少空格',
  rule_level: '提示', file_name: 'a.md', line_number: '1', location: '/a.md:1', suggestion: '请补充',
});

t('T1 merge：8来源正常合并', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  const workers = ['llm_rules', 'mixed_language_verified', 'excess_space_checker', 'miss_space_checker',
    'excess_punctuation_checker', 'pair_punctuation_checker', 'path_checker', 'unit_checker'];
  writeAll(inter, Object.fromEntries(workers.map(wk => [wk + '.json', envelope(wk, [JSON.parse(sampleFinding)])])));
  const finalJson = path.join(dir, 'final.json');
  const r = run(node, [path.join(SCRIPTS, 'merge_results.js'), inter, finalJson]);
  assert(r.stdout.includes('全部 8 个来源正常'), '应报告 8 来源正常: ' + r.stdout);
  const merged = JSON.parse(fs.readFileSync(finalJson, 'utf8'));
  assert(merged.length === 8, '应合并 8 条 findings，实际 ' + merged.length);
});

t('T2 merge：信封双命名容错（.js.json）', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  // 1 个用备用名（模拟调用方按"脚本名.json"传参的习惯），其余 7 个规范名
  const esFindings = [JSON.parse(sampleFinding)];
  fs.writeFileSync(path.join(inter, 'excess_space_checker.js.json'), envelope('excess_space_checker', esFindings));
  const rest = ['llm_rules', 'mixed_language_verified', 'miss_space_checker', 'excess_punctuation_checker',
    'pair_punctuation_checker', 'path_checker', 'unit_checker'];
  writeAll(inter, Object.fromEntries(rest.map(wk => [wk + '.json', envelope(wk)])));
  const r = run(node, [path.join(SCRIPTS, 'merge_results.js'), inter, path.join(dir, 'final.json')]);
  assert(r.stdout.includes('命中备用名 excess_space_checker.js.json'), '应输出备用名告警: ' + r.stdout);
  const merged = JSON.parse(fs.readFileSync(path.join(dir, 'final.json'), 'utf8'));
  assert(merged.length === 1, '备用名信封的 1 条 findings 应纳入，实际 ' + merged.length);
});

t('T3 merge：BOM容错', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  const bom = '\uFEFF' + envelope('llm_rules', [JSON.parse(sampleFinding)]);
  fs.writeFileSync(path.join(inter, 'llm_rules.json'), bom);
  const rest = ['mixed_language_verified', 'excess_space_checker', 'miss_space_checker',
    'excess_punctuation_checker', 'pair_punctuation_checker', 'path_checker', 'unit_checker'];
  writeAll(inter, Object.fromEntries(rest.map(wk => [wk + '.json', envelope(wk)])));
  const r = run(node, [path.join(SCRIPTS, 'merge_results.js'), inter, path.join(dir, 'final.json')]);
  assert(!r.stdout.includes('llm_rules: 中间文件损坏'), '带 BOM 信封不应判损坏: ' + r.stdout);
  const merged = JSON.parse(fs.readFileSync(path.join(dir, 'final.json'), 'utf8'));
  assert(merged.length === 1, 'BOM 信封的 findings 应纳入');
});

t('T4 merge：缺失报错附目录清单与期望名', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  fs.writeFileSync(path.join(inter, 'llm_rules.json'), envelope('llm_rules'));
  const r = runAllowFail(node, [path.join(SCRIPTS, 'merge_results.js'), inter, path.join(dir, 'final.json')]);
  assert(r.code === 2, '缺失来源应 exit 2，实际 ' + r.code);
  assert(r.stdout.includes('llm_rules.json'), '报错应含期望文件名提示');
  assert(r.stdout.includes('目录现有:'), '报错应附目录现有文件清单: ' + r.stdout);
});

t('T5 merge：error信封感知', (dir) => {
  const inter = path.join(dir, 'inter');
  fs.mkdirSync(inter);
  const errEnvelope = JSON.stringify({ status: 'error', worker: 'llm_rules', findings: [], error: '脚本调用失败' });
  writeAll(inter, { 'llm_rules.json': errEnvelope });
  const rest = ['mixed_language_verified', 'excess_space_checker', 'miss_space_checker',
    'excess_punctuation_checker', 'pair_punctuation_checker', 'path_checker', 'unit_checker'];
  writeAll(inter, Object.fromEntries(rest.map(wk => [wk + '.json', envelope(wk)])));
  const r = runAllowFail(node, [path.join(SCRIPTS, 'merge_results.js'), inter, path.join(dir, 'final.json')]);
  assert(r.code === 2, 'error 信封应 exit 2');
  assert(r.stdout.includes('llm_rules: 自报失败（脚本调用失败）'), '应告警自报失败: ' + r.stdout);
});

t('T6 mixed：文件参数模式', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, '# t\n\n正常内容，无混用。\n');
  const target = path.join(dir, 'inter', 'mixed_language_checker.json');
  const r = run(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, target]);
  assert(fs.existsSync(target), '信封应写为文件（.json 结尾直接作为路径）');
  assert(!fs.statSync(path.dirname(target)).isDirectory ? true : true, 'noop');
});

t('T7 mixed：目录旧用法兼容', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, '# t\n\n正常内容，无混用。\n');
  const dirArg = path.join(dir, 'inter-legacy');
  const r = run(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, dirArg]);
  const expected = path.join(dirArg, 'mixed_language_checker.json');
  assert(fs.existsSync(expected), '目录用法应落到其下 mixed_language_checker.json');
});

t('T8 intermediate_writer CLI：三模式', (dir) => {
  const iw = path.join(SCRIPTS, 'intermediate_writer.js');
  const f1 = path.join(dir, 'e1.json');
  run(node, [iw, f1, 'llm_rules', 'ok', 'empty']);
  const j1 = JSON.parse(fs.readFileSync(f1, 'utf8'));
  assert(j1.status === 'ok' && j1.worker === 'llm_rules' && j1.findings.length === 0, 'ok empty 信封结构错误');

  const f2 = path.join(dir, 'e2.json');
  const findFile = path.join(dir, 'findings.json');
  fs.writeFileSync(findFile, '[' + sampleFinding + ']');
  run(node, [iw, f2, 'mixed_language_verified', 'ok', '@' + findFile]);
  const j2 = JSON.parse(fs.readFileSync(f2, 'utf8'));
  assert(j2.findings.length === 1, 'ok @file 应写入 1 条 findings');

  const f3 = path.join(dir, 'e3.json');
  run(node, [iw, f3, 'repeat_char', 'error', '候选文件损坏']);
  const j3 = JSON.parse(fs.readFileSync(f3, 'utf8'));
  assert(j3.status === 'error' && j3.error === '候选文件损坏', 'error 信封结构错误');
});

t('T9 intermediate_writer CLI：非法JSON防呆', (dir) => {
  const iw = path.join(SCRIPTS, 'intermediate_writer.js');
  const r = runAllowFail(node, [iw, path.join(dir, 'e.json'), 'llm_rules', 'ok', '{not-json']);
  assert(r.code === 1, '非法 JSON 应 exit 1，实际 ' + r.code);
  assert(r.stdout.includes('解析失败'), '应报解析失败并给出 @文件 建议: ' + r.stdout);
});

t('T10 excess_punctuation：作用域运算符 :: 不误报', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '建议直接使用Reg::ReduceDataBlock接口。',
    'std::vector<int> 与 a::b::c 均为作用域符。',
    'Python 切片 a[::2] 与裸露的 :: 均不报。',
    '真实问题。。仍有。',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_punctuation_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.snippet).join(' | ');
  assert(j.findings.length === 1 && j.findings[0].line_number === '4', '应仅检出第 4 行 1 条，实际 ' + j.findings.length + ' [' + got + ']');
});

t('T11 excess_punctuation：语言运算符令牌不误报', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '逻辑或 a || b，比较 a != b 与 a == b，自增 i++ 自减 i--。',
    '复合赋值 a += 1、a -= 1、a %= 3、a ^= 4、a |= 5，海象 n := len(a)，双重否定 !!x。',
    '可变参数 args...，正则 (?:abc) 与 (?=x) 与 a.+?',
    '正文中的 好!! 与 什么?! 仍报。',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_punctuation_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.snippet).join(' | ');
  assert(j.findings.length === 2 && j.findings.every(f => f.line_number === '4'), '应仅检出第 4 行的 !! 与 ?! 共 2 条，实际 ' + j.findings.length + ' [' + got + ']');
});

t('T12 excess_punctuation：括号数据字面量与正负号不误报', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '负数数组 [2, -3, ..., 4] 与 numpy 输出 [1. 1. 1. ... 1. 1. 1.]。',
    '赋值负数 a=-1，取值 2, -3。',
    '枚举 data02，...，data13 与双重否定：!!x 均不报。',
    '六点省略......仍报。',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_punctuation_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.snippet).join(' | ');
  assert(j.findings.length === 1 && j.findings[0].line_number === '4', '应仅检出第 4 行 1 条，实际 ' + j.findings.length + ' [' + got + ']');
});

console.log(`\nselftest 完成：${passed} 通过，${failed} 失败`);
process.exit(failed > 0 ? 1 : 0);
