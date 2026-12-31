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
 *  T13 excess_space：行内代码两侧的空格不误报（等长占位符掩码，不删成空字符串）
 *  T14 excess_space：真实多余空格仍检出，报告片段显示原行真实文本
 *  T15 excess_space：省略号 ... 不视为句点，普通句点左侧空格仍检出
 *  T16 mixed 阶段1：可机械判定的部分由脚本直接确定（参数表单元格/中文分句不误报，英文句子误用全角标点检出）
 *  T17 excess_space：行内代码后的连续空格、行内代码包裹按键的快捷键仍检出
 *  T18 mixed 阶段3：中文分句里残留的半角标点按 LLM 判定（ok 不报 / wrong 报出）
 *  T19 mixed 阶段3：语境待判定分句按 LLM 结论处理，unsure/未判定则跳过并计数
 *  T20 mixed 阶段3：判定文件损坏写 error 信封；待判定项按文本去重且结论作用于全部出现位置
 *  T21 pair/mixed：混用括号的取值范围（边界为描述文字）不误报，真实的不配对仍检出
 *  T22 path：两侧带空格的 "//"（整除运算符）不误报；行内代码中的真实路径问题仍检出
 *  T23 punct：公式块内容、HTML 标签两侧文字、点号连接的模块路径不误报；正文中的真实问题仍检出
 *  T24 pair/excess：比较运算符（<=、>）与绝对值竖线（|x|）不误报；占位符尖括号与真实连续标点不受影响
 *  T25 punct 争议符号：按消歧口径分层判定——数学写法不报、标点写法报出、歧义写法不报
 *  T26 punct：HTML 实体结尾分号不参与连续标点/缺少空格判定；真实问题仍检出
 *  T27 mixed：括注内含行内代码不按"结构串半角"报告；纯结构串仍报出
 *  T28 punct：行内代码里的未配对 <!-- 不是跨行注释起点；行中开启的真实跨行注释仍整段跳过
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

t('T13 excess_space：行内代码两侧的空格不误报', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    'For real inputs, the result is NaN when `x < -1`.',
    '- Empty tensors are supported. The in-place API preserves the empty `selfRef`.',
    '使用 `xxx` 实现。',
    '参数 `x`，表示输入。',
    '结果为 `NaN`。',
    '当 `x < -1` 时，结果为 `NaN`。',
    'English `code` 中文',
    '（见 `a`）和（见 `b`）。',
    'Static Check. `code` Next sentence.',
    '大小为 `100`GB时',
    '按 `Ctrl+S` 保存',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_space_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.description + ' [' + f.snippet + ']').join(' | ');
  assert(j.findings.length === 0, '应 0 条，实际 ' + j.findings.length + ' [' + got + ']');
});

t('T14 excess_space：真实多余空格仍检出，片段显示原行真实文本', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '参数 `x` ，表示输入。',
    '结果为 `NaN` 。',
    'For real inputs, the result is NaN when `x < -1` .',
    'Static Check,  punctuation.',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_space_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.description + ' [' + f.snippet + ']').join(' | ');
  assert(j.findings.length === 4, '应 4 条（每行 1 条），实际 ' + j.findings.length + ' [' + got + ']');
  const byLine = Object.fromEntries(j.findings.map(f => [f.line_number, f]));
  assert(byLine['1'] && byLine['1'].snippet.includes('`x` ，'), '第 1 行片段应显示原行真实文本: ' + (byLine['1'] && byLine['1'].snippet));
  assert(byLine['3'] && byLine['3'].snippet.includes('`x < -1` .'), '第 3 行片段应显示原行真实文本: ' + (byLine['3'] && byLine['3'].snippet));
  assert(!Object.values(byLine).some(f => f.snippet.includes('``')), '片段不应含占位符反引号: ' + got);
});

t('T15 excess_space：省略号 ... 不视为句点，普通句点左侧空格仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    'The concatenation is cat(x[0], x[1], ..., x[N-1]).',
    'For i = 1, 2, ..., M, the result holds.',
    'shape为(d_0, d_1, ..., d_n)。',
    'The result is ...',
    'Use the tool .',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_space_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.description + ' [' + f.snippet + ']').join(' | ');
  assert(j.findings.length === 1 && j.findings[0].line_number === '5', '应仅检出第 5 行 1 条，实际 ' + j.findings.length + ' [' + got + ']');
  assert(j.findings[0].snippet.includes('tool .'), '第 5 行片段应含真实文本: ' + j.findings[0].snippet);
});

// mixed 两阶段运行：阶段 1 → （可选）写入 LLM 判定并执行阶段 3
function runMixed(dir, lines, labels, labelsRaw) {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, lines.join('\n') + '\n');
  const cand = path.join(dir, 'inter', 'mixed_language_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, cand]);
  const c = JSON.parse(fs.readFileSync(cand, 'utf8'));
  if (labels === null && labelsRaw === undefined) return { cand: c, final: null };
  const lab = path.join(dir, 'labels.json');
  fs.writeFileSync(lab, labelsRaw !== undefined ? labelsRaw : JSON.stringify(labels), 'utf8');
  const fin = path.join(dir, 'inter', 'mixed_language_verified.json');
  const r = runAllowFail(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, fin, '--context=' + lab]);
  const final = fs.existsSync(fin) ? JSON.parse(fs.readFileSync(fin, 'utf8')) : null;
  return { cand: c, final, exit: r.code };
}

t('T16 mixed 阶段1：可机械判定的部分由脚本直接确定——参数表单元格/中文分句不误报，英文句子误用全角标点检出', (dir) => {
  const { cand } = runMixed(dir, [
    '<tr><td>x（const aclTensor*）</td></tr>',
    '- 空tensor（numel=0）：接口直接返回成功，workspaceSize为0，输出不做写操作。',
    '- 输入Tensor（ND）的shape为空时，接口直接返回成功，不执行计算。',
    '- 张量长度用len(shape)计算，元素个数为numel(self)。',
    'This is an English sentence (with halfwidth parens) in it。',
    'Press Ctrl+S to save.',
    'This is an English sentence（numel=0）with a fullwidth paren。',
  ], null);
  assert(cand.status === 'ok' && cand.worker === 'mixed_language_checker', '阶段 1 应产出 ok 信封');
  const got = cand.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(cand.findings.length === 4 && cand.findings.every(f => f.line_number === '5' || f.line_number === '7'), '应仅检出第 5 行 1 处、第 7 行 3 处，实际 ' + cand.findings.length + ' [' + got + ']');
  const req = cand.context_request || [];
  assert(req.length === 1 && req[0].type === 'context' && req[0].text === 'Press Ctrl+S to save.', '仅功能词不足两个的第 6 行应列为待判定项，实际 ' + req.length + ' [' + req.map(r => r.type + ':' + r.text).join('；') + ']');
});

t('T17 excess_space：行内代码后的连续空格、行内代码包裹按键的快捷键仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    'Static Check. `code`  Next sentence.',
    'Press Ctrl + `S` + Shift to save.',
    'Static Check. `code` Next sentence.',
    'Press Ctrl+S to save.',
    '按 `Ctrl+S` 保存',
    'Static Check.  Next sentence.',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'excess_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_space_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.description + ' [' + f.snippet + ']').join(' | ');
  assert(j.findings.length === 3, '应检出第 1、2、6 行各 1 条，实际 ' + j.findings.length + ' [' + got + ']');
  const byLine = Object.fromEntries(j.findings.map(f => [f.line_number, f]));
  assert(byLine['1'] && byLine['1'].description.includes('"."右侧多余空格') && byLine['1'].snippet.includes('`code`  Next'), '第 1 行应报标点右侧多余空格且片段为原文: ' + (byLine['1'] && byLine['1'].snippet));
  assert(byLine['2'] && byLine['2'].rule_name === '快捷键空格' && byLine['2'].snippet === 'Ctrl + `S` + Shift', '第 2 行应报快捷键空格且片段为原文: ' + (byLine['2'] && byLine['2'].snippet));
});

t('T18 mixed 阶段3：中文分句里残留的半角标点按 LLM 判定（ok 不报 / wrong 报出），含汉字分句的全角标点不误报', (dir) => {
  const lines = [
    '<tr><td>维度(shape)</td></tr>',
    '- 该融合模式识别"先拼后拆"的冗余结构：',
    '<tr><td>支持空Tensor。表示待更新的索引张量，Device侧的aclTensor。shape支持0维及以上。</td></tr>',
    '<tr><td>注意：The input must not be empty。shape must match。</td></tr>',
  ];
  const { cand } = runMixed(dir, lines, null);
  const req = cand.context_request || [];
  const got1 = cand.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(cand.findings.length === 1 && cand.findings[0].line_number === '4', '阶段 1 应仅直接检出第 4 行英文句子的全角句号 1 处，实际 ' + cand.findings.length + ' [' + got1 + ']');
  assert(req.length === 2 && req.every(r => r.type === 'punctuation'), '应有 2 项 punctuation 类待判定（第 1、2 行），实际 ' + req.length + ' [' + req.map(r => r.type + ':' + r.text).join('；') + ']');
  const ok = runMixed(dir, lines, req.map(r => ({ id: r.id, verdict: 'ok' })));
  assert(ok.final && ok.final.status === 'ok' && ok.final.worker === 'mixed_language_verified' && ok.final.findings.length === 1, 'LLM 判 ok 时最终应仅 1 条，实际 ' + (ok.final && ok.final.findings.length));
  const wrong = runMixed(dir, lines, req.map(r => ({ id: r.id, verdict: r.text === '维度(shape)' ? 'wrong' : 'ok' })));
  const got3 = wrong.final.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(wrong.final.findings.length === 3 && wrong.final.findings.filter(f => f.line_number === '1').length === 2, 'LLM 判 wrong 时应报出第 1 行半角括号 2 处 + 第 4 行 1 处，实际 ' + wrong.final.findings.length + ' [' + got3 + ']');
});

t('T19 mixed 阶段3：语境待判定分句按 LLM 结论处理，unsure/未判定则跳过并计数', (dir) => {
  const lines = [
    '- 输入Tensor的shape为空时，接口直接返回成功，不执行计算，输出保持原值。',
    '<tr><td>dstFormat (int)</td></tr>',
  ];
  const { cand } = runMixed(dir, lines, null);
  const req = cand.context_request || [];
  assert(req.length === 1 && req[0].type === 'context', '应有 1 项 context 类待判定，实际 ' + req.length + ' [' + req.map(r => r.type + ':' + r.text).join('；') + ']');
  const cn = runMixed(dir, lines, [{ id: req[0].id, lang: 'chinese' }]);
  assert(cn.final.findings.length === 2 && cn.final.findings.every(f => f.line_number === '2'), '判为中文语境应报出第 2 行半角括号 2 处，实际 ' + cn.final.findings.length);
  const un = runMixed(dir, lines, [{ id: req[0].id, lang: 'unsure' }]);
  assert(un.final.findings.length === 0 && un.final.context_unresolved === 1, '判为 unsure 应不报出并计 1 个未解决，实际 findings=' + un.final.findings.length + ' unresolved=' + un.final.context_unresolved);
});

t('T20 mixed 阶段3：判定文件损坏时写 error 信封并退出码 2；待判定项按文本去重且结论作用于全部出现位置', (dir) => {
  const lines = ['<tr><td>维度(shape)</td></tr>', '<tr><td>维度(shape)</td></tr>'];
  const bad = runMixed(dir, lines, null, '{not json');
  assert(bad.exit === 2 && bad.final && bad.final.status === 'error' && bad.final.worker === 'mixed_language_verified', '判定文件损坏应 exit 2 并写 error 信封，实际 exit=' + bad.exit);
  const { cand } = runMixed(dir, lines, null);
  const req = cand.context_request || [];
  assert(req.length === 1 && req[0].occurrences === 2, '相同写法应去重为 1 项且 occurrences=2，实际 ' + req.length + ' 项 ' + (req[0] && req[0].occurrences));
  const wrong = runMixed(dir, lines, [{ id: req[0].id, verdict: 'wrong' }]);
  assert(wrong.final.findings.length === 4 && new Set(wrong.final.findings.map(f => f.line_number)).size === 2, '判 wrong 应在两处各报 2 个半角括号，实际 ' + wrong.final.findings.length);
});

t('T21 pair/mixed：混用括号的取值范围（边界为描述文字，如 [0, varRef首维大小)）不误报，真实的不配对仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '<td>索引值的取值范围为[0, varRef首维大小)（varRef首维大小为varRef第一维大小）。支持标量索引（0维张量）。</td>',
    '- 温度范围为(-20, 50]，取值范围为[0, 100)。',
    '- 这个括号没有闭合(示例。',
  ].join('\n') + '\n');
  const pair = path.join(dir, 'inter', 'pair_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'pair_punctuation_checker.js'), md, pair]);
  const p = JSON.parse(fs.readFileSync(pair, 'utf8'));
  const gotP = p.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(p.findings.length === 1 && p.findings[0].line_number === '3', '配对检查应仅检出第 3 行 1 条，实际 ' + p.findings.length + ' [' + gotP + ']');
  const mixed = path.join(dir, 'inter', 'mixed_language_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, mixed]);
  const m = JSON.parse(fs.readFileSync(mixed, 'utf8'));
  const gotM = m.findings.map(f => f.line_number + ':' + f.description).join(' | ') + ' pending=' + (m.context_request || []).map(r => r.text).join('；');
  assert(m.findings.length === 0 && (m.context_request || []).every(r => !/取值范围|温度范围/.test(r.text)), '混用检查不应报出，且前两行的取值范围不应成为待判定项，实际 ' + gotM);
});

t('T22 path：两侧带空格的 "//"（整除运算符，如 `[M // 64 + groupNum, N, 1]`）不误报；行内代码中的真实路径问题仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '| scale | Tensor | 必选 | 三级缩放因子输出。 | float32 | `[M // 64 + groupNum, N, 1]` |',
    '- 安装脚本位于 /usr/local//ascend 目录下。',
    '- 仿真工具执行日志文件在`\\examples/examples/build/bin/cannsim_*`目录。',
  ].join('\n') + '\n');
  const target = path.join(dir, 'inter', 'path_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'path_checker.js'), md, target]);
  const j = JSON.parse(fs.readFileSync(target, 'utf8'));
  assert(j.status === 'ok', '信封应为 ok');
  const got = j.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(j.findings.length === 2 && !j.findings.some(f => f.line_number === '1'), '第 1 行不报；第 2、3 行各 1 条，实际 ' + j.findings.length + ' [' + got + ']');
});

t('T23 punct：公式块内容、HTML 标签两侧文字、点号连接的模块路径不误报；正文中的真实问题仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '$$',
    '  var[i] = updates[i] \\quad , \\quad 0 \\le k < len',
    '$$',
    '',
    '<td>The shape satisfies the <a href="x.md" target="_blank">broadcast relationship</a> with updates.<br>The data type of each tensor is the same.</td>',
    '',
    '- 算子功能：实现兼容tf.compat.v1.scatter_min的功能，取值范围为self.dim()，调用obj.method()处理。',
    '',
    'Hello,World and Hello.World are wrong.',
    'This is an English sentence , with a stray space.',
  ].join('\n') + '\n');
  const ex = path.join(dir, 'inter', 'excess_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_space_checker.js'), md, ex]);
  const e = JSON.parse(fs.readFileSync(ex, 'utf8'));
  const pair = path.join(dir, 'inter', 'pair_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'pair_punctuation_checker.js'), md, pair]);
  const p = JSON.parse(fs.readFileSync(pair, 'utf8'));
  const miss = path.join(dir, 'inter', 'miss_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'miss_space_checker.js'), md, miss]);
  const m = JSON.parse(fs.readFileSync(miss, 'utf8'));
  const got = ['excess: ' + e.findings.map(f => f.line_number + ':' + f.description).join(' | '), 'pair: ' + p.findings.map(f => f.line_number + ':' + f.description).join(' | '), 'miss: ' + m.findings.map(f => f.line_number + ':' + f.snippet).join(' | ')].join(' || ');
  assert(e.findings.length === 1 && e.findings[0].line_number === '10', '多余空格应仅检出第 10 行 1 条，实际 ' + got);
  assert(p.findings.length === 0, '配对检查对公式块不应报出，实际 ' + got);
  assert(m.findings.length === 2 && m.findings.every(f => f.line_number === '9'), '缺少空格应仅检出第 9 行 2 条（Hello,World / Hello.World），实际 ' + got);
});

t('T24 pair/excess：正文中的比较运算符（<=、>）与绝对值竖线（|x|）不误报；占位符尖括号与真实连续标点不受影响', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '- 对角线满足-(m-1) <= diagonal <= (n-1)，其中(m,n)为输入的shape。',
    '<td>diagonal为0则输出为空Tensor；|diagonal|&gt;0时输出为(|diagonal|, |diagonal|)的全零矩阵。</td>',
    '<td>self 为空且 |diagonal| = 0 时输出 0 × 0；|diagonal| > 0 时输出全零方阵。</td>',
    '- 使用 <param> 与 <dtype> 占位符时应成对。',
    '- 正文中的 好!! 仍报。',
  ].join('\n') + '\n');
  const pair = path.join(dir, 'inter', 'pair_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'pair_punctuation_checker.js'), md, pair]);
  const p = JSON.parse(fs.readFileSync(pair, 'utf8'));
  const ex = path.join(dir, 'inter', 'excess_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_punctuation_checker.js'), md, ex]);
  const e = JSON.parse(fs.readFileSync(ex, 'utf8'));
  const got = 'pair: ' + p.findings.map(f => f.line_number + ':' + f.description).join(' | ') + ' || excess: ' + e.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(p.findings.length === 0, '比较运算符与占位符不应报配对问题，实际 ' + got);
  assert(e.findings.length === 1 && e.findings[0].line_number === '5', '多余标点应仅检出第 5 行 1 条，实际 ' + got);
});

t('T25 punct 争议符号：按 rules.md"公式内容与数学符号的消歧口径"逐层判定——数学写法不报、标点写法报出、歧义写法不报', (dir) => {
  // [说明, 行文本数组, 期望四项检查合计报出条数]
  const cases = [
    ['第 2 层：公式块', ['$$', 'a < b \\quad , \\quad |x|', '$$'], 0],
    ['第 2 层：行内公式', ['- 行内公式 $a < b$ 与 \\(c > d\\) 不检查。'], 0],
    ['第 3 层：比较运算符', ['- 取值满足 -(m-1) <= diagonal <= (n-1)，即 i<n。'], 0],
    ['第 3 层：绝对值竖线', ['- 输出为空Tensor；|diagonal|>0 时输出全零方阵，|对角线| 亦同。'], 0],
    ['第 3 层：成对占位符', ['- 使用 <param>、<dtype> 占位符时应成对。'], 0],
    ['第 4 层：白名单', ['- 模块路径 tf.compat.v1.scatter_min 不加点号空格。'], 0],
    ['第 5 层：歧义兜底', ['- 正文中的 > 孤立出现，与 a > b 同形。'], 0],
    ['占位符缺配对：报出', ['- 未闭合的占位符 <param 需要报出。'], 1],
    ['真实问题：连续标点', ['正文中的 好!! 仍报。'], 1],
  ];
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, cases.map(c => c[1].join('\n')).join('\n') + '\n', 'utf8');
  let total = 0;
  const detail = [];
  // 只统计涉及符号消歧的两个检查（成对配对、多余标点）；多余空格/缺少空格检查的"中英文之间不加空格"等规则与本用例无关
  for (const sc of ['pair_punctuation_checker', 'excess_punctuation_checker']) {
    const out = path.join(dir, 'inter', sc + '.json');
    runAllowFail(node, [path.join(SCRIPTS, sc + '.js'), md, out]);
    for (const f of JSON.parse(fs.readFileSync(out, 'utf8')).findings) { total++; detail.push(`${sc}@L${f.line_number}:${f.description}`); }
  }
  const expected = cases.reduce((s, c) => s + c[2], 0);
  assert(total === expected, `配对与多余标点两项检查合计应报出 ${expected} 条，实际 ${total} 条 [${detail.join(' | ')}]`);
});

t('T26 punct：HTML 实体（&quot; &lt; &gt;）是字面内容，其结尾分号不参与连续标点/缺少空格判定；真实问题仍检出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '<td>TP通信域名称（预留参数，当前版本不支持），默认值为&quot;&quot;。</td>',
    '<td>取值范围为 a &lt;= x &gt;= b。</td>',
    '<td>输出为 |x| &gt; 0 的全零矩阵。</td>',
    '正文中的 好!! 仍报。',
  ].join('\n') + '\n');
  const ex = path.join(dir, 'inter', 'excess_punctuation_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'excess_punctuation_checker.js'), md, ex]);
  const e = JSON.parse(fs.readFileSync(ex, 'utf8'));
  const miss = path.join(dir, 'inter', 'miss_space_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'miss_space_checker.js'), md, miss]);
  const m = JSON.parse(fs.readFileSync(miss, 'utf8'));
  const got = 'excess: ' + e.findings.map(f => f.line_number + ':' + f.description).join(' | ') + ' || miss: ' + m.findings.map(f => f.line_number + ':' + f.description).join(' | ');
  assert(e.findings.length === 1 && e.findings[0].line_number === '4', '多余标点应仅检出第 4 行 1 条，实际 ' + got);
  assert(m.findings.length === 0, '缺少空格对实体不应报出，实际 ' + got);
});

t('T27 mixed：结构串半角——括注内含行内代码（如（`[...,ceil(D/64),2]`，FLOAT8_E8M0））属混合内容不报；纯结构串（0，100）仍报出', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '- `output_mode=1`时仅输出`y_quant`（与`x`同形状，FLOAT8_E4M3FN）和`y_scale`（`[...,ceil(D/64),2]`，FLOAT8_E8M0）。',
    '- 取值范围为（0，100）。',
  ].join('\n') + '\n');
  const out = path.join(dir, 'inter', 'mixed_language_checker.json');
  runAllowFail(node, [path.join(SCRIPTS, 'mixed_language_checker.js'), md, out]);
  const e = JSON.parse(fs.readFileSync(out, 'utf8'));
  const hit = e.findings.filter(f => /结构串/.test(f.description));
  const got = hit.map(f => f.line_number + ':' + f.description).join(' | ') || '(无)';
  assert(hit.length === 1 && hit[0].line_number === '2', '结构串半角应仅检出第 2 行 1 条，实际 ' + hit.length + ' 条 ' + got);
});

t('T28 punct：行内代码里的未配对 <!-- 不是跨行注释起点（后续正文照常检查）；行中开启的真实跨行注释仍整段跳过', (dir) => {
  const md = path.join(dir, 'doc.md');
  fs.writeFileSync(md, [
    '注释以 `<!--` 开头，正文 a=1 要检查。',
    '',
    '此处开始注释 <!-- 跨行注释',
    '    注释内部 d=3 与括号 ( 不检查',
    '--> 注释结束',
    '注释结束后 e=4 要检查，好!! 要报。',
  ].join('\n') + '\n');
  const runOne = (name) => {
    const out = path.join(dir, 'inter', name + '.json');
    runAllowFail(node, [path.join(SCRIPTS, name + '.js'), md, out]);
    return JSON.parse(fs.readFileSync(out, 'utf8')).findings.map((f) => f.line_number + ':' + f.description.slice(0, 12)).join(' | ');
  };
  const miss = runOne('miss_space_checker');
  const pair = runOne('pair_punctuation_checker');
  const excess = runOne('excess_punctuation_checker');
  const missLines = miss ? miss.split(' | ').map((s) => s.split(':')[0]) : [];
  assert(missLines.includes('1') && missLines.includes('6') && !missLines.includes('3') && !missLines.includes('4'),
    '缺少空格检查应报出第 1、6 行且不报注释内的第 3、4 行，实际 ' + (miss || '(无)'));
  assert(pair === '', '配对检查不应有任何报出（行内代码中的 <!-- 与注释内的括号均不检查），实际 ' + (pair || '(无)'));
  assert(excess.startsWith('6:') && excess.indexOf('|') === -1, '多余标点应仅检出第 6 行 1 条，实际 ' + (excess || '(无)'));
});

console.log(`\nselftest 完成：${passed} 通过，${failed} 失败`);
process.exit(failed > 0 ? 1 : 0);
