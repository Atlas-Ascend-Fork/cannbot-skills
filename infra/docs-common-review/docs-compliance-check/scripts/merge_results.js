// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * merge_results.js — compliance 检查结果合并器（fan-in）
 *
 * 单点写出最终结果文件 compliance-check-result.json；对每个预期来源做
 * 文件系统事实核验（存在性 / 可解析 / status 信封），异常来源逐条告警、
 * 绝不静默丢弃；ok 来源的检出全部纳入最终结果。
 *
 * 判定口径（不依赖执行者自觉或对话上下文记忆）：
 * - 文件缺失        → 该脚本未执行或崩溃（原子发布下"存在即完整"）
 * - JSON 解析失败   → 中间文件损坏
 * - status:"error" → 脚本显式失败（信封自带 error 描述）
 * - status:"ok"     → 正常，findings 参与合并（含空数组＝正常无检出）
 * - --skip 声明     → 合法跳过（用户参数 --skip-tag/--skip-encoding 或内容模式），
 *                     在摘要中记"已跳过"，不计异常；未声明而缺失的仍按异常告警
 * - 两段式来源回退  → code_lint 的候选文件（<中间目录>/code_lint_check_result.json）经 LLM 复核后由
 *                     intermediate/code_lint.json 进入合并；复核信封缺失/损坏/自报失败时，回退为按候选
 *                     文件全量纳入（未经复核）并在摘要中标注——宁多报不丢失脚本检出
 *
 * 用法: node merge_results.js <中间文件目录> <最终结果JSON绝对路径> [--skip w1,w2]
 * 退出码: 0 = 全部来源正常（含合法跳过）；2 = 存在异常来源（最终文件仍写出，含全部 ok 来源检出）
 */

// 预期产出方清单（固定顺序 = 最终结果顺序）
const EXPECTED_WORKERS = [
  'llm_rules',
  'tag_checker',
  'encoding_format_checker',
  'prohibited_words_checker',
  'table_checker',
  'section_checker',
  'formula_checker',
  'caption_num_checker',
  'code_lint',
  'product_model_naming_checker',
  'product_delta_checker'
];

function main() {
  const rawArgs = process.argv.slice(2);

  // 解析 --skip（合法跳过清单：用户参数或内容模式跳过的脚本名，逗号分隔）
  let skipList = [];
  const skipIdx = rawArgs.indexOf('--skip');
  if (skipIdx !== -1) {
    const val = rawArgs[skipIdx + 1];
    if (!val || val.startsWith('--')) {
      console.log('使用方法: node merge_results.js <中间文件目录> <最终结果JSON绝对路径> [--skip w1,w2]');
      console.log('示例: node merge_results.js <中间目录>/intermediate '
        + '<输出目录>/compliance-check-result.json --skip tag_checker,section_checker');
      process.exit(1);
    }
    skipList = val.split(',').map(s => s.trim()).filter(Boolean);
    rawArgs.splice(skipIdx, 2);
  }

  if (rawArgs.length < 2) {
    console.log('使用方法: node merge_results.js <中间文件目录> <最终结果JSON绝对路径> [--skip w1,w2]');
    console.log('示例: node merge_results.js <中间目录>/intermediate <输出目录>/compliance-check-result.json');
    process.exit(1);
  }

  const intermediateDir = path.resolve(path.normalize(rawArgs[0]));
  const finalPath = path.resolve(path.normalize(rawArgs[1]));

  if (intermediateDir.includes('..') || finalPath.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }

  const unknownSkips = skipList.filter(w => !EXPECTED_WORKERS.includes(w));
  if (unknownSkips.length > 0) {
    console.log(`错误: --skip 含未知来源名: ${unknownSkips.join(', ')}`);
    console.log(`合法来源名: ${EXPECTED_WORKERS.join(', ')}`);
    process.exit(1);
  }

  if (!fs.existsSync(intermediateDir)) {
    console.log(`错误: 中间文件目录 ${intermediateDir} 不存在（各检查方尚未产出，请先执行检查步骤）`);
    process.exit(1);
  }

  const merged = [];
  const anomalies = [];
  const summary = [];

  // 两段式来源的候选文件：复核信封异常时回退为候选全量纳入（未经复核），不静默丢失脚本检出
  const CANDIDATE_FILES = {
    code_lint: path.join(intermediateDir, '..', 'code_lint_check_result.json')
  };

  // 统一 11 字段；code_lint 候选附带的 rule / review_required 仅供复核使用，不进入最终结果
  const RESULT_FIELDS = [
    'rule_group', 'rule_item', 'rule_type', 'rule_name', 'snippet', 'description',
    'rule_level', 'file_name', 'line_number', 'location', 'suggestion'
  ];
  const toResult = (worker, f) => {
    if (worker !== 'code_lint') {
      return f;
    }
    const o = {};
    for (const k of RESULT_FIELDS) {
      if (f[k] !== undefined) {
        o[k] = f[k];
      }
    }
    return o;
  };

  const fail = (worker, msg) => {
    const candidatePath = CANDIDATE_FILES[worker];
    let n = 0;
    if (candidatePath && fs.existsSync(candidatePath)) {
      try {
        const c = JSON.parse(fs.readFileSync(candidatePath, 'utf8').replace(/^\uFEFF/, ''));
        if (c && c.status === 'ok' && Array.isArray(c.findings)) {
          const kept = c.findings.filter(f => f && typeof f === 'object').map(f => toResult(worker, f));
          merged.push(...kept);
          n = kept.length;
        }
      } catch (e) {
        // 候选文件损坏 → 无可回退的候选
      }
    }
    if (n > 0) {
      summary.push(`${worker}: ${n} 条（按脚本候选全量纳入，未经复核）`);
      anomalies.push(`${msg}——已按脚本候选全量纳入 ${n} 条（未经复核）`);
    } else {
      anomalies.push(msg);
    }
  };

  for (const worker of EXPECTED_WORKERS) {
    if (skipList.includes(worker)) {
      summary.push(`${worker}: 已跳过（用户参数或内容模式）`);
      continue;
    }

    const filePath = path.join(intermediateDir, worker + '.json');

    if (!fs.existsSync(filePath)) {
      fail(worker, `${worker}: 中间文件缺失（未执行或崩溃）`);
      continue;
    }

    let payload;
    try {
      // 容错剥离 UTF-8 BOM（LLM/编辑器写入 llm_rules.json 等中间文件时可能携带）
      payload = JSON.parse(fs.readFileSync(filePath, 'utf8').replace(/^\uFEFF/, ''));
    } catch (e) {
      fail(worker, `${worker}: 中间文件损坏（JSON 解析失败）`);
      continue;
    }

    if (!payload || typeof payload !== 'object' || typeof payload.status !== 'string') {
      fail(worker, `${worker}: 中间文件结构非法（缺 status 信封）`);
      continue;
    }

    if (payload.status === 'error') {
      fail(worker, `${worker}: 自报失败（${payload.error || '未提供错误信息'}）`);
      continue;
    }

    if (payload.status !== 'ok') {
      fail(worker, `${worker}: 未知状态 "${payload.status}"`);
      continue;
    }

    const findings = Array.isArray(payload.findings) ? payload.findings : [];
    merged.push(...findings.filter(f => f && typeof f === 'object').map(f => toResult(worker, f)));
    summary.push(`${worker}: ${findings.length} 条`);
  }

  // 原子写出最终结果（单点写出）
  const parentDir = path.dirname(finalPath);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }
  const tmpPath = finalPath + '.tmp';
  fs.writeFileSync(tmpPath, JSON.stringify(merged, null, 2), 'utf8');
  fs.renameSync(tmpPath, finalPath);

  // 合并摘要（异常感知的唯一权威输出）
  console.log('===== 合并摘要 =====');
  summary.forEach(s => console.log('  ' + s));
  if (anomalies.length > 0) {
    console.log('===== 异常来源 =====');
    anomalies.forEach(a => console.log('  [警告] ' + a));
    console.log(`合并完成：${merged.length} 条结果，${anomalies.length} 个来源异常——异常来源须向用户如实报告并排查`
      + `（摘要标注"按脚本候选全量纳入"的来源为未经复核的脚本候选）`);
    process.exit(2);
  }
  console.log(`合并完成：${merged.length} 条结果，全部 ${EXPECTED_WORKERS.length - skipList.length} 个来源正常`
    + `（${skipList.length} 个已跳过）`);
}

main();
