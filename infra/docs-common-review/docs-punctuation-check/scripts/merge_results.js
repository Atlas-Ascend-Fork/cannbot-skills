// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * merge_results.js — punctuation 检查结果合并器（fan-in）
 *
 * 单点写出最终结果文件 punctuation-check-result.json；对每个预期来源做
 * 文件系统事实核验（存在性 / 可解析 / status 信封），异常来源逐条告警、
 * 绝不静默丢弃；ok 来源的检出全部纳入最终结果。
 *
 * 判定口径（不依赖执行者自觉或对话上下文记忆）：
 * - 文件缺失        → 该来源未执行或崩溃（原子发布下"存在即完整"）
 * - JSON 解析失败   → 中间文件损坏
 * - status:"error" → 该来源显式失败（信封自带 error 描述）
 * - status:"ok"     → 正常，findings 参与合并（含空数组＝正常无检出）
 *
 * 来源说明（共 8 个）：
 * - llm_rules              LLM 规则检查（SKILL.md 步骤 2.1.7 ~ 2.1.12）
 * - mixed_language_verified 中英文标点混用二次校验后的采纳项（步骤 2.1.3.1）
 * - 其余 6 个为直写脚本各自的信封中间文件（步骤 2.1.1/2.1.2/2.1.4/2.1.5/2.1.6/2.1.8）
 * 注意：mixed_language_checker.json 是脚本的原始检出（仅供二次校验读取），
 * 不在本清单内——未经 LLM 校验采纳的条目不得进入最终结果。
 *
 * 用法: node merge_results.js <中间文件目录> <最终结果JSON绝对路径>
 * 退出码: 0 = 全部来源正常；2 = 存在异常来源（最终文件仍写出，含全部 ok 来源检出）
 */

// 预期产出方清单（固定顺序 = 最终结果顺序）
const EXPECTED_WORKERS = [
  'llm_rules',
  'mixed_language_verified',
  'excess_space_checker',
  'miss_space_checker',
  'excess_punctuation_checker',
  'pair_punctuation_checker',
  'path_checker',
  'unit_checker'
];

function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.log('使用方法: node merge_results.js <中间文件目录> <最终结果JSON绝对路径>');
    console.log('示例: node merge_results.js <中间目录>/intermediate <输出目录>/punctuation-check-result.json');
    process.exit(1);
  }

  const intermediateDir = path.resolve(path.normalize(args[0]));
  const finalPath = path.resolve(path.normalize(args[1]));

  if (intermediateDir.includes('..') || finalPath.includes('..')) {
    console.log('错误: 路径包含非法的目录遍历字符 ".."');
    process.exit(1);
  }
  if (!fs.existsSync(intermediateDir)) {
    console.log(`错误: 中间文件目录 ${intermediateDir} 不存在（各检查方尚未产出，请先执行检查步骤）`);
    process.exit(1);
  }

  const merged = [];
  const anomalies = [];
  const summary = [];

  for (const worker of EXPECTED_WORKERS) {
    // 双命名容错：优先 <worker>.json，缺失时兼容 <worker>.js.json（调用方按"脚本名.json"传参的习惯）
    let filePath = null;
    let usedAltName = false;
    for (const candidate of [worker + '.json', worker + '.js.json']) {
      const p = path.join(intermediateDir, candidate);
      if (fs.existsSync(p)) {
        filePath = p;
        usedAltName = candidate !== worker + '.json';
        break;
      }
    }

    if (filePath === null) {
      // 修复指引：列出目录中实际存在的 json 文件，辅助定位命名漂移
      const existing = fs.existsSync(intermediateDir)
        ? fs.readdirSync(intermediateDir).filter(f => f.endsWith('.json')).join(', ') || '（无任何 .json 文件）'
        : '（目录不可读）';
      anomalies.push(`${worker}: 中间文件缺失（未执行或崩溃；目录现有: ${existing}；期望文件名: ${worker}.json 或 ${worker}.js.json）`);
      continue;
    }
    if (usedAltName) {
      summary.push(`[命名提示] ${worker}: 命中备用名 ${path.basename(filePath)}（建议调用方统一传 ${worker}.json）`);
    }

    let payload;
    try {
      // 容错剥除 UTF-8 BOM（LLM 以 PowerShell Set-Content -Encoding UTF8 写入的文件常见）
      payload = JSON.parse(fs.readFileSync(filePath, 'utf8').replace(/^\uFEFF/, ''));
    } catch (e) {
      anomalies.push(`${worker}: 中间文件损坏（JSON 解析失败；常见原因：BOM/半途截断/非信封结构——可用 intermediate_writer 重写）`);
      continue;
    }

    if (!payload || typeof payload !== 'object' || typeof payload.status !== 'string') {
      anomalies.push(`${worker}: 中间文件结构非法（缺 status 信封）`);
      continue;
    }

    if (payload.status === 'error') {
      anomalies.push(`${worker}: 自报失败（${payload.error || '未提供错误信息'}）`);
      continue;
    }

    if (payload.status !== 'ok') {
      anomalies.push(`${worker}: 未知状态 "${payload.status}"`);
      continue;
    }

    const findings = Array.isArray(payload.findings) ? payload.findings : [];
    merged.push(...findings.filter(f => f && typeof f === 'object'));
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
    console.log(`合并完成：${merged.length} 条结果，${anomalies.length} 个来源异常——异常来源的结果未纳入最终文件，须向用户如实报告并排查`);
    process.exit(2);
  }
  console.log(`合并完成：${merged.length} 条结果，全部 ${EXPECTED_WORKERS.length} 个来源正常`);
}

main();
