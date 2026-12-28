// SPDX-License-Identifier: CANN-2.0
const fs = require('fs');
const path = require('path');

/**
 * 中间结果写出器（单写者＋状态信封＋原子发布）
 *
 * 约定：每个检查脚本只写自己名下的中间文件（调用方传专属路径），禁止写其他文件。
 * 信封格式：{ "status": "ok" | "error", "worker": "<脚本名>", "findings": [...], "error": null | "..." }
 * 原子发布：先写 .tmp 再 rename —— 文件存在即完整，缺失即未完成（崩溃/未执行）。
 * 零检出也必须写 ok + findings:[]，与"未执行"明确区分；合并器（merge_results.js）
 * 基于文件系统事实判定各来源异常，不依赖执行者自觉或对话上下文记忆。
 *
 * 家族同构副本（docs-punctuation-check / docs-compliance-check / docs-basic-aicheck 三份保持一致）；含 appendOk：
 * 累积语义——读取已有信封的 findings 与本次结果合并后原子写出，兼容"逐文件/分批
 * 多次调用同一脚本"的执行模式（单次调用传目录时同样正确，从空信封起步）。
 */

function writeEnvelope(jsonPath, envelope) {
  const target = path.resolve(jsonPath);
  const parentDir = path.dirname(target);
  if (!fs.existsSync(parentDir)) {
    fs.mkdirSync(parentDir, { recursive: true });
  }
  const tmpPath = target + '.tmp';
  fs.writeFileSync(tmpPath, JSON.stringify(envelope, null, 2), 'utf8');
  fs.renameSync(tmpPath, target);
}

/**
 * 写成功信封：status=ok + 检出数组（可为空数组）
 * @param {string} jsonPath  本脚本专属中间文件路径
 * @param {string} worker    脚本名（与中间文件名一致）
 * @param {Array}  findings  检出结果数组（统一 11 字段结构；零检出传 []）
 */
function writeOk(jsonPath, worker, findings) {
  writeEnvelope(jsonPath, {
    status: 'ok',
    worker: worker,
    findings: Array.isArray(findings) ? findings : [],
    error: null
  });
}

/**
 * 累积写成功信封：读取已有信封 findings 与本次结果合并后原子写出
 * 供逐文件/分批多次调用的脚本使用；已有文件缺失/损坏/非 ok 信封时从空数组起步
 * （数据准备步骤会清理历史中间文件，正常起点为不存在）。
 * @param {string} jsonPath  本脚本专属中间文件路径
 * @param {string} worker    脚本名（与中间文件名一致）
 * @param {Array}  findings  本次调用检出的结果数组（零检出传 []）
 */
function appendOk(jsonPath, worker, findings) {
  const incoming = Array.isArray(findings) ? findings : [];
  let existing = [];
  try {
    const prev = JSON.parse(fs.readFileSync(path.resolve(jsonPath), 'utf8'));
    if (prev && typeof prev === 'object' && prev.status === 'ok' && Array.isArray(prev.findings)) {
      existing = prev.findings;
    }
  } catch (e) {
    // 文件不存在 / 为空 / 损坏 / 非信封结构 → 从空数组起步
  }
  writeOk(jsonPath, worker, existing.concat(incoming));
}

/**
 * 写失败信封：status=error + 错误信息（脚本显式失败时调用，供合并器感知）
 * @param {string} jsonPath  本脚本专属中间文件路径
 * @param {string} worker    脚本名
 * @param {string} message   失败原因
 */
function writeError(jsonPath, worker, message) {
  writeEnvelope(jsonPath, {
    status: 'error',
    worker: worker,
    findings: [],
    error: String(message || '未知错误')
  });
}

/**
 * CLI 入口：供 LLM（或任何执行者）以一行命令写信封，替代手工编辑/echo/Set-Content
 * （消灭手写信封的 BOM/格式/字段名错误——合并器对损坏信封的感知成本远高于一次 CLI 调用）
 *
 * 用法:
 *   node intermediate_writer.js <信封文件路径> <worker> ok empty          写零检出 ok 信封（findings: []）
 *   node intermediate_writer.js <信封文件路径> <worker> ok @<findings文件>  从 JSON 文件读检出数组写 ok 信封
 *   node intermediate_writer.js <信封文件路径> <worker> ok '<JSON数组>'    直接传检出数组字符串
 *   node intermediate_writer.js <信封文件路径> <worker> error '<原因>'      写 error 信封
 */
function main() {
  const args = process.argv.slice(2);
  if (args.length < 3) {
    console.log('用法: node intermediate_writer.js <信封文件路径> <worker> ok empty|@<findings文件>|<JSON数组>');
    console.log('      node intermediate_writer.js <信封文件路径> <worker> error <原因>');
    console.log('示例: node intermediate_writer.js ./intermediate/llm_rules.json llm_rules ok empty');
    console.log('示例: node intermediate_writer.js ./intermediate/llm_rules.json llm_rules ok @findings.json');
    process.exit(1);
  }
  const [target, worker, mode] = args;
  const payload = args.slice(3).join(' ');

  if (mode === 'ok') {
    let findings = [];
    if (payload && payload !== 'empty') {
      if (payload.startsWith('@')) {
        try {
          // 容错剥除 UTF-8 BOM
          findings = JSON.parse(fs.readFileSync(payload.slice(1), 'utf8').replace(/^\uFEFF/, ''));
        } catch (e) {
          console.log(`错误: findings 文件 ${payload.slice(1)} 读取或解析失败: ${e.message}`);
          process.exit(1);
        }
      } else {
        try {
          findings = JSON.parse(payload);
        } catch (e) {
          console.log(`错误: findings JSON 解析失败: ${e.message}（建议将检出先写入文件再用 @文件 形式传入）`);
          process.exit(1);
        }
      }
    }
    if (!Array.isArray(findings)) {
      console.log('错误: findings 必须是 JSON 数组');
      process.exit(1);
    }
    writeOk(target, worker, findings);
    console.log(`信封已写入: ${target}（worker=${worker}, status=ok, findings=${findings.length} 条）`);
    return;
  }

  if (mode === 'error') {
    writeError(target, worker, payload || '未知错误');
    console.log(`信封已写入: ${target}（worker=${worker}, status=error）`);
    return;
  }

  console.log(`错误: 未知模式 "${mode}"（支持 ok / error）`);
  process.exit(1);
}

if (require.main === module) {
  main();
}

module.exports = { writeOk, appendOk, writeError };
