#!/usr/bin/env node
// SPDX-License-Identifier: CANN-2.0
/**
 * docs-aclnn-api-review「API 参数用语不规范」规则候选收集脚本
 *
 * 用途：对待检 aclnn 文档做确定性关键词全量扫描，收集 `默认 / 缺省 / None / 麒麟 / Kirin /
 *      GE图 / 图模式 / 算子原型 / ACL Graph / aclGraph / default` 的全部命中行（**全部大小写不敏感**，
 *      ACL Graph 覆盖带空格与驼峰两种拼写），供 LLM 逐条做语义判定（禁用词直接违规；
 *      `默认`/`缺省` 是否为参数取值的默认说明）。脚本只负责"收集"，不负责"判定"——
 *      语义判定标准见 references/aclnn-rules-1.md 的「API 参数用语不规范」节。
 *
 * 用法：node scan_usage_terms.js <待检文档路径>
 * 输出：stdout 输出 JSON：
 *      { "doc": "<路径>", "total": <命中行数>,
 *        "hits": [ { "line": <行号>, "section": "<所属最近标题>", "keywords": [...], "context": "<该行内容>" } ] }
 *      文件不存在/不可读时向 stderr 输出错误并以非 0 退出码结束。
 */
'use strict';

// 全部候选词统一「大小写不敏感」命中（none/NONE/kirin/ACL GRAPH 等均入候选）；
// ACL Graph 覆盖带空格（acl graph）与驼峰/无空格（aclgraph）两种拼写；default 为默认/缺省的英文变体
const KEYWORDS_CI = [
  '默认', '缺省', '麒麟', 'GE图', '图模式', '算子原型',
  'none', 'kirin', 'default',
  'acl graph', 'aclgraph',
];

function main() {
  const args = process.argv.slice(2);
  if (args.length < 1) {
    process.stderr.write('用法: node scan_usage_terms.js <待检文档路径>\n');
    process.exit(2);
  }
  const docPath = args[0];
  const fs = require('fs');
  let content;
  try {
    content = fs.readFileSync(docPath, 'utf8');
  } catch (err) {
    process.stderr.write(`无法读取文档: ${docPath} (${err.message})\n`);
    process.exit(1);
  }

  const hits = [];
  const lines = content.split(/\r?\n/);
  let section = '';
  lines.forEach((raw, idx) => {
    const line = idx + 1;
    const heading = raw.match(/^\s{0,3}#{1,6}\s+(.*?)\s*$/);
    if (heading) {
      section = heading[1];
      return; // 标题行本身不作为候选
    }
    const matched = new Set();
    for (const kw of KEYWORDS_CI) {
      if (new RegExp(kw, 'i').test(raw)) matched.add(kw);
    }
    if (matched.size > 0) {
      hits.push({ line, section, keywords: [...matched], context: raw.trim() });
    }
  });

  process.stdout.write(JSON.stringify({ doc: docPath, total: hits.length, hits }, null, 2) + '\n');
}

main();
