#!/usr/bin/env node
// SPDX-License-Identifier: CANN-2.0
/**
 * Markdown文件名称与图片文件名称质量检查脚本（docs-filename-check）
 * 用于检查Markdown文档及图片文件名称的规范性和正确性
 *
 * 检查项（Markdown 文件）：中文字符、不允许的特殊字符、名称长度（>70 ASCII）、同目录重名（按去扩展名 Stem 判定）。
 *
 * 检查项（图片文件，png/jpg/jpeg/svg，依据《文档写作规范》"图片"）：
 * ① 检查 png/jpg/svg 格式的图片文件（.jpg 含 .jpeg 变体）
 * ② 图片文件需以英文字母命名，大小写字母均可，不允许出现中文字符
 * ③ 多个单词以下划线（_）或中划线（-）或数字连接
 * ④ 名称不宜过长，建议不超过 70 个字符
 * 例外：draw.io/Excalidraw 等绘图工具导出的双扩展名命名（如 xxx.drawio.svg、xxx.excalidraw.png、
 * xxx.mmd.svg、xxx.puml.png），其中的源工具标识（.drawio/.excalidraw/.mmd/.mermaid/.puml/.plantuml）
 * 不判定为非法字符；其余含 . 的文件名（如 my.image.svg）仍报。
 * 图片检查的两种来源：
 * - 文件目标（.md）：解析文档中的图片引用 ![alt](url) / ![alt](url "标题")，检查引用文件名（跳过代码块、
 *   行内代码与外部/数据 URL；引用行号计入结果）
 * - 目录目标：第一层物理图片文件扫描（与 .md 目录语义一致，仅第一层）
 *
 * 用法: node docs-filename-check.js <输入路径> [输出目录]
 *   输入路径: Markdown 文档、图片文件或包含它们的文件夹（绝对路径）
 *   输出目录: 检查结果存放目录（可选，默认 <本 skill 安装目录>/output/）
 *
 * 结果文件: <输出目录>/filename-markdown-check-result.json（运行前删除旧文件后重建；
 *           重名检查按脚本语义仅覆盖目标所在目录第一层的 .md 文件，多目标须各用独立输出目录）。
 *
 * 退出码：0 = 正常执行（含 0 问题）；1 = 参数缺失。
 */
"use strict";

const fs = require("fs");
const path = require("path");

// ---------- 常量 ----------
const RULE_INFO = {
  rule_item_name: "filename-check",
  rule_name: "Filename Check",
  rule_type: "规范性",
  rule_level: "提示",
};

// 图片文件命名检查（规则①~④，依据《文档写作规范》"图片"）
const IMAGE_RULE_INFO = {
  rule_item_name: "filename-check",
  rule_name: "Image Filename Check",
  rule_type: "规范性",
  rule_level: "提示",
};
const IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".svg"];
const IMAGE_NAME_MAX_LENGTH = 70;

// ---------- 工具函数 ----------
function isMarkdownFile(filePath) {
  return filePath.toLowerCase().endsWith(".md");
}

function isImageFile(filePath) {
  const lower = filePath.toLowerCase();
  return IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function getFilenameWithoutExtension(filePath) {
  const filename = path.basename(filePath);
  if (filename.toLowerCase().endsWith(".md")) {
    return filename.slice(0, -3);
  }
  return filename;
}

// 源工具双扩展名白名单：绘图工具导出图片的惯用命名（如 xxx.drawio.svg、xxx.excalidraw.png、
// xxx.mmd.svg、xxx.puml.png），源工具标识（.drawio/.excalidraw/.mmd/.mermaid/.puml/.plantuml）
// 属合法文件名组成部分，不判定为非法字符（见 docs-diagram-check 对 .drawio.svg 的支持口径）
const SOURCE_TOOL_SUFFIXES = [".drawio", ".excalidraw", ".mmd", ".mermaid", ".puml", ".plantuml"];

// 取文件名去扩展名的 stem（图片等任意扩展名）；
// 若剥离最后一级扩展名后剩余 stem 以源工具标识结尾（如 xxx.drawio.svg → xxx），再剥掉该后缀
function getStem(basename) {
  let stem = basename;
  const dot = stem.lastIndexOf(".");
  stem = dot > 0 ? stem.slice(0, dot) : stem;
  const lower = stem.toLowerCase();
  for (const suffix of SOURCE_TOOL_SUFFIXES) {
    if (lower.endsWith(suffix)) {
      stem = stem.slice(0, stem.length - suffix.length);
      break;
    }
  }
  return stem;
}

function makeIssue(basename, locationPath, description, suggestion) {
  return {
    rule_group: "通用规则",
    rule_item: RULE_INFO.rule_item_name,
    rule_type: RULE_INFO.rule_type,
    rule_name: RULE_INFO.rule_name,
    snippet: basename,
    description: description,
    rule_level: RULE_INFO.rule_level,
    file_name: basename,
    line_number: "",
    location: locationPath,
    suggestion: suggestion,
  };
}

// ---------- 图片文件命名检查 ----------
// 图片问题条目：.md 引用模式带引用行号（location 指向 .md 文件），目录物理扫描无行号（location 指向图片自身）
function makeImageIssue(basename, locationPath, lineNumber, snippet, description, suggestion) {
  const loc = lineNumber
    ? locationPath + ":" + lineNumber
    : locationPath;
  return {
    rule_group: "通用规则",
    rule_item: IMAGE_RULE_INFO.rule_item_name,
    rule_type: IMAGE_RULE_INFO.rule_type,
    rule_name: IMAGE_RULE_INFO.rule_name,
    snippet: snippet,
    description: description,
    rule_level: IMAGE_RULE_INFO.rule_level,
    file_name: basename,
    line_number: lineNumber ? String(lineNumber) : "",
    location: loc,
    suggestion: suggestion,
  };
}

// 检查图片文件名 stem：规则②中文字符、规则③特殊字符（应以下划线/中划线/数字连接）、规则④长度 ≤70
function checkImageStemRules(stem) {
  const problems = [];
  const chineseChars = stem.match(/[\u4e00-\u9fff]+/g);
  if (chineseChars) {
    problems.push({
      description:
        '图片文件名中包含"' + chineseChars.join("") + '"中文字符，图片需以英文字母命名（大小写均可）',
      suggestion: "建议将图片文件名修改为纯英文格式（英文字母、数字、下划线（_）或中划线（-）组合）",
    });
  } else if (!/^[a-zA-Z0-9_-]+$/.test(stem)) {
    const invalidChars = [];
    for (const char of stem) {
      if (!/[a-zA-Z0-9_-]/.test(char)) {
        invalidChars.push(char);
      }
    }
    if (invalidChars.length > 0) {
      problems.push({
        description:
          '图片文件名中包含不允许的字符"' + invalidChars.join("") + '"，多个单词应以下划线（_）或中划线（-）或数字连接',
        suggestion: "建议将图片文件名中的特殊字符替换为英文字母、数字、下划线（_）或中划线（-）",
      });
    }
  }
  if (stem.length > IMAGE_NAME_MAX_LENGTH) {
    problems.push({
      description:
        "图片文件名超过了" + IMAGE_NAME_MAX_LENGTH + "个字符（当前长度为" + stem.length + "），名称不宜过长",
      suggestion: "建议缩短图片文件名，使其不超过" + IMAGE_NAME_MAX_LENGTH + "个字符",
    });
  }
  return problems;
}

// 文件目标模式：解析 .md 中的图片引用并检查引用文件名
// 语法：![alt属性文本](图片地址) 或 ![alt属性文本](图片地址 "可选标题")
// 图片地址支持成对平衡括号（CommonMark 规范，如 my(1).svg），未闭合括号仍在第一个 ) 处结束
// 跳过代码块、行内代码与外部/数据 URL（外部图片命名不在本仓治理范围）
function checkImageReferences(mdFilePath) {
  const issues = [];
  const content = fs.readFileSync(mdFilePath, "utf8");
  const lines = content.split("\n");
  let inCodeBlock = false;
  lines.forEach((line, index) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      inCodeBlock = !inCodeBlock;
      return;
    }
    if (inCodeBlock) {
      return;
    }
    // 移除行内代码后再匹配图片引用
    const text = line.replace(/`[^`]*`/g, "");
    const re = /!\[([^\]]*)\]\(\s*((?:\([^)\s]*\)|[^()\s])+)(?:\s+"[^"]*")?\s*\)/g;
    let match;
    while ((match = re.exec(text)) !== null) {
      const url = match[2];
      if (/^(https?:|data:|ftp:)/i.test(url)) {
        continue;
      }
      const lower = url.toLowerCase();
      if (!IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
        continue;
      }
      // 去除查询参数/锚点后取引用文件名
      const cleanUrl = url.split("?")[0].split("#")[0];
      const basename = path.posix.basename(cleanUrl);
      const stem = getStem(basename);
      for (const p of checkImageStemRules(stem)) {
        issues.push(
          makeImageIssue(
            basename,
            mdFilePath.replace(/\\/g, "/"),
            index + 1,
            match[0],
            p.description,
            p.suggestion
          )
        );
      }
    }
  });
  return issues;
}

// 目录目标模式：第一层物理图片文件扫描（与 .md 目录语义一致，仅第一层）
function checkImageFilesInDirectory(directory) {
  const issues = [];
  for (const file of fs.readdirSync(directory)) {
    const filePath = path.join(directory, file);
    let st;
    try {
      st = fs.statSync(filePath);
    } catch {
      continue;
    }
    if (st.isFile() && isImageFile(filePath)) {
      const stem = getStem(file);
      for (const p of checkImageStemRules(stem)) {
        issues.push(
          makeImageIssue(
            file,
            filePath.replace(/\\/g, "/"),
            null,
            file,
            p.description,
            p.suggestion
          )
        );
      }
    }
  }
  return issues;
}

// ---------- 单项检查 ----------
// 文件名包含中文字符
function checkChineseCharacters(filenameWithoutExt, fullPath) {
  const chineseChars = filenameWithoutExt.match(/[\u4e00-\u9fff]+/g);
  if (chineseChars) {
    const chineseText = chineseChars.join("");
    const basename = filenameWithoutExt + ".md";
    return makeIssue(
      basename,
      fullPath.replace(/\\/g, "/"),
      '文件名称中包含"' + chineseText + '"中文字符',
      "建议将文件名称修改为纯英文格式"
    );
  }
  return null;
}

// 文件名包含不允许的特殊字符（存在中文问题时跳过）
function checkSpecialCharacters(filenameWithoutExt, fullPath) {
  if (/^[a-zA-Z0-9\-_&]+$/.test(filenameWithoutExt)) {
    return null;
  }
  const invalidChars = [];
  for (const char of filenameWithoutExt) {
    if (!/[a-zA-Z0-9\-_&]/.test(char) && !/[\u4e00-\u9fff]/.test(char)) {
      invalidChars.push(char);
    }
  }
  if (invalidChars.length === 0) {
    return null;
  }
  const invalidText = invalidChars.join("");
  const basename = filenameWithoutExt + ".md";
  return makeIssue(
    basename,
    fullPath.replace(/\\/g, "/"),
    '文件名称中包含不允许的特殊字符"' + invalidText + '"',
    "建议将文件名称中的特殊字符替换为英文字母、数字、英文中横线（-）、英文下划线（_）或&符号"
  );
}

// 文件名长度超过 70 个 ASCII 字符
function checkFilenameLength(filenameWithoutExt, fullPath) {
  let asciiCount = 0;
  for (const char of filenameWithoutExt) {
    if (char.charCodeAt(0) < 128) {
      asciiCount++;
    }
  }
  if (asciiCount <= 70) {
    return null;
  }
  const basename = filenameWithoutExt + ".md";
  return makeIssue(
    basename,
    fullPath.replace(/\\/g, "/"),
    "文件名称超过了70个ASCII字母/数字/符号，当前长度为" + asciiCount,
    "建议缩短文件名称，使其不超过70个ASCII字母/数字/符号"
  );
}

// 同目录第一层重名（按去扩展名 Stem 判定，扩展名大小写不同亦视为重名）
function checkDuplicateFilenames(directory) {
  const issues = [];
  const mdFiles = [];
  for (const file of fs.readdirSync(directory)) {
    const filePath = path.join(directory, file);
    let st;
    try {
      st = fs.statSync(filePath);
    } catch {
      continue;
    }
    if (st.isFile() && isMarkdownFile(filePath)) {
      mdFiles.push({
        full_path: filePath,
        filename: getFilenameWithoutExtension(filePath),
        basename: file,
      });
    }
  }
  const filenameCount = new Map();
  for (const mdFile of mdFiles) {
    if (!filenameCount.has(mdFile.filename)) {
      filenameCount.set(mdFile.filename, []);
    }
    filenameCount.get(mdFile.filename).push(mdFile);
  }
  for (const [filename, files] of filenameCount) {
    if (files.length > 1) {
      for (const fileInfo of files) {
        issues.push(
          makeIssue(
            fileInfo.basename,
            fileInfo.full_path.replace(/\\/g, "/"),
            '目录下存在重名文件"' + filename + '"',
            "建议修改文件名称，确保同一目录下不存在重名的markdown文件"
          )
        );
      }
    }
  }
  return issues;
}

// ---------- 组合检查 ----------
function checkSingleFile(filePath) {
  const issues = [];
  if (!isMarkdownFile(filePath)) {
    return issues;
  }
  const filenameWithoutExt = getFilenameWithoutExtension(filePath);

  const chineseIssue = checkChineseCharacters(filenameWithoutExt, filePath);
  if (chineseIssue) {
    issues.push(chineseIssue);
  } else {
    const specialIssue = checkSpecialCharacters(filenameWithoutExt, filePath);
    if (specialIssue) {
      issues.push(specialIssue);
    }
  }

  const lengthIssue = checkFilenameLength(filenameWithoutExt, filePath);
  if (lengthIssue) {
    issues.push(lengthIssue);
  }

  const duplicateIssues = checkDuplicateFilenames(path.dirname(filePath));
  for (const issue of duplicateIssues) {
    if (issue.file_name === filenameWithoutExt + ".md") {
      issues.push(issue);
    }
  }
  return issues;
}

function checkDirectory(directory) {
  const issues = [];
  const mdFiles = [];
  for (const file of fs.readdirSync(directory)) {
    const filePath = path.join(directory, file);
    let st;
    try {
      st = fs.statSync(filePath);
    } catch {
      continue;
    }
    if (st.isFile() && isMarkdownFile(filePath)) {
      mdFiles.push(filePath);
    }
  }
  for (const mdFile of mdFiles) {
    issues.push(...checkSingleFile(mdFile));
  }

  const duplicateIssues = checkDuplicateFilenames(directory);
  const existingFiles = new Set(issues.map((issue) => issue.file_name));
  for (const duplicateIssue of duplicateIssues) {
    if (!existingFiles.has(duplicateIssue.file_name)) {
      issues.push(duplicateIssue);
    }
  }
  return issues;
}

function run(inputPath) {
  let st = null;
  try {
    st = fs.statSync(inputPath);
  } catch {}
  if (st && st.isFile()) {
    const issues = checkSingleFile(inputPath);
    if (isMarkdownFile(inputPath)) {
      // 文件目标（.md）：追加图片引用名检查（hub 逐文件派发模式，无跨目标重复）
      issues.push(...checkImageReferences(inputPath));
    } else if (isImageFile(inputPath)) {
      // 单个图片文件目标：直接检查自身命名
      const basename = path.basename(inputPath);
      for (const p of checkImageStemRules(getStem(basename))) {
        issues.push(
          makeImageIssue(
            basename,
            inputPath.replace(/\\/g, "/"),
            null,
            basename,
            p.description,
            p.suggestion
          )
        );
      }
    }
    return issues;
  }
  if (st && st.isDirectory()) {
    const issues = checkDirectory(inputPath);
    // 目录目标：追加第一层物理图片文件扫描
    issues.push(...checkImageFilesInDirectory(inputPath));
    return issues;
  }
  console.log("错误：输入路径不存在 - " + inputPath);
  return [];
}

function saveResult(result, outputPath) {
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  // 与被替换的 python 版文本模式写盘行为保持一致：Windows 下行尾为 CRLF，其余平台 LF；
  // JSON 字符串内的换行已被转义，仅结构换行参与替换；结尾不带换行符。
  const eol = process.platform === "win32" ? "\r\n" : "\n";
  fs.writeFileSync(outputPath, JSON.stringify(result, null, 2).replace(/\n/g, eol), "utf8");
  console.log("检查结果已保存到: " + outputPath);
}

// ---------- 主流程 ----------
function main() {
  if (process.argv.length < 3) {
    console.log("使用方法: node docs-filename-check.js <输入路径> [输出路径]");
    console.log("输入路径可以是:");
    console.log("  - Markdown文档的绝对路径");
    console.log("  - 包含Markdown文档的文件夹绝对路径");
    console.log("输出路径（可选）:");
    console.log("  - 检查结果存放的绝对路径（文件夹）");
    console.log("  - 默认为项目根目录下的output文件夹");
    process.exit(1);
  }

  const inputPath = process.argv[2];
  let outputDir;
  if (process.argv.length >= 4) {
    outputDir = process.argv[3];
  } else {
    outputDir = path.join(path.resolve(__dirname, ".."), "output");
  }
  const resultFilePath = path.join(outputDir, "filename-markdown-check-result.json");

  if (fs.existsSync(resultFilePath)) {
    fs.rmSync(resultFilePath, { force: true });
    console.log("已删除旧的检查结果文件: " + resultFilePath);
  }

  const result = run(inputPath);

  if (result.length > 0) {
    console.log("发现 " + result.length + " 个问题:");
    for (const issue of result) {
      console.log("  - " + issue.file_name + ": " + issue.description);
    }
  } else {
    console.log("未发现问题");
  }

  saveResult(result, resultFilePath);
}

main();
