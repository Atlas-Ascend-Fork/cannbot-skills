# Debug CPU Schedule 输入输出格式

## 输入

| 参数 | 类型 | 必选 | 说明 |
|------|------|------|------|
| problem_info_md | string | 是 | 问题原始信息集合MD文档路径 |
| log_path | string | 是 | 日志文件所在路径（从MD文档提取） |
| first_error | object | 否 | 首报错信息（含timestamp, error_message, source_file, line_number） |
| source_path | string | 是 | CANN代码仓根路径（从MD文档提取） |

## 输出

### JSON格式

```json
{
  "skill_name": "cpu-schedule-debugger",
  "matched": true,
  "confidence": "高",
  "root_cause_component": "AICPU",
  "analysis": "问题描述",
  "evidence": [
    "时间戳 日志内容 (来源文件:行号)"
  ],
  "recommendations": [
    "修复建议"
  ]
}
```

### 必需字段

| 字段 | 类型 | 必选 | 说明 |
|------|------|------|------|
| skill_name | string | 是 | 固定为 "cpu-schedule-debugger" |
| matched | boolean | 是 | 问题是否由调度框架引起 |
| confidence | string | 是 | 高/中/低 |
| root_cause_component | string | 是 | matched=true时为"AICPU" |
| analysis | string | 是 | 详细分析内容 |
| evidence | string[] | 是 | 日志证据列表 |
| recommendations | string[] | 条件 | matched=false时必需 |
