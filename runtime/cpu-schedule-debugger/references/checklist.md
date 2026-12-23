# Debug CPU Schedule 检查清单

## 阶段1：问题确认与信息收集

- [ ] 日志路径存在且可读
- [ ] 确认组件标识类型：日志中存在 `[TDT]`(Host+Device TSD模块) 或 `[CCECPU]`(Device侧调度框架) 标识的ERROR行
- [ ] 提取到首报错信息（时间戳、错误码E3xxxx/EM9xxx、来源文件:行号）
- [ ] 确认环境信息完整（芯片型号、CANN版本、设备验签配置）
- [ ] `[TSCH]` 标识仅作为辅助参考，不作为诊断证据

## 阶段2：问题类型识别

- [ ] 通过关键词匹配确认问题为调度框架类
- [ ] 识别具体问题类型（初始化/超时/资源/策略/包加载验签/队列调度）
- [ ] 提取相关错误日志（至少2条）
- [ ] 问题类型与关键词匹配表一致

## 阶段3：根因定位与代码分析

- [ ] 代码仓路径可访问性检查
- [ ] 按两轮搜索策略搜索代码（主路径→兜底路径）
- [ ] 定位到具体代码文件和行号
- [ ] 提取问题代码片段
- [ ] 分析错误触发条件
- [ ] 代码仓不可用时已标注并降低置信度

## 阶段4：定位结论输出与保存

- [ ] JSON 文件已生成
- [ ] 包含所有必需字段（skill_name, matched, confidence, root_cause_component, analysis, evidence）
- [ ] matched=true 时 root_cause_component 为 "AICPU"
- [ ] matched=false 时包含 recommendations 字段
- [ ] evidence 数组非空且每条包含来源信息
- [ ] confidence 为 高/中/低 三档之一

## 阶段5：结果检查与验证

- [ ] JSON 语法正确性验证通过
- [ ] 所有必需字段类型正确
- [ ] evidence 条目格式符合要求
- [ ] confidence 与证据充分性一致
- [ ] 最终结论与证据链一致
