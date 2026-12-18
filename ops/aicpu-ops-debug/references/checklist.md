# Debug OPS AICPU 检查清单

## 阶段1：问题确认与信息收集

- [ ] 日志路径存在且可读
- [ ] 确认组件标识：`debug/device-*/` 中存在 `[AICPU]` 标识的ERROR行（算子根因）
- [ ] 提取到首报错信息（时间戳、源文件:行号、错误消息、算子名称）
- [ ] 确认算子名称（从 `[AICPU]` 行源文件名或 `[RUNTIME]` 行kernelName获取）

## 阶段2：问题类型识别

- [ ] 通过关键词匹配确认问题为 AICPU 算子类
- [ ] 识别具体问题类型（加载/执行/超时/精度/注册/性能劣化）
- [ ] 提取相关错误日志（至少2条）
- [ ] 按问题类型查阅对应先验知识地图

## 阶段2.5：AICPU 性能劣化专项分析（仅性能劣化场景）

- [ ] profiling 数据路径存在且可读
- [ ] 从 `op_summary.csv` 或 `op_statistic.csv` 确认目标算子的 Task Type/Core Type
- [ ] 确认目标算子为 `AI_CPU`，排除 `AI_CORE` 和 `AI_VECTOR_CORE`
- [ ] 从 `aicpu.csv` 提取 Compute_time、Memcpy_time 等量化数据
- [ ] 隔离硬件、软件版本和数据规格变量
- [ ] 查阅 `km_operator_performance.md` 和 `profiling_analysis.md`
- [ ] 给出量化劣化倍数及有证据支持的根因方向

## 阶段3：根因定位与代码分析

- [ ] 代码仓路径可访问性检查
- [ ] 按两轮搜索策略搜索算子代码（主路径→兜底路径）
- [ ] 定位到具体代码文件和行号
- [ ] 提取问题代码片段
- [ ] 分析错误触发条件
- [ ] 代码仓不可用时已标注并降低置信度

## 阶段4：定位结论输出与保存

- [ ] JSON 文件已生成
- [ ] 包含所有必需字段
- [ ] matched=true 时 root_cause_component 为 "AICPU"
- [ ] matched=false 时包含 recommendations 字段
- [ ] evidence 数组非空且每条包含来源信息
- [ ] 性能劣化场景包含 degradation_metrics 字段

## 阶段5：结果检查与验证

- [ ] JSON 语法正确性验证通过
- [ ] 所有必需字段类型正确
- [ ] evidence 条目格式符合要求
- [ ] 最终结论与证据链一致
