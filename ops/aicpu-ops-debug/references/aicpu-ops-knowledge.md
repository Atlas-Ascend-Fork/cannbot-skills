# OPS AICPU 算子知识参考

> AICPU类型算子(运行在AI CPU上的算子)诊断知识。代码仓路径由调用方通过 source_path 传入。

## AICPU算子vs AICore算子

- AICore算子: 运行在AI Core上，使用AscendC核函数
- AICPU算子: 运行在AI CPU上，使用C++实现
- 引擎选择: OPS框架根据算子注册信息选择AICore或AICPU引擎
- 常见AICPU算子: 分支/循环/排序/字符串处理类算子

## 知识模块

| 知识文件 | 用途 |
|---------|------|
| references/knowledge/km_aclnn_aicpu_boundary.md | aclnn接口与AICPU边界 |
| references/knowledge/km_custom_aicpu_boundary.md | 自定义AICPU算子安装/加载 |
| references/knowledge/km_engine_selection.md | 引擎选择失败/unsupported |
| references/knowledge/km_constant_folding.md | 常量折叠问题 |
| references/knowledge/km_operator_performance.md | AICPU算子性能问题 |
| references/knowledge/km_operator_precision.md | AICPU算子精度问题 |

## 常见故障模式

1. **引擎选择失败**: unsupported → 检查算子注册信息/引擎配置
2. **AICPU算子超时**: E30008 → 检查算子执行逻辑/死循环
3. **自定义AICPU安装失败**: 包加载/验签失败 → 检查OPP包
4. **AICPU算子精度问题**: 输出不正确 → 检查C++实现逻辑
5. **AICPU算子性能问题**: 执行慢 → 检查DataDump/Profiling

## 边界判定

- AICPU算子执行失败 → 归OPS(AICPU类型算子)
- QueueSchedule调度异常 → 归CPU调度框架
- 自定义AICPU安装/加载失败 → 归OPS(自定义算子)
