# 分入口诊断指南

## 1. 确认入口与源码

GE 集成链可包含 AutofuseOptimize、Symbolic、Lowering、CanFuse、Schedule、Codegen；以实际版本调用链为准，不断言所有版本的顺序或失败回退行为一致。
Inductor 可直接调用 Autofuser，不必经过 GE Lowering/CanFuse。用 FX、AscIR 和生成代码追踪真实阶段，不补造 GE 图。

源码以用户指定、与运行包匹配的版本为准。graph-autofusion 仓的 `autofuse/` 为 AF 核心入口，优先检索 `optimize/`、`optimize/autoschedule/`、`codegen/` 及版本实际存在的 v35 路径。GE 的集成 wrapper 不等于 AF 核心；SuperKernel 即使同仓也独立定界。路径不存在就记录缺口，不回退到猜测目录。

## 2. 融合决策与 Brc-Reduce

- 对齐融合前后节点、边、shape、dtype 与属性，构建“输入节点 → 融合组 → 生成 kernel”映射，不仅统计节点数量。
- GE 路径检索 FusionStrategySolver、FusionDecider、CanFuseVertical/Horizontal 等实际符号及决策日志。区分能力限制、环检测、资源限制和错误拒绝；未融合不自动等于 bug。
- Broadcast+Reduce 检查广播轴、归约轴、保留维、数据类型转换和计算等价性，再检查访存及 tiling。
- Inductor 核对 FX 到 AscIR 的边界，特别是 output_code 中外调 aten 算子与 AF kernel 的输入输出。kernel 名称不能证明完整语义范围。

## 3. Schedule 与 tiling

1. 确认候选是否生成、是否被过滤、最终哪些候选进入评分，不能把“最终未选中”直接归因评分。
2. 用目标芯片实际容量核对 UB：队列槽位、共享组规则、缓冲倍数、临时空间、对齐和生命周期。不能把理论逻辑大小直接等同物理驻留。
3. 对齐 host 求解结果、tiling key、block_dim 与实际 kernel，检查动态维度和尾块边界。
4. 核数是否合理需要 shape、工作量和实际执行证据；不能仅凭耗时或等待时间判断。
5. 平台能力与最大输入数从目标版本源码/官方文档取证，不沿用旧平台数量表。

## 4. Codegen、加载与执行

- 从最早错误区分 AF 生成逻辑、AscendC 编译、动态库加载与设备执行。检查 stdout/stderr，避免只保留最后的通用失败。
- 检查生成 AscendC 的索引、类型转换、边界、同步及临时缓冲契约，并与图和 tiling 对齐。
- 对 AIC ERROR 检查输入合法性、实际加载库/缓存、编译器及 Runtime 配套。`autofuse_*` 或 `te_ascbackend_*` 只说明调查入口，不足以认定根因。
- 仿真只能证明其覆盖的行为；退出码正常不代表全部输出正确。检查子核异常、输出覆盖和数值误差。不得把 CPU 仿真称为真机性能验证。

## 5. 范围外问题转交

- **性能问题**：包括慢于基线、融合收益、profiling 热点、Block Dim/利用率优化和跨后端性能对比。交给 `ge-inductor-autofuse-analysis`；本 Skill 仅可提供功能路径是否成功所需的产物，不解释性能差异。
- **精度问题**：包括结果不一致、误差、NaN/Inf、容差和数值稳定性。交给精度诊断 Skill；本 Skill 仅可确认是否存在功能执行失败、错误输出或编译/加载链路异常，不判定数值误差根因。
- **功能与精度边界**：如果用户报告“融合后结果错误”，先转精度 Skill；只有报告明确为编译失败、kernel 未加载、执行异常或图/生成代码功能路径断裂时，才由本 Skill 处理。
- **功能与性能边界**：如果用户报告“融合后变慢但功能正确”，转性能 Skill；只有报告融合未发生、错误回退、生成/加载/执行失败时，才由本 Skill 处理。

冻结原始用例、输入、断言和验收标准；本 Skill 不修改它们来消除失败。
