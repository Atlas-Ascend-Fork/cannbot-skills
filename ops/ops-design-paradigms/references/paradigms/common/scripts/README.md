# RegBase Buffer 校验脚本

本目录从 cannbot-skills 提交 d0f97ba2 的 ascendc-regbase-best-practice 适配而来，承接 PR #1415 的三脚本实现；原有三脚本算法保持原样，随 ops-design-paradigms 独立安装，不依赖旧 Skill 或兄弟仓库。

执行责任、阶段覆盖与失败判据见 [设计校验契约](../regbase-design-validation.md)，VF 段边界见 [C1–C9、C1′、C10](../vf-split-fusion-rules.md)。模型决定调度、融合、独占与分支约束，allocate 生成映射，physical_p 验证物理流。

| 脚本 | 输入 | 输出 |
|---|---|---|
| design_evidence.py | stdin 的 case/dag/alloc；或 --verify 文档路径 | 内存调用三脚本，stdout 完整证据块；只读复算退出码 0/1/2/3，见设计校验契约 |
| liveness.py | steps 中的 inputs/outputs、pinned、excluded、exclusive_branches | 给定调度的 L、P_baseline、trace（--json） |
| allocate.py | SSA tensor 级 steps（id/op/reads/writes）、pinned、exclusive_branches、顶层 inputs/outputs | 槽位映射；--out 输出 B 名物理流 |
| physical_p.py | B 名 steps（id/op/reads/writes）、pinned、exclusive_branches、顶层 inputs/outputs | P、peak_step、warnings、lower_bound_check、trace（--json） |

输入格式参见 [example-dag.json](example-dag.json)、[example-alloc.json](example-alloc.json) 与 [example-flow.json](example-flow.json)。这些例子用于工具自检，不是当前算子的证据。脚本不验证数学语义或调度本身是否正确；输入必须由设计与评审确认。

只允许写设计文档的任务必须使用 `python3 -B design_evidence.py` 的内存模式及 `--verify`，完整命令见 [设计校验契约](../regbase-design-validation.md)。无需额外 JSON 文件或临时目录。

允许额外文件时，在本目录运行最小示例（结果写到自行指定的临时目录）：

```bash
python3 liveness.py --demo
python3 allocate.py --demo
python3 physical_p.py --demo
python3 liveness.py example-dag.json --pinned mu --json
python3 allocate.py example-alloc.json --out /tmp/regbase-example-flow.json
python3 physical_p.py /tmp/regbase-example-flow.json --json
```

配槽示例 P=3、峰值 S4。pinned 中流写入仅计一次；互斥分支按变体保持公共步骤原有顺序，取各变体峰值最大值。SSA 层的跨分支覆写安全性由 allocate 检查，physical_p 仅看到 B 名，不能恢复 tensor 身份；必须消费分配器输出，不能另行手写流冒充配槽结果。

基线与融合流采用不同表示：liveness 的未融合 dag 保留数学中间节点，allocate 的 reads/writes 仅去掉纯寄存器中间值，VF 内 UB 交接仍建模。C10 成本表单独记录 UB 读写字节、动态 VF 调用次数和同步/资源差异；这些指标不由三脚本自动计算。同一 VF 不等于没有 UB 流量。
