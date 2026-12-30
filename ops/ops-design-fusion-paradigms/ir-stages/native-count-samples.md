# 原生计数样例

ir_after_p0与ir_after_vf各9份CPU样例直接使用本地physical_p.py。每份IR旁有Agent编制的`*_count.json`及工具实际产生的`*_count_result.json`，计数输入使用原生字段，不从IR自动提取。

算子check读取当前IR和两份JSON，核已审核版本、调用 `physical_p.py` 复算 P（峰值）、峰值位置 `peak_step`、`trace` 和 `warnings`，并与原始结果对账；P0/P1打印来自实际结果。VF样例另读取冻结的P0输入、IR和机器结果，使用样例任务明确给定的tol=0验证预算，不重建P0决策。

工具目录可由BUFFER_ANALYSIS_DIR指定；仓内默认定位本工作流references/buffer-analysis。生产工作区使用派发提供的绝对路径。

```bash
BUFFER_ANALYSIS_DIR=/absolute/path/to/buffer-analysis \
  python3 ir_after_p0/check_ir_after_p0.py
BUFFER_ANALYSIS_DIR=/absolute/path/to/buffer-analysis \
  python3 ir_after_vf/check_ir_after_vf.py
```

## 名称与范围

- `add_cast` 是搬入与 Cast 的语义样例。它在 P₀、VF 两级均没有配套的原生计数 JSON，示例中的数值不能作为计数器实测结果。

- ub_x.0/ub_x.1等名称表示IR中已声明DB的实际成员，全部适用成员通过pinned计入并去重；只运行成员0不免除备用成员，也不补假写入。
- 普通归一化样例按一核3行给出有限见证。每行临时内容在该行搬出前闭合，gamma/beta等背景值保留真实未来消费者；上界由相同操作和固定实体集合给出，不把3行当作所有输入的数值验证。
- ReduceMean输入按同一核沿 A 轴切出的多个分片、沿 R（归约）轴切出的两个块描述累加；partial当轮消费，ub_sum跨轮读写，DB保留。原有CPU tiling仅用于这些样例控制流，不据此证明真实UB预算或R分核workspace已满足范式。
- GroupNorm的均值、方差等为(G,1)数组，明确申请为UB实体，按独立动作产生和消费；不能标作Python标量或仅凭尺寸排除计数。
- NumPy单API仿真的内部临时数组与VF寄存器值按实际语义处理。声明和原生模型须对照源码；固定的源码/输入hash只防旧输入被静默复用，不能证明任意新输入模型正确。

## 验证职责

- `GOLDEN`：用数值反例核验计算结果。
- `UB_COUNT`：比对重新计算的 UB 计数与冻结结果，以遗漏 DB 成员作为计数输入反例。
- `P1_BUDGET`：构造实际增加 UB 实体同时需求量的输入，检查预算约束。

完整 IR 的语义变换及所涉范式约束，仍按工作流的独立审核和正式检查要求核验。局部样例只验证上述行为。

这组样例的DB是其代码声明，不是Reduction范式默认要求。完整BinaryBase的主尾配对、缓存树、无DB及实际物理预算链路，见工作流_dev/native-json-chain-validation中的独立回放夹具；两类证据分别解释适用范围。
