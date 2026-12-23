# 方案无关的理论下界

固定硬件、输入域、数值契约和计时边界。逐项说明每个合法实现都必须完成的工作，以及硬件能提供的最高服务率。分核、模板、VF 和排程会随实现变化，相关估时由模型内评估承接。[指定方案的条件估时](candidate-timing.md)

1. 明确一般输入或限定值域、初始驻留和必须物化的输出。证明每个方向的最小字节量，已知别名按同一分配的字节区间取并集。包含未知掩码、稀疏访问或可消去的表达式时，仅计已有证明的部分。
2. 从所选硬件读取整机费率和时钟。每个独立资源的必要工作量除以其吞吐上界，允许最大程度重叠后取最强下界。HBM 全设备同向合计，读写可重叠时取两个方向服务时间的最大值。平台 INI 的 GB/s 用所选 GHz 换算成 B/周期。记录实际来源与资格。
3. 计算项需同时证明不可消去的运算量和覆盖全部合法执行单元的吞吐上限。首尾项需证明所有合法实现都经过该次序，且该段不能被其他工作覆盖。能证明的附推导，只能在某种实现中成立的交给候选评估。
4. 交付时先列实际解析的硬件配置名、时钟、整机速率和读写方向假设，再列周期、µs、输入与驻留条件、各项依据和未计价项。单次模型耗时和实测时间可在同一边界下与它对照。

## 可复算的边界估算

在用户项目目录运行以下命令，省略文件时读取标准输入。脚本给出边界服务的已证部分，保留未解析输出和缺少费率的存储层。`platform_ini` 可指定对应 SKU 的带宽来源。[估算脚本](../../scripts/lower_bound/estimate.py)

```bash
python -IB "$OPMODEL_SKILL_DIR/scripts/lower_bound/estimate.py" case.yaml
```

在一般稠密输入域上，脚本从化简后的输出追溯输入。转置、求和、最大值组成的单路链可穿过标量加零、减零、乘一、除一，以及一次逐元素 `exp` 或 `cast`。`sum(X + 0, axis=0)` 与 `sum(X, axis=0)` 的必读区间相同。加零和乘一也接受常数在左侧。直接作用于输入的加、减、乘和稠密收缩也可推导必读量。相消的依赖和零长度输入可免读，已知别名按实际字节区间取并集。未解析的输出见 `unresolved_outputs`，待证明的访问见 `unpriced`。

以下独立示例限定一般稠密输入和冷 HBM，所有查询、键和值都可能改变输出。`required_reads` 记录这三个输入须全量读取的语义证明。

```yaml
hardware: ascend_950PR
inputs:
  Q: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
  K: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
  V: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
required_reads: [Q, K, V]
outputs:
  O: {shape: [1, 8, 1024, 128], dtype: bf16, location: HBM}
formula: |
  S = einsum("bhqd,bhkd->bhqk", Q, K) / sqrt(128)
  E = exp(S - max(S, axis=-1, keepdims=True))
  U = einsum("bhqk,bhkd->bhqd", cast(E, "bf16"), V)
  O = cast(U / sum(E, axis=-1, keepdims=True), "bf16")
```

`lower_bound_cycles` 和 `lower_bound_us` 始终对应共同边界。`output_commit_lower_bound_cycles` 单列必交输出。输出应为独立物化区间。原地写回或仅需返回视图时，先明确实际提交契约。相同语义输入即使附带一个或多个候选，返回的下界和依据均相同。
