# 通过 opmodel 评估静态布局

已有 opmodel 环境时复用 `accel_model.app.cli.buffer_layout`。950 的硬件地址编码、版本化清单和输出字段按本次 wheel 与硬件配置核对。

- **已有 DAG**：用实际 case 构造槽和依赖，必要时用 `--constraints` 补充端口、访问几何、视图范围和行距。对物理程序可以用 `--group` 指定核组。
- **独立 manifest**：直接描述物理空间、槽、事件和带相位的访问窗口。当前 v3 支持 `ascend_950PR` 和 `ascend_950DT`。给每个请求绑定角色、槽／视图及字节偏移、宽度和步长。用 `after` 或 `after_read` 表达真实依赖，按实际执行次数设置窗口权重。UB 按实际 AIV 实例分开，多个 AIV 共用地址表时在各窗口选实际端口。已知同拍与仅可能重叠分别声明，并记录未知的访问与仲裁规则。

```bash
python -m accel_model.app.cli.buffer_layout "$OP_DIR" --case "$CASE_YAML" --output "$OUT_DIR/layout.json"
python -m accel_model.app.cli.buffer_layout --manifest "$MANIFEST" --output "$OUT_DIR/layout.json"
```

两条命令可独立使用。小空间可提高 `--max-states` 覆盖全部合法候选，已安装 Z3 时可选 `--prove` 做严格更优查询。先读 `coverage.gaps` 和 `search`，再看 `baseline`、`selected`、`slots`。用 `space_results.<地址表>.window_comparison` 对照同一窗口和相位。按报告的物理地址表解释最坏窗口冲突数、加权冲突数、占用上界及移动槽数。预算耗尽时交付已找到的解与覆盖范围。`search.proven_for_windows` 和 `search.proven_for_case` 分别说明窗口范围和完整 case 的静态评分是否已证明最优。

向源码优化交回表名、物理实例和对应的访问窗口。槽记录的 `baseline`、`address` 是原基址和选中基址；视图记录的 `offset`、`effective_address`、`pitch` 分别给出选中的相对偏移、有效地址和行距（声明行距时）。把地址映射回实际分配和全部引用后再编译。若调用方只授权静态分析，交付地址表和证据。需要实机选型时沿用[源码布局与实测](../model-opt/source-layout.md)的配对流程。

## 窗口级回归示例

[独立 v3 清单](../../assets/examples/bank-layout.yaml)在一个固定 UB 槽内比较两种行距。两个访问窗口共用同一命名视图，改变行距时同时核对所有读写端。用下列命令检查报告中的地址和证明范围。

```bash
python -m accel_model.app.cli.buffer_layout --manifest "$OPMODEL_SKILL_DIR/assets/examples/bank-layout.yaml" \
  --output "$OPMODEL_WORKSPACE/bank-layout.json"
```

本例只覆盖所列窗口，应分别核对 `search.proven_for_windows` 与 `search.proven_for_case`。核实每个 view 的字节范围、对齐、固定基址与所在实例。若模型报槽大小或地址范围不合法，先恢复实际分配、间距和保留区域。不能通过虚增容量消除冲突。静态最优仍须用整例模型或真实 kernel 复评。
