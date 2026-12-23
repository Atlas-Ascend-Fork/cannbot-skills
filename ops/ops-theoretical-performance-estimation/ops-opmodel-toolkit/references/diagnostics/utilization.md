# 计算完整 case 的 MFU 和 MBU

输入为分核前的总 case、目标硬件及该次执行的总周期 `T`。核对参与者、缓存与计时起止，说明耗时来自完整共享仿真、满足独立资源假设的最重核，或同口径设备测量。[运行与计时口径](../framework/runtime-and-trace.md)

| 指标 | 本工具的计算口径 |
|---|---|
| MFU | 有 Cube 工作量时，以理论 Cube FLOPs 除以 `2 × 单核 MAC/周期 × usedCoreNum × T`。单核峰值取同一硬件 `CycleModel` 的输入 dtype 档位。纯 Vec 或该 case 的 Cube 工作量为零时显示“不适用”，JSON 返回 `MFU: null` 并由 `mfu_reason` 说明原因。 |
| MBU | 全 case 必要的 HBM 读字节除以整机读速率，加上必要写字节除以整机写速率，再除以 `T`。这里按同一共享 HBM 服务的占用计量。读写同速时等于总必要字节除以 `带宽 × T`。 |
| 单位与来源 | 速率为 B/模型周期，时钟为 GHz。输出记录 `shared_services.HBM` 的费率与参数资格。缺少整机服务声明时 MBU 为 `null`，仍可报告有效 GB/s 与 MFU。 |

算子目录的 `metrics.py` 提供 `flops(shape, hw)`、`bytes_in(shape, hw)` 和 `bytes_out(shape, hw)`。`flops` 返回与 Cube 峰值对应的有效 FLOPs，纯 Vec case 返回 0，两个字节函数照常给出完整 case 的必要读写量。重复搬运及实现私有的 workspace 另计。有 Cube 工作量时用 `DTYPE` 或 `dtype(shape)` 指明输入类型。可选 `hardware(shape)` 提供相应配置，命令行的 `--hardware` 优先。`hw` 提供 `dtype_bytes`、`cube_mac_per_cycle`、`used_core_num`、`clock_ghz` 和整机 `hbm`。利用率受核数、工作量及计时窗口影响，根因需要执行证据。[流水空泡与归因](../dag-bubble-opt.md)

## 运行

可参考[矩阵乘示例的指标函数](../../assets/examples/matmul/metrics.py)。`OP_DIR` 为算子目录，`CASE_FILE` 是总输入 YAML。已知周期时优先使用第二条命令，避免重复运行。

```bash
python -IB "$OPMODEL_SKILL_DIR/scripts/diagnostics/mfu_mbu.py" "$OP_DIR" --shape "$CASE_SHAPE"
python -IB "$OPMODEL_SKILL_DIR/scripts/diagnostics/mfu_mbu.py" "$OP_DIR" --shape-yaml "$CASE_FILE" --t-cycles "$CASE_CYCLES"
python -IB "$OPMODEL_SKILL_DIR/scripts/diagnostics/mfu_mbu.py" "$OP_DIR" --csv "$CASE_CSV" --t-column "$TIME_COLUMN" --hardware "$HARDWARE" --json
```

仅使用可信模型，脚本会导入模型目录内的 Python 代码。未给周期时，有 `run.py` 则调用算子的 `run.launch`，否则使用 `run_native_case` 在工作区的新目录运行。入口显式接收 `hardware` 关键字时传入所选硬件。只接收形状的入口按算子默认硬件运行，工具核对请求与默认配置的实际内容。两者有差异时，可提供目标硬件的 `--t-cycles` 或 CSV，每行使用同一完整输入与耗时。

单 case 和 CSV 批量报告逐项显示有效带宽，即必要读写总字节除以完整 case 用时。整机 HBM 费率齐备时可计算 MBU，纯 Vec case 同样适用。单 case 报告另显示该读写配比对应的峰值。`--json` 在 `$OPMODEL_WORKSPACE` 下新建 `mfu_mbu.json`，也可以传文件名。已有文件不会覆盖。例如整机读写速率均为 100 B/周期，10,000 周期内需搬入 200,000 B 并写出 50,000 B，MBU 为 25%。
