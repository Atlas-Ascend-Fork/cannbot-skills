# ATC 常见报错排查与定界

本文件汇总 ATC 转换阶段的典型错误码、隔离定界方法与官方 FAQ 索引。

## 报错速查表

| 报错特征 | 常见根因 | 排查与处置 |
| --- | --- | --- |
| `EZ3003: No supported Ops kernel and engine are found` | ① OPP 组件不完整；② 目标 `--soc_version` 的算子信息库未覆盖该算子或 dtype；③ 默认 `force_fp16` 下 FE 降精度插入 `trans_Cast` 但目标平台无该 Cast 内核；④ 自定义算子未安装或未生效 | ① 运行 `scripts/find_atc.sh` 核对 `opp/built-in`；② 核对 `--soc_version`；③ fp32/bf16 转换加 `--precision_mode=must_keep_origin_dtype`（或 `--precision_mode_v2=origin`）；④ 自定义算子确认当前会话 `ASCEND_CUSTOM_OPP_PATH` 已生效（如已执行 `source <vendor_dir>/bin/set_env.bash`） |
| `E20002: Invalid_Environment_Variable ... ASCEND_OPP_PATH is invalid`（伴生 `Failed to build OpsStoreInfo Vector` / `GELib init failed`） | ① 未通过 `set_env.sh` 正确初始化或 `atc` 与 `ASCEND_OPP_PATH` 版本错配；② 工具链 `opp/built-in` 缺失 `op_graph`（旧版 `op_proto`）、`op_impl`、`framework` 三子目录之一 | 先检查 `which atc` 与 `ASCEND_OPP_PATH` 是否同源；再运行 `scripts/find_atc.sh` 检查 `opp/built-in` 三子目录，缺失时换装 OPP 完整的 CANN 包 |
| `E10032`（单算子 JSON 解析失败） | 单算子描述文件中 `type` 或 `format` 写成数组，或顶层非 JSON 数组 | 确保顶层为 `[...]`，`type`/`format` 为字符串标量（如 `"float32"`、`"ND"`），可用 `scripts/gen_singleop_json.py` 生成 |
| `E90003: Tiling func of op_type <X> failed` | 模型 shape/dtype/attr 超出算子规格约束，或对应 dtype 缺少 kernel 模板实例（`Template constraint`） | 核对模型输入输出的 shape/dtype/attr 与算子契约，排查算子 tiling 校验与模板实例覆盖 |
| `E19999: The opp version of the model does not match the current opp run package` | 动态 shape 或虚拟化实例场景下，编译与运行环境 OPP 版本不一致 | 统一两端 CANN/OPP 版本并重新转换模型 |
| `The required parameter --xxx for ATC is empty` | 必填参数为空，或含分号/特殊字符的值未加双引号 | 补全参数并用双引号包裹含 `;` 的取值 |
| `contains "layers" structures ... unsupported by ATC` | Caffe 模型使用了旧版 `layers` 结构 | 升级转换为 `layer` 格式后再转换 |
| `input_shape` 节点名不匹配 | `--input_shape` 指定的输入名与模型图节点名不一致 | 用 `--mode=3` pre-check 或模型查看工具核对输入名 |
| 量化 / 融合类失败（校准集不匹配、不支持量化层、`build graph failed` 等） | 量化配置与网络层不匹配，或特定图融合/UB 融合规则异常 | 结合 `--mode=3` pre-check、`--log=debug`、`--fusion_switch_file` 与官方 FAQ 定位 |

## 隔离定界方法

1. **最小单算子隔离**：当框架整网转换失败时，抽取失败节点用 `--singleop` 单独转换，快速区分「模型解析/图优化问题」与「算子自身/OPP 环境问题」。
2. **精度模式对照**：对 fp32/bf16 节点同时对比默认模式与 `--precision_mode=must_keep_origin_dtype`，若追加后报错消失，说明根因为 FE 默认 `force_fp16` 插入了 `Cast` 节点。
3. **预检与调试日志**：
   - 使用 `--mode=3 --check_report=check_result.json` 在完整编译前检查图与算子支持度；
   - 使用 `--log=debug` 获取详细日志；若设置 `ASCEND_PROCESS_LOG_PATH`，目标目录**必须提前创建**（注意部分主进程图优化阶段日志不保证全部落盘，排查 FE 行为优先结合单算子/精度模式对照实验）。

## 典型回显参考

### `EZ3003` 报错示例

```text
ATC run failed, Please check the detail log, Try 'atc --help' for more information
[PID: xxx] Unsupported_Operator(EZ3003): No supported Ops kernel and engine are found for [Add], optype [Add].
        Possible Cause: The operator is not supported by the system. Therefore, no hit is found in any operator information library.
        Solution: 1. Check that the OPP component is installed properly. 2. Submit an issue to request for the support of this operator type.
```

### 转换成功回显

```text
ATC start working now, please wait for a moment.
...
ATC run success, welcome to the next use.
```

## 官方 FAQ 索引

官方仓 `docs/zh/user_guides/atc_tools/FAQ/`（查阅方式见 [cli-and-modes.md](cli-and-modes.md)）涵盖：

- aarch64 环境下模型转换慢
- AIPP 视频格式支持判断
- 框架算子与 CANN 算子对应关系查询
- 量化层不支持 / 校准集不匹配 / 输入过大 / build 失败
- 算子库包版本不匹配导致加载失败（`E19999`）
- `nca load model failed, ret=254`
