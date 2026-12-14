# Kirin 端侧设备验证四阶段故障决策表

本文件按「构建/安装 → 转换/插件 → 设备/HAP → 精度比对」四阶段汇总端侧验证高频故障与处置动作；通用 `atc` 参数与通用 `hdc` 连接错误码分别见 `tool-atc` 与 `tool-hdc`。

## 阶段一：构建、CPack 打包与 vendor 安装

| 现象 | 根因 | 处置 |
| --- | --- | --- |
| 编译报 `There is duplicated number ...` | 工具链对 tiling key 有字面查重，TPL 宏参数使用了内嵌数字的符号常量名 | TPL 宏参数统一改用**字面数字** |
| 改码重编后 `.run` 时间戳更新，但 `atc` 报 `KeyError: '<N>'`（tiling key 缺失）或行为仍是旧版 | ① CPack staging 目录（`build/_CPack_Packages`）增量构建未刷新头文件；② 安装器对已存在 vendor 目录跳过覆盖 | 先 `rm -rf build` 全量重编；清理旧隔离目录（先 `chmod -R u+w "${VENDOR_DIR}"` 再 `rm -rf "${VENDOR_DIR}"`）后以 `--install-path` 重装，再核对 vendor 文件时间戳 |
| vendor 安装校验报 `undefined symbol: mmDladdr` | 安装器独立 `dlopen` 校验 proto 库时缺少运行时 `libmmpa.so`（属误报） | 安装时追加 `--force`（如 `bash "${VENDOR_PKG}" --quiet --force --install-path="${OPP_INSTALL_DIR}"`） |
| 安装成功但 `atc` 找不到自定义算子或 proto 行为漂移 | 未在同一会话激活当前隔离 vendor 的 `ASCEND_CUSTOM_OPP_PATH`，或旧路径残留导致串包 | 在同一 shell 会话依次执行 `source <CANN安装根>/set_env.sh`、`export ASCEND_CUSTOM_OPP_PATH="" && source "${VENDOR_DIR}/bin/set_env.bash"` |

## 阶段二：`atc` 转换、ONNX 插件与同名冲突

| 现象 | 根因 | 处置 |
| --- | --- | --- |
| `E20002: ASCEND_OPP_PATH is invalid`（内置算子也失败） | 当前 CANN 包 `opp/built-in` 缺失 `op_graph`（旧版 `op_proto`）、`op_impl`、`framework` 之一，或环境变量错配 | 运行 `ascendc-kirin-env-check` 与 `tool-atc` 的 `find_atc.sh` 核对完整 OPP |
| fp32 / bf16 转换报 `EZ3003` 且节点名为 `trans_Cast_*` | `atc` 默认 `--precision_mode=force_fp16`，FE 自动插 `Cast` 节点而目标平台缺少对应 Cast 内核 | 转换命令追加 `--precision_mode=must_keep_origin_dtype` |
| `E90003: Tiling func of op_type ... failed`（details 常为空） | ① ONNX/singleop 的 rank/shape/dtype 超出算子规格；② 对应 dtype 缺少 kernel 模板实例（`Template constraint`） | ① 严格按算子规格核对输入输出 `value_info`/JSON；② 补齐该 dtype 的模板实例化 |
| `E10032`（singleop JSON 解析失败） | JSON 顶层非数组，或 `type`/`format` 写成数组 | 确保顶层 `[...]` 且 `type`/`format` 为字符串标量 |
| `atc rc=0` 但 `strings <omc>` 不含本 vendor 路径或自定义 kernel 符号 | ONNX 路线缺少有效插件，或与 CANN 内置算子同名导致被内置实现接管 | 检查 C++/Python 插件注册与自检；同名冲突时采用同源换名 vendor 载体（详见 [onnx-and-plugin.md](onnx-and-plugin.md)） |
| 0 元素空张量用例在 `atc` 阶段被直接短路 | `atc` 构图阶段对 0 元素张量短路，不会生成正常设备执行路径 | 空张量语义由 host 侧 Tiling UT 覆盖；其他非法 dtype/shape/attr 负向用例在 `atc` 边界断言 `rc != 0` 且 0 个 `.omc` |

## 阶段三：设备连接、HAP 准备与推理执行

| 现象 | 根因 | 处置 |
| --- | --- | --- |
| 直接下载 HAP raw 链接返回 `403` | GitCode raw 链接不支持二进制文件预览/直下 | 改用 `git clone --depth 1 <样例仓>` 获取 HAP |
| `aa start` 报应用不存在或找不到 bundle | 文档与样例源码中 bundle 名拼写不一致 | 执行 `hdc -t "${SN}" shell bm dump -a` 以设备实际输出作为 `${BUNDLE_NAME}` |
| 第二次 `aa start` 返回成功但 `output0.bin` 未更新 | 宿主应用进程仍存活，重复 `aa start` 复用 Ability 并忽略新 `--ps` 参数 | 每轮执行前先删旧 `output0.bin` 并执行 `hdc -t "${SN}" shell aa force-stop "${BUNDLE_NAME}"` |
| 批量用例中结果错乱或数据被覆盖 | 不同用例共用了 `x1.bin` 或未立即重命名回传的 `output0.bin` | 推送前全部文件加 `<case_id>_` 前缀；`file recv` 后立即保存为 `output0_<case_id>.bin` |
| `output0.bin` 字节数短缺（瞬态部分写）或始终无输出 | 异步写盘尚未完成即拉回，或模型被设备端运行时栈（NNRt/HIAI）拒载 | 先按双次稳定轮询 + 受控重试排除部分写；持续无输出时抓 `hilog` 并用已知通过用例做 A/B 对照（见 [hap-protocol.md](hap-protocol.md)） |
| 设备暂未上线 | 设备未连接或需人工介入 | 先传 `--skip-device` 完成 Stage A（步骤 1–4）全部本地产物，设备上线后再继续 Stage B（步骤 5–8） |

## 阶段四：精度比对

| 现象 | 根因 | 处置 |
| --- | --- | --- |
| `compare_output.py` 报字节数自校验失败 | 传输截断、未等写盘完成或 `--shape`/`--dtype` 与实际输出不符 | 核对设备侧与本地 `stat -c %s` 是否等于 `prod(shape) × dtype_bytes` |
| 浮点 `bitwise` 比对因 `+0.0`/`-0.0` 或 NaN payload 差异判 FAIL | `bitwise` 按 IEEE 位模式逐比特比对 | 浮点语义比对改用 `--mode tolerance --rtol ... --atol ...`；`bitwise` 仅用于 bool/整型或要求严格按位一致的场景 |
| bool 输出 golden 与设备输出大小或值域不一致 | golden 未按 `uint8(0/1)` 存盘或比对 dtype 不匹配 | golden 与比对参数统一按 `uint8` 处理，使用 `--mode bitwise` |
