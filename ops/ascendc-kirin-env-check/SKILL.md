---
name: ascendc-kirin-env-check
description: "Kirin 端侧（麒麟 NPU）开发环境检查：只读校验宿主机依赖、当前 CANN 包的 atc→omc 与 camodel sim 双能力，以及 hdc 设备连接与芯片型号识别。触发场景：麒麟环境检查、Kirin 端侧开发前环境核验、鸿蒙 NPU 开发环境排查、E20002 或 camodel aclInit 500000 环境定位时使用。"
---

# Kirin 端侧开发环境检查

面向 **Kirin 端侧（麒麟 NPU）** 的只读环境检查。本 skill **只检查、不安装、不修改环境**，发现缺项时按「缺什么 → 影响哪个功能 → 如何补齐」如实报告。

## 检查入口

```bash
# 完整检查（宿主机依赖 + CANN 双能力 + hdc 设备与芯片型号）
bash scripts/check_kirin_env.sh

# 仅检查宿主机与 CANN（跳过设备连接检查）
bash scripts/check_kirin_env.sh --skip-device
```

## 三段式检查门禁

### [1/3] 宿主机开发前提

检查编译、模型构造与比对所需基础工具与 Python 包（`python3`、`gcc`、`cmake`、`dos2unix`、`gawk`、`glibc`、`pigz` 可选，以及 `numpy`/`onnx`）。最低版本要求与安装方法见 [kirin-env-guide.md](references/kirin-env-guide.md)。

### [2/3] CANN 基础就绪与双能力校验

默认面向当前已 `source set_env.sh` 的单个 `$ASCEND_HOME_PATH` 执行检查（未设置时直接报错并提示先 `source`，不做多包混合推断）：

1. **基础就绪**：`$ASCEND_HOME_PATH` 有效，存在安装信息文件（`ascend_toolkit_install.info` 或 `ascend_all_cann_install.info`）及 `bin/`、`lib64/`、`ccec_compiler/`。
2. **能力项 1：`[atc→omc]`**：
   - `atc` 可执行，且 `which atc` 与 `ASCEND_OPP_PATH` 指向同一套 CANN 包（不同源或 `opp/built-in/` 缺子目录均会导致 `atc` FE 初始化报 `E20002`）；
   - `opp/built-in/` 下 `op_graph`（旧版 `op_proto`）、`op_impl`、`framework` 三子目录齐备。
3. **能力项 2：`[camodel sim]`**：
   - `${HOST_ARCH}-linux/simulator/<SIM_PLATFORM>/lib/libruntime_camodel.so` 存在；
   - 同目录存在 camodel 版 `libascendcl.so` 壳（缺失会导致直调报 `aclInit 500000`、`Segfault`/挂死；可通过 `ldd <可执行> | grep ascendcl` 确认解析落点）；
   - 系统 `libstdc++` 的 `GLIBCXX` 符号版本满足 `libruntime_camodel.so` 需求（不满足时用 `LD_PRELOAD` 提供，判别方法见 [kirin-env-guide.md](references/kirin-env-guide.md)）。

camodel 直调时，`LD_LIBRARY_PATH` 中 `simulator/<SIM_PLATFORM>/lib` **必须排在 CANN 包 `lib64` 之前**（否则报 `100039`）。

### [3/3] 设备连接与芯片型号识别

设备连接与命令用法委托 `tool-hdc`（不在此重复命令细节）。识别顺序：

1. 执行 `hdc list targets` 确认在线设备；**多台设备同时在线时，列出全部设备并要求用户通过 `-t <connect-key>` 显式指定目标**，不静默取首台。
2. 首选执行 `hdc -t <SN> shell "hidumper -c base"`（管道与过滤须在宿主机侧完成），从输出解析芯片型号（`ohos.boot.hardware` / `ohos.boot.chiptype`）与设备型号（`MarketName` / `ProductModel`）；字段缺失时用 `param get` 补充。
3. 若设备离线或输出中无芯片型号，不猜测芯片型号，**交由用户显式指定**。

## 输出结构

```text
CANN 包: <ASCEND_HOME_PATH>
  [基础就绪]     ✓ / ✗（安装信息文件 + bin/lib64/ccec_compiler）
  [atc→omc]      ✓ / ✗（缺什么 → 影响功能 → 补齐指引）
  [camodel sim]  ✓ / ✗（缺什么 → 影响功能 → 补齐指引）
设备连接: 在线 <SN> / 未连接 / 已跳过（芯片型号：<实测值或待用户指定>）
```

## 常见问题

- **在 Kirin 开发机运行 `npu-smi` 查不到设备**：`npu-smi` 属昇腾服务器侧工具，不适用于 Kirin 端侧；设备状态统一通过 `hdc list targets` 查询。
- **aclnn 两段式 ST 在 camodel sim 上报 `361001`**：camodel 版 `libascendcl.so` 为裁剪符号面，与真实 runtime 隔离，属预期边界；仿真精度验证走 simulator 直调。
- **hdc 找不到设备或连接异常**：按 `tool-hdc` 排查 USB 连接、授权弹窗与 `hdc kill -r`。

## 参考与脚本

| 路径 | 内容 |
| --- | --- |
| [references/kirin-env-guide.md](references/kirin-env-guide.md) | 宿主机前提版本与安装、CANN 与 `kirin-bisheng` 安装、`GLIBCXX` 与仿真库加载顺序 |
| [scripts/check_kirin_env.sh](scripts/check_kirin_env.sh) | 三段式只读环境检查脚本（支持 `--skip-device`） |

## 与其他 Skill 的关系

- **tool-hdc**：负责设备连接、`find_hdc.sh` 与 hdc 命令排障。
- **tool-atc**：负责 `atc` 模型/单算子转换参数与报错细节。
- **npu-arch**：提供芯片型号到架构代号（如 `DAV_3003`）与硬件规格的映射。
