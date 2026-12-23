---
name: ops-kirin-device-verify
description: "Kirin（麒麟）端侧算子设备验证：串联算子编译、vendor 重装、ONNX/golden 生成、atc 转 OMC 与来源验真、HAP 与 hdc 部署推理、输出回传与精度比对全流程。触发场景：自定义算子在麒麟设备上做端到端功能/精度验证、HAP 推理、output0.bin 比对或端侧 OMC 转换排障时使用。"
---

# Kirin 端侧算子设备验证

在 Kirin 端侧设备上完成自定义算子的端到端功能与精度验证。全流程分前置门禁（步骤 0）及两阶段共 8 步：**Stage A（Host 侧，步骤 1–4）** 与 **Stage B（Device 侧，步骤 5–8）** 可分段暂停与恢复；设备暂未就绪时先完成 Stage A 全部产物。

## 变量约定

| 变量 | 含义 | 获取方式 |
| --- | --- | --- |
| `${WORK_DIR}` | 算子工作目录 | 用户实际路径 |
| `${SKILL_DIR}` | 本 skill 目录 | 当前已安装 skill 路径 |
| `${OP_NAME}` | 目标算子名 | 算子规格或工程定义 |
| `${SOC_VERSION}` | 目标芯片型号 | 由 `ascendc-kirin-env-check` 设备查询确认 |
| `${SOC_TOKEN}` | 构建脚本小写 soc 标识 | `echo "${SOC_VERSION}" \| tr '[:upper:]' '[:lower:]'` |
| `${SN}` | 设备序列号 | `hdc list targets` 获取 |
| `${BUNDLE_NAME}` | HAP 推理应用 bundle 名 | **必须** `hdc shell bm dump -a` 核实，不设默认值 |
| `${DEVDIR}` | 设备端应用数据目录 | 核实后的应用下载/工作目录 |
| `${VENDOR_PKG}` | 编译产出的 `.run` vendor 包 | `find build build_out -maxdepth 1 -name '*.run' -print -quit` |
| `${VENDOR_DIR}` | 隔离安装后的 vendor 目录 | `<隔离安装根>/vendors/<vendor_name>`（如 `${WORK_DIR}/dev-package/vendors/<vendor_name>`） |
| `${HAP_PATH}` | 推理宿主 HAP 文件路径 | 用户提供或从样例仓获取 |

## 步骤 0：环境与就绪门禁

1. 若当前会话尚未确认宿主机与 CANN 双能力，先调用 `ascendc-kirin-env-check` 确认环境就绪。
2. 运行本 skill 就绪检查脚本，退出码 `0` 方可进入后续步骤：

```bash
bash "${SKILL_DIR}/scripts/check_ready.sh" --skip-device                 # 仅执行 Stage A（步骤 1–4）
bash "${SKILL_DIR}/scripts/check_ready.sh" --hap "${HAP_PATH}"           # 完整执行（含本机 hdc 在线校验）
```

---

## Stage A：Host 侧构建与转换（步骤 1–4）

### 步骤 1：编译目标算子

按工程形态执行构建（改码后先清理 `build/` 避免 CPack staging 目录残留陈旧源码）：

```bash
# 形态一：自定义算子工程
cd "${WORK_DIR}/operators/${OP_NAME}"
rm -rf build && bash build.sh --soc="${SOC_TOKEN}"

# 形态二：官方算子仓工程
bash build.sh --pkg --soc="${SOC_VERSION}" --ops="${OP_NAME}" -j16
```

### 步骤 2：隔离安装并激活 vendor 包

安装器对已存在 vendor 目录默认不覆盖旧文件；每次安装前先清理旧隔离目录再以 `--install-path` 安装，在同一会话加载 `bin/set_env.bash` 使 `ASCEND_CUSTOM_OPP_PATH` 生效，并核对产物时间戳晚于最新源码：

```bash
source <CANN安装根>/set_env.sh
OPP_INSTALL_DIR="${WORK_DIR}/dev-package"
VENDOR_DIR="${OPP_INSTALL_DIR}/vendors/<vendor_name>"

# scripts/ 默认只读(0550)，先补写权限再清理
chmod -R u+w "${VENDOR_DIR}" 2>/dev/null || true
rm -rf "${VENDOR_DIR}" && mkdir -p "${OPP_INSTALL_DIR}"

VENDOR_PKG=$(find build build_out -maxdepth 1 -name '*.run' -print -quit)
bash "${VENDOR_PKG}" --quiet --force --install-path="${OPP_INSTALL_DIR}"
export ASCEND_CUSTOM_OPP_PATH="" && source "${VENDOR_DIR}/bin/set_env.bash"
```

成功判据：`${VENDOR_DIR}` 下 `op_proto`（或 `op_graph`）、`op_tiling`、`kernel` 产物时间戳晚于最新源码修改时间，且 `ASCEND_CUSTOM_OPP_PATH` 包含 `${VENDOR_DIR}`。

### 步骤 3：生成测试用例（模型 + 输入 bin + golden）

仅当工作目录已有数据且经核对 `op`/`shape`/`dtype` 与当前目标完全一致时方可复用，否则重新生成：

```bash
# a) ONNX 单算子模型（默认 opset=11、ir_version=6；shape/dtype 严格对齐算子规格，防止 E90003）
cp "${SKILL_DIR}/assets/create_onnx_template.py" "./create_onnx_${OP_NAME}.py"
python3 "./create_onnx_${OP_NAME}.py" --output "./${OP_NAME}.onnx"

# b) 输入数据与 golden（内置常见逐元素算子；非逐元素算子请复制修改或使用工程 golden.py）
python3 "${SKILL_DIR}/scripts/gen_cases.py" \
    --golden-op add --shape 128,512 --dtype float16 \
    --seed 97 --special nan,inf,equal,ulp,spread,zpair --out-dir ./case_data
```

硬约束：golden 必须与设备输出同构（bool 输出以 `uint8(0/1)` 存盘，其余按实际 dtype 存盘）。

### 步骤 4：`atc` 转 OMC 与来源验真

通用 `atc` 转换命令与参数委托 `tool-atc`。端侧转换须满足四项专属门禁：

1. **路线与插件**：
   - **ONNX 路线（默认）**：先完成 C++（推荐）或 Python ONNX Plugin 就绪（模板见 `assets/onnx_plugin.cpp` / `assets/onnx_plugin.py`，构建与自检见 [onnx-and-plugin.md](references/onnx-and-plugin.md)）；
   - **singleop 路线（免插件）**：JSON 顶层为数组且 `type`/`format` 为字符串标量（由 `tool-atc` 辅助生成）。
2. **高精度保持原 dtype**：fp32/bf16 输入必须追加 `--precision_mode=must_keep_origin_dtype`（否则默认 `force_fp16` 插 `trans_Cast` 报 `EZ3003`）。
3. **OMC 算子来源验真与同名冲突处置**：`atc rc=0` 不代表命中自定义 kernel，须验证产物包含本 vendor 路径与自定义 kernel 符号且安装态 `.o` 与构建态 `sha256` 一致；若与 CANN 内置算子同名导致被接管，采用同源换名 vendor 载体绕行（详见 [onnx-and-plugin.md](references/onnx-and-plugin.md)）。
4. **负向用例与空张量边界**：非法 dtype/shape/attr 负向用例在 `atc` 转换边界断言拒绝（`rc != 0`、无 `.omc` 生成、匹配预期拒绝信息）；0 元素空张量用例会被 `atc` 短路，交由 host Tiling UT 覆盖。

---

## Stage B：Device 侧部署、推理与比对（步骤 5–8）

### 步骤 5：HAP 准备、安装与核实

设备连接、安装与 shell 命令委托 `tool-hdc`。

1. 获取 HAP：由用户提供，或通过 `git clone --depth 1 <样例仓>` 拉取（raw 链接下载二进制会报 `403`）。
2. 安装并强制核实 bundle 名（不信任文档默认值）：
   ```bash
   hdc -t "${SN}" install -r "${HAP_PATH}"
   hdc -t "${SN}" shell bm dump -a      # 从输出确认 ${BUNDLE_NAME}
   ```
3. 在本步骤确认测试目标应用 `${BUNDLE_NAME}`；后续步骤 7 对该已确认目标应用执行 `aa force-stop` 复位。卸载 HAP（`hdc uninstall`）属破坏性操作，执行前须单独经用户确认。

### 步骤 6：推送输入与 OMC 到设备

批量用例推送前须为输入与模型文件加用例前缀防覆盖，`file send` 逐个传输并做双侧字节数校验：

```bash
cp ./case_data/x1.bin ./case1_x1.bin && cp ./case_data/x2.bin ./case1_x2.bin
hdc -t "${SN}" file send ./case1_x1.bin "${DEVDIR}/case1_x1.bin"
hdc -t "${SN}" file send ./case1_x2.bin "${DEVDIR}/case1_x2.bin"
hdc -t "${SN}" file send "./model/${OP_NAME}_case1.omc" "${DEVDIR}/${OP_NAME}_case1.omc"
```

### 步骤 7：复位应用并启动推理

每次执行前必须先删除设备端旧 `output0.bin`（`rm -f`）并执行 `aa force-stop`（防止读到上一轮残留输出，或应用存活时 `aa start` 复用 Ability 忽略新参数）：

```bash
hdc -t "${SN}" shell "rm -f ${DEVDIR}/output0.bin"
hdc -t "${SN}" shell aa force-stop "${BUNDLE_NAME}"
hdc -t "${SN}" shell aa start -a EntryAbility -b "${BUNDLE_NAME}" \
    --ps path case1_x1.bin,case1_x2.bin --ps omPath "${OP_NAME}_case1.omc"
```

`aa start` 为异步拉起，启动后轮询 `${DEVDIR}/output0.bin` 直到字节数达到 `元素总数 × dtype 字节数` 且连续两次采样稳定（遇瞬态部分写按 [hap-protocol.md](references/hap-protocol.md) 重试；超时无输出则抓 `hilog` 排查）。

### 步骤 8：回传输出与精度比对

```bash
hdc -t "${SN}" file recv "${DEVDIR}/output0.bin" ./output0_case1.bin   # 立即改名防覆盖

# bool / 整型输出：显式 bitwise 模式（反转=0 即 PASS）
python3 "${SKILL_DIR}/scripts/compare_output.py" \
    ./output0_case1.bin ./case_data/golden.bin --shape 128,512 --dtype uint8 --mode bitwise

# 浮点输出：显式 tolerance 模式（rtol/atol 按算子规格配置并在报告留痕）
python3 "${SKILL_DIR}/scripts/compare_output.py" \
    ./output0_case1.bin ./case_data/golden.bin --shape 128,512 --dtype float16 \
    --mode tolerance --rtol 1e-3 --atol 1e-3
```

## 输出要求

1. **每步产物路径**：vendor 包、ONNX/singleop JSON、输入 bin、golden、OMC、设备回传输出文件。
2. **最终结论与容差留痕**：PASS/FAIL、比对模式（`bitwise` 附反转数；`tolerance` 附 `rtol`/`atol` 与不匹配占比）、OMC 算子来源验真结果。
3. **可复现命令序列**：按步骤列出实际执行的命令（已代入真实值）。

## 参考文档、脚本与资产

| 路径 | 用途 |
| --- | --- |
| [references/onnx-and-plugin.md](references/onnx-and-plugin.md) | ONNX 构造、C++/Python 插件构建与自检、同名内置算子绕行、Kirin OMC 算子来源验真 |
| [references/hap-protocol.md](references/hap-protocol.md) | HAP 获取（避 403）、`--ps` 参数协议、每轮 `aa force-stop`、批量防覆盖、字节稳定轮询与重试、A/B 定界 |
| [references/troubleshooting.md](references/troubleshooting.md) | 四阶段故障决策表（构建/CPack/安装 → 转换/插件/同名冲突 → 设备/HAP/拒载 → 精度比对） |
| [scripts/check_ready.sh](scripts/check_ready.sh) | 步骤 0 就绪检查（vendor、本机 `hdc` 在线状态、HAP 文件；支持 `--skip-device` / `--hap`） |
| [scripts/gen_cases.py](scripts/gen_cases.py) | 固定 seed 输入与 golden 生成参考脚本（支持浮点特殊值注入） |
| [scripts/compare_output.py](scripts/compare_output.py) | 输出 vs golden 精度比对脚本（`bitwise` / `tolerance` 双模式与字节自校验） |
| [assets/create_onnx_template.py](assets/create_onnx_template.py) | ONNX 单算子构造模板（默认 `opset=11`/`ir_version=6`） |
| [assets/onnx_plugin.cpp](assets/onnx_plugin.cpp) / [assets/onnx_plugin.py](assets/onnx_plugin.py) | C++（默认）与 Python（备选）ONNX 插件模板 |

## 与其他 Skill 的关系

- **ascendc-kirin-env-check**：步骤 0 委托其完成 Kirin 宿主机前提、CANN 双能力及设备型号检查。
- **tool-atc**：步骤 4 委托其完成通用 `atc` 模型/单算子转换参数选型与通用转换报错排查。
- **tool-hdc**：步骤 5–8 委托其完成设备连接、HAP 安装、文件传输、shell 执行与 `hilog` 抓取。

## 信息来源

- 鸿蒙端侧推理实践与模板：`https://gitcode.com/cann/cann-recipes-harmony-infer`
- HAP 推理应用参考：`https://gitcode.com/funna2000/kirin_cann_test`
