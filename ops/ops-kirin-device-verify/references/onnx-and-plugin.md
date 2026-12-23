# ONNX 构造、插件接入与 OMC 算子来源验真

本文件覆盖 Kirin 端侧验证步骤 3–4 的专属工程规程：ONNX 单算子构造、C++/Python ONNX 插件接入、同名内置算子冲突绕行，以及 Kirin OMC 算子来源验真。

## 1. ONNX 单算子模型构造

模板见 [assets/create_onnx_template.py](../assets/create_onnx_template.py)，复制后按目标算子修改节点类型、属性及输入输出 `value_info`：

- **基线版本**：默认从 `opset_import.version = 11`、`ir_version = 6` 起步；仅当算子语义需要更高 opset 且目标工具链 parser 接受时再升级。
- **严格对齐规格**：`value_info` 的 rank、shape、dtype 必须严格匹配算子规格；维度或类型超界会在 `atc` 阶段触发 `E90003 Tiling func of op_type ... failed`。

## 2. ONNX 插件接入（仅 ONNX 路线需要，singleop 路线跳过）

ONNX 前端按节点类型名解析；自定义算子未注册插件时，无法映射至自定义 IR 或会被同名内置算子静默接管。提供两种接入方式，默认推荐 C++ 插件随 vendor 包部署：

### 方式一：C++ 插件（默认，推荐）

模板见 [assets/onnx_plugin.cpp](../assets/onnx_plugin.cpp)（源自官方 `cann-recipes-harmony-infer` 的 `add_custom/framework/onnx_plugin`）。

1. 将模板复制到算子工程 `framework/onnx_plugin/`，替换 `<OpPascal>`、`<OnnxNodeType>`、`<opset>`（多个 origin type 写入同一个 `std::vector<ge::AscendString>`；带属性算子在 `ParseParams` 中从 `src` 读取并 `SetAttr` 写入 `dst`）。
2. 对齐官方样例配置 `framework/onnx_plugin/CMakeLists.txt`（需由顶层 `framework/CMakeLists.txt` 引入），随算子工程 `build.sh` 编译并自动打包至 `${VENDOR_DIR}/framework/onnx/libcust_onnx_parsers.so`：
   ```cmake
   aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} plugin_srcs)
   add_library(cust_onnx_parsers SHARED ${plugin_srcs})
   target_compile_definitions(cust_onnx_parsers PRIVATE google=ascend_private)
   if(ENABLE_CROSS_COMPILE)
       target_link_directories(cust_onnx_parsers PRIVATE
                               ${CMAKE_COMPILE_COMPILER_LIBRARY}
                               ${CMAKE_COMPILE_RUNTIME_LIBRARY}
       )
   endif()
   target_link_libraries(cust_onnx_parsers PRIVATE intf_pub graph)
   install(TARGETS cust_onnx_parsers
           LIBRARY DESTINATION packages/vendors/${vendor_name}/framework/onnx
   )
   ```
   - 关键编译/链接契约：`google=ascend_private` 隔离 protobuf 符号，`intf_pub` 注入 CANN 兼容 ABI（含 `-D_GLIBCXX_USE_CXX11_ABI=0`、`-fvisibility=hidden` 与头库路径），`graph` 提供注册符号；避免脱离该契约裸调 `g++ -lgraph` 引发链接失败或符号冲突。
   - 若仅在隔离目录临时替换 `.so`，放置路径为 `${VENDOR_DIR}/framework/onnx/libcust_onnx_parsers.so`（重装 vendor 后需重新放置）。

### 方式二：Python 插件（备选，免编译）

模板见 [assets/onnx_plugin.py](../assets/onnx_plugin.py)（基于 CANN `ge.onnx_plugin`）。

1. 复制并重命名为 `<vendor>_onnx_plugin.py`（须符合 `*_onnx_plugin.py` 发现规则），替换 `source`、`target`、`opsets`。
2. 含属性算子在 `parse_params` 中解析 `source.get_attr("attribute")` 并写入 `target.set_attr(...)`，不能只返回 `None`。
3. 放入 `ASCEND_CUSTOM_OPP_PATH` 指向目录的直接子项并导出环境变量：
   ```bash
   export ASCEND_CUSTOM_OPP_PATH="<插件目录>${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
   ```

### 插件就绪自检

```bash
ls "${VENDOR_DIR}/framework/onnx/"*.so 2>/dev/null
ls <插件目录>/*_onnx_plugin.py 2>/dev/null
```

任一命中且节点名与插件声明一致即就绪。

## 3. 同名内置算子冲突处置（OpType Shadowing）

**现象**：自定义算子名与 CANN `opp/built-in` 中已有算子同名时，常见两类拦截：

1. `--singleop` 命中内置 InferShape/格式规则，`ASCEND_CUSTOM_OPP_PATH` 无法覆盖，导致 vendor tiling 报 shape/format 不匹配或 `EZ3002`/`E13010`/`E89999`；
2. ONNX 标准节点走内置 parser，自定义插件仅加载未触发 `parse` 回调，或强制套用与自定义算子不兼容的 layout（如强制 `NCHW` 而算子仅支持 `ND`）。

**判定**：

- 仅见插件加载日志但无 `parse` 回调；或
- 同一份算子源码仅更改 OpType 名称后即可正常通过 `atc` 转换。

**标准绕行方案（同源换名 vendor 载体）**：

1. 在临时验证工作目录复制未修改的算子源码，仅将 OpType 令牌与 kernel 入口符号重命名为非冲突名（如 `<OpPascal>X`），**保持 kernel、tiling、infershape 核心逻辑逐字一致**（原工程源码保持不动）。
2. 将该换名 vendor 隔离安装到独立临时目录（`--install-path=<临时隔离根>`），先 `export ASCEND_CUSTOM_OPP_PATH=""` 再加载其 `bin/set_env.bash`（验证后直接删除该临时目录）。
3. 留存源码 diff 证明（除令牌名替换外零逻辑改动），再用换名载体执行 `atc --singleop` 或自定义域 ONNX 转换，并在下一步完成 OMC 来源验真。

## 4. Kirin OMC 算子来源验真

`atc→OMC` 路线在编译期将 kernel 打包入 `.omc`，设备端闭源运行态默认不输出 host GE 的 bin-path 日志，因此不能仅凭 `atc rc=0` 或设备无报错推定执行了自定义算子。须在转换后执行三项等价验真：

```bash
OMC_FILE="./model/<case>.omc"
VENDOR_DIR="$(realpath "${VENDOR_DIR}")"   # 规范化绝对路径，与 ASCEND_CUSTOM_OPP_PATH 一致

# 1. 验证 OMC 引用当前隔离 vendor 目录且内嵌自定义 kernel 符号
strings "${OMC_FILE}" | grep -qF "${VENDOR_DIR}"
strings "${OMC_FILE}" | grep -qE "te_[a-z0-9_]+_[0-9a-f]+__kernel[0-9]+"

# 2. 核对已安装 vendor 下的 kernel .o 与当前工程构建态产物 sha256 一致（防陈旧安装）
sha256sum "${VENDOR_DIR}"/op_impl/ai_core/tbe/kernel/*/*/*.o
sha256sum <构建目录>/op_kernel/.../*.o   # 或与 build_out/ 构建态 .o 核对

# 3. 可选：用 nm 检查 .o 导出的 tilingKey 入口符号集合是否覆盖预期分支
nm "${VENDOR_DIR}"/op_impl/ai_core/tbe/kernel/*/*/*.o | grep -E " T "
```

三项全部吻合（OMC 指向目标 vendor、内嵌自定义 kernel 符号、`.o` `sha256` 与最新构建一致），方可认定该 OMC 确由本轮构建的自定义算子生成。
