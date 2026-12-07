# Quantization 范式参考实现：fake_quant_with_min_max_args 包

> **来源**：`cann/ops-nn` 仓 `quant/fake_quant_with_min_max_args`（arch35 正式版）为基线移植；为满足本仓 `ascendc-code-review` 规则，代码做了有限合规改造（见 §6），不再是逐字节原样。对应上游：remote `https://gitcode.com/cann/ops-nn.git`，路径 `quant/fake_quant_with_min_max_args`，commit `c56f7d0e`。许可遵循本仓 LICENSE（CANN Open Software License Version 2.0，与源仓同源）。
>
> **角色**：Quantization 范式「属性驱动 per-tensor fake-quant（TF min/max args 变体）」的**唯一代码级参考实现**。范式知识（怎么推导、约束是什么）以 [../../../../generic/fake-quant-minmax.md](../../../../generic/fake-quant-minmax.md)、[../../../../patterns.md](../../../../patterns.md) 与 [../../index.md](../../index.md) 为准；本包提供"推导结果在 AscendC 上长什么样"的代码事实。**实现参考用于核对 API 与组织方式；名称或类型匹配不能证明可以直接复制或融合，算法与参数需依据当前规格判断。**
>
> **原始算子说明**：本目录的 `README.ops-nn.md` 是 ops-nn 源仓自带的算子文档（产品支持、参数说明、公式、调用示例）；本 README 只做**范式 → 代码**的导航桥接。代码已按 §6 做 review 合规改造，算子语义未变。

---

## 0 为什么选它

| 依据 | 事实 |
|---|---|
| **唯一性** | 这是 CANN 内置仓中该算子的完整 arch35 实现；改造前 kernel 文件与本机 CANN 9.3.0 安装包 `opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/fake_quant_with_min_max_args/arch35/` 一致，改造点见 §6 |
| **覆盖精度关键路径** | Host Nudge 的 H1–H5（独立 `scaleInv`、除法零点、`std::round`、开区间裁剪、`quantZero` 重算）与 Kernel 的 floor 后减零点、NaN 直通全部落地，不是简化示例 |
| **架构对齐** | `ascend950` / `ascend350`（arch35），`KERNEL_TYPE_AIV_ONLY`，RegBase 向量链；与当前 Ascend950 任务一致 |
| **工程完整** | OpDef、InferShape、Tiling、Kernel、TF 插件、GEIR 示例、tiling/infershape/kernel UT 齐备；`ACLNNTYPE aclnn_exclude`（无 aclnn 通路） |
| **可核对** | 以 ops-nn 源仓为基线，review 合规改造见 §6；UT 为源仓自带，未在本轮重写 |

**适用边界（如实声明）**：

- 仅 AscendC + arch35（ascend950/350）。A2/A3 的 TBE 实现（`canndev/.../fake_quant_with_min_max_args.py`）不在本包。
- 仅 fp32 输入/输出；tf 语义为**无 mask 的 TF min/max args 变体**。
- 无 aclnn 通路；构建依赖 ops-nn/CANN 的算子工程框架（`add_modules_sources` / `add_kernel_sources`），**不承诺在范式 skill 内独立构建**。
- 本包**不包含**反向算子 `fake_quant_with_min_max_args_gradient`（源仓另有实现）。

---

## 1 范式概念 → example 文件/行号

> 行号基于本包当前版本；修改代码时请同步本表。

### 1.1 接口与注册

| 范式概念 | 包内位置 | 看什么 |
|---|---|---|
| IR / 属性与默认值 | `op_graph/fake_quant_with_min_max_args_proto.h:40-46` | `REG_OP(FakeQuantWithMinMaxArgs)`：`x/y` fp32、`min=-6.0f/max=6.0f/num_bits=8/narrow_range=false` |
| OpDef 与芯片配置 | `op_host/fake_quant_with_min_max_args.cpp:18-57` | 默认值常量、`AddConfig("ascend950")`、`AddConfig("ascend350")`；`OP_ADD` |
| InferShape | `op_host/fake_quant_with_min_max_args_infershape.cpp:25-42` | `y.shape = x.shape`（`InferDataType` 已按 HOST-1 移到 op_graph） |
| InferDataType（op_graph） | `op_graph/fake_quant_with_min_max_args_graph_infer.cpp:21-28` | `IMPL_OP(...).InferDataType(...)`，输出 fp32 |
| Binary / simplified key | `op_host/config/ascend950/`、`op_host/config/ascend350/` | 单 bin fp32 配置；`simplified_key.ini` 的 key 形态 |
| 构建入口 | `CMakeLists.txt`、`op_kernel/CMakeLists.txt` | `SUPPORT_COMPUTE_UNIT "ascend950" "ascend350"`、`ACLNNTYPE aclnn_exclude`；kernel 仅 `arch35/fake_quant_with_min_max_args.cpp` |

### 1.2 Host Nudge（精度关键）

| 范式概念 | 包内位置 | 看什么 |
|---|---|---|
| Nudge 总入口 | `op_host/arch35/fake_quant_with_min_max_args_tiling_arch35.cpp:136-184` | `CalcNudge()`：由 `min/max/num_bits/narrow_range` 算 5 个标量并写入 TilingData |
| H1 独立 `scaleInv` | 同文件 `:144` | `(qMax-qMin)/(fMax-fMin)`，**不是** `1/scale` |
| H2 除法零点 | 同文件 `:147` | `qMin - fMin/scale`，**不是** `qMin - fMin*scaleInv` |
| H3 `std::round` + 开区间裁剪 | 同文件 `:151-158` | half-away；严格 `<` / `>` 判边界 |
| `nudgedMin/nudgedMax` | 同文件 `:160-161` | `(qMin-nudgedZeroPoint)*scale` / `(qMax-nudgedZeroPoint)*scale` |
| H5 `quantZero` 重算 | 同文件 `:164` | `floor(-nudgedMin*scaleInv + ROUND_BIAS)`，**不直接复用** `nudgedZeroPoint` |
| 非法/不可表示拦截 | 同文件 `:169-177` | `scale`/`scaleInv`/`nudged*`/`quantZero` 有限性检查；溢出/下溢走拒绝而非 NaN 传播 |
| TilingData 字段 | `op_kernel/arch35/fake_quant_with_min_max_args_tilingdata.h:24-32` | `blockFactor`、`baseLen`、`nudgedMin/Max`、`scale`、`scaleInv`、`quantZero` |

### 1.3 Kernel（RegBase）

| 范式概念 | 包内位置 | 看什么 |
|---|---|---|
| Kernel 入口 | `op_kernel/arch35/fake_quant_with_min_max_args.cpp:34-45` | `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`；`Init → Process` |
| 初始化 / 主循环 / 搬入 / 搬出 | `op_kernel/arch35/fake_quant_with_min_max_args_regbase.h:145/172/197/212` | `Init`、`Process`、`CopyIn`（`DataCopyPad`）、`CopyOut` |
| CastTrait | 同文件 `:41-46` | `FP32→S32` 用 `CAST_FLOOR`；`S32→FP32` 用 `CAST_RINT`；定义在 namespace/file scope（`constexpr static`） |
| 具名 VF（KERNEL-12） | 同文件 `:51-114` | `__simd_vf__ inline void FakeQuantWithMinMaxArgsVf(__ubuf__ float* yAddr, __ubuf__ float* xAddr, uint32_t count, uint16_t repeatTimes, 5 个 fp32 标量)`：自由函数、返回 void、VL 循环在 VF 体内（`uint16_t`，从 0 起）、无运行时分支 |
| 逐元素链 | 同文件 `:76-113` | VL=64（`:55`）；由 `Compute` 内 `asc_vf_call<FakeQuantWithMinMaxArgsVf>` 一次启动（`:245`） |
| NaN 自比较 | 同文件 `:83` | `Compare<NE>(nanMask, vX, vX)`（IEEE754：仅 NaN 与自身不等） |
| 截断（NaN 安全） | 同文件 `:86-91` | `CompareScalar<GT/LT>` + `Select`（先上后下），**不用 Min/Max** |
| 量化（先取整再减零点） | 同文件 `:98-101` | `Adds(-nudgedMin) → Muls(scaleInv) → Adds(ROUND_BIAS) → Cast<int32, FLOOR>`；注释明确禁止把 `quantZero` 前移 |
| 反量化 | 同文件 `:102-106` | `Cast<float, RINT> → Adds(-quantZero) → Muls(scale)`（floor 后相减，两操作数均为精确整数） |
| NaN 直通 | 同文件 `:109` | `Select(vY, vX, vY, nanMask)` |
| 写回 | 同文件 `:112` | `DataCopy<StoreDist::DIST_NORM_B32>`，mask 外不写 |
| VF 启动点 | 同文件 `:226-250` | `Compute`：`DeQue/AllocTensor → GetPhyAddr → asc_vf_call<...>(yAddr, xAddr, count, repeatTimes, 5 标量) → FreeTensor/EnQue` |

### 1.4 验证资产

| 范式验证要求 | 包内位置 | 看什么 |
|---|---|---|
| Tiling / Nudge UT | `tests/ut/op_host/test_fake_quant_with_min_max_args_tiling.cpp` | Nudge 常量、非法属性、tiling 字段的期望值 |
| InferShape UT | `tests/ut/op_host/test_fake_quant_with_min_max_args_infershape.cpp` | shape 透传 |
| Kernel UT | `tests/ut/op_kernel/test_fake_quant_with_min_max_args.cpp`、`..._tiling_def.h` | kernel 侧用例结构与 tiling 桩 |
| TF 插件 | `framework/fake_quant_with_min_max_args_tf_plugin.cpp` | TF `AutoMappingByOpFn` 属性映射 |
| GEIR 示例 | `examples/test_geir_fake_quant_with_min_max_args.cpp` | 图模式调用示例 |

---

## 2 与范式文档的对应关系

| 范式文档 | 本包提供的事实 |
|---|---|
| [../../../../generic/fake-quant-minmax.md](../../../../generic/fake-quant-minmax.md) §3 Host Nudge | `CalcNudge()` 的 H1–H5 真实写法与 TilingData 落点 |
| 同文件 §4 逐元素前向 | 具名 VF `FakeQuantWithMinMaxArgsVf`（KERNEL-12，`asc_vf_call` 启动）的比较+选择截断、`floor(z+ROUND_BIAS)`、floor 后减 `quantZero`、NaN 直通 |
| 同文件 §5 舍入与零点子口径 | 本包采用 **CANN A5/ops-nn 口径**（Host half-away + Kernel `floor(z+0.5)` + floor 后零点后移） |
| [../../../../patterns.md](../../../../patterns.md) §1 Step 0 | 属性驱动 per-tensor 假量化 → Elementwise + 本变体（不进场景 A/B/C） |
| [../../static-quant-kernel.md](../../static-quant-kernel.md) §9 | **注意**：其 fake-quant 专项是 **scale/zp + mask** 的 PyTorch 风格变体；本包是 **min/max args + 无 mask**，两者不是同一模型 |

---

## 3 阅读路线（按角色）

| 角色 | 建议顺序 |
|---|---|
| **设计者**（写 DESIGN.md） | 先读 [../../../../generic/fake-quant-minmax.md](../../../../generic/fake-quant-minmax.md) §3–§5 → 用 §1.2 对照 `CalcNudge()` 核对 H1–H5 → 再用 [../../static-quant-tiling.md](../../static-quant-tiling.md) 的 TilingKey/TilingData 组织方式 |
| **开发者**（写 kernel） | 先读 [../../static-quant-kernel.md](../../static-quant-kernel.md) 的公共框架 → 用 §1.3 定位 RegBase 链 → 只参考本包的**属性驱动、无 mask**路径，不要混入 §9 的 mask 分支 |
| **评审者** | 用 [../../design-spec.md](../../design-spec.md) 一致性检查表 + §1.2/§1.3 的行号锚点核对 Nudge 与运算顺序 |
| **测试开发者** | 用 §1.4 的 UT 结构为模板；Nudge 边界（`min==max`、`num_bits` 越界、区间溢出）与 NaN/±Inf 必须显式覆盖 |

---

## 4 已验证事实与未验证项

| 项 | 证据/状态 |
|---|---|
| 代码来源 | 以 ops-nn checkout `c56f7d0e` 的 `quant/fake_quant_with_min_max_args` 为基线；本包按 §6 做了 review 合规改造，不再逐字节一致（源 `README.md` 保留为 `README.ops-nn.md`） |
| 与安装包一致 | 改造前 kernel 文件与本机 CANN 9.3.0 安装包一致；改造后 `_regbase.h`/tiling 有 §6 的合规改动 |
| UT 资产 | 源仓自带；tiling UT 已随 HOST-4 改造同步（移除 TilingParse/CompileInfo），并补 rank 0/9 负例；其余 UT 未改 |
| Host 语法检查 | `g++ -std=c++17 -fsyntax-only` 对 `def.cpp`、`infershape.cpp`、`graph_infer.cpp`、`tiling_arch35.cpp` 通过（CANN 9.3.0 头文件；非完整构建） |
| Kernel 语义编译（KERNEL-12 改造后） | bisheng（CANN 9.3.0，`-x asc --npu-arch=dav-3510 --cce-aicore-only -O2`）编译直接包含 `_regbase.h` 并实例化 `<schMode=0>` 的 wrapper TU：**rc=0，0 error / 0 warning**。负向注入验证：VF 体内类型错误、在 `__simd_vf__` 内调用非 `__simd_callee__` 函数均被编译器拒绝。入口 `.cpp` 依赖 ops-nn 生成的 TPL/tiling 头，未在本地编译 |
| 本轮编译/上板 | **未上板**：KERNEL-12 改造只做了 bisheng 语义编译，未重新编译二进制包、未运行 UT/ST；本包作为代码级参考，不冒充本轮设备验证 |
| 构建 | 依赖 ops-nn/CANN 算子工程框架，不是独立 CMake 工程 |

---

## 5 与范式文档的引用关系

- 本包**不重复**范式知识——Nudge 公式、舍入子口径、精度判据全部以 [../../../../generic/fake-quant-minmax.md](../../../../generic/fake-quant-minmax.md) 为准。
- 本 README 的 §1 是两者之间的**唯一桥接**：左列是范式概念，右列是代码事实。
- 修改本包代码时须同步 §1 的行号锚点；本包以 ops-nn 为基线并保留 §6 的 review 合规改造，上游更新时需重新评估这些改造。

---

## 6 本仓 review 合规改造清单

为满足 `ascendc-code-review` 的 file-review 规则，本包在**保持 Nudge 公式、运算顺序、NaN/Inf 语义、分核/搬运结构不变**的前提下做了以下改造：

| 规则 | 改造 |
|---|---|
| HOST-1 | `InferDataType` 从 `op_host/..._infershape.cpp` 迁到 `op_graph/fake_quant_with_min_max_args_graph_infer.cpp`，改用 `IMPL_OP(...).InferDataType(...)` |
| HOST-4 | 删除 `TilingParse` 与 `FakeQuantWithMinMaxArgsCompileInfo` 平台字段；Tiling 内直接 `context->GetPlatformInfo()` 获取 `GetCoreNumAiv()` / `GetCoreMemSize(UB)` |
| LOG-2 | `TilingFor` 正常路径改用 `OP_LOGD(context, ...)`；仅 `context == nullptr` 判空分支保留字符串 |
| GEN-4.2 | 新增 `UB_RESERVE_BYTES` / `IO_BUFFER_NUM` / `ROUND_BIAS` / `DEFAULT_MIN/MAX/NUM_BITS` 等命名常量；kernel 使用 `FAKEQUANT_ROUND_BIAS` |
| RED-3 | `GetOpParam` 增加 rank、维度非负、乘法前溢出校验；`totalLen_` 上界限制为 `INT64_MAX/2` |
| TOPK-6 | 显式校验 rank ∈ [1,8] |
| KERNEL-12 | `Compute` 内上游内联向量作用域块提取为具名 `__simd_vf__` 函数 `FakeQuantWithMinMaxArgsVf`（自由函数、仅 `__ubuf__` 指针 + 内置标量、返回 void、VL 循环在 VF 体内且循环变量 `uint16_t`、无运行时分支）+ `Compute` 内一次 `asc_vf_call<...>` 启动；指令链、CastTrait、掩码用法不变；bisheng dav-3510 语义编译通过 |

改造同时同步了 tiling UT（移除 TilingParse/CompileInfo，补 rank 0/9 负例）；kernel UT 无需改。改造后仍需在 ops-nn/CANN 算子工程框架中重新编译二进制并运行 UT/ST（含 `num_bits=16`、NaN/±Inf、空 Tensor）；**本轮未上板**，不在本包内宣称设备验证结果。
