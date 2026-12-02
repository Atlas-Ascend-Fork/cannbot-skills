# 参考资料：适配模式判定（Pattern A ~ E）

Stage 1 必读。对目标算子按顺序判定命中模式；可叠加（同一算子常同时命中 B + host 调整）。判定素材来自 4 个算子仓 48 个已适配算子（训练集 24 个实测提炼）。

## 判定流程

```
1. 算子 op_kernel 是否已有独立 arch92 目录，且实现差异较大（不同算法/调度器）？
   → 是 → Pattern D（arch92 专属 kernel）
2. 入口 kernel cpp 中是否用 KERNEL_TASK_TYPE / KERNEL_TASK_TYPE_DEFAULT 直接声明核型？
   → 是 → Pattern A（入口条件宏）
3. 核型是否经 tiling key 头文件的 ASCENDC_TPL_KERNEL_TYPE_SEL / 宏间接选择？
   → 是 → Pattern B（宏映射）或 Pattern C（模板维度）
4. 是否通过共享宏（AUTO 等）由框架解析核型？
   → 是 → Pattern E（AUTO 映射）
5. host tiling / kernel 内部还有核数、配对、调度差异 → 一律叠加"共性适配点 P1~P8"。
```

## Pattern A：入口条件宏（最普遍，约半数算子）

**特征**：核型在 kernel 入口 cpp/头文件直接声明。

**改法**：在声明处包 `__NPU_ARCH__` 条件，920 分支选 `MIX_AIC_1_1`，原 3510 分支保持 `MIX_AIC_1_2`：

```cpp
// rotate_quant.cpp:40-44（样板）
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1); // DAV_9201/DAV_9202(AIC:AIV=1:1)
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
```

变体：
- `KERNEL_TASK_TYPE(key, ...)` 按 tiling key 逐个分支（conv3d_transpose_v2.cpp:68-70、mhc_pre_sinkhorn apt.cpp:36-39）
- 宏别名双写：`#if defined(__DAV_920R1__) || defined(__DAV_920R2__) || (defined(__NPU_ARCH__) && (9201||9202))`（mhc_pre_sinkhorn_backward_entry_arch92.h:48）
- 920 专属 include + 专属 DEFAULT：`#if 9201||9202 → #include "xxx_920.h"`，头内再 `KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_1)`（quant_batch_matmul_v4_920.h:73,80）
- 不同 kernel 入口函数各自声明（quant_flash_attn.cpp:323/441）
- 功能宏门控：先在独立 arch_select 头中按多种守卫拼写聚合出特性宏，入口按特性宏分支（quant_block_sparse_attn 样板：`quant_block_sparse_attn_arch_select.h:10-23` 以 `DAV_9201/DAV_9202/__DAV_9201__/__DAV_9202__/__NPU_ARCH__==9201||9202` 多写法定义 `QBSA_ARCH_9102R1`，入口按其选 tiling data 与核型）。多写法兼容用于屏蔽不同工具链版本宏差异。

**适用**：实现主体在 3510/920 间可复用，只差核型与少量分支。

## Pattern B：tiling key 宏映射（host tilingKey 不变）

**特征**：核型由 tiling key 头文件中的宏间接选择；host 下发的 tilingKey 数值与模板参数组合保持不变，仅 device 侧实例化核型随架构映射。

**改法**：宏定义处加架构分支：

```cpp
// 样板（新代码 MUST 双覆盖 9201/9202）
// A6(ascend960) AIC:AIV为1:1，混合核型由AIC_1_2映射为AIC_1_1
// 仅影响device侧kernel实例化核型，不影响GET_TPL_TILING_KEY生成的tilingKey值
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#define APT_MM_ALL_REDUCE_MIX_AIC_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define APT_MM_ALL_REDUCE_MIX_AIC_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif
```

**注意**：上游存量代码存在仅判 `9201` 的写法（如 `matmul_all_reduce_apt_tiling_key.h:22`），复用/引用时属于"9202 未覆盖"——按 [route.md](../route.md) CV11 分支铁律 C4，交付前必须补 9202 论证或标注 `9202=NEEDS_EVIDENCE`，新写代码一律双覆盖。

同型样板：`MMRS_MIX_AIC_TYPE`（matmul_reduce_scatter_v2_apt_tiling_key.h:22-27）、`MATMUL_ALLTOALL_ORIGINAL_KERNEL_TYPE_SEL`（matmul_allto_all_tiling_key.h:40-44）、`ALL_GATHER_MATMUL_V2_MIX_AIC_TYPE`、`FIA_ARCH35_TASK_TYPE`（fia_arch35_common.h:25-28，KERNEL_TASK_TYPE 级）、`BLOCK_ATTN_RES_PREPARE_MIX_KERNEL_TYPE`、`MHC_PRE_TPL_KERNEL_TYPE`（mhc_pre_tiling_key.h:28-33）、`TQBMM_MIX_AIC_KERNEL_TYPE`、`QUANT_GROUPED_MAT_MUL_ALLTO_ALLV_MIX_AIC_TYPE`、`A2AVGMM_ORIGINAL_KERNEL_TYPE_SEL`。

**host 侧配套**：核型映射后 host 下发核数仍按 960 实际硬件（1:1）计算；若 host 曾按 1:2 假设推导核数/分工，必须同步改（见 cv11-core-pairing-sync.md P2）。

## Pattern C：模板维度 / #elif 整套模板选择

**特征**：950 与 960 使用不同的模板集合（调度器、能力面不同），核型随整套模板切换。

**改法**：
- `#elif` 架构分支选整套模板（mat_mul_v3 的 arch35/mat_mul_tiling_key.h:71-72：`#elif 9201||9202 → ASCENDC_TPL_MIX_AIC_1_1`，3510 分支 1_2；grouped_matmul 的 gqmm_tiling_key.h:119-125 同型）
- SOC_VERSION_TYPE 模板维度：给 SOC 维度增加 920 枚举值并与 1_1 绑定（weight_quant_batch_matmul_v2_arch35_tiling_key.h:90-96 枚举 `WQBMMV2_SOC_DAV9201=6`，:645 起 `#if 9201||9202 → ARGS_SEL(MIX_AIC_1_1, SOC=WQBMMV2_SOC_DAV9201,...)`；dual_level_quant_batch_matmul_tiling_key.h:78-80 同型）
- 能力裁剪：920 分支同步收窄模板空间（grouped_matmul non_quant：920 只保留无激活组合，注释 "DAV_9201/9202 only support non-quant matmul without activation; mixed kernels use AIC:AIV = 1:1"）

**适用**：matmul/gmm 类大模板算子；950/960 调度器或能力面本就分叉的场景。

## Pattern D：arch92 专属 kernel

**特征**：960 实现与 3510 差异大（不同调度、不同任务划分），复用代价高于重写。

**改法**（flash_attention_score_grad_apt.cpp:29-37 样板）：

```cpp
#if (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)))
#include "arch92/flash_attention_score_grad_entry_david.h"
#include "arch92/flash_attention_score_grad_template_tiling_key_david.h"
...
#else
#include "arch35/flash_attention_score_grad_entry_regbase.h"
...
#endif
```

arch92 目录自带：entry（含 `KERNEL_TASK_TYPE_DEFAULT(MIX_AIC_1_1)`）、template_tiling_key、tiling_data、kernel 实现。host 侧建 `op_host/op_tiling/arch92/`（独立 tiling 类，如 `MhcPreSinkhornBackward960Tiling`），配 `config/ascend960dt|pr/` binary 配置。可共享代码放 `arch35_92/`（mega_moe 模式：common 文件内 `#if 9201||9202` 微分支）。

**适用**：FA/SFA grad 系列、mega_moe、mhc_pre_sinkhorn_backward、compressor（arch92/compressor_kernel_arch92.h）。

## Pattern E：AUTO 宏映射

**特征**：核型经共享 `ASCENDC_TPL_MIX_AIC_AUTO` 宏解析。

**改法**：在 AUTO 定义处加架构分支（conv/common/op_kernel/arch35/conv_tilingkey.h:21-25 样板）：

```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && defined(ASCENDC_TPL_MIX_AIC_1_1)
#define ASCENDC_TPL_MIX_AIC_AUTO ASCENDC_TPL_MIX_AIC_1_1
#elif defined(ASCENDC_TPL_MIX_AIC_1_2)
#define ASCENDC_TPL_MIX_AIC_AUTO ASCENDC_TPL_MIX_AIC_1_2
#endif
```

**适用**：conv2d_v2/conv3d_v2 等通过 conv/common 共享 tiling key 的算子。注意 `defined(ASCENDC_TPL_MIX_AIC_1_1)` 分支只在模板参数显式携带 1_1 时命中，AUTO 默认解析到 1_2 分支。

**配套改动（测试校准项）**：AUTO 算子的 kernel/host 常伴随结构级 920 分支，需一并核对：
- kernel 类成员/工具类按架构增删（conv2d_v2_api_impl.h:133：920 分支新增 `Conv2dFunc::Weight5HDProcessTools<Intf>` 成员）
- def/注册层按架构挂接 binary config（conv3d_v2_def.cpp:196-197 `AddConfigByArch(DAV_9201/9202, aicoreConfigDav3510)` 复用 950 配置）
- host tiling 按 DAV_9201/9202 走能力门控（conv3d_v2_api_tiling.cpp:56 等）

## 识别陷阱

1. `__CCE_AICORE__ == 220`（910B）、`__NPU_ARCH__ == 3003/3113`（310 系列）分支里的 `MIX_AIC_1_1` 与 960 无关，不要混改（matmul_all_reduce_tiling_key.h:429 的 220 分支、fused_infer_attention_score.cpp:64 的 3003/3113 分支）。
2. 无条件 `KERNEL_TASK_TYPE(key, MIX_AIC_1_1)` 可能是 **950 的 CV 1:1 场景备选**（mhc_pre_sinkhorn 3000/4000 key、text_gated_residual 14/21 key），不是 960 适配点，不得据此判定已适配。
3. 注释中的 `MIX_AIC_1_2`（dump 分析脚本、说明文字）不是声明。
4. 同文件不同入口的多个 `KERNEL_TASK_TYPE_DEFAULT` 各自独立生效，都要覆盖。

## Pattern F：架构分派宏的 960 值（实测校准）

**实测**：`__CCE_AICORE__` 在 Ascend950 为 `310`，在 Ascend960（9201/9202，CCEC dav-c310）为 **`920`**，910B 为 `220`。大量 arch35/A5 实现用 `#if __CCE_AICORE__ == 310` 分派；只加 `AddConfig("ascend960dt/pr")` 而不扩这个守卫时，960 会走 910B `#else` 分支，典型报错：

- `using namespace NpuArch;` → `error: expected namespace name`（arch35 头未 include）
- `unknown type name 'ScaleGranularity'` / `no template named 'TileCopyTla'`（A5 专用类型未定义）

**改法**（op_kernel/op_host 全量 grep，含共享头）：

```cpp
// == 310 → 310 || 920
#elif defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310 || __CCE_AICORE__ == 920)
// != 310 → != 310 && != 920
#if (__CCE_AICORE__ != 310 && __CCE_AICORE__ != 920)
```

**不要动**：`== 220`、`< 220`、`> 300`（920 天然命中 `> 300`）、`== 200`。

**配套**：`__NPU_ARCH__ == 3510` 守卫同样会漏 9201/9202。复用 arch35 实现时必须同步扩为 `3510 || 9201 || 9202`，否则链接期报未定义符号（实测 cholesky：`Cholesky<T>::ProcessTrilCube/ProcessTriuCube()` undefined on 960）。

**9202 编译器限制（实测）**：shared `blaze` 头中 `constexpr uint64_t x = asc_get_vf_len();` 在 9202（ascend960pr）不被识别为常量表达式，`scale_mx_bias.h`/`shift_w4_to_w8.h` 等报 `constexpr variable ... must be initialized by a constant expression`。9201（dt）可过。若算子宣称 9202 覆盖，需把这些 `constexpr` 改为运行期 `const`（或等编译器修复）；否则交付标注 `COVERAGE=9201`。

## Pattern G：第三方 A5 库（Catlass/Blaze/tensor_api）的 920 覆盖缺口（实测）

复用 950 arch35 实现时，`third_party/catlass`、`third_party/ops-tensor`（Blaze/tensor_api）被一并带入。这些库的 `__NPU_ARCH__ == 3510` 守卫尚未覆盖 9201/9202，典型现象：

1. `catlass/gemm/tile/ascend950/copy_l0c_to_ub.hpp`：`CFG_ROW_MAJOR_UB`/`CFG_COLUMN_MAJOR_UB` 未定义（`#if 3510`）。
   规避：op 侧兼容头（在 `CATLASS_ARCH` 定义之后）为 920 补定义这两个常量；或等 catlass 上游支持 920。
2. `blaze/gemm/tile/*` + `tensor_api`：链接期 `undefined symbol: asc_copy_gm2ub_align/asc_copy_ub2gm_align`（10 参 9201 重载未被发射）。
3. `mixed_quant_sparse_flash_mla` 等 mx/fp8 路径：backend 报 `fp8e8m0/... type only supports pointer operations, scalar float type semantics are not supported`，920 标量语义不完整。

**处置**：Stage 1/2 先对目标算子 grep `third_party` 依赖与 mx/fp8 实例化；受上述缺口影响的算子，9201 本身即受阻时统一标注 `CV11=BLOCKED COVERAGE=NONE BLOCK_REASON=NEEDS_THIRD_PARTY`，不得标成 `COVERAGE=9201`，也不得仅凭“补了 AddConfig + 1:1 核型”宣称 960 可用。若必须在当前版本交付，优先选择不经过 Blaze/Catlass A5 定制的实现路径，或拉齐 catlass/ops-tensor 的 920 支持后再开启 960 注册。

## Pattern H：920 专用编译/运行时限制（逐算子验证发现）

1. **PyPTO 仅认 3510**：`compressor_grad`、`sparse_flash_mla_softmax_l1_norm` 在 PyPTO codegen/runtime 阶段报 `unknown arch '9201'; expected ... '3510'`。此类算子必须等 PyPTO 支持 920，或在 960 上关闭 PyPTO 路径。
2. **CANN 9.3 的 dav_9201 reg_compute 头**：`flash_attention_score` 在 `kernel_reg_compute_datacopy_load_impl.h` 报 static_assert / `vlds` 无匹配，属 CANN 9201 基础库实现缺口。
3. **向量循环约束更严**：`mhc_pre_backward` 报 `Loop bound should be divided by the step value with no remainder` 与 `expected type of ops in vector loop cond is uint16_t [-Wcce-compat]`。920 编译器把 950 可接受的循环边界/步长类型组合视为错误；需要把循环上界改为编译期可整除的 `uint16_t` 常量，或重写为带 mask 的固定 tripcount。
4. **fp8/fp4/hif8 标量语义**：`msa_index_score`、`mixed_quant_sparse_flash_mla` 的部分变体报 `scalar float type semantics are not supported`。只能规避对应 dtype/变体，或等编译器支持。

**结论**：全量逐算子构建是必须的；仅靠静态守卫与 AddConfig 不能证明 960 可用。9201 本身受阻的算子统一标注 `CV11=BLOCKED COVERAGE=NONE BLOCK_REASON=NEEDS_<PYPTO/CANN/COMPILER>`；仅 9202 受阻而 9201 可用时才标 `COVERAGE=9201`。
