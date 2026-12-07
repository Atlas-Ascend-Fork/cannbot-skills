# Quantization 范式 CANNBotDSL 语言适配层

> **层级**：CANNBotDSL 语言适配层（adapters/dsl/）。语言中立的量化模型见 [../../generic/index.md](../../generic/index.md)；范式入口与语言路由见 [../../patterns.md](../../patterns.md)；通用兜底方法见 [../../../general-methodology-dsl.md](../../../general-methodology-dsl.md)。
>
> **版本前提**：CANNBotDSL 0.8.3，Ascend950DT_9582 / DAV_3510。本文的 API、能力真值与经验按该版本核对；换版本/芯片时重新核对，不把数值当跨代际常量。
>
> **覆盖范围**：本适配层当前只沉淀 **属性驱动 per-tensor fake-quant（TF min/max args 变体）** 的 DSL 落地。scale/zp 输入、MX、动态量化等场景可复用本层的查询/组织原则，但其 kernel 路径与能力需另行补证，不能直接套用本变体。建设 DSL 的 MX / 场景 A / B / C 知识时，以 cannbot-dsl 仓 `samples/vector` 中的 `dynamic_mx_quant` 类样例为评估起点（先核对版本与验证状态，再决定是否沉淀），不要从 AscendC 模板直接翻译。
>
> **权威实现**：[example/fake_quant_with_min_max_args_dsl](example/README.md)——AscendC arch35 `fake_quant_with_min_max_args` 的逐项翻译，已通过目标设备验证（见 §5）。本目录文档描述的是该 example 的设计；文档与 example 不一致时**以 example 为准**（[../../patterns.md](../../patterns.md) §4 规则 5/8）。

## 1 定位

本目录承载量化范式中**强耦合 CANNBotDSL（下文简称 DSL）**的知识：Host Nudge 的 Python 实现、与 AscendC 同构的 baseLen/blockFactor 切分、动态 N 编译/启动、RingBuffer depth=2、VF SIMD 假量化链与陷阱。

```text
量化通用模型/公式（generic/）× DSL 实现细节（本目录，以 example 为准）→ DSL 设计与代码产出
```

与 AscendC 适配层的根本差异：

| 维度 | AscendC 适配层 | DSL 适配层 |
|------|----------------|------------|
| Tiling 载体 | `TilingData` / `TilingKey` / `OpDef` | Host Python 计算标量 + `Dim` + `TensorSpec` + `compile`；`base_len` 为编译期常量 |
| platform 参数 | `GetPlatformInfo`/`CompileInfo`（按规则用 Tiling 内查询） | `get_platform_info(stream).vector_core_num` / `get_mem_size("ub")` 直接查询 |
| 逐核区间 | TilingData 下发 blockFactor/blockTailFactor | Host 只传 `block_dim`；Kernel 用 `get_block_num()/get_block_idx()` 按 AscendC 同一公式复算 `blockFactor`，尾核取余量 |
| Buffer | `TBuf`/`TQue`/`TPipe` | `RingBuffer`（x/y 各 depth=2）+ `mem_copy` |
| 计算 | `AscendC::Reg::*` / 具名 `__simd_vf__` + `asc_vf_call`（KERNEL-12） | `cannbotdsl.ops.reg.v*` + `vf(mode="simd")` |
| 启动 | `kernel[bn]` + `SetBlockDim` | `@host` 内以 `kernel[block_dim]` 启动，`block_dim` 作为 int64 参数 |
| 导出 | op_api/aclnn/二进制包 | `cannbotdsl.aot.export` + `build_program` |

## 2 阅读路径

| 任务阶段 | 入口 | 内容 |
|----------|------|------|
| 设计约束 | [design-spec.md](design-spec.md) | DSL 设计必填要素与一致性检查 |
| 能力真值 | [capability-mapping.md](capability-mapping.md) | `vl-fp32`/`ub-block`/`ub-capacity`/`core-num` 等量化谓词的 DSL 真值与查询方式 |
| Host 启动/切分 | [tiling.md](tiling.md) | baseLen 推导、blockFactor/tail 切分与 Kernel 复算、动态 N 编译与按 base_len 缓存、AOT 导出 |
| Kernel/VF | [fake-quant-kernel.md](fake-quant-kernel.md) | Host Nudge、校验顺序、RingBuffer 顺序流水、VF 链（与 AscendC 指令顺序一致）、NaN/Inf/空 Tensor |
| 陷阱 | [pitfalls.md](pitfalls.md) | `vmin/vmax`、`vcast` 舍入、掩码、补齐区、槽复用、资源写死等错题 |
| 参照实现（权威） | [example/README.md](example/README.md) | DSL 基例：AscendC 逐项翻译 |
| 语言中立语义 | [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) | Nudge 公式、TF/CANN 子口径、不变量与判别义务 |
| AscendC 对照 | [../ascendc/index.md](../ascendc/index.md) | 只读对照组织方式，不复制其 API/模板 |

## 3 强制规则（生成前必读）

1. **先确认变体**：只有「属性驱动 + 单输入 + 无 mask + 无广播」的 per-tensor fake-quant 才走本层；`_vars`/per-channel/scale-zp/MX 不走本层，按场景路由补证。
2. **Nudge 在 Host、用 numpy.float32**：独立 `scale_inv`、除法零点、round-half-away、开区间裁剪、`quant_zero` 重算；不能用 Python float 双精度替代。校验与 Nudge 全部在分配/启动之前完成（空 Tensor 也要先过校验）；属性类错误抛带 `error_code` 的异常（`attribute_value_out_of_range` / `dtype_not_supported`），device/layout/rank 类错误为普通 `ValueError`。
3. **动态 N 程序按 base_len 缓存**：`Dim("N", min=0, max=None)` + 一个 `TensorSpec`；`base_len` 是编译进 kernel 的常量，`n < 8192` 时取 `ceil(n/64)*64`，运行期按需编译并进程级缓存（变体数有界，最多 128 个）；不按 `n` 逐值枚举 `TensorSpec`；空 Tensor 在 Host 早退、不编译不启动。
4. **base_len 必须查询推导**：`max_base_len = ((ub − 2048) // (2 × 2 × 4)) // 64 × 64`（in/out 两类 buffer × depth 2 × fp32）；`base_len = min(8192, max_base_len)`；`max_base_len <= 0` 报错；禁止写死 253952 / 15744。
5. **核划分与 AscendC 同构**：`num_core = min(core_num, ceil(n/64))` → `bf = align_up(ceil(n/num_core), 8)` → `num_core = min(ceil(n/bf), core_num)`，要求 `0 < block_tail ≤ bf`；Kernel 用 `get_block_num()/get_block_idx()` 复算 `bf`，尾核取余量、越界核 `count=0`。
6. **VF 链顺序冻结（与 AscendC 指令顺序一致）**：`vne(x,x)` 标记 NaN → `vgt/vselect` 上截断 → `vlt/vselect` 下截断 → `vsub/vmul/vadd/vfloor` → `vcast int32` → `vcast float32` → `vsub(quant_zero)` → `vmul(scale)` → `vselect(x, y, nan)` 直通 → `vstore`；不预净化 NaN；`quant_zero` 在 floor **之后**相减（两操作数均为精确整数，fp32 域相减与 int32 域逐位等价）；同一余数掩码贯穿。
7. **禁止 AscendC 写法污染**：不引入 TilingData/TilingKey/OpDef/TBuf/TQue/`AscendC::Reg::`；不把 cacheLine 切核模板直接搬入 DSL。
8. **生产 Kernel 无打印/probe**；Host 不用 torch 设备算子补算/初始化公开结果；只做元数据、分配、零拷贝视图。

## 4 能力映射

量化通用层引用的能力谓词以 [capability-mapping.md](capability-mapping.md) 为 DSL 真值；关键值（目标卡）：`vl-fp32=64`、`ub-block=32B`、`ub-capacity=253952`（查询）、`core-num=64`（查询）。`cacheline` 在 DSL 不适用，切核对齐用 32B（8 个 fp32 元素）；`atomic-dtype`/`fp8-overflow-ctrl` 在本变体不适用。

## 5 参考实现与验证

- 本适配层的全部落地口径来自 [example/fake_quant_with_min_max_args_dsl](example/README.md)：Host Nudge（numpy.float32）、AscendC 同构 baseLen/blockFactor 切分、动态 N 编译（按 base_len 缓存）、RingBuffer depth=2 顺序 CopyIn/Compute/CopyOut、与 AscendC 同序的 VF 链。
- 该 example 已验证：`n=6`（含 NaN/±Inf）、`n=1000`、`n=4097`（尾段）、`n=10000`、`n=2e6`（多 tile）、`num_bits=16`、`narrow_range`、`num_bits=2`，输出与独立 CPU Golden **逐位一致**（maxdiff=0，NaN 位置一致）；交付 testcase 80/80 active case 通过（blackbox 26 / whitebox 19 / tdd 35）。设备 Ascend950DT_9582，DSL 0.8.3。
- 新算子复用本层时，验证义务不低于上表（小 shape、尾段、多 tile、空 Tensor、NaN/±Inf、`num_bits=16`、窄域）；只做 CPU/编译自检不能替代设备验证。
- DSL 权威资料：cannbot-dsl 仓（开源：https://gitcode.com/cann/cannbot-dsl ）`docs/zh/guide/`（编程模型）与 `docs/zh/api/`（API 详情）；以目标安装版本的公开签名为准。

## 6 消费规则

1. 语言路由命中本适配层后，**只读本适配层 + 量化通用层**，不加载 AscendC 适配层、不复制其 API/模板。
2. 单个子问题最多展开 5 个叶子文档；仍未闭环则拆分子问题。
3. 能力真值以 [capability-mapping.md](capability-mapping.md) 为准；"待验证"项作为假设输出并附验证义务，不编造数值。
4. 当前只覆盖属性驱动 per-tensor fake-quant；其他量化场景在 `patterns.md` 的语言路由下报告适配缺口，不静默套用本变体。
5. 设计、实现与验收使用同一版本依据；API 签名以实际安装版本核对，不能以同名符号或版本号相同证明整段兼容。
6. 文档与 example 冲突时以 example 为准，并回填本文档族。
