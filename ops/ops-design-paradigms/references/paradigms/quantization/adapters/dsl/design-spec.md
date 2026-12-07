# Quantization DSL 设计约束（design-spec）

> **层级**：DSL 语言适配层。适用范围：属性驱动 per-tensor fake-quant（TF min/max args）。语言中立语义见 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md)；能力真值见 [capability-mapping.md](capability-mapping.md)。
>
> **落地口径以 [example](example/README.md) 为准**：下表"依据"列指向的文档描述的是该 example 的设计。

## 输入与输出

**输入**：`spec.yaml` 的数学语义、公开属性、shape/dtype/layout 范围；目标平台与设备事实；当前 DSL 版本。

**输出**：单文件 DESIGN.md（由调用方指定路径），至少覆盖：接口与支持域、校验顺序与错误码、Host Nudge 标量、动态 N 编译/缓存/导出、baseLen 推导与核间划分、RingBuffer/流水、VF 计算链、空 Tensor/特殊值、验证方案与待补证项。

## 必填设计要素

| 主题 | 设计必须写清 | 依据 |
|------|--------------|------|
| 接口与支持域 | 公开 Python 参数、dtype=float32/rank 1~8/连续 ND、空 Tensor、错误码与校验顺序（校验与 Nudge 在分配/启动前完成，空 Tensor 也先过校验） | [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) §1–§2、[fake-quant-kernel.md](fake-quant-kernel.md) §2 |
| Host Nudge | `qmin/qmax/scale/scale_inv/zp_from_min/nudged_zp/nudged_min/nudged_max/quant_zero` 的 fp32 顺序；H1–H5 稳定性措施 | 同文件 §2 |
| 编译/导出 | `Dim("N", min=0)`、`TensorSpec`、5 个 fp32 标量 + `block_dim` int64、`build_program(base_len)`、程序按 `base_len` 进程级缓存（变体数有界）、`@export` 复用同一工厂导出 canonical 变体 | [tiling.md](tiling.md) §4 |
| 容量 | `get_mem_size("ub")` 查询、`base_len` 公式（`(ub−2048)//16//64×64`，上限 8192，`n<base_len` 时 `ceil(n/64)×64`）、`base_len ≥ 64` | [tiling.md](tiling.md) §2 |
| 核间划分 | `num_core = min(core_num, ceil(n/64))` → `bf = align_up(ceil(n/num_core), 8)` → `num_core = ceil(n/bf)`；`0 < block_tail ≤ bf`；Kernel 用 `get_block_num()/get_block_idx()` 复算；越界核 `count=0` | [tiling.md](tiling.md) §3 |
| Kernel | RingBuffer `(1, base_len)` depth=2、顺序 CopyIn/Compute/CopyOut（AscendC Process 同构）、`mem_copy` 绑定 actual、尾块 mask、x/y 分离无原地复用 | [fake-quant-kernel.md](fake-quant-kernel.md) §3 |
| VF 链 | `vne(x,x)` 标 NaN → `vgt/vlt + vselect` 截断 → `floor(z+0.5)` → `vcast int32` → `vcast float32` → 减 `quant_zero` → `vselect(x, y, nan)` 直通 → `vstore` 只写有效 lane | 同文件 §3.3 |
| 特殊值 | NaN 直通（仅末尾恢复，不预净化）；±Inf 截断到端点格点；空 Tensor 不编译不启动；`num_bits=16` 时 floor 后减零点 | 同文件 §3.3–§5 |
| 验证 | 单 VL 含 NaN/±Inf（`n=6`）、`n=1000`、尾段（`n=4097`）、核数收缩（`n=10000`）、多 tile（`n=2e6`）、空 Tensor、`num_bits=16`、窄域、`@export` canonical 变体 | 同文件 §5 |
| 能力依据 | 目标版本实际 API 签名、`VECTOR_REG_WIDTH`、`get_mem_size`、`get_platform_info`、RingBuffer/`mem_copy`/`v*` 的存在性 | [capability-mapping.md](capability-mapping.md) |

## 一致性检查

- [ ] 没有 `TilingData` / `TilingKey` / `OpDef` / `SetBlockDim` / `TilingParse` 的 AscendC 写法
- [ ] 核数、UB、对齐粒度、`base_len` 均来自查询或具名常量，没有写死目标卡数值
- [ ] 动态 N 程序按 `base_len` 缓存、变体数有界（64 的倍数、≤ 128 个）；不按 `n` 逐值枚举 `TensorSpec`；AOT 导出 canonical 变体
- [ ] 空 Tensor 在 Host 早退，不编译、不启动（校验与 Nudge 仍先执行）
- [ ] `base_len` 由实际 `get_mem_size("ub")` 按 `(ub−2048)//16//64×64` 推导，`min(8192, …)`，且为 64 倍数
- [ ] 核区间：前 `num_core−1` 核各 `block_factor`、尾核余量 `> 0`、越界核 `count = 0`；Kernel 复算公式与 Host 一致
- [ ] VF 链顺序与 example 一致：NaN 仅末尾 `vselect` 恢复、不预净化；`quant_zero` 在 floor 后相减（两操作数为精确整数）；与 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) §4 代数等价
- [ ] `scale_inv` 独立除法；`quant_zero` 由 `nudged_min` 重算；未把减法前移进 floor 前
- [ ] 所有 `v*` 使用同一余数掩码；`vstore` 只写有效 lane
- [ ] 多 tile（`n=2e6`）与尾段（`n=4097`）有设备验证安排
- [ ] 生产 Kernel 无打印/probe；Host 无 torch 设备算子补算
- [ ] 未验证 API/能力登记为待验证，未用 AscendC 行为推定 DSL 行为

## 按主题读取

| 主题 | 文档 |
|------|------|
| 通用量化模型与 fake-quant 变体 | [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) |
| 场景判定与语言路由 | [../../patterns.md](../../patterns.md) |
| DSL 能力真值 | [capability-mapping.md](capability-mapping.md) |
| Host 启动/切分/编译缓存 | [tiling.md](tiling.md) |
| Kernel/VF 实现 | [fake-quant-kernel.md](fake-quant-kernel.md) |
| DSL 陷阱 | [pitfalls.md](pitfalls.md) |
| DSL 通用方法 | [../../../general-methodology-dsl.md](../../../general-methodology-dsl.md) |
| 参照实现（权威） | [example/README.md](example/README.md) |
| AscendC 对照（只读对照，不复制 API） | [../ascendc/index.md](../ascendc/index.md) |
