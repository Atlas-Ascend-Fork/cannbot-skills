# Quantization 范式 CANNBotDSL 能力映射

> **层级**：DSL 语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中量化通用层引用的能力谓词给出 DSL 真值与实体；语言中立公式见 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md)。
>
> **版本前提**：以下真值基于 CANNBotDSL 0.8.3（Ascend950DT_9582 / DAV_3510）的实际接口与已验证实现。换版本或换芯片时重新核对，不把本文数值当成跨代际常量。

## 1 通用谓词真值表

| 谓词 | DSL 真值 | 获取方式 / 实体 | 说明 |
|------|---------|----------------|------|
| `vl-fp32` | **64 lane**（256 B / 4 B） | `cannbotdsl.VECTOR_REG_WIDTH // sizeof(float32)`；实现中以 `_VECTOR_LANES` 具名常量承载 | 一个满向量寄存器处理 64 个 fp32；尾段用 `update_mask` 收敛 |
| `cacheline` | **不适用**（DSL 无 cacheline 概念） | — | 不要把 AscendC 的 `cacheLine` 切核模板直接搬入 DSL；DSL 侧以 `ub-block` / 32B DMA 单元作为切核与对齐粒度 |
| `ub-block` | **32 B** | `_DMA_ALIGNMENT_BYTES = 32`；`mem_copy` 目的侧按 32B 对齐补齐；`Tensor`/`Buffer` 分配按编译布局核对 | 32B 对齐是 DMA 与向量访存的架构粒度；fp32 对应 8 个元素（`_ALIGNMENT_ELEMENTS`） |
| `ub-capacity` | 查询值，目标卡 **253952 B** | `cannbotdsl.get_mem_size("ub")`（Host、在当前 `torch.npu.device(x.device)` 上下文中查询） | 禁止写死 248KB/253952；`base_len` 必须由查询值推导（见 [tiling.md](tiling.md)） |
| `core-num` | 查询值，目标卡 **64** | `get_platform_info(stream=stream).vector_core_num`；Kernel 内 `get_block_num()` | 禁止写死 64；Host 用查询值决定 launch block 数，Kernel 用 `get_block_num()` 复核 |
| `atomic-dtype` | 本变体 **不使用** | 若其他量化变体需要跨核归约，核对 `cannbotdsl.simt.atomic_*` 的实际 dtype 白名单 | 本属性驱动 fake-quant 是单遍逐元素，无 atomic；不为“可能用到”引入原子路径 |
| `fp8-overflow-ctrl` | 本变体 **不适用** | fp32/fp16 变体不涉及 FP8 输出 | 若扩展 FP8 输出，先核对目标版本的 FP8 cast/饱和 API，不假设 AscendC 行为 |

> **原则**：通用层只引用谓词名；DSL 适配层给出真值与获取方式。标注“查询值”的项必须在当前设备/stream 上实际查询，不能以本文目标卡数值代替运行时查询。

## 2 DSL 专属能力与约束

| 能力/约束 | DSL 形态 | 对量子算子的影响 |
|-----------|---------|------------------|
| SIMD VF | `cannbotdsl.lang.vf.vf(mode="simd")` + `cannbotdsl.ops.reg` 的 `v*` 接口 | 逐元素量化链在寄存器级完成；尾段用 mask，不按标量循环展开 |
| 动态 N | `Dim("N", min=0, max=None)` + `TensorSpec((N,), dtypes.float32)` | 一个编译程序覆盖同一 `base_len` 下的全部合法 numel；`base_len` 是编译期变体键（`n < 8192` 时 `ceil(n/64)*64`，有界），按 `base_len` 缓存；不按 `n` 逐值枚举 |
| 标量参数 | `@host`/`@kernel` 形参使用 `dtypes.float32` / `dtypes.int64` 描述符 | Nudge 的 5 个 fp32 标量与 `block_dim` 直接作为参数传入，无 TilingData 载体；`blockFactor/blockTail` 由 Kernel 按 `get_block_num()` 复算 |
| RingBuffer | `RingBuffer(MemLoc.UB, dtype, make_layout((1, base_len)), depth=2)` | x/y 各 depth 2，共 4 槽；槽位推进只在 `@kernel/@jit`；`vload/vstore` 用 `.view(-1)`（0.8.3 可编译写法） |
| GM↔UB 搬运 | `cannbotdsl.ops.memcpy.mem_copy` | 搬运绑定 `[0, actual)`；目的侧 32B 补齐，补齐 lane 由 mask 排除 |
| 掩码 | `full_mask` / `mask_counter` / `update_mask(elem_bits=32)` | 一个余数掩码贯穿 clamp/quantize/dequant/NaN 直通/writeback |
| 编译与导出 | `cannbotdsl.compile` + `cannbotdsl.aot.export` | 运行与 Native 导出共用同一 build factory；不生成 TilingKey/TilingData |

## 3 AscendC 不可照搬项与 DSL 替代

| AscendC 侧 | DSL 侧替代 |
|------------|------------|
| `TilingData` / `TilingKey` / `OpDef` | Host Python 计算标量 + `Dim` + `TensorSpec` + `compile` |
| `TilingParse` / `CompileInfo` 传 platform | `get_platform_info(stream).vector_core_num` / `get_mem_size("ub")` 直接查询 |
| `TBuf` / `TQue` / `TPipe` | `RingBuffer` / DSL Buffer + `mem_copy` |
| `AscendC::Reg::v*` 具体签名 | `cannbotdsl.ops.reg` 的 `v*` 接口（参数与 mask 语义按 0.8.3 核对） |
| `SetBlockDim` / `kernel[bn]` 的 AscendC 启动 | `@host` 内以 `kernel[block_dim]` 启动；`block_dim` 作为 int64 标量参数 |
| aclnn/op_api 包装 | DSL 公开 Python 入口 + `@export`；本变体无 aclnn |

## 4 查询片段（Host）

```python
import torch
import torch_npu  # 注册 NPU 后端
from cannbotdsl import get_platform_info
from cannbotdsl.ops.info import get_mem_size

with torch.npu.device(x.device):
    stream = torch.npu.current_stream(x.device)
    info = get_platform_info(stream=stream)
    vector_core_num = int(info.vector_core_num)  # 目标卡 64，实际以查询为准
    ub_bytes = get_mem_size("ub")                # 目标卡 253952，实际以查询为准
```

Kernel 内用 `get_block_num()` 取得实际启动核数，不能把 Host 查询值写进设备常量。

## 5 消费规则

1. 通用层公式、Nudge 子口径、精度判据以 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) 为准；本表只负责“在 DSL 上是什么”。
2. `vl-fp32` / `ub-block` / `ub-capacity` / `core-num` 必须来自实际查询或具名常量；未知项保留待验证，不编造数值。
3. 当前适配层覆盖 **属性驱动 per-tensor fake-quant（TF min/max args）**；scale/zp 输入、MX、动态量化等场景如需复用本层，先补充其能力查询与 kernel 路径，不默认套用本变体。
4. 不读取/不复制 AscendC 适配层的 API 与代码模板；只读本层 + 量化通用层。
