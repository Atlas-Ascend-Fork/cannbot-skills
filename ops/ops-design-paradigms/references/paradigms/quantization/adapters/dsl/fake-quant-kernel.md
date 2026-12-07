# Quantization DSL Kernel：TF min/max args 假量化

> **层级**：DSL 语言适配层。语义、Nudge 公式与舍入子口径以 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md) 为准；Host 切分/启动见 [tiling.md](tiling.md)；能力真值见 [capability-mapping.md](capability-mapping.md)。
>
> 本文是 [example/fake_quant_with_min_max_args_dsl/fake_quant_with_min_max_args.py](example/fake_quant_with_min_max_args_dsl/fake_quant_with_min_max_args.py) 的骨架提炼：AscendC arch35 `fake_quant_with_min_max_args` 的逐项翻译（CANNBotDSL 0.8.3，Ascend950DT_9582 / DAV_3510）。**代码以 example 为准**；换版本时重新核对 API。

## 1 程序结构

```python
import math
import threading

import numpy as np
import torch
import torch_npu  # 注册 NPU 后端

import cannbotdsl
from cannbotdsl import Dim, MemLoc, Tensor, TensorSpec, dtypes, get_platform_info, jit, make_layout
from cannbotdsl.aot import export
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.info import get_mem_size
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    mask_counter, update_mask,
    vadd, vcast, vdups, vfloor, vgt, vload, vlt,
    vmul, vne, vselect, vstore, vsub,
)
from cannbotdsl.ring_buffer import RingBuffer
```

```text
公开 Python 入口 fake_quant_with_min_max_args(x, min_value=-6.0, max_value=6.0, num_bits=8, narrow_range=False)
  → _validate_and_nudge（HOST-VALIDATE → HOST-NUDGE → 可表示性）
  → 空 Tensor 早退（torch.empty，不编译/不启动）
  → 分配 y；x/y 展平 1D；查询 vector_core_num / ub；_ascendc_tiling → base_len, num_core
  → _launch_program(base_len)（按 base_len 缓存/编译）→ program(x1d, y1d, 5 个标量, num_core)
     → @host run → _FakeQuantKernel[block_dim] → @kernel __call__ → 逐 tile _load_tile / _compute_tile / _store_tile
@export 回调 → 同一 build_program（canonical base_len）→ AOT Native
```

固定入口 `run` 与公开入口是同一 callable。

## 2 Host 侧 Nudge 与校验

全部常量在 `numpy.float32` 中按冻结顺序计算；不要用 Python float 双精度替代：

```python
qmin = np.float32(1.0) if narrow_range else np.float32(0.0)
qmax = np.float32(float(2 ** int(num_bits) - 1))
span = qmax - qmin
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    scale      = (max_f32 - min_f32) / span          # 反量化步长
    scale_inv  = span / (max_f32 - min_f32)          # H1：独立除法，不用 1/scale
    zp_from_min = qmin - min_f32 / scale             # H2：除法，不乘 scale_inv
    nudged_zp = np.copysign(np.floor(np.abs(zp_from_min) + np.float32(0.5)), zp_from_min)  # half-away
    if zp_from_min < qmin:   nudged_zp = qmin        # H3/H4：严格开区间裁剪
    elif zp_from_min > qmax: nudged_zp = qmax
    nudged_min = (qmin - nudged_zp) * scale
    nudged_max = (qmax - nudged_zp) * scale
    quant_zero = np.floor(-nudged_min * scale_inv + np.float32(0.5))  # H5：由 nudged_min 重算
```

校验顺序（全部在分配/启动之前完成；空 Tensor 也要先过校验）：

| 顺序 | 检查 | 失败形态 |
|---|---|---|
| 1 | `x` 是 `torch.Tensor`、位于 NPU（`npu` / `privateuseone`）、`dtype == float32` | `TypeError` / `ValueError` / `dtype_not_supported` |
| 2 | `x.layout is torch.strided`、`is_contiguous()`、非负 view；`rank ∈ [1, 8]` | `ValueError` |
| 3 | `min` / `max` 为实数、有限、`|v| ≤ 3.4e38`，且 `min < max` | `attribute_value_out_of_range` |
| 4 | `num_bits` 为 `[2, 16]` 内整数；`narrow_range` 为 bool | `attribute_value_out_of_range` |
| 5 | HOST-NUDGE 后：`max − min` 有限且 `> 0`；`scale / scale_inv / nudged_min / nudged_max / quant_zero` 有限；`scale > 0` 且 `scale_inv > 0` | `attribute_value_out_of_range` |

## 3 设备 Kernel 骨架

### 3.1 核区间与 RingBuffer

```python
@kernel
class _FakeQuantKernel:
    def __init__(self, base_len):
        self.base_len = base_len

    def __call__(self, gm_x: Tensor, gm_y: Tensor,
                 nudged_min: dtypes.float32, nudged_max: dtypes.float32,
                 scale_inv: dtypes.float32, quant_zero: dtypes.float32, scale: dtypes.float32):
        start, count, tiles = self._core_range(gm_x)              # 见 tiling.md §3
        base_len = self.base_len
        x_ring = RingBuffer(MemLoc.UB, gm_x.dtype, make_layout((1, base_len)), depth=_RING_DEPTH)
        y_ring = RingBuffer(MemLoc.UB, gm_y.dtype, make_layout((1, base_len)), depth=_RING_DEPTH)
        for i in cannbotdsl.range(tiles):                          # 顺序 CopyIn → Compute → CopyOut（AscendC Process 同构）
            self._load_tile(x_ring, gm_x, start, count, i)
            self._compute_tile(x_ring, y_ring, count, i,
                               nudged_min, nudged_max, scale_inv, quant_zero, scale)
            self._store_tile(y_ring, gm_y, start, count, i)
```

- `tiles == 0`（越界核）不选槽、不搬运、不计算、不写回。
- RingBuffer 布局用 `(1, base_len)` 二维视图，`vload` / `vstore` 时 `.view(-1)`；example 注明这是 0.8.3 可编译写法。

### 3.2 搬运与尾块

```python
@jit
def _tile_bounds(self, start, count, tile_index):
    base_len = self.base_len
    offset = start + tile_index * base_len
    actual = min(base_len, count - tile_index * base_len)
    return offset, actual

@jit
def _load_tile(self, x_ring, gm_x, start, count, tile_index):
    g0, actual = self._tile_bounds(start, count, tile_index)
    x_slot = x_ring.next_write()
    mem_copy(x_slot[0:1, 0:actual], gm_x.view(1, gm_x.shape[0])[0:1, g0:g0 + actual])

@jit
def _store_tile(self, y_ring, gm_y, start, count, tile_index):
    g0, actual = self._tile_bounds(start, count, tile_index)
    y_slot = y_ring.next_read()
    mem_copy(gm_y.view(1, gm_y.shape[0])[0:1, g0:g0 + actual], y_slot[0:1, 0:actual])
```

- 搬运/写回绑定 `[0, actual)`，`actual = min(base_len, count − tile_index × base_len)`。
- `mem_copy` 在 UB 目的侧按 32B 补齐，补齐 lane 不参与计算/写回；`base_len` 为 64 倍数保证物理访问不越出槽。
- 不要求初始化槽内 `[actual, base_len)`；不得把它当有效数据读取。

### 3.3 VF SIMD 链（每个 VL 段共享一个余数掩码；与 AscendC 指令顺序一致）

```python
@jit
def _compute_tile(self, x_ring, y_ring, count, tile_index, nudged_min, nudged_max,
                  scale_inv, quant_zero, scale):
    base_len = self.base_len
    lanes = 64  # _VECTOR_LANES
    actual = min(base_len, count - tile_index * base_len)
    seg = (actual + lanes - 1) // lanes
    x_slot = x_ring.next_read().view(-1)
    y_slot = y_ring.next_write().view(-1)
    with vf(mode="simd"):
        min_reg = vdups(nudged_min, dtypes.float32)
        max_reg = vdups(nudged_max, dtypes.float32)
        sinv_reg = vdups(scale_inv, dtypes.float32)
        half_reg = vdups(0.5, dtypes.float32)
        scale_reg = vdups(scale, dtypes.float32)
        zero_point = vdups(quant_zero, dtypes.float32)      # 整数值以 fp32 承载

        remaining = mask_counter(actual)
        for segment in range(seg):
            offset = segment * lanes
            xv = vload(x_slot, offset)
            lane_mask, remaining = update_mask(remaining, elem_bits=32)

            # NaN 标记（x != x）；不预净化
            nan_lanes = vne(xv, xv, mask=lane_mask)

            # 截断：先上后下，比较 + 选择，不用 vmin/vmax
            above = vgt(xv, max_reg, mask=lane_mask)
            clamped = vselect(max_reg, xv, cond_mask=above)
            below = vlt(clamped, min_reg, mask=lane_mask)
            clamped = vselect(min_reg, clamped, cond_mask=below)

            # (c - nudged_min) * scale_inv + 0.5 → floor
            shifted = vsub(clamped, min_reg, mask=lane_mask)
            normalized = vmul(shifted, sinv_reg, mask=lane_mask)
            biased = vadd(normalized, half_reg, mask=lane_mask)
            floored = vfloor(biased, mask=lane_mask)

            # 取整后减 quant_zero（两操作数均为精确整数），再乘 scale
            quantized = vcast(floored, dtypes.int32, mask=lane_mask)
            quantized_f = vcast(quantized, dtypes.float32, mask=lane_mask)
            offset_f = vsub(quantized_f, zero_point, mask=lane_mask)
            dequantized = vmul(offset_f, scale_reg, mask=lane_mask)

            # NaN 直通 + 只写有效 lane
            result = vselect(xv, dequantized, cond_mask=nan_lanes)
            vstore(y_slot, offset, result, lane_mask)
```

**必须保持的顺序与写法**：

1. NaN 用 `vne(x, x)` 标记，末尾 `vselect(xv, y, cond_mask=nan_lanes)` 恢复；**不预净化**。截断用 `vgt`（上）/ `vlt`（下）+ `vselect`，NaN 在两次比较中均为 false，自然穿过截断；`vmin/vmax` 的 NaN 语义不保证，不可用。
2. `quant_zero` 在 `floor` **之后**相减（`vcast int32 → vcast float32 → vsub(quant_zero)`）：此时两操作数都是精确整数，fp32 域相减与 int32 域相减逐位等价（example 实测与 CPU Golden 逐位一致，含 `num_bits=16`）。禁止把减法前移进 floor 前的浮点式。
3. `vfloor` 是向负无穷取整，不是 half-away；half-away 只用于 Host 的 `nudged_zp`。
4. `vcast` 的默认舍入为 RN；本链进入整型转换前已保证输入是精确整数（`vfloor` 后），因此值保持。
5. 每一步都使用同一个 `lane_mask`；`vstore` 只写有效 lane。
6. 不要在链中引入 `vmadd/vmula` 等融合乘加：会改变"先乘后加、各自舍入"的数值契约。

寄存器：每段 6 个常量寄存器 + 若干临时/掩码寄存器；example 在 0.8.3 上可编译运行，具体分配以编译产物为准。

## 4 Host 启动与空 Tensor

```python
scalars = _validate_and_nudge(x, min, max, num_bits, narrow_range)
if x.numel() == 0:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)

nudged_min, nudged_max, quant_zero, scale, scale_inv = scalars
with torch.npu.device(x.device):
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    input_view, output_view = x.view(-1), y.view(-1)
    n = input_view.numel()
    stream = torch.npu.current_stream(x.device)
    core_count = int(get_platform_info(stream=stream).vector_core_num)
    ub_size = get_mem_size("ub")
    base_len, num_core, _block_factor, _block_tail = _ascendc_tiling(n, core_count, ub_size)
    program = _launch_program(base_len)
    program(input_view, output_view,
            float(nudged_min), float(nudged_max), float(scale_inv),
            float(quant_zero), float(scale), num_core)
return y
```

- `torch` 只用于 Host 元数据、分配与零拷贝视图；禁止用 torch 设备算子补算/初始化公开结果。
- 空 Tensor 不编译、不启动；返回同 shape 空输出。
- `run` 别名与公开入口同一 callable；`@export` 回调复用同一 `build_program`（canonical `base_len`）。

## 5 验证义务（example 已覆盖；新算子不低于此）

| 场景 | 最小输入 | 通过判据 |
|------|---------|---------|
| 小 shape / 单 VL（含 NaN/±Inf） | `n=6` | 输出与独立 CPU Golden 逐位一致；NaN 位置一致，±Inf 截断到端点格点 |
| 一般 shape | `n=1000` | 逐位一致 |
| 非整除尾段 | `n=4097` | 尾段 mask 正确，输出尾部正确 |
| 对齐导致核数收缩 | `n=10000`（→ 63 核） | 逐位一致 |
| 多 tile | `n=2e6`（`n > num_core × base_len`） | 单核多 tile 正确，无残值/越界 |
| 空 Tensor | `shape=[0,4]` | 同 shape 空输出，无编译/启动 |
| `num_bits=16` | `min=-6,max=6,x=-6.0` | floor 后减零点不被 fp32 ULP 吞掉；与 Golden 一致 |
| 窄域 / 位宽边界 | `narrow_range=true`、`num_bits=2/16` | 与 Golden 一致 |
| 导出 | `@export` canonical `base_len` 变体 | 与运行期同一 `build_program`、参数契约一致 |

只做 CPU 或编译自检不能替代设备验证；单 tile 通过不能代替多 tile。
