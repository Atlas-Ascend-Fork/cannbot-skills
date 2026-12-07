# fake_quant_with_min_max_args_dsl

AscendC arch35 计算逻辑的 **CANNBot-DSL 逐项翻译**示例：Host Nudge、baseLen/blockFactor/tail tiling、Init → Process（CopyIn/Compute/CopyOut）、VF 计算链均按 `ops-nn` AscendC 实现对齐。

## 来源与验证

| 项 | 值 |
|---|---|
| 翻译基线 | `ops-nn` `quant/fake_quant_with_min_max_args` 的 `op_host/arch35/..._tiling_arch35.cpp` 与 `op_kernel/arch35/..._regbase.h` |
| DSL 版本 | CANNBotDSL 0.8.3（本机 `py310_dsl0.8_torch213`） |
| 设备 | Ascend950DT_9582（npu:0 / DAV_3510） |
| 本机冒烟 | `n=6`（含 NaN/±Inf）、`n=1000`、`n=4097`、`n=10000`、`n=2e6`、`num_bits=16`、`narrow_range`、`num_bits=2`：输出与独立 CPU Golden **逐位一致**（maxdiff=0，NaN 位置一致） |
| 全量回归 | 同一交付 testcase 的 80/80 active case 通过（blackbox 26 / whitebox 19 / tdd 35） |

> 本实现采用 AscendC 的 tiling/pipeline：`baseLen=min(8192, maxBaseLen)`、`blockFactor`+`tail` 切分、顺序 `CopyIn/Compute/CopyOut`。与全 UB 均衡写法相比数学语义相同，但划分结果不同。

## 文件

| 文件 | 内容 |
|---|---|
| `fake_quant_with_min_max_args.py` | 单文件：HOST-VALIDATE/NUDGE、AscendC tiling、`@kernel`（Init/Process）、`@host`、`build_program`、`@export` |
| `__init__.py` | 包标记 |

## AscendC → DSL 映射

| AscendC | DSL |
|---|---|
| `DEFAULT_BASE_LEN=8192`、`UB_RESERVE_BYTES=2048`、`IO_BUFFER_NUM=2`、`BUFF_NUM=2` | `_ascendc_tiling` / `_canonical_base_len` 中的同名常量 |
| `maxBaseLen = (ubSize-2048)/(2*2*4)`、`baseLen = min(8192, maxBaseLen)`、`n<baseLen` 时 `ceil(n/64)*64` | `_ascendc_tiling` 的同一顺序 |
| `coreUpper=ceil(n/64)`、`numCore=min(coreNum, coreUpper)`、`bf=align_up(ceil(n/numCore),8)`、`numCore=ceil(n/bf)`、`blockTail=n-bf*(numCore-1)` | Host `_ascendc_tiling`（校验）与 Kernel `_core_range` 复算（`get_block_num()` 为最终核数） |
| `Init`：`blockOffset/blockLen`（末核 `blockTail`，越界核 0） | `_core_range` 用 `block_idx`/`block_num` 生成 `start/count` |
| `Process`：`loopNum=blockLen/baseLen` + `loopTail` | `tiles=ceil(count/baseLen)`，按 tile 顺序 `_load_tile → _compute_tile → _store_tile` |
| `CopyIn/CopyOut` TQue depth=2 | `RingBuffer(..., depth=2)` + `mem_copy` |
| RegBase VF 链：NaN mask → 上截断 → 下截断 → `floor(z+0.5)` → `Cast<int32,FLOOR>` → `Cast<float,RINT>` → `Adds(-quantZero)` → `Muls(scale)` → NaN Select → store | `_compute_tile` 中相同顺序：`vne → vgt/vselect → vlt/vselect → vsub/vmul/vadd/vfloor → vcast int32 → vcast float32 → vsub(zero_point) → vmul(scale) → vselect(x, y, nan) → vstore` |

## 与全 UB 均衡写法的差异（有意为之）

| 维度 | 全 UB 均衡写法 | 本翻译 |
|---|---|---|
| Tile 容量 | 全 UB `T_ALLOC=15616`（4096 预留） | `baseLen=min(8192, 15744)=8192`；`n<8192` 缩为 `ceil(n/64)*64` |
| 核区间 | 32B 单元 `base/rem` 均衡 | `blockFactor` + `blockTail`；`numCore` 可能因 bf 对齐减少（如 n=10000→63） |
| 流水 | 三拍 load 超前/compute/store 滞后 | 顺序 CopyIn/Compute/CopyOut（对应 AscendC `Process`） |
| 计算链 | NaN 预净化为 0，int32 域减 `quant_zero` | **按 AscendC 实际指令顺序**：NaN 仅末尾 Select；`vcast int32→float32` 后浮点减 `quant_zero` |
| UB 视图 | 1D `slot[0:actual]`（旧 DSL 写法） | `(1, baseLen)` + `[0:1, 0:actual]`，`vload/vstore` 用 `.view(-1)`（当前 0.8.3 可编译写法） |

## 最小用法

```python
import torch
import torch_npu

from fake_quant_with_min_max_args_dsl.fake_quant_with_min_max_args import (
    fake_quant_with_min_max_args,
)

x = torch.randn(2, 3, dtype=torch.float32).npu()
y = fake_quant_with_min_max_args(x, min_value=-6.0, max_value=6.0, num_bits=8, narrow_range=False)
print(y.shape, y.dtype)
```

将 `.../example` 加入 `PYTHONPATH`；需要 NPU 与 CANNBotDSL 0.8.3。

## 边界

- 仅 Ascend950（DAV_3510）、fp32、ND、rank 1~8。
- 仅属性驱动 per-tensor fake-quant；`_vars`/per-channel/MX/动态量化不适用。
- 不是 AscendC 工程；没有 OpDef/TilingData/TilingKey/aclnn。不要复制 AscendC API。
- AOT `@export` 只演示 canonical `baseLen=8192` 变体；`n<8192` 的 `ceil(n/64)*64` 变体在运行期按需编译/缓存。
