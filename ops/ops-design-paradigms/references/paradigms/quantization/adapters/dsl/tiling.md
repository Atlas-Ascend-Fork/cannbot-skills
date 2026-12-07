# Quantization DSL Host 启动与切分

> **层级**：DSL 语言适配层。适用范围：属性驱动 per-tensor fake-quant（TF min/max args）。语言中立语义见 [../../generic/fake-quant-minmax.md](../../generic/fake-quant-minmax.md)；能力真值见 [capability-mapping.md](capability-mapping.md)。
>
> **权威实现**：[example/fake_quant_with_min_max_args_dsl/fake_quant_with_min_max_args.py](example/fake_quant_with_min_max_args_dsl/fake_quant_with_min_max_args.py)（下称 example）。本文的常量与公式均取自 example；冲突时以 example 为准。
>
> **核心差异**：DSL 没有 `TilingData` / `TilingKey` / `OpDef`。切分产物是 **Host Python 算出的 `base_len`（编译进程序的常量）+ `block_dim`**；逐核区间由 Kernel 用 `get_block_num()/get_block_idx()` 按 AscendC 同一公式复算，不经参数传递。

## 1 总流程

```text
校验 x（NPU 设备 / dtype=float32 / 连续 ND 无负 stride / rank 1~8）
校验属性（min/max 为有限数且 min<max、num_bits 为 [2,16] 内整数、narrow_range 为 bool）
Host Nudge：numpy.float32 计算 5 个标量 + 可表示性校验（见 fake-quant-kernel.md §2）
空 Tensor（numel == 0）：返回同 shape 空输出，不编译、不启动
查询 platform：vector_core_num、ub
_ascendc_tiling(n, core_num, ub) → base_len, num_core（见 §2 / §3）
取或编译 base_len 对应的程序（按 base_len 进程级缓存，见 §4）
在 torch.npu.device(x.device) 上下文中分配 y，x/y 展平为 1D，program(x1d, y1d, 5 个标量, num_core)
```

## 2 base_len 推导（AscendC `CalcTiling` 同构）

example 顶部常量（与 AscendC `fake_quant_with_min_max_args_tiling_arch35.cpp` 同名同值）：

| 常量 | 值 | 含义 |
|---|---|---|
| `_VECTOR_LANES` | `256 // 4 = 64` | fp32 每向量寄存器 lane 数（`vl-fp32`） |
| `_RING_DEPTH` | 2 | x / y RingBuffer 深度 |
| `_DEFAULT_BASE_LEN` | 8192 | 单 tile 元素数上限（每 buffer 32KB） |
| `_UB_RESERVE_BYTES` | 2048 | UB 预留 |
| `_IO_BUFFER_NUM` / `_BUFF_NUM` | 2 / 2 | in + out 两类 buffer × 双缓冲，共 4 槽，16 B/元素 |
| `_BLOCK_ALIGN_FP32` | 8 | 切核对齐粒度（32B / 4B） |
| `_MIN_BLOCK_FACTOR` | 64 | 单核最少工作量（256B） |

```text
max_base_len = ((ub − 2048) // (2 × 2 × 4)) // 64 × 64     # 向下对齐 64：VF 整寄存器加载不越出 tile
if max_base_len <= 0: 报错（UB 无法容纳 4 个 ring 槽）
base_len = min(8192, max_base_len)
if base_len > n:  base_len = align_up(n, 64)，最小 64
```

- 目标卡（`ub = 253952`）：`(253952 − 2048) // 16 = 15744`，`//64×64 = 15744` → `base_len = 8192`。数值仅作示例，**代码必须查询**。
- `base_len` 必须是 64 的倍数：`vload`/`vstore` 按 64 lane 整段访问，`actual ≤ base_len` 的末段才不越出槽。
- `base_len` 编译进 `_FakeQuantKernel(self.base_len)`，是程序变体键（§4）。

## 3 核间划分（Host 计算 + Kernel 复算）

Host（`_ascendc_tiling`）：

```text
core_upper = ceil(n / 64)                              # _MIN_BLOCK_FACTOR
num_core   = min(core_num, core_upper)，至少 1
bf         = align_up(ceil(n / num_core), 8)           # _BLOCK_ALIGN_FP32，为 0 时取 8
num_core   = min(ceil(n / bf), core_num)
block_tail = n − bf × (num_core − 1)                   # 要求 0 < block_tail ≤ bf，否则报错
```

Kernel（`_core_range`，`@jit`）用同一公式复算：

```python
n = gm_x.shape[0]
block_num = get_block_num()                            # 即 Host 传入的 num_core
block_idx = get_block_idx()
block_factor = _align_up((n + block_num - 1) // block_num, _BLOCK_ALIGN_FP32)   # 最小 8
if block_idx < block_num:
    start = block_idx * block_factor
    count = n - block_factor * (block_num - 1) if block_idx == block_num - 1 else block_factor
else:
    start, count = 0, 0                                # 越界核保护
tiles = ceil(count / base_len)
```

性质（设计验收点）：

- 前 `num_core − 1` 核各处理 `bf` 个元素，尾核处理余量 `block_tail`（`> 0`）。`bf` 按 32B 对齐可使实际 `num_core` 小于 `min(core_num, ceil(n/64))`（如 `n = 10000 → 63` 核），这是 AscendC 同构行为，不是错误。
- `count == 0`（越界核）→ `tiles = 0`，不搬运、不计算、不写回。
- 单核 tile 数 `tiles = ceil(count / base_len)`；`n > num_core × base_len` 时出现多 tile（`base_len = 8192`、64 核时约 `n > 5.2e5`），需专门验证多 tile（建议 `n = 2e6`）。
- 负载不均衡上界：尾核比其余核少至多 `bf − 1` 个元素。

## 4 动态 N 编译、缓存与启动

```python
def build_program(base_len):
    length = Dim("N", min=0, max=None)                 # 空 Tensor 在 Host 早退，不会真正启动
    input_spec = TensorSpec((length,), dtypes.float32)
    output_spec = TensorSpec((length,), dtypes.float32)
    return cannbotdsl.compile(
        _FakeQuantLauncher(base_len).run,              # @host 入口
        input_spec, output_spec,
        dtypes.float32,  # nudged_min
        dtypes.float32,  # nudged_max
        dtypes.float32,  # scale_inv
        dtypes.float32,  # quant_zero（整数值用 fp32 承载）
        dtypes.float32,  # scale
        dtypes.int64,    # block_dim
    )
```

- **程序按 `base_len` 缓存**（进程级 `_PROGRAM_CACHE`，带锁）：动态 `Dim` 覆盖同一 `base_len` 下的全部 `n`；`n < 8192` 时 `base_len = ceil(n/64) × 64` 是编译期常量，因此变体数有界（64 的倍数，最多 128 个），按需编译并缓存。禁止按 `n` 逐值枚举 `TensorSpec`。
- `n == 0` 在 Host 早退（校验与 Nudge 之后），不调用 `compile` / `program`；`Dim` 允许 0 只是让类型与支持域边界一致。
- `@export("fake_quant_with_min_max_args")` 回调复用同一个 `build_program`，只导出 canonical 变体 `base_len = min(8192, max_base_len)`；`n < 8192` 的变体在运行期按需编译。导出回调以 `with build_program(...) as program` 管理自己取得的句柄，不触碰运行期缓存。

## 5 与 AscendC Tiling 的对应

| AscendC | DSL |
|---------|-----|
| `TilingData` 字段 `baseLen / blockFactor / blockTailFactor / numCore` | `base_len` 为编译期常量；`blockFactor / blockTail / numCore` 由 Host 与 Kernel 各按同一公式计算，不经参数传递 |
| `TilingData` 字段 `nudged* / scale / scaleInv / quantZero` | Nudge 标量直接作为 `@host` 参数（fp32） |
| `TilingKey` / `SetTilingKey` | 无；单 schMode |
| `SetBlockDim` / `TilingParse` | `kernel[block_dim]`；platform 在 Host 直接查询 |
| AscendC 的 `cacheLine` 切核 | 8 元素（32B）对齐 + `MIN_BLOCK_FACTOR = 64`；DSL 无 cacheline 概念 |
| 空 Tensor：`numCore = 0`、`SetBlockDim(1)`、kernel 早退 | Host Python 早退，返回 `torch.empty`，不编译/不启动 |

## 6 容量与启动验收

- `base_len` 由实际 `get_mem_size("ub")` 推导，且为 64 的倍数、`≥ 64`。
- 任意合法 `n`：`0 < block_tail ≤ bf`；前 `num_core − 1` 核各 `bf`、尾核余量、越界核 `count = 0`；Kernel 复算所用的 `block_num` 即 Host 传入的 `num_core`。
- 空 Tensor 不产生编译/设备启动。
- 小 shape（`n = 6`、`n = 1000`）、尾块（`n = 4097`）、多 tile（`n = 2e6`）均需在目标设备验证；单 tile 通过不能代替多 tile。
- 核数、UB、对齐粒度均来自查询/具名常量；代码中不得出现写死的 `64` 核或 `253952` UB 预算。
