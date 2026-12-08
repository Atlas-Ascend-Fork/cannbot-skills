# Reduction 范式 DSL 语言硬规则

> **层级**：CANNBotDSL 语言适配层叶子文档。谓词真值见 [capability-mapping.md](capability-mapping.md)；算法落地见 [index.md](index.md) 的阅读路径。

指令支持的 dtype、访问范围和对齐粒度须根据目标指令文档确定。

## 1 VF 作用域

- 在 VF 外做 GM↔UB、UB↔UB 搬运，调用 `RingBuffer.next_write()/next_read()` 选出本次使用的 Tensor。
- 在 `vf(mode="simd")` 内执行寄存器加载、转换、算术、归约和存储。一个 VF 内可以循环处理多个已经驻留于 UB 的 chunk。
- `ops.reg` 的寄存器操作（`create_mask`、`vload`、`vadd`、`vreduce_*` 等）只能在 `vf(mode="simd")` 内调用，在外面调用直接报错（已实测诊断：`create_mask can only be called inside with cannbotdsl.lang.vf(mode='simd')`）。
- 跨 VF 传递结果时，在第一段写入 UB，在下一段重新加载。运行时分支产生的值遵循各自的 SSA 作用域；只有编译期已知的条件才能用于 `const_expr`。

以下片段示意如何依次写入各个完整 f32 tile 的部分和。

```python
for c in range(full_chunks):                  # 搬运在 VF 外
    mem_copy(rb.next_write(), tile_slice(gm_x, (1, lanes), (row, c)))
    slot = rb.next_read()
    with vf(mode="simd"):                     # 只做寄存器计算
        vstore_first(cache, c, vreduce_sum(vload(slot, 0), mask=create_mask(pattern="all", elem_bits=32)))
```

## 2 掩码

| 规则 | 说明 |
|------|------|
| 归约输入掩码 | 普通单 dtype 归约按输入位宽选 mask。f16/int16 原始输入用 b16，f32/int32 用 b32。unpack、转型与 pack 按对应指令的元素布局选 mask。 |
| 尾块用 `update_mask` | `m, remain_out = update_mask(n, elem_bits=...)` 返回二元组；n 是本次 `vload` 起点后的有效元素数，从 lane 0 开始 |
| 短 buffer 必须限长 | 常规 `vload` 按寄存器长度加载。尾段须保证指令的实际物理读范围合法，并以有效元素数构造归约 mask |
| 掩码只影响参与元素 | sum/max/min 仅归约有效 lane。填充区若参与归约，须使用对应操作的单位元。 |
| 输出只读 lane 0 | VL 归约 `vreduce_sum/max/min` 只消费 lane 0，用 `vstore_first`。datablock 归约和 pair 归约按各自的多结果布局写回。 |
| `vcast` 掩码粒度 | f16/bf16 unpack 后转 f32 以及 f32 转 f16 使用 b32 尾掩码。16→32 以 `RegLayout.ZERO/ONE` 选择源 lane 时使用 b16 源掩码。`vstore_pack` 的 `B32_TO_B16` 模式用 b32 掩码和关键字 `pack_mode=`。 |
| `full_mask` 是别名 | 0.8.4 中 `full_mask(elem_bits)` 是 `create_mask(pattern="all", elem_bits=elem_bits)` 的 deprecated 别名，语义不变；新代码直接用 `create_mask`。 |

## 3 对齐

1. 从目标 SDK 的 Buffer、对应搬运和向量指令契约取得起址及行跨步的对齐要求，以字节计算。元素 offset 先乘以该 Tensor 的元素宽度，再与视图起址相加检查。
2. 对齐后的 UB 行字节数为 `alignUp(validElems × elementBytes, alignmentBytes)`。分配实际带 padding 的 UB 布局，按其物理跨步从行首加载。GM 按原始 Tensor 的 stride 取址。
3. tail-A 按有效 A0 长度构造输出 mask。对所用指令分别核对输入行、partial 缓存行、输出 tile 和最后一段的实际访问范围。
4. 已实测值（dav-3510，cannbotdsl 0.8.4）：`vload`/`vstore` 是 align 版本，起址与行跨步按 32 字节对齐；一个向量寄存器为 256 字节，即 64 个 f32 lane。换目标时用 [example](example/README.md) 的 `--ub-alignment-bytes`/`--vector-bytes` 校准。

## 4 视图与搬运

| 规则 | 说明 |
|------|------|
| rank 必须一致 | `mem_copy` 源/目 View rank 必须相同。需要时显式 `reshape`/`flatten`（已实测诊断：`mem_copy source and destination View ranks must match; apply flatten or reshape explicitly`） |
| `tile_slice` 坐标是 tile 序号 | `tile_slice(x, (1, width), (row, bi))` 选择起点为 `bi * width` 的列 tile。尾块有效范围由父视图裁出 |
| `tile_slice` 叶数不超过 rank | tiler 的 K 个叶子作用于输入末尾 K 个逻辑维。对 rank-1 的 tensor 用两叶 tiler 报 `Operation creation failed`，先在 host 侧 `view`/`reshape` 到足够维数（已实测） |
| 区间切片保持 rank | `x[a:a+1, c1:c2]` 是 rank 保持视图，适合非 tile 对齐的尾块；使用整数索引时，须核对返回视图的实际 rank |
| 源/目 dtype | `mem_copy` 不做隐式 dtype 转换（已实测诊断：`UB->GM plan requires equal byte-addressable storage element widths`）；f16→f32 用 `vcast` |
| 一次搬运的范围 | `mem_copy` 一条指令受 burst 数量/长度约束；超大块分多次搬 |
| 静态范围校验 | 编译期检查每次 GM 访问的跨度不超过该视图的根存储窗口（`destination GM access spans N bytes, exceeding root storage window of M bytes`），循环体内的搬运同样检查，见 §8 |

## 5 Buffer / RingBuffer

| 规则 | 说明 |
|------|------|
| `Buffer` 签名 | `Buffer(mem_loc, dtype, make_layout(shape))` |
| 静态 shape | `Buffer`/`RingBuffer` 的 shape 必须编译期静态；tiling 参数按 shape 特化或用 max-capacity + 动态 view |
| RingBuffer 深度 | `depth` 是编译期正整数；`next_write/next_read` 独立游标，选槽不初始化、不等待、不搬运 |
| 片上位置 | 按所用分配接口和目标支持选择片上位置；GM workspace 以普通 `Tensor` 形参传入 |
| 深度不是规范 | 按同时在飞的任务数、缓冲生命周期和物理预算确定深度 |

## 6 Host / Launch

| 规则 | 说明 |
|------|------|
| `@host` 是 Python 入口 | kernel 启动必须写在 `@host` 源函数体内；不能在普通 Python 函数或 `@jit` 里启动 |
| Host 不做设备计算 | 公开入口/launcher 不能调用 `torch.add/zeros/full/cast/...` 补算；只能读元数据、分配输出/workspace、建立零拷贝视图、launch |
| 输出/workspace 用 empty | 普通 Python 入口用 `torch.empty`/`empty_like` 分配，再传入 `@host` 执行 launch。每个会被读取的输出或 partial 必须先由相应路径初始化或完整覆盖。 |
| block 数 ≥ 1 | `block_dim` 必须 > 0；EMPTY_A 用 host 短路 |
| 只有 kernel 启动在 host | `@host` 之间不能互调；共享计算拆 `@jit` |
| 平台参数 | 普通 Python 入口用 `get_platform_info(stream=torch.npu.current_stream(x.device)).vector_core_num` 获取纯 AIV 可用核数。`get_block_num()`/`get_block_idx()` 在 kernel 内读取本次 launch 尺寸及索引。`get_mem_size("ub")` 查编译目标架构容量表。已实测（dav-3510，cannbotdsl 0.8.4）：`vector_core_num=56`（`core_num=28`），`get_mem_size("ub")=253952`；kernel 内 `get_vf_len()` 返回运行期值 256，按**字节**使用（64 个 f32 lane），SDK 注释写的“bits”与之不符，以实跑 example 的 `--vector-bytes` 为准 |

## 7 dtype 专项

| 规则 | 说明 |
|------|------|
| f16/bf16 → f32 | 算子要求 f32 累加时先数值扩位。可选用 `vload_unpack(..., unpack_mode=UnpackMode.B16_TO_B32)` 配合 `vcast(..., dtypes.float32, mask=m32)`；每次处理量按目标 VF 宽度与扩位布局推导。 |
| int16 求和 | 要求有符号扩位时使用相应数值转换。可选 `vcast(..., dtypes.int32, reg_layout=RegLayout.ZERO/ONE)` 分别处理两组源 lane，再按规定顺序合并；或在目标支持时使用 datablock sum。 |
| datablock 布局 | `vreduce_sum_datablock` 对 int16/uint16 返回 int32/uint32，max/min_datablock 保留输入 dtype。归约 mask 依据输入 dtype；存储 mask 与输出布局及有效 DataBlock 数匹配。具体 dtype/原语组合须在目标验证。 |
| NaN | 依据算子规格选择传播或忽略 NaN 的 golden。用有效 lane 和被屏蔽 lane 中的 NaN 分别验证对应 reducer 及后续 combine。 |
| 输出 f16 | 逐 tile 将 f32 结果转为 f16，转换与 B32_TO_B16 pack 使用 b32 尾掩码。完整调用见 [vf-fusion-rules.md](vf-fusion-rules.md) §4.1。 |

## 8 循环与分支

| 规则 | 说明 |
|------|------|
| 编译期 `if` 在 trace 期裁剪 | 条件只含编译期常量时，未选中的分支不生成代码。用它排除对当前 shape 不合法的代码路径 |
| 运行期 `if` 是 region | 条件含运行时值时，分支体进入 region；分支内定义的值不能逸出到分支外（已实测诊断 `FE202_REGION_VALUE_ESCAPE`），需要输出时按 region 结果声明。`const_expr` 的条件必须是编译期 Python 值 |
| `for` 体无条件编译 | 循环体总是编译成回调并做静态校验，迭代次数为 0 也不例外（SDK `core/frontend/lowering.py` 的 `visit_For`）。循环体必须对实际 tensor 尺寸静态合法；某形状下不该执行的循环用编译期 `if` 包住 |
| 三种循环写法 | 内建 `range` 降低为 DSL 循环 region；`cannbotdsl.range(n, unroll=..., unroll_full=...)` 同为运行期循环并声明展开策略；`range_constexpr` 只接受编译期整数并静态展开 |

已实测的拦截：输出只有 8 个 f32，fill kernel 仍保留按整寄存器（64 个 f32）分块的搬出循环；该循环 0 次迭代，编译仍报 `mem_copy ... destination GM access spans 256 bytes, exceeding root storage window of 32 bytes`。给循环加编译期 `if` 后通过。

本文档以 cannbotdsl 0.8.4 为准；换 SDK 版本时按 [capability-mapping.md](capability-mapping.md) §4 的基线重新核对。
