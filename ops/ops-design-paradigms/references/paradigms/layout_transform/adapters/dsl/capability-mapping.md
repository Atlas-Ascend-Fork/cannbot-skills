# LayoutTransform 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL 语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部 10 项能力谓词给出 DSL 真值与 API 实体。
>
> **核验基线**：CANNBotDSL **0.8.3** 安装包公开导出面（`import cannbotdsl` / `from cannbotdsl import tensor`）。本文只把源码或公开 docstring 能直接证明的条目标为**已核验**；平台相关且无公开查询接口的量标**待验证**，按 §3 声明假设与验证义务。

## 1 谓词真值表

| 谓词 | DSL 真值 | DSL 实体 / 依据 | 状态与影响 |
|------|------|------|------|
| `ONCHIP_TOTAL_BYTES` | 运行时查询；dav-3510 SIMD 口径为 **253952 B（248 KB）** | `cannbotdsl.get_mem_size("ub")`（`cannbotdsl/ops/info.py`） | **运行时查询**：严禁写死。开 SIMT 时须自留 32768 B，可用预算为 `get_mem_size("ub") − 32768` |
| `TRANSFER_MAX_BLOCK_BYTES` | **按 64 KB 保守上限**；同时受 `ONCHIP_TOTAL_BYTES / 2` 约束 | DSL 未暴露单独的单块字节上限；按 `cannbotdsl.Buffer` 容量与 `mem_copy` 规划落地 | **待验证**：目标平台若存在更小/更大的单次搬运上限，产出须声明假设并回填真值 |
| `CACHE_LINE_BYTES` | **待验证** | DSL 无公开查询接口 | **待验证**：影响 `startAxis` 与最小切分因子。设计产出可先按目标平台实测值（如 128/256/512 B）代入并声明假设，禁止写成通用常数 |
| `ALIGN_GRANULARITY` | **32 B** | `Buffer` 的 UB 分配起点按 32 B 对齐（`cannbotdsl/buffer.py`）；`mem_copy` 的 UB→L1 地址/burst 也要求 32 B 对齐（`cannbotdsl/ops/memcpy.py::mem_copy`） | **已核验**。元素对齐可用 `make_tiler(..., alignment=32 // sizeof(T))` 表达 |
| `TRANSFER_STACK_LEVELS` | **不适用（无公开栈位上限）**：普通 DMA 由编译器按 View 地址递推自动规划 burst/loop | `mem_copy(dst, src)` 默认 `engine="auto"` | **已核验（机制）**。设计按 `TRANSFER_MAX_DIMS = 5` 做保守上限与降级，避免依赖未公开的规划层数 |
| `TRANSFER_MAX_DIMS` | **5** | `copy_options(engine="nddma")` 选择逐轴 NDDMA；底层 `copy_gm2ub_nddma` 暴露 `loop0..loop4` 五个维度（`cannbotdsl/_mlir/dialects/_ascvec_ops_gen.py`） | **已核验**。逻辑轴数 > 5 时用外层 for 循环拆成多次 NDDMA |
| `CAP_BLOCK_GAP_TRANSFER` | **true** | `mem_copy` 的普通 DMA 由 View 地址递推规划 burst/loop，支持连续块 + 源/目的侧间隙；元素跨步布局合法但会退化为逐元素 burst | **已核验**（`mem_copy` docstring）。转置/跳读应在性能路径显式选 NDDMA |
| `CAP_MULTIDIM_TRANSFER` | **true** | `copy_options(engine="nddma")` 显式选择逐轴 NDDMA；自动选择**永不**选 NDDMA | **已核验**（`copy_options` / `mem_copy` docstring） |
| `CAP_ZERO_STRIDE_REREAD` | **true** | `Tensor.expand` 对被扩展的 singleton 轴生成 **stride=0** 的广播视图；NDDMA 可组合 replicated 布局 | **已核验**（`tensor.py::_expand`；`copy_options` docstring） |
| `MULTIDIM_TRANSFER_DIRECTION` | **仅 GM → UB** | `copy_options` 的 `engine` 选择的是物理 **GM → UB** copy engine；NDDMA 指令为 `copy_gm2ub_nddma` | **已核验**。CopyOut 仍走普通 DMA（`mem_copy(gm_view, ub)`） |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| 输入 / 输出 GM Tensor | `Tensor`（公开入口的 torch 张量绑定后的 DSL 值） |
| 片上 tile（阶段内临时量） | `Buffer(MemLoc.UB, dtype, make_layout(shape))`；仅静态 shape |
| 片上多槽位流水 | `RingBuffer(MemLoc.UB, dtype, layout, depth=N)`；`next_write()` / `next_read()` 选槽 |
| 搬入（DMA） | `mem_copy(ub, source_view)`（默认 `engine="auto"`） |
| 搬入（NDDMA） | `mem_copy(ub, source_view, copy_options(engine="nddma"))` |
| 搬出 | `mem_copy(destination_view, ub)`（普通 DMA） |
| tile 选择 | `tile_slice(tensor, tiler, coord)`；`make_tiler(shape, alignment=...)` |
| 坐标视图 | `Tensor.permute` / `Tensor.expand` / `tensor[...]` 区间切片 / `Tensor.reshape` / `Tensor.unflatten` / `Tensor.flatten` |
| 视图重绑定（布局/偏移） | `from_tensor(input, dtype=..., layout=..., offset=...)`（**不是** `cannbotdsl.reinterpret`，0.8.3 未导出该名） |
| 多核任务分配 | `get_block_idx()` / `get_block_num()`；核数经 `get_platform_info().vector_core_num` |
| Host / Kernel / 编译入口 | `@host` / `@kernel` / `cannbotdsl.compile` |
| 片上容量 | `get_mem_size("ub")` |

## 3 待验证谓词的使用与收敛规则

1. **产出声明**：设计/代码产出引用 `CACHE_LINE_BYTES` 或 `TRANSFER_MAX_BLOCK_BYTES` 支撑的公式时，必须显式写“该结论依赖待验证假设”，并给出验证义务（目标平台实测、官方文档或运行时接口）。
2. **禁止虚假确定**：不得把“API 类目存在”写成“能力已验证”；不得把某平台实测值推广成通用常数。
3. **真值收敛**：拿到目标平台官方资料或实测结论后，逐项替换待验证真值并删除对应假设；长期填不出真值时，按 [../../generic/capability-contract.md](../../generic/capability-contract.md) §1 规则 3 修订通用层抽象，而不是绕过。
4. **替代策略**：`CACHE_LINE_BYTES` 未定前，Tiling 可先以 `ALIGN_GRANULARITY`（32 B）为最小对齐粒度；`TRANSFER_MAX_BLOCK_BYTES` 未定前，`bufferSize` 取 `min(get_mem_size("ub") / 2, 64 KB)` 并声明 64 KB 为保守假设。

## 4 关键语言级附加约束

1. **视图 ≠ 搬运**：`permute` / `expand` / 区间切片 / `reshape` 只构造零拷贝视图；必须调用 `mem_copy` 才发生数据移动。默认 `mem_copy` 不选 NDDMA，转置、广播和尾轴跳读切片必须显式 `copy_options(engine="nddma")`。
2. **rank 必须一致**：`mem_copy` 要求源、目的 View rank 相同；`reshape` / `unflatten` / `expand` 改变 rank 时，UB Buffer 要按同一 rank 声明，或在拷贝前用 `flatten` / `reshape` 对齐。
3. **UB→UB 转置不支持**：`mem_copy` 的 UB→UB 路径要求源/目的存在共同单位步距轴，不能把 UB 转置视图直接物化；转置应在 GM→UB 阶段用 NDDMA 完成，或使用 raw VF。`vtranspose` 只支持 256 元素 int16/uint16，**不是**通用转置接口。
4. **Buffer 仅静态 shape**：`Buffer` 的 shape/stride 必须是编译期可定的布局；动态规模从静态分配派生 `from_tensor` 视图，且调用方保证访问不越界。
5. **RingBuffer 语义**：`next_write()` / `next_read()` 只选槽并推进游标，不等待、不搬运；同步由后续 Tensor 访问推导。游标推进必须在 VF 外完成。
6. **Host 禁止设备补算**：公开入口与 Host launcher 只能做元数据、分配、零拷贝视图和 launch；禁止用 `torch` 设备小算子补算、初始化、复制或转换（含 `torch.zeros` / `zeros_like` / `.to(...)` / `.contiguous()` 等会下发设备操作的写法）。
7. **64 位 dtype**：`mem_copy` 允许 int64/uint64 的 GM→UB、UB→GM、UB→UB；但 NDDMA 对 64 位直接输入的支持需按目标版本核实。已验证的实践是 Host 侧把 64 位 Tensor 位级别名为成对 `uint32` 字（末维大小 2），不做数值转换、不复制设备数据。
8. **平台参数运行时获取**：核数、UB 容量等必须经 `get_platform_info()` / `get_mem_size()` 获取，严禁写死；不可用时报告缺项，不能用开发机常数替代。
9. **空输出早退**：`total == 0` 时 Host 侧早退，不发起 `core_num=0` 的非法 launch。

## 5 API 核验表（CANNBotDSL 0.8.3）

> 核验方法：在安装包环境中 `import cannbotdsl`，用 `inspect.signature` 读取公开签名，并核对对应模块源码/docstring。下表是 LayoutTransform DSL 产出可用的 API 白名单。

| API | 签名 / 行为 | 核验入口 |
|------|------|------|
| `mem_copy` | `mem_copy(dst, src, options=None) -> None`；拷贝 `src` 到 `dst`；源/目的 rank 必须相同；GM→UB 默认普通 burst/loop DMA | `cannbotdsl/ops/memcpy.py::mem_copy` |
| `copy_options` | `copy_options(base=None, *, engine=..., ...)`；`engine` 取 `"auto"` 或 `"nddma"`；自动选择不选 NDDMA | `cannbotdsl/ops/memcpy.py::copy_options` |
| `Tensor.permute` | `Tensor.permute(*dims)`；只构造轴重排视图，不搬数据；要求 flat logical layout | `cannbotdsl/tensor.py::Tensor.permute` |
| `Tensor.expand` | `Tensor.expand(*sizes, size=None)`；只扩展 singleton 轴；被扩展轴生成 stride=0 | `cannbotdsl/tensor.py::_expand` |
| `Tensor.__getitem__` | `tensor[coord]`；支持 `None` 保轴与 `start:stop:step` 区间视图；只改寻址 | `cannbotdsl/tensor.py::Tensor.__getitem__` |
| `Tensor.reshape` / `flatten` / `unflatten` | 只构造 reshape 视图，不搬数据 | `cannbotdsl/tensor.py::Tensor.reshape` 等 |
| `Tensor.view` | `Tensor.view(*shape, dtype=None)`；shape 与 dtype 二选一；可做位级别名 | `cannbotdsl/tensor.py::_tensor_view_dispatch` |
| `from_tensor` | `from_tensor(input, dtype=None, layout=None, *, physical_layout=None, offset=0, data_format=None)`；零拷贝重绑定布局/偏移 | `cannbotdsl/tensor.py::from_tensor` |
| `make_layout` | `make_layout(shape, *, stride=None) -> Layout`；省略 stride 时按连续布局推导 | `cannbotdsl/tensor.py::make_layout` |
| `make_tiler` | `make_tiler(tiler, *, alignment=None)`；声明 tile 名义对齐（元素单位） | `cannbotdsl/tensor.py::make_tiler` |
| `tile_slice` | `tile_slice(input, tiler, coord) -> Tensor`；零拷贝 tile 视图；尾块报告实际 extent | `cannbotdsl/tensor.py::tile_slice` |
| `Buffer` | `Buffer(mem_loc, dtype, layout, *, physical_layout=None, data_format=None)`；UB 分配按 32 B 对齐；仅静态 shape | `cannbotdsl/buffer.py::Buffer` |
| `RingBuffer` | `RingBuffer(mem_loc, dtype, layout, *, depth, ...)`；`next_write()` / `next_read()` 选槽并推进游标 | `cannbotdsl/ring_buffer.py::RingBuffer` |
| `@kernel` / `@host` / `@jit` | 设备 kernel 类、Host launcher、设备内辅助计算的组织边界 | `cannbotdsl/lang/kernel.py`、`cannbotdsl/lang/host.py`、`cannbotdsl/lang/jit.py` |
| `compile` | `compile(func, /, *args, **kwargs)`；返回可复用的编译程序句柄 | `cannbotdsl/__init__.py` |
| `get_mem_size` | `get_mem_size(mem_type) -> int`；`mem_type` 为 `ub` / `l1` / ...；按编译 arch 静态容量表 | `cannbotdsl/ops/info.py::get_mem_size` |
| `get_platform_info` | `get_platform_info(force_refresh=False, stream=None) -> PlatformInfo`；核数按 stream 配额截断 | `cannbotdsl/ops/info.py::get_platform_info` |
| `get_block_idx` / `get_block_num` | 返回本核 block 索引 / 本次 launch 的 block 数 | `cannbotdsl/ops/arch.py` |
| `vtranspose` | `vtranspose(dst, src)`；仅 256 元素 int16/uint16（含 16×16）UB 转置 | `cannbotdsl/ops/permute.py::vtranspose` |

### 5.1 易误用写法（0.8.3 不导出）

| 写法 | 0.8.3 状态 | 正确替代 |
|------|------|------|
| `cannbotdsl.permute(x, dims)` | **未导出**（`hasattr(cannbotdsl, "permute") == False`） | `x.permute(*dims)` |
| `cannbotdsl.reinterpret(...)` | **未导出** | `from_tensor(x, dtype=..., layout=..., offset=...)`，或 `Buffer(..., make_layout(shape, stride=...))` |
| 把 `permute` / `expand` 视图直接当已完成搬运 | 仅是视图 | 必须跟一次 `mem_copy`，并按需显式 `engine="nddma"` |
| 用 `vtranspose` 做通用转置 | 仅 256 元素 int16/uint16 | 通用转置走 GM→UB NDDMA |
| 在 Host 用 `torch.zeros` / `.to()` / `.contiguous()` 初始化或补算 | 会下发设备操作 | `torch.empty` 分配，设备侧由 DSL 路径建立必要初值 |
