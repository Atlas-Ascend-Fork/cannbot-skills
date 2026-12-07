# LayoutTransform 范式 CANNBotDSL 实现指引

> **层级**：CANNBotDSL 语言适配层叶子文档。通用场景模型见 [../../generic/index.md](../../generic/index.md)；谓词真值与 API 白名单见 [capability-mapping.md](capability-mapping.md)。
>
> 本文中的代码块是**结构伪码**，不是已通过编译的完整算子。落地时按当前算子签名、目标版本 API 和 [capability-mapping.md](capability-mapping.md) §5 白名单替换变量；不要引入未导出的 API。

## 1 数据流 → DSL 三层结构

通用层数据流（[../../generic/scene.md](../../generic/scene.md) §3）在 DSL 中的固定落法：

```
GM 输入 ──视图构造 + mem_copy(engine="nddma")──► UB Buffer ──mem_copy──► GM 输出
```

| 通用层阶段 | DSL 落地 | 关键约束 |
|------|------|------|
| 段 1 搬入 | 用 `permute` / `expand` / 区间切片 / `reshape` 构造**输出视角**的源视图，再 `mem_copy(ub, source_view, copy_options(engine="nddma"))` | 默认 `auto` 不选 NDDMA；转置、广播、尾轴跳读必须显式选 |
| 段 2 计算 | LayoutTransform 不涉及 | 不引入 VF 计算；不要用 `vtranspose` 冒充通用转置 |
| 段 3 搬出 | `mem_copy(destination_view, ub)` | 普通 DMA；目的视图用输出坐标，尾块用实际 extent |

`permute` / `expand` / 切片 / `reshape` 都是**零拷贝视图**，只改变寻址。只有 `mem_copy` 发生真实数据移动。

## 2 场景视图组合

### 2.1 转置（transpose）

输入 `[A,B,C]`，`perm=[1,2,0]`，输出 `[B,C,A]`：

```python
source_view = x.permute(1, 2, 0)          # 只改视图，输出视角
# tile 按输出坐标选择；UB 声明为输出 tile 的完整形状
source = cb.tile_slice(source_view, tiler, coord)
cb.mem_copy(ub, source, cb.copy_options(engine="nddma"))
```

- `source_view` 的逻辑 shape 已经是输出 shape，`tiler` / `coord` 全部用输出坐标。
- UB 排列即输出顺序，搬出可单次连续写回。
- 非尾轴转置在通用层可走 DMA；DSL 侧仍建议对非平凡跨步显式选 NDDMA，避免普通 DMA 退化为逐元素 burst。
- `mem_copy` 不支持 UB→UB 转置；转置必须在 GM→UB 阶段完成。

### 2.2 广播（broadcast / 复制）

输入 `[1,A,1,C]`，输出 `[N,A,M,C]`：

```python
source_view = x.expand(N, A, M, C)        # singleton 轴生成 stride=0
source = cb.tile_slice(source_view, tiler, coord)
cb.mem_copy(ub, source, cb.copy_options(engine="nddma"))
```

- `expand` 只扩展 singleton 轴；被扩展轴在视图中是 stride=0，依赖 NDDMA 的回退重读能力。
- `expand` 可前置新轴；传入完整输出 shape 最直接。
- 若同一 GM 源 tile 要广播到多个规则排列的 UB/L1 目的 tile，可用 `mem_copy(dst_tuple, gm_src)` 的多目的形式，但它只接受默认 GM→UB/L1 的 identity 拷贝，不能与 padding/atomic 等选项组合；一般场景优先用 `expand` + NDDMA。

### 2.3 切片（slice / strided slice）

每轴 `begin[ax]`、`stride[ax]`，输出 `outShape[ax] = ceil((end-begin)/stride)`：

```python
source_view = x[
    (slice(begin[0], begin[0] + out_shape[0] * stride[0], stride[0]), ...)
]
source = cb.tile_slice(source_view, tiler, coord)
options = cb.copy_options(engine="nddma") if any(s > 1 for s in stride) else None
cb.mem_copy(ub, source, options)
```

- `begin` 偏移已折进区间视图，不需要在拷贝参数里重复加。
- 尾轴 `stride == 1` 的连续切片可走默认 DMA；尾轴 `stride > 1` 的跳读切片必须显式 NDDMA。
- 区间视图的 step 可以是静态或运行期正整数；不要使用负边界。

### 2.4 隐藏 reshape（logical-axis）

BatchToSpace / SpaceToBatch / SpaceToDepth / DepthToSpace 一类先展开物理轴，再按逻辑轴排序：

```python
logical = x.reshape(N, H, bs, W, bs, C)   # 展开物理轴，元素数不变
source_view = logical.permute(0, 1, 3, 2, 4, 5)
source = cb.tile_slice(source_view, tiler, coord)
cb.mem_copy(ub, source, cb.copy_options(engine="nddma"))
```

- 逻辑轴数超过 `TRANSFER_MAX_DIMS = 5` 时，一次 NDDMA 放不下：把最外层逻辑轴改成 for 循环，逐次 `mem_copy`；或把连续且步距规律的外层轴先 `flatten`。
- `reshape` / `unflatten` 只改视图；真正的分段、回绕和 crop 偏移仍按 [../../generic/logical-axis.md](../../generic/logical-axis.md) 的坐标映射推导。
- `Tensor.permute` 要求 flat logical layout；嵌套 shape 先 `reshape` 成平铺 rank 再转置。

### 2.5 多场景组合

同时含转置与切片时，先把切片区间与转置轴序都体现在同一个视图上，再执行一次 `mem_copy`；不要先做一次切片搬运、再做一次转置搬运，除非通用层的切分分析明确要求分段。

## 3 CopyOut 与尾块

```python
destination = cb.tile_slice(out, tiler, coord)   # 尾块自动报告实际 extent
# ub 按最大 tile 声明为与 destination 同 rank 的多维布局；尾块只收窄 shape，stride 保持 UB 声明值
valid_ub = cb.from_tensor(ub, out.dtype, cb.make_layout(destination.shape, stride=ub.stride))
cb.mem_copy(destination, valid_ub)
```

- `tile_slice` 的主块返回名义 tile 形状，尾块返回实际 extent；不要在尾块位置写满名义容量。
- UB 声明为最大 tile 容量；尾块用 `from_tensor` 把有效域收窄到 `destination.shape`，保证源/目的 rank 一致且不越界。
- 输出短行完整落在 tile 内时，可像转置短行那样在 UB 内紧凑排列、`flatten` 后连续写回，减少小 burst；这是性能选型，不影响正确性。
- `mem_copy` 只要求源/目的 rank 相同，不自动截断；调用方必须用有效域表达尾块。

## 4 Tiling 落地

通用层 Tiling（[../../generic/tiling.md](../../generic/tiling.md)）在 DSL 侧分两层：

| 类别 | 内容 | 放置 |
|------|------|------|
| 编译期结构键 | dtype、合轴后 rank、CopyMode（DMA/NDDMA）、模板选择键 | `@kernel` 类的 `__init__` 参数 / `const_expr` |
| 运行期标量 | `totalCount`、`perCoreCount`、`ubFactor`、输出 shape 派生量 | `@host` 派生的 kernel 标量参数；避免 shape 数值进结构键导致重编译 |

```python
ub_size = cb.get_mem_size("ub")
core_num = cb.get_platform_info().vector_core_num
buffer_size = min(ub_size // 2, 64 * 1024)          # 64KB 为待验证的保守假设
# 按通用层 §5~§7 计算 ubAxis / ubFactor / totalCount / perCoreCount
tiler = cb.make_tiler(tile_shape, alignment=32 // dtype_bytes)
```

- 核数、UB 容量必须运行时查询，禁止写死；`core_num <= 0` 或 `ub_size <= 0` 时报告缺项。
- `buffer_size` 受 `ONCHIP_TOTAL_BYTES / 2`（ping-pong）与 `TRANSFER_MAX_BLOCK_BYTES` 约束；后者未定前按 64 KB 保守假设并声明。
- 多核任务用一维扁平任务号分配，每个 task 处理一个互不重叠的 tile：

```python
for task in range(cb.dtypes.int64(cb.get_block_idx()), total_tiles, blocks):
    coord = decode_task_coord(task)                  # 按合轴后 tile 空间反解
    ...
```

- 空输出（`total_tiles == 0`）在 Host 侧早退，不 launch。

## 5 Buffer / RingBuffer 与同步

- 单 tile 临时量用 `Buffer(MemLoc.UB, dtype, make_layout(shape))`；需要 ping-pong 或跨阶段交接时用 `RingBuffer(..., depth=N)`。
- `next_write()` / `next_read()` 只选槽并推进游标，不等待、不搬运；同步由后续 `mem_copy` 的实际访问推导。
- 游标推进必须在 VF 外完成；纯搬运路径通常不需要 VF。
- `Buffer` 仅静态 shape；动态规模从静态分配派生 `from_tensor` 视图，调用方保证访问不超出分配。
- 容量预算按实际存活 buffer 数计算，不要把未使用的 Buffer 也算进去；RingBuffer 的 `depth` 计入容量。

## 6 64 位与受限 dtype

- `mem_copy` 允许 int64/uint64 的 GM→UB、UB→GM、UB→UB；但 NDDMA 对 64 位直接输入的支持需按目标版本核实。
- 已验证实践：Host 侧把 64 位 Tensor 位级别名为成对 `uint32` 字（末维大小 2），NDDMA 按 32 位字搬运；这不是数值转换，不复制设备数据。
- `Tensor.view(dtype=...)` 可做位级别名，但必须满足字节宽度整除与末维 stride 约束；不满足时在 Host 侧用 torch dtype view 构造别名。
- fp8 / bool 等受限 dtype 按原生 dtype 纯搬运；不要在 Kernel 内做数值 cast。

## 7 产出与验证义务

每个 DSL 实现决策按如下格式回答：

```
适用前提 → 视图/搬运代码位置 → 有效域与不变量 → 对应验证
```

- 必须用本算子自身的 shape / perm / begin / stride 推导坐标映射，不能只写“同示例”。
- 引用待验证谓词的结论，按 [capability-mapping.md](capability-mapping.md) §3 声明假设与验证义务。
- 最小验证建议：
  1. 视图坐标：用 ≥5 组参数把视图下标公式与参考坐标映射逐元素比对；
  2. 尾块：覆盖 `dimSize % ubFactor == 0` 和 `!= 0`、单元素尾块、全空输出；
  3. 广播/跳读：覆盖 stride=0 轴与尾轴 stride>1 的边界；
  4. 多核：覆盖 `totalTiles < coreNum`、`totalTiles == coreNum`、`totalTiles > coreNum`；
  5. dtype：至少覆盖本算子支持的 8/16/32 位 dtype，64 位按 §6 的字对路径单测。
