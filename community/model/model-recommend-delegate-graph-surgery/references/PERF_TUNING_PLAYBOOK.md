# 推荐召回模型 GE 部署推理优化总结（案例实录）

> 案例：某召回打分模型（目标模型 A，结构细节从略），部署链路 `torch.export` → `.pt2` → `torch_delegate` 转 `.epair` → GE 图推理（Ascend910）。
> 优化历程（实测墙钟）：**2.8s → 284ms（opt1+2）→ 127ms → 40ms（opt6）→ 33.7ms（opt7）→ 27.9ms（opt8）→ 26.2ms（opt9）**；其中 opt8 起因模型换基线重测（opt7 基线 34.6ms），opt8+9 累计 **34.6 → 26.2ms（−24.4%）**，真实输入逐位对拍一致。

---

## 一、优化总览

| # | 优化项 | 算子/位置 | 根因 | 状态 | 收益 |
|---|--------|-----------|------|------|------|
| 1 | expand+gather → index 算子 | 源码 fuse/select | 避免 expand materialize `[N,L,D]` | ✅ 已完成 | 1+2 合计 |
| 2 | gather 3D 摊平成 2D（满足末轴/首轴条件） | 源码 fuse（key/value 取数） | 3D 非末轴 gather 落 AICPU | ✅ 已完成 | **2.8s → 284ms** |
| 3 | topk 输入 int64 → int32 | 源码 select（topk） | 整型 topk 落 AICPU，int64 数据量大 | ❌ 已否决（int32 仍落 AICPU，135.7ms）；进阶版 float32 ✅ 已落地（TopKD/AIV 2.74ms） | 见详情 |
| 4 | index 算子 → `torch.embedding` | 源码 select/fuse（mask、key/value） | GE `Index` kernel 效率低（13.6ms） | 🔜 预期 | **284ms → 50ms** |
| 5 | equal 算子输入 int64 → int32 | 源码 select（类目匹配打分） | GE int64 `Equal` 广播效率低（3.58ms） | 🔜 预期 | **50ms → 19ms** |
| 6 | **GatherV2 开高性能模式** | `main.cpp` ge_opts + `implmode.ini` | 默认 GatherV2 kernel 对集中 index 走争用慢路径（16.2ms） | ✅ 已完成 | **127ms → 40ms** |
| 7 | **mask 单元素行改 gather（GatherElements）** | 源码 select（mask 取数） | 高性能 GatherV2 对 `[2000,1]` 单元素行反而慢（4.76ms） | ✅ 已完成 | **40ms → 33.7ms** |
| 8 | **topk 后 key 解码链 int64 → int32** | 源码 select（`ki = top_keys.round().long()`） | AIV 上 int64 `FloorMod` 无向量化指令（软件模拟 64 位除法），1438us/个 | ✅ 已完成 | **34.6ms → 27.9ms**（换基线后）|
| 9 | **topk 前 score/key 编码链 int32 → 全程 float32** | 源码 select（`key = (score*L + rev).float()`） | 编码用 int32 算、topk 又要 float32 → 白跑一趟 385MB `INT32→FLOAT` Cast（568.6us/个 ×3） | ✅ 已完成 | **27.9ms → 26.2ms** |

---

## 二、优化详情

### 优化 1 + 2：expand+gather → index，3D 摊平 2D（已完成，2.8s → 284ms）

**问题（旧版导出）**：sim attention 的 key/value 取数用「expand + 3D gather」：

```python
# 旧: state.key 是 expand 后的 [N, L, D] = [52185, 2000, 16]
gather_idx = idx.unsqueeze(-1).expand(B, K, D)        # [N, K, D]
key_k = torch.gather(state.key, 1, gather_idx)        # 3D, axis=1 非末维 → AICPU
```

- `expand` 把 user 的 `[1,2000,16]` 广播成 `[52185,2000,16]`（materialize **6.2GiB**）
- `gather` 是 **3D 且 axis=1 不是末维**（末维是 D=16）→ legacy GatherElements 的 AIV kernel 只支持末轴 gather → **落 AICPU**

**优化（新版导出）**：改成 index 算子 + 2D：

```python
# 新: state.key[0] 是 [L, D] = [2000, 16] (不 expand)
key_k = state.key[0][idx]        # 2D data + 1 索引 → first-axis 行 gather → AIV
```

- 输入也从 3D 摊平成 2D（`sim_keys [1,2000,16]` → `[1,32000]`），内部 reshape 回 `[2000,16]`
- index 在 2D data 上只索引 dim0（`len(indices)=1 != rank=2`）→ **first-axis 行 gather 模式 → AIV**
- 不再 materialize `[N,L,D]`，源张量从 6.2GiB 降到 128KB

**收益**：单片推理 **2.8s → 284ms**（实测旧模型 ~2572-2885ms，新模型 ~282ms，约 **9-10 倍**）

**原理**：GatherElements/index 的 AIV 支持取决于 gather 轴位置：

- 末轴 gather（2D `[..., L]` axis=-1）→ AIV
- 首轴行 gather（2D `[L, D]` 索引 dim0，保留 tail D）→ AIV
- 非末轴 gather（3D `[N, L, D]` axis=1）→ **AICPU**

---

### 优化 3：topk 输入 int64 → int32（❌ 原方案已被实测否决，进阶版 float32 已落地）

**位置**：模型源码 `select()`（topk 调用处）

```python
top_keys = torch.topk(key, k, dim=1).values    # key = score*L + offset, [51873, 2000]
```

**问题**：

- AIV 的 TopK（TopKV2）白名单只有 `float16/float32/bfloat16`（`top_k_v2.py:61`），**整型 topk 一律落 AICPU**
- `key` 是整型（int64/int32），3 个 sim action 各一个 topk（k=50, `[51873,2000]`），AICPU topk 开销大

**~~优化~~：topk 输入 dtype 从 int64 降到 int32** —— ⚠️ **2026-10-08 实测否决**：int32 仍是整型，照样落 AICPU，而且更慢：

| topk 输入 dtype | GE 算子 | 落点 | graph 耗时 |
|---|---|---|---|
| int32 | `TopK` | **AI_CPU** | **135.7 ms** |
| **float32** | **`TopKD`** | **AI_VECTOR_CORE** | **2.74 ms** |

→ **int32 比 float32 慢 49.5 倍**。所以 `key` 编码链保持 int32 算、**topk 前必须 `.float()`**，这次 385MB 的 `INT32→FLOAT` Cast（569us/个 ×3）是**必需且极划算**的（13us 级 Cast 换 133ms）。

> **进阶（✅ 已落地，换基线后实测确认）**：`key` 值域 = `score(0~6)*2000 + offset(0~1999)` ≤ 13999 < 2²⁴，**cast 成 float32 无损**，topk 走 AIV `TopKD`。图里 `to_64 = add_8(int32).to(float32)` → `topk_default` 返回 `(float32 values, int64 indices)`，确认已是这条路径。

**TopKD 成本模型（2026-10-08 实测，`bench_op_torchair.py --op topk`）**：

| 维度 | 实测 | 结论 |
|---|---|---|
| `sorted=False` | graph **190.8ms**，`TopK` 落 **AI_CPU** | ❌ 慢 **70x**，绝不能改（虽然 3 个大 topk 的 indices 是死代码、下游置换不变） |
| k 扫描 (L=2000) | k=10→2.754ms, k=50→2.993, k=200→3.088 | ❌ k 几乎无关（20×k 只 +12%） |
| L 扫描 (k=50) | L=500→0.629, 1000→1.487, 2000→2.777, 4000→6.475 ms | ✅ **耗时 ∝ N×L**（120~153 GB/s），唯一杠杆是降 `sim_cap`(L) 或候选数 N |
| graph vs eager | 2.743ms (TopKD/AIV) vs 2.974ms (TopKV2/MIX_AIV) | graph/eager = **0.93x**，torchair 转换器无额外损耗 |

→ 3 个大 TopKD 共 **8.24ms = 端到端 23.8%**，已是该 shape 的地板价，**不要再挖**。

---

### 优化 4：index 算子 → `torch.embedding`（预期，284ms → 50ms 主力）

**位置**：模型源码 `select()`（mask）、`fuse()`（key/value）

```python
pos_valid = state.mask[0][top_indices]    # 1D [2000] index → multi-index 模式 → AICPU
key_k     = state.key[0][idx]             # 2D [2000,16] index → GE Index 算子 (AIV 但慢)
value_k   = state.value[0][idx]
```

**问题（profiling 实测）**：`data[idx]` 映射到 GE **`Index`** 算子，device 耗时 **13.6ms/个**：

```text
OP Type   Task Type        avg(us)   in_dtype
Index     AI_VECTOR_CORE   13623     FLOAT;INT64;INT64;INT64
```

- GE `Index` kernel 对「按行查表」效率低（虽在 AIV，但 13.6ms）
- mask 的 1D index 更是落 **AICPU**（`len(indices)==rank` 全维索引 + 输出 259万 > 50万限制）

**优化**：改用 `torch.embedding`（映射到 GE **`GatherV2`** 算子）：

```python
pos_valid = torch.embedding(state.mask[0].unsqueeze(-1), top_indices).squeeze(-1)  # 1D→2D 查表
key_k     = torch.embedding(state.key[0],   idx)        # [2000,16] + [N,50] → [N,50,16]
value_k   = torch.embedding(state.value[0], idx)
```

**profiling 实测对比**（`data[2000,16]` + `idx[52185,50]` → `[52185,50,16]`）：

| 实现 | GE 算子 | Task Type | device 耗时 |
|------|---------|-----------|-------------|
| `data[idx]` | `Index` | AI_VECTOR_CORE | **13623 us** |
| `torch.embedding(data, idx)` | `GatherV2` | AI_VECTOR_CORE | **601 us** |

→ **embedding 比 index 快 22.7 倍**，结果逐位一致（max diff = 0）

**收益**：6 个 key/value gather `6×13.6ms → 6×0.6ms`，省 ~78ms；3 个 mask 从 AICPU 回 AIV。是 284ms→50ms 的主力。

> `torch.embedding(weight[V,D], indices[任意shape])` → `[*indices.shape, D]`，语义就是「按行查表」，正好匹配 `out[n,k,:] = data[idx[n,k],:]`。1D 的 mask 需先 `unsqueeze(-1)` 补成 2D。

---

### 优化 5：equal 算子输入 int64 → int32（预期，50ms → 19ms）

**位置**：模型源码 `select()`（类目匹配打分）

```python
score = ((state.aux["cate3"] == item_meta["cate3"]).int() * 3      # → GE Equal
         + (state.aux["cate2"] == item_meta["cate2"]).int() * 2    # → GE Equal
         + (state.aux["cate1"] == item_meta["cate1"]).int())       # → GE Equal
```

- **9 个 Equal** = 3 类目层级（cate1/2/3）× 3 sim action（view/cart/ord）
- 每个：`[1,2000] int64 == [51873,1] int64` → `[51873,2000] bool`（1.037 亿元素）

**问题（profiling 实测）**：int64 的 GE `Equal` 广播效率低：

```text
OP Type   Task Type        avg(us)   in_dtype
Equal     AI_VECTOR_CORE   3584.6    INT64;INT64     ← 网络里的 3.5ms
```

- 全在 AIV（不是 AICPU），但 GE int64 Equal kernel 对广播优化差
- eager（torch_npu kernel）只要 1118us，graph（GE Equal）3584us，慢 3.2 倍

**优化**：类目 eq 的 dtype 从 int64 降到 int32（类目 ID 范围小，int32 足够）：

```python
cate3_u = state.aux["cate3"].to(torch.int32)     # [1,2000] int32
cate3_i = item_meta["cate3"].to(torch.int32)     # [51873,1] int32
score = ((cate3_u == cate3_i).int() * 3 + ...)
```

**profiling 实测对比**（`[1,2000]==[51873,1]` → `[51873,2000]`）：

| dtype | 模式 | GE 算子 | Task Type | device 耗时 |
|-------|------|---------|-----------|-------------|
| int64 | graph | Equal | AI_VECTOR_CORE | **3584.6 us** |
| int32 | graph | Equal | AI_VECTOR_CORE | **165.5 us** |

→ **int32 比 int64 快 21.7 倍**

**收益**：9 个 Equal `9×3.585ms → 9×0.166ms`，省 ~31ms（**50ms → 19ms**）

---

### 优化 6：GatherV2 开高性能模式（已完成，127ms → 40ms，本轮最大收益）

**问题**：key/value 的 `F.embedding`（GE `GatherV2`）在**集中 index**（随机输入下 topk 对各候选都选位置 0~49，index = `arange(50)` 重复，仅 50 个 distinct）下走**内存访问争用慢路径**——48 个 block 反复读表里同 50 行，单个 GatherV2 device 耗时高达 **16.2ms**，6 个共 ~97ms，是整图头号瓶颈。

**改法**：给 GE 配置 GatherV2 的 **高性能实现模式**（impl_mode = high_performance），让它选用对集中/重复索引更优的 kernel。

1. 新建 `implmode.ini`（与 main.cpp 同目录）：

   ```ini
   GatherV2=high_performance
   ```

2. `main.cpp` 的 `GEInitializeV2` 选项里加载该 ini：

   ```cpp
   std::map<ge::AscendString, ge::AscendString> ge_opts = {
       {ge::AscendString("ge.exec.deviceId"), ge::AscendString("0")},
       // ★ 新增: 指定算子实现模式配置文件
       {ge::AscendString("ge.exec.op_precision_mode"),
        ge::AscendString("<绝对路径>/implmode.ini")},
   };
   ```

**profiling 实测对比**（device 侧 op_summary）：

| 算子 | 输出 shape | 默认模式 | 高性能模式 | 提升 |
|------|-----------|---------|-----------|------|
| key/value GatherV2 | `[48540,50,16]` | 16.2 ms/个 | **1.07 ms/个** | **15x** |
| Equal（int32） | `[48540,2000]` | 0.166 ms/个 | 0.285 ms/个 | ~持平 |
| **整图墙钟** | — | **~127 ms** | **~40 ms** | **3.2x** |

**收益**：6 个 key/value GatherV2 `6×16.2ms=97ms → 6×1.07ms=6.4ms`，省 ~90ms，整图 **127ms → 40ms**。

**注意点**：

- 高性能 kernel 对**多元素行**（key/value 的 `[2000,16]`，每行 16 float=64B，可向量化）收益巨大；但对**单元素行**（mask 的 `[2000,1]`，每行 1 float=4B）反而偏慢（mask GatherV2 高性能模式下 ~4.76ms）。即 `high_performance` 不是对所有 GatherV2 形状都最优，需按算子形状权衡。
- 该模式是**全局按算子类型**生效（ini 里 `GatherV2=high_performance` 对所有 GatherV2 生效）。若只想对 key/value 生效、mask 用默认，需要更细粒度的 per-op 配置（GE 当前按 op_type 配置，无法区分同类型的不同实例）。
- 与 index 分布的关系：高性能模式主要解决**集中 index 的争用慢路径**；生产真实数据下 index 本就分散（默认 kernel 也快），但开高性能模式仍有收益且无副作用（key/value 部分）。

---

### 优化 7：mask 单元素行改 gather（GatherElements），承接 opt6 的遗留问题（已完成，40ms → 33.7ms）

**问题**：opt6 开了 `GatherV2=high_performance` 后，key/value 的 GatherV2（`[2000,16]` 多元素行）从 16.2ms 降到 1.07ms（大收益）；但 opt4 把 mask 改成的 embedding（GatherV2 `[2000,1]` **单元素行**）在高性能 kernel 下反而慢——mask GatherV2 高达 **4.76ms**，成为新的 GatherV2 大头（3×4.76=14.3ms）。

**根因**：高性能 GatherV2 kernel 是为**多元素行**（每行 ≥ 一个向量，可走 vgather 向量化）优化的；mask 每行只有 1 个 float（4B < 32B block），高性能 kernel 对单元素行走了低效路径。

**改法**：mask 不用 embedding（GatherV2），改用 `torch.gather`（**GatherElements 末轴**），且 GatherElements **不受 `GatherV2=high_performance` 影响**（implmode.ini 只配 GatherV2）：

```python
# 原 (opt4, 源码 select() mask 取数): embedding → GatherV2 [2000,1] 单元素行, 高性能下 4.76ms
pos_valid = torch.embedding(state.mask[0].unsqueeze(-1), top_indices).squeeze(-1)

# 改 (opt7): expand 成 [N,L] 后末轴 gather → GatherElements, 0.62ms
pos_valid = torch.gather(
    state.mask[0].unsqueeze(0).expand(top_indices.shape[0], -1),  # [2000]→[1,2000]→[N,2000]
    1, top_indices)                                               # 末轴 gather → [N,50]
```

图手术脚本：`patch_index_to_gather.py`（把 1D mask Index 直接替换成 `unsqueeze→expand→gather`）。

**profiling 实测对比**（都开 GatherV2 高性能模式）：

| 版本 | mask GE 算子 | 落点 | mask device 耗时 | 整图墙钟 |
|------|-------------|------|-----------------|---------|
| 原始 2000 | `Index` | AICPU | 6144 us | 127 ms |
| embfix（opt4） | `GatherV2 [2000,1]` | AIV | 4758 us | 40 ms |
| **gatherfix（opt7）** | **`GatherElements`** | AIV | **622 us** | **33.7 ms** |

→ mask 算子 **4758us → 622us（7.6x）**，整图 **40ms → 33.7ms**。对拍输出逐位一致（max diff=0）。

**原脚本代码位置**（Index / GatherV2 / GatherElements 三个版本都来自同一行）：

模型源码 `select()` 函数内：

```python
pos_valid = state.mask[0][top_indices]                 # [N, k] float
```

| 版本 | 源码写法 | pt2 aten 算子 | GE 算子 | 落点/耗时 |
|---|---|---|---|---|
| 原始 2000 | `state.mask[0][top_indices]` | `aten.index.Tensor` | Index | AICPU / 6144us |
| embfix（opt4） | `embedding(mask.unsqueeze(-1), idx).squeeze(-1)` | `aten.embedding` | GatherV2 `[2000,1]` | AIV / 4758us |
| **gatherfix（opt7）** | `gather(mask.expand([N,L]), 1, idx)` | `aten.gather` | **GatherElements** | **AIV / 622us** |

> `patch_index_to_gather.py` 在 pt2 图层把 `aten.index.Tensor` 节点替换成 `unsqueeze→expand→gather`，新节点仍带原源码 stack_trace。3 个 sim action（view/cart/ord）各调一次 `select()`，故共 3 个节点。
> **源码层治本**：直接把 mask 取数那行改成 `pos_valid = torch.gather(state.mask[0].unsqueeze(0).expand(top_indices.shape[0], -1), 1, top_indices)`，重新导出即可，无需每次图手术。

**核心经验：按 data 形状选 gather 算子**

| data 行宽 | 推荐算子 | 原因 |
|-----------|---------|------|
| 多元素行（D≥8，如 key/value `[2000,16]`） | `torch.embedding` → GatherV2 + high_performance | 行可向量化，高性能 kernel 收益大 |
| 单元素行（D=1，如 mask `[2000]`） | `torch.gather` → GatherElements 末轴 | 高性能 GatherV2 对单元素行低效；末轴 GatherElements 走 AIV 快路径 |

**最终最优组合（gatherfix 模型，33.7ms）**：

```text
key/value: F.embedding (GatherV2 [2000,16]) + high_performance → 0.70ms/个
mask:      torch.gather (GatherElements 末轴 [N,2000])          → 0.62ms/个
equal:     int32 (Equal AIV)                                    → 0.28ms/个
```

---

### 优化 8：topk 后 key 解码链 int64 → int32（已完成，34.6ms → 27.9ms）

**位置**：模型源码 `select()`，topk 之后把编码 key 反解回原始下标那段：

```python
top_keys    = torch.topk(key.float(), k, dim=1).values   # float32 [N,50]
ki          = top_keys.round().long()                    # ★ int64 —— 就是这行
top_indices = (L - 1) - (ki % L)                         # 还原原始下标
pos_valid   = torch.gather(state.mask[0].unsqueeze(0).expand(N, -1), 1, top_indices)
valid       = (ki >= L) & (pos_valid > 0)
key_k       = torch.embedding(state.key[0],   top_indices)
value_k     = torch.embedding(state.value[0], top_indices)
```

**问题**：`.long()` 让整条解码链变成 int64，GE 把 `FloorMod + Sxpy + Mul` 融成一个
`AutomaticBufferFusionOp`，3 个共 **4314us/iter（端到端 12.4%）**，单个 **1438us**：

```text
OP Type                   Task Type        n/iter   us/iter   in_dtype
AutomaticBufferFusionOp   AI_VECTOR_CORE      3      4314.3   INT64;INT64;INT64;INT64
  └ 节点名: FloorModSxpy_7_MulSxpy_7 / FloorMod_1Sxpy_10_MulSxpy_10 / FloorMod_2Sxpy_13_MulSxpy_13
    in_shapes "48181,50;;;"  out INT64 "48181,50"
```

**根因**：AIV 上 **int64 整数取模没有向量化指令**，要软件模拟 64 位除法；int64 数据量本身还翻倍。
eager 拆开看更清楚（`bench_op_torchair.py --op decode`，`[48181,50]`）：

| 算子 | INT64 | INT32 | 倍数 |
|---|---|---|---|
| `FloorMod` | **897.2 us** | **59.7 us** | **15.0x** |
| `Sub` | 122.0 us | 12.9 us | 9.5x |
| `BroadcastTo` | 85.0 us | 8.8 us | 9.7x |
| 融合后 `AutomaticBufferFusionOp` | **1462.7 us** | **64.3 us** | **22.7x** |

有效带宽对比（同在 AIV）：int32 的 score 累加融合算子 ~1038 GB/s，int64 FloorMod 融合算子仅 **~26.8 GB/s**（差 39 倍）—— 说明是**指令级慢路径**，不是带宽瓶颈。

**改法（源码层，一行）**：

```python
- ki = top_keys.round().long()      # int64
+ ki = top_keys.round().int()       # int32: key <= 6*2000+1999 = 13999, 无损
```

`ki % L`、`(L-1) - ...`、`ki >= L` 自动跟随 int32，`top_indices` 变 int32 后直接喂
`torch.gather` / `torch.embedding`，**不需要在 index 位再 `.long()` 回来**。

> **torch 版本前提（2026-10-08 实测 torch 2.9.0）**：`torch.gather` / `torch.embedding` 的
> int32 index 在 **eager / `torch.export` / `torchair→epair` 三条路全通**（7/7 节点，无 fallback）。
> 老版本（约 <2.4）的 `gather` 会报 `Expected dtype int64 for index`，届时退路是只在 gather
> 那一处 `.long()`（embedding 仍 int32），代价 ~13us/个 Cast，仍远小于收益。

**值域前提**：`key = score*L + rev ≤ 6*2000 + 1999 = 13999`，int32 上限 2,147,483,647，余量 15 万倍。
若以后 `sim_cap`(L) 或 score 权重变大，需重新确认 `score_max*L + L - 1 < 2^31`。

**图手术脚本**：`patch_decode_int32.py`（只碰 3 类节点 ×3 条链 = 9 个节点：
`to.dtype(round, int64)` 改 `int32`，下游 `remainder.Scalar` / `rsub.Scalar` 同步 meta dtype）。
图里 int64 张量节点 **23 → 14**，剩下的正是硬约束（cate/sku 常量、topk indices、sku_ids 输出链）。

**实测收益（`run.sh --warmup 5 --iters 30`）**：

```text
                orig        i32decode      Δ
平均延迟      34.645 ms  →  27.942 ms    −6.703 ms  (−19.3%)
P50 / P99     34.641/34.672 → 27.940/27.963
吞吐          28.864     →  35.789 iters/s   (+24.0%)
抖动          44us       →  49us            同样稳定
```

**op 级归因（profiling，per-iter）**：

| OP | orig us | i32 us | Δ |
|---|---|---|---|
| **AutomaticBufferFusionOp** | 9363.1 | 5046.7 | **−4316.4** ← FloorMod int64→int32 |
| **GatherV2** | 4208.9 | 1776.8 | **−2432.1** ← 意外红利（见下） |
| Cast | 5038.1 | 5077.0 | +38.9 |
| TopKD | 8243.3 | 8246.6 | +3.3（不变，符合预期） |
| Equal / BatchMatMul / 其余 | ~15690 | ~15685 | ~0 |
| **合计** | **34543.4** | **27835.8** | **−6707.6 (−19.4%)** |

**意外红利 —— GatherV2 −2432us**：`top_indices` 变 int32 后，6 个 GatherV2 的输入 dtype 从
`FLOAT;INT64;INT64` → `FLOAT;INT32;INT64`，index 张量 19.3MB → 9.6MB。在
`GatherV2=high_performance`（opt6）模式下收益被放大。

**代价（已预判并实测确认）**：GE 为仍需 int64 index 的 GatherV2 新插了 3 个 `INT32→INT64 (48181,50)` Cast：

```text
FLOAT→INT64 (48181,50)   3个 34.3us  →  消失
FLOAT→INT32 (48181,50)   0         →  3个 28.5us   (替代)
INT32→INT64 (48181,50)   3个 57.1us →  6个 95.9us   (+3个)
──────────────────────────────────────────────────
Cast 净变化                                    +38.9us  (可忽略)
```

**精度对拍（真实输入 `input/inputs.npz`，NPU eager，lifted graph_module）**：

| 输出 | shape/dtype | 结果 |
|---|---|---|
| `topk_sku_ids` | (1,400) int64 | **逐位相同 400/400 (100.00%)** |
| `scores` | (1,400) float32 | **逐位相同，max\|abs diff\| = 0.000000e+00** |

```text
值域 orig  : [-14.433071, -8.943462]
值域 patch : [-14.433071, -8.943462]      完全重合
eager 墙钟 : orig 427.9 ms  vs  patch 136.3 ms   (3.14x)
```

GE/epair 侧（固定种子 20260916 随机输入）两个 epair 输出**逐字节相同**。
符合预期：整数取模/减法在 int32 与 int64 下都是精确运算，无任何舍入。

> **对拍踩坑记录**（pt2 是 CPU 导出的，直接在 NPU 上跑 eager 会失败）：
>
> 1. 104 个 `_assert_tensor_metadata` guard 硬编码 `device(type='cpu')` → 必须先删（复用 `convert_pt2_to_epair.py:remove_assert_tensor_metadata`）
> 2. 3 个 `arange` 的 `device` kwarg 是 cpu → 改写到 npu
> 3. **6 个 mask 上的 `aten.to.device(x, cpu, float32)` 空转节点**（位置参数里的 cpu）→ 改写到 npu
> 4. `ep.module()` 的 unlift 机制会引入绕不开的 CPU 张量 → 改成直接驱动 lifted `ep.graph_module`，按 `graph_signature.inputs_to_parameters/buffers` 显式喂全部 65 个 placeholder
> 5. `ep.module()` 的 pytree 签名是 `((), {user_embedding: T, a_keys: (T,T,T), ..., cat_inputs: (T×9)})` —— 分组值必须是 **tuple 不是 list**
>
> 以上 5 个坑已固化成脚本 **`compare_pt2_parity.py`**（`--pack` 指定真实输入目录），后续对拍直接用它。

---

### 优化 9：topk 前 score/key 编码链 int32 → 全程 float32（已完成，27.9ms → 26.2ms）

**位置**：模型源码 `select()`，topk **之前**的类目匹配打分 + key 编码那段：

```python
score = ((state.aux["cate3"] == item_meta["cate3"]).int() * 3      # int32 [N,L]
       + (state.aux["cate2"] == item_meta["cate2"]).int() * 2
       + (state.aux["cate1"] == item_meta["cate1"]).int())
rev   = (L - 1) - torch.arange(L, dtype=torch.int32)               # 位置反转, int32 [L]
key   = score * L + rev                                            # int32 [N,L], 值域 <= 13999
top_keys = torch.topk(key.float(), k, dim=1).values                # ★ 这趟 .float()
```

**问题**：编码链用 int32 算，但 topk 又必须吃 float32（opt3：整型 topk 落 AICPU，135.7ms vs 2.74ms），
于是最后要多跑一趟 `key.float()` —— 3 个 `INT32→FLOAT [48181,2000]` Cast，实测
**568.6us/个 ×3 = 1705.9us/iter（端到端 4.9%）**，是当时 Cast 里最大的一块：

```text
Cast  in->out        out shape        n/iter   us/iter
      INT32->FLOAT   "48181,2000"        3      1705.9     ← 读 385MB int32 + 写 385MB float32
      BOOL->INT32    "48181,2000"        9      3136.7
```

**根因**：这趟 Cast 不是必需的 —— 只要**编码链从一开始就用 float32**，`key` 天然是 float32，Cast 无处产生。

**改法（源码层）**：

```python
- score = ((cate3==C3).int()*3 + (cate2==C2).int()*2 + (cate1==C1).int())
- rev   = (L-1) - torch.arange(L, dtype=torch.int32)
- key   = (score * L + rev).float()          # ← 385MB Cast ×3 = 1705.9us
+ score = ((cate3==C3).float()*3 + (cate2==C2).float()*2 + (cate1==C1).float())
+ rev   = (L-1) - torch.arange(L, dtype=torch.float32)
+ key   = score * L + rev                    # 全程 float32, 直接喂 topk
```

**值域安全（逐位无损）**：`score ∈ [0,6]`、`rev ∈ [0,L-1]`、`key = score*L + rev ≤ 6*2000+1999 = 13999 < 2²⁴`
→ float32 尾数 24 位，13999 以内整数**精确表示**，乘加全程无舍入。

**图手术脚本**：`patch_score_float32.py`。改写 **33 个节点 + 删除 3 个 Cast**（每条链 11 个 ×3）：

```text
to.dtype(bool -> int32) ×9   →  to.dtype(bool -> float32)
arange(dtype=int32)     ×3   →  arange(dtype=float32)      (改 kwargs)
mul / add / rsub        ×21  →  仅同步 meta dtype
to.dtype(int32 -> float32) ×3 →  ★ 删除, topk 直接吃 key
```

链是**封闭的**（回溯确认：唯一链外消费者是 3 个 `_assert_tensor_metadata` guard，转换脚本本来就删）。
图里 int32 张量节点 **51 → 18**，剩下的 18 个正是该保留的：9 个 `cat_inputs` 输入 cast（`[1,2000]`，16.5us）

+ opt8 的 9 个解码链节点（`[48181,50]`）。

> **实现坑**：改 `node.kwargs` 会触发 fx 重新登记 users，遍历 `n.users` 时必须先 `list(n.users)` 快照，
> 否则报 `RuntimeError: dictionary keys changed during iteration`。

**实测收益（`run.sh --warmup 5 --iters 30`，三版本同口径）**：

```text
版本                     平均延迟      吞吐           vs 基线
orig                   34.624 ms    28.882 it/s    —
i32decode  (opt8)       27.921 ms    35.815 it/s    −6.703 ms (−19.4%)
i32f32     (opt8+9)     26.160 ms    38.226 it/s    −8.464 ms (−24.4%)   吞吐 +32.4%
P50 26.159 / P99 26.174 / 抖动 26.146~26.175 (29us)   同样稳定
```

opt9 单独贡献 **−1.761ms（−6.3%）**，与预估的 −1.71ms 吻合。

**op 级归因（profiling，per-iter，三版本对比）**：

| OP | orig | i32decode | **i32f32** | Δ(orig→f32) |
|---|---|---|---|---|
| AutomaticBufferFusionOp | 9363.1 | 5046.7 | 5093.9 | −4269.2 |
| TopKD | 8243.3 | 8246.6 | 8246.4 | +3.1 |
| **Cast** | 5038.1 | 5077.0 | **3335.0** | **−1703.2** |
| GatherV2 | 4208.9 | 1776.8 | 1793.2 | −2415.8 |
| 其余 | ~7690 | ~7688 | ~7675 | ~−15 |
| **合计** | **34543.4** | **27835.8** | **26143.3** | **−8400.2 (−24.3%)** |

Cast 明细（opt9 的作用）：

```text
BOOL→INT32   (48181,2000)   9个 3144.0us  →  消失
BOOL→FLOAT   (48181,2000)   0            →  9个 3095.3us   (如预期持平, −48.7us)
INT32→FLOAT  (48181,2000)   3个 1705.9us  →  消失  ★ 目标达成
FLOAT→INT32  (2000)         3个    4.5us  →  消失  (arange 变 float32)
──────────────────────────────────────────────────────
Cast 总数 58 → 52,  总耗时 5077.0 → 3335.0 us  (−1742.0)
```

**关键验证：`AutomaticBufferFusionOp` 从 9 个 int32 输入变 9 个 float32 输入，5046.7 → 5093.9us（+47.2，噪声级）**
→ 证实该融合算子是**带宽瓶颈**（~1038 GB/s），ALU 是 int 还是 float 不影响。这是本优化"只省 Cast、不伤融合算子"的前提。

**精度对拍（`compare_pt2_parity.py`，真实 `inputs.npz`，NPU eager，原模型 vs 双优化模型）**：

| 输出 | shape/dtype | 结果 |
|---|---|---|
| `topk_sku_ids` | (1,400) int64 | **逐位相同 400/400 (100.00%)** |
| `scores` | (1,400) float32 | **逐位相同，max\|abs diff\| = 0.000000e+00** |

```text
值域 orig  : [-14.433071, -8.943462]
值域 patch : [-14.433071, -8.943462]      完全重合
eager 墙钟 : orig 507.1 ms  vs  patch 138.2 ms   (3.67x)
```

GE/epair 侧三个模型输出**逐字节相同**；epair 转换 **329/329 节点全落 GE**（比原来少 3 个 = 删掉的 Cast），无 fallback。

**剩余 Cast 大头（消不掉）**：`BOOL→FLOAT (48181,2000)` ×9 = **3095.3us**，占现在 Cast 总耗时的
**92.8%**、端到端 11.8%。这是 `(cateN==CateN).float()`，必须把 96.4M 个 bool 物化成 4 字节，改 dtype 无用。
唯一解是 UB fusion（见 §三 结论 9）。

---

## 三、性能验证数据汇总（torch_npu profiling 实测）

验证脚本：`bench_op_torchair.py`（eager vs graph 对比 + Level2 profiling，`--op eq/gather/topk/decode`）

### Equal 算子（`[1,2000]==[51873,1]` → `[51873,2000]`）

| dtype | eager | graph(GE) | GE 算子 | Task Type | device avg |
|-------|-------|-----------|---------|-----------|-----------|
| int64 | 1.117ms | 3.603ms | Equal | AI_VECTOR_CORE | 3584.6us |
| int32 | 0.246ms | 0.190ms | Equal | AI_VECTOR_CORE | 165.5us |

### Index vs Embedding（`data[2000,16]` + `idx[52185,50]` → `[52185,50,16]`）

| 实现 | eager | graph(GE) | GE 算子 | Task Type | device avg |
|------|-------|-----------|---------|-----------|-----------|
| `data[idx]` | 14.024ms | 13.691ms | Index | AI_VECTOR_CORE | 13623us |
| `torch.embedding` | 0.611ms | 0.624ms | GatherV2 | AI_VECTOR_CORE | 601us |

### TopKD（`x[48181,2000] f32, k=50, dim=1`，2026-10-08）

| 变体 | eager | graph(GE) | GE 算子 | Task Type | device avg |
|------|-------|-----------|---------|-----------|-----------|
| float32 `sorted=True`（模型现状） | 2.974ms | **2.777ms** | TopKD | AI_VECTOR_CORE | **2742.9us** |
| float32 `sorted=False` | 2.980ms | **198.220ms** | TopK | **AI_CPU** | 190835us |
| int32 `sorted=True` | 140.116ms | 140.158ms | TopK | **AI_CPU** | 135703us |

成本模型（graph，k=50）：`L=500→0.629ms, 1000→1.487, 2000→2.777, 4000→6.475`（**∝ N×L**，120~153 GB/s）；
k 扫描 `k=10→2.754, 50→2.993, 100→3.053, 200→3.088`（**与 k 基本无关**）。

### decode 链（`round(f32)→to(dt)→%2000→1999-x`，`[48181,50]`，2026-10-08）

| dtype | eager | graph(GE) | GE 算子 | Task Type | device avg |
|-------|-------|-----------|---------|-----------|-----------|
| int64 | 1.119ms | 1.515ms | AutomaticBufferFusionOp | AI_VECTOR_CORE | **1462.7us** |
| int32 | 0.105ms | 0.113ms | AutomaticBufferFusionOp | AI_VECTOR_CORE | **64.3us** |

→ **22.7x**，逐位相同（值域 ≤13999）。eager 未融合时 `FloorMod` int64 897.2us vs int32 59.7us（15.0x）。

### 关键结论

1. **eager 和 graph 模式走不同 kernel**：eq 的 graph(GE Equal) 比 eager 慢 3.2 倍（int64）；但 TopKD 的 graph/eager = 0.93x，转换器无损耗 —— **要逐算子实测，不能一概而论**
2. **算子落点（AIV/AICPU）由 shape/dtype 决定**：
   - gather/index：末轴或首轴行 gather → AIV；非末轴 3D gather / 1D 全维 index → AICPU
   - topk：仅 float16/float32/bfloat16 → AIV；**整型（含 int32）→ AICPU**；`sorted=False` 也 → AICPU
   - equal：都在 AIV，但 int64 广播效率远低于 int32
3. **dtype 优化收益巨大**：int64→int32 让 Equal 快 21.7 倍、decode 链快 22.7 倍；index→embedding(GatherV2) 快 22.7 倍
4. **int64 在 AIV 上是重灾区**：`FloorMod`/`Sub`/`BroadcastTo` 的 int64 版都比 int32 慢 9~15 倍（无向量化指令，软件模拟 64 位运算）。有效带宽 int64 ~27 GB/s vs int32 ~1038 GB/s
5. **但不是所有 int64 都能降**：`tail.sku_ids` 实测 max = **10,235,712,961,956**（1.02e13，超 int32 上限 4770 倍）→ 输出 `topk_sku_ids` 必须 int64；`aten.topk` 的 indices 由 PyTorch/GE 契约强制 int64。**"整体 int32" 不可行**
6. **微基准要先验证再外推**：`sorted=False`（indices 是死代码、下游置换不变，看似免费）实测慢 70 倍；topk 输入 int32（看似省一次 Cast）实测慢 49.5 倍
7. **大张量上的融合算子是带宽瓶颈，ALU 类型不影响**：`AutomaticBufferFusionOp`（9 输入 `[48181,2000]`）从 int32 换 float32 只变 +47us（5046.7→5093.9，噪声级），有效带宽 ~1038 GB/s。→ **省 Cast 的收益来自"少一趟 HBM 读写"，不是"换更便宜的算术"**；反过来说，int64 那种 27 GB/s 的才是真的算术瓶颈（见结论 4）
8. **dtype 改写要沿数据流整条链一起改，不能只改一处**：opt8（topk **后**解码链降 int32）和 opt9（topk **前**编码链升 float32）方向相反、互不冲突，因为 topk 是分界点 —— 它要求输入 float32、输出 indices int64，而 values 的解码可以自选 dtype
9. **bool cast 大张量物化，改 dtype 无用**：`(a==b).float()` 的 `BOOL→FLOAT (N,L)` 大张量 Cast（案例中 9 个共 3095us、占 Cast 总耗时 92.8%）是"把 96.4M 个 bool 物化成 4 字节数值"的固有代价，int32/float32 持平。唯一解是让 `Equal+Cast+Mul+Add` 走 UB fusion 不落 HBM（每行 2000 元素=8KB，UB 192KB 放得下），但 GE `AutomaticUbFusion` 因单张量 96.4M 元素超融合规模上限没吃下——超高元素量融合区是 UB fusion 的已知边界
10. **死的 topk indices 源码层删不掉**：`topk(...).values` 只取 values，但 `aten.topk` 返回 tuple，`torch.export` 仍会生成 `getitem[1]`，且 torchair 会把它 materialize 并挂到 GE `NetOutput`（图输出里挂着死 indices）。这类"导出器/torchair 行为产物"只能图手术删除或给 torchair 提 issue
11. **GE 图 dump 方法**（CANN 9.2）：`ASCEND_GLOBAL_DUMP_GRAPH=1` **无效**，要用 `DUMP_GE_GRAPH=1 DUMP_GRAPH_PATH=<dir> DUMP_GRAPH_LEVEL=2`，产出 13 个阶段的 `ge_onnx_*.pbtxt` + `ge_proto_*.txt`

---

## 四、目标模型 B 实战 pattern 库（多分片合图召回，26.2ms → 14.8ms 跨模型验证）

> 本章是第一轮（目标模型 A）调优方法的**跨模型复用与升级**，pattern 均已泛化，实战数据作为案例标注。

### 4.0 芯片型号 × dtype 支持矩阵（dtype 优化的第一步）

**任何降精度改写动手前，先确认目标芯片**：

```bash
python3 -c "import acl; print(acl.get_soc_name())"   # 如 Ascend910B1 / Ascend950_XXX
```

| dtype | 支持范围 | 备注 |
|---|---|---|
| fp32 / fp16 / int32 | **全芯片** | 优化的安全落点 |
| int64 | 全芯片但**慢**（AIV 无 64 位向量化，软件模拟） | 尽量消除 |
| int16 | 仅 **Ascend950\*** 系 | Ascend910\* 不支持；topk 降精度首选（无舍入风险） |
| int8 | 仅 **Ascend950\*** 系 | 裸 topk 会触发 TopKV2 k dtype 编译拒绝，需 topk.py k-dtype 补丁（见 model-recommend-delegate-convert skill 的 PT2_CONVERT_ADAPTATION.md §7）；值域必须 ≤127（见 4.3） |
| fp8 | 仅 **Ascend950\*** 系 | |

判定规则：`soc_name` 以 `Ascend950` 开头才考虑窄整型/低精度；否则降精度上限是 fp16/int32。

**高收益算子（topk/BMM/gather 等）落地前，先用 `bench_op_torchair.py` 微基准实测目标芯片上的真实行为，或与用户确认支持情况**——矩阵是案例实测沉淀，不同 CANN 版本/子型号可能有差异（如 int8 topk 的 k dtype 拒绝只在部分版本触发）。

### 4.1 expand 零拷贝视图物化陷阱（eager 免费，GE 巨贵）

**模式**：PyTorch `expand` 是零拷贝 view（eager 零成本），但 GE converter 会把它**物化成完整数据复制**
（BroadcastTo + 全量张量 + 独立 kernel 下发）。逐处看似无害，几十上百处累计后：内存翻倍、kernel 数暴涨、
融合区域被割裂。

**改写**（`patch_expand_elim.py` 六类等价改写，全部逐位等价）：沿消费链把 expand 传递改为等价
reshape/matmul/squeeze 组合或直接让下游算子广播。案例：160 处 expand 消除 132 处，GE 123→64.5ms（-48%），
其中 materialize 的 BroadcastTo 占单 iter 45%。

**排查方法**：dump GE 图数 BroadcastTo/Axp y 节点数；回 pt2 图数 `aten.expand` 且输出 shape 含派生维的节点。

### 4.2 广播 BMM 降维（数值更稳，还意外治好 autofuse 缺陷）

**模式**：`(N,1,K) × (1,K,M)` 广播型 bmm（B 是 expand 的）→ 等价普通矩阵乘 `(N,K) × (K,M)`
（`patch_bmm_mm.py`）。BatchMatMulV2 → MatMulV2，且彻底消除 broadcast B 融合区域。

**意外收益**：广播型 B 的融合区域是 autofuse 数值缺陷（Elemwise/Broadcast 基础融合 bug）的触发条件，
降维后缺陷消失——跨机器（CANN 9.2.0/9.2.1）复现验证。**在 910 上，这是绕开 autofuse 数值缺陷的
可行路径**。

### 4.3 topk 编码链三段论（同构图不同 dtype 行为完全不同）

topk 前置 `score*2000 + (1999 - arange)` 编码链（防并列输入触发 TopKV2 病态慢路径）的结论**必须按 dtype
分情况**：

**为什么可以删编码链——topk 自带保序**：TopKV2 对并列分数按**原始下标顺序**取值（稳定/保序），
编码链承担的「平局裁决」功能因此冗余——这就是删编码链数值安全（eager 逐位一致、GE 平局裁决与基线
对齐）的机制前提。唯一的例外是下表 fp32 kernel 的并列**性能**慢路径：保序保证了数值正确，但不保证快。

| 方案 | no-af | af | 结论 |
|---|---|---|---|
| fp32 保留编码链 | 基线 | 基线 | fp32 kernel 并列输入有慢路径，编码链防它 |
| fp32 删编码链 | 略快 | **劣化**（并列慢路径） | af 下编码链本被融合为零成本，删了反触发慢路径 |
| 删编码链 + int16（950） | 快 | **最快**（-30%） | **int16 kernel 对并列输入行为完全不同，不劣化反更快**——编码链防并列的结论只对 fp32 kernel 成立 |
| 删编码链 + int8（950 + k 补丁） | 快 | **最终生产形态**（目标机实测 af P50 14.82ms） | **可行，但有三个前提**：① topk.py k-dtype converter 补丁（int8 输入会把 k 常量连带提升成 DT_INT8 → CompileAndLoad 拒绝，见 model-recommend-delegate-convert skill 的 PT2_CONVERT_ADAPTATION.md §7）或 fix_topk_k_dtype.py 应急；② 值域 ≤127，仅「删编码链后的裸分数」满足（score∈[0,6]），保留编码链时 key~13999 远超 int8；③ 仅 Ascend950\* |
| fp16 编码链 | 快 | 快（-25%） | **有舍入风险**：fp16 整数精确域仅到 2048，key~4000 处 ULP=2，非零分数下解码 remainder 偏 1~4 行 |

最终生产推荐（950）：**删编码链 + int16/int8 topk**（int16 无 k 补丁依赖、无值域约束更稳；int8 更省带宽
但需 k 补丁且值域 ≤127，案例最终产物即 i8topk，af P50 14.8ms）；910 上：保留编码链 fp32
（或 `patch_score_float32.py` 全程 fp32 消大 Cast），或走 4.2 消掉并列来源。
案例实测：af 25.18 → 17.66ms（-30%）。

### 4.4 autofuse 数值缺陷指纹（报障/规避用）

**指纹**（两台机器两个模型复现一致）：输出 ids 类指标 Jaccard ~0.82x、分数整体偏移 ~1.1x、值域整体平移；
no-af 输出与 eager 逐位一致（~3.8e-06）。触发条件与**广播型 BMM 的融合区域强绑定**（4.2 降维后消失），
与 fp16 无关；`--autofuse-passes` 置空也关不掉 Elemwise/Broadcast 基础融合。

**规避路径**：① BMM 降维（4.2）；② `--experimental_enable_jit_executor_v2=true`（断图 5→2 张，
kernel 总耗时再降 ~3%，案例 13.03→12.66ms）。jit_executor_v2 与 matmul pass 已固化进模板 main.cpp 默认参数。

### 4.5 Axpy 广播下推（通用 pattern）

**模式**：GE 图里 `Axpy`（GE 自动把 `add(mul(a,b),c)` 折叠成 Axpy）前面挂着 `Cast→BroadcastTo→Pack`
物化链——源头上是 pt2 里「先物化广播副本再逐元素算」的写法（典型：attention mask 加法
`scores/√d + (1-mask).unsqueeze(-2)*(-1e9)`，mask 侧 bool/float 两次全量复制）。

**改写**（`patch_axpy_mask.py`）：rsub/mul/add 等形状泛型广播算子**直接收原始小形状输入**（如 `[1,L]`
mask），广播交给算子自身；DCE 清物化链（案例 24 处 DCE 108 节点）。本质是编译器式「广播下推 + 死代码清除」，
**逐位等价**（广播语义不变，只删预物化副本）。

**收益特征**：kernel 总耗时降幅小（案例 12.66→12.39ms，-2%）但物化 kernel 大幅消失
（BroadcastTo 364→52 次/13it、Cast 1495→793），**每 iter 少 ~250 次 kernel 下发**——对 host 下发贵的
机器（如驱动较新的机型，单次下发 6.15us vs 3.11us 实测差异）是重要收益。

### 4.6 测量纪律（跨轮次沉淀）

1. **同窗口背靠背 A/B**：共享机突发负载可致下发延迟 2 倍抖动（load 27→37 时 48.7→97ms），跨时段

   绝对值不可比；对照实验必须同窗口背靠背。干净窗口判定：`uptime` load ≤28 左右。

2. **kernel 耗时为主，墙钟为辅**：CPU 不稳时端到端墙钟噪声大，`op_summary` 的 Task Duration 总和

   （kernel 总耗时）才是模型本身的度量；下发间隙差异用 profiling 的 ModelExecute 墙钟差分析。

3. **msprof 空间检查**：结果目录所在卷需 ≥20MB 可用，否则采集被拒（host/device 空目录，export 报

   找不到 PROF，与业务无关）。

4. **解析命令**：`msprof --export=on --output=<profiling-output>/PROF_*`；run.sh `--profiling` 运行结束已自动集成解析。

### 4.7 产物链范式（案例）

```text
target.pt2
  → patch_fold_item.py        (折叠 8 个 item + DCE 103 节点 + FakeTensorMode 重算 meta)
  → patch_expand_elim.py      (六类 expand 等价改写, DCE 132 处)
  → patch_bmm_mm.py           (48 个广播 BMM 降维)
  → patch_topk_score.py       (删编码链)
  → patch_topk_score.py int16 (topk 降精度 int16)
  → patch_axpy_mask.py        (Axpy 物化链删除)
  → convert_pt2_to_epair.py   (转 epair)
  → patch_epair_trim.py       (裁剪)
  → target_bmm2d_acmf_tscore_i8topk_axpy_trim.epair   (af P50 14.8ms, 基线 176ms, ~12×)
```

每步 patch 后 `compare_pt2_parity.py` eager 对拍；最终产物 `compare_ge_eager.py` epair 对拍 PASS。
