<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindow 范式 Kernel 入口与编译组织（DSL）

> CANNBotDSL 的入口结构、params ABI、编译实例与 launch 要点。基准：`samples/vector/scatter_elements/scatter_elements.py`（host 分派 + params Tensor ABI + 两段 launch + AOT 缓存完整先例）；同算子正向 DSL 草稿见 [example/max_pool_with_argmax_simt_draft/](example/max_pool_with_argmax_simt_draft/)。

## 1 三层结构（对 AscendC 三段式的映射）

| AscendC（[../ascendc/kernel-entrance.md](../ascendc/kernel-entrance.md)） | DSL 对等物 |
|------|------|
| `__global__` 入口 + `GET_TILING_DATA_WITH_STRUCT` | `@kernel` 函数：Tensor 形参 + `cb.Constexpr[int]` 编译期配置；tiling 载体无 |
| TilingData（host 可算标量打包） | **params Tensor**（GM int64 数组，手工 ABI）——窗口参数（k/s/pad/dilation × 轴）、输入/输出维、count；`Constexpr`——编译期配置（布局档、索引 dtype 档、路径开关） |
| TilingKey 场景分派 | host 侧 Python 路径选择 + **每路径独立编译实例**（NCHW/NHWC、int32/int64 索引档、正向/反向分支各一实例），或 `cb.const_expr(...)` 编译期分支 |
| tiling 侧校验（`OP_CHECK_IF`） | 公开入口侧纯 Python 校验（shape/rank/dtype、窗口参数越界，scatter_elements `ScatterElementsTiling` 先例） |
| 属性归一化在 host tiling（padding_mode / ceil_mode） | **构图期纯 Python 归一化**（DSL host 就是 Python）：SAME/VALID → 数值 pad、ceil/floor 模式 → 输出尺寸公式取整档，kernel 只见数值（经 params Tensor） |
| `asc_vf_call` + `LAUNCH_BOUND(THREAD_DIM)` | `@kernel` 内 `with cb.vf(mode="simt")`；纯 SIMT 线程数由 `kernel[dim3(block), dim3(thread)]` launch 给定 |
| 正向多输出（y + argmax 两个 GM 指针） | 两个输出 Tensor 形参（草稿：`y` + `argmax` 各一，1D 平铺视图口径） |

## 2 kernel 骨架（正向 max 聚合 + argmax 双输出）

```python
@kernel
def _max_pool_with_argmax_simt(x: Tensor, y: Tensor, argmax: Tensor, params: Tensor):
    with cb.vf(mode="simt"):
        tid = dtypes.int64(cb.simt.thread_idx()[0])
        blk = dtypes.int64(cb.simt.block_idx()[0])
        ...   # grid-stride 输出遍历 → 坐标分解 → 窗口枚举 max/argmax（window-ops §1-§3）
        y[i] = maxval
        argmax[i] = maxidx

@host
def max_pool_with_argmax(x, y, argmax, params, cores: cb.Constexpr[int]) -> None:
    _max_pool_with_argmax_simt[cb.dim3(cores), cb.dim3(THREADS)](x, y, argmax, params)
```

- **方括号 launch 必须直接位于 `@host` 函数体**；`@kernel` 不能作为普通 Python 函数调用
- 同算子多路径（正/反向、NCHW/NHWC、索引 dtype 档）各建 `@kernel` + host 分派函数，独立编译实例
- params Tensor 由调用方在 host 侧打包为 `torch.tensor(..., dtype=torch.int64, device=...)`；跨 stream 复用缓存时须先完成一次 host-to-device 初始化再发布（scatter_elements `_cached_params` 先例）

## 3 编译实例管理（AOT 缓存）

```python
@lru_cache(maxsize=COMPILE_CACHE_SIZE)
def _compiled(path, n, c, h, w, out_h, out_w, x_dtype, idx_dtype, cores):
    descriptors = (
        cb.TensorSpec((n * c * h * w,), x_dtype),      # 秩 1 裸视图口径
        cb.TensorSpec((n * c * out_h * out_w,), x_dtype),
        cb.TensorSpec((n * c * out_h * out_w,), idx_dtype),
        cb.TensorSpec((PARAM_COUNT,), dtypes.int64),
    )
    return cb.compile(launch, *descriptors, cores)
```

- **缓存键 =（路径, shape, dtype, 核数, 全部 Constexpr）**——只把「影响代码生成」的量设为 Constexpr；窗口参数（k/s/pad/dilation）走 params Tensor **不进缓存键**（同 shape 不同窗口复用同一编译实例）
- shape 校验、输出尺寸推导、属性归一化在构图期纯 Python 完成，产物打包进 params Tensor
- 对照 AscendC TilingKey 实例爆炸教训：布局/索引 dtype 档进编译实例维度，窗口数值参数不进

## 4 正向单段 vs 反向 launch 形态

| 方向 / 分支 | launch 形态 | 依据 |
|------|------|------|
| 正向 WindowAggregate | **单段 kernel 逐位直写**（y + argmax 双输出一次写完）——无零初始化段、无原子、无核间协调 | [../../generic/splitting.md](../../generic/splitting.md) §1；草稿实例 |
| 反向分支 A/B（反窗口枚举 / argmax 路由） | **单段 kernel 直写**（输入驱动，写侧无冲突，零原子）——mask 命中检查是 kernel 内运行期直读 | [../../generic/grad-routing.md](../../generic/grad-routing.md) §3/§4 |
| 反向分支 C（原子散射） | **零初始化 + 散射两段顺序 launch**：同一 `@host` 内先 launch 初始化 kernel、再 launch 散射 kernel——同 stream 排序天然有序，**免 SyncAll/SetScheduleMode**（scatter_elements `_copy_simt` → `_scatter_*` 先例）；初始化段不可省 | grad-routing §5；[capability-mapping.md](capability-mapping.md) §1 `CAP_SYNC_SCHEDULE_MODE` 行 |
| 单 kernel 内跨段依赖（不推荐） | DSL 0.8.5 在纯 Vector 阶段间使用 `BlockSync("all_vec_to_vec", flag_id=...)`，见 [同步范围](capability-mapping.md) | synchronization.md |

**反向与正向 argmax 语义契约的依赖关系**（反向设计前必读）：

1. **mask 索引口径**：批次内线性索引 `h·W + w`（不含 n/c 偏移）；正向写入与反向命中比较**必须同口径同 dtype**（int32/int64 档一致）——DSL 下正反向是独立编译实例、无 TilingKey 载体强约束，口径契约只能靠两算子规格 + 设计文档钉死（AscendC 侧 pitfalls「mask 口径漂移」同源教训在 DSL 更易发生）
2. **tie-break 契约**：首遇保留（严格大于才替换，[../../generic/window-math.md](../../generic/window-math.md) §3）；分支 B 的 scatter-to-winner 形态依赖「每窗口唯一 winner」由该契约保证
3. **空窗 mask 初值**：正向空窗输出的 mask 初值口径（草稿对齐 golden：`hstart·W + wstart` 推进后值）决定反向对该位置的命中行为——正反向同批定义，不得单侧改动
4. 反向算子以独立输入消费正向注册输出的 argmax 张量（非 workspace 临时量）

**本轮交付边界**：反向仅文档（本节 + [window-ops.md](window-ops.md) §4），无内嵌示例代码；反向示例是否补齐由上层裁决后再登记 `example-routes.yaml`。

## 5 值依赖输入

DSL host 是**构图期**执行，不能读运行期张量内容（AscendC tiling `GetData` 的能力不存在）：

1. **本范式摩擦小**：窗口参数（k/s/pad/dilation）与维度均为 host 已知标量（属性或 shape 推导，[../../generic/window-math.md](../../generic/window-math.md) §1），构图期直接归一化打包进 params Tensor
2. **值依赖张量 kernel 内运行期直读是正解**：反向的 argmax mask、orig_input/orig_output（重算路由）都是运行期读值，不需要 host 预知
3. 若出现「输出 shape 依赖运行期值」的形态（如 adaptive 变体按运行期张量定输出维）：**AI CPU 路线**（`@aicpu_kernel` 运行期读 GM 产出计划 → 写 GM metadata → AI Core kernel 消费，同 stream 保证先后）或**入口预解析**（公开 Python 入口能拿到真实值时）
4. 声明义务：设计文档登记「构图期不可读值」清单 + 所选路线

## 6 launch 几何与核数

- 纯 SIMT：`kernel[dim3(block), dim3(thread)]`，thread.x*y*z ∈ [1,1024]；混合形态不可互换，编译器校验
- 核数经 `torch.npu.get_device_properties(idx).vector_core_num`（scatter_elements `_resolve_core_num` 先例）或 `get_platform_info()` 查询，**严禁写死**；有用核数截断：`useful = min(requested, ceil(total / THREAD_COUNT))`
- `totalOut = 0` 时不 launch（`dim3(0)` 非法）——与 AscendC「下限 1 核短路」不同；正向无输出初始化需求（逐位直写），反向分支 C 才有零初始化段（且初始化段自身的空输出判断同理）
- 输出超单 launch 覆盖（> 65535 × 1024）时 host 多段 launch + 偏移累进
- 两步法核间切分公式同通用层 [../../generic/splitting.md](../../generic/splitting.md) §3（grid-stride 步进天然覆盖尾块，空载核直接返回）
