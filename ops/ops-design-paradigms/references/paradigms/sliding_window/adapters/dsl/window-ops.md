<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindow 范式窗口实现（DSL SIMT）

> 本范式**专有文档**（登记于 [index.md](index.md) §3）。CANNBotDSL 下坐标分解、窗口枚举、max/argmax 聚合与反向路由的落地。以 scatter_elements（SIMT 数据面先例）+ max_pool_with_argmax 草稿为基准；算法模型见 [../../generic/window-math.md](../../generic/window-math.md)、[../../generic/splitting.md](../../generic/splitting.md) 与 [../../generic/grad-routing.md](../../generic/grad-routing.md)（语言中立，直接引用不重写）。

## 1 grid-stride 与坐标分解

```python
with cb.vf(mode="simt"):
    tid = dtypes.int64(cb.simt.thread_idx()[0])
    blk = dtypes.int64(cb.simt.block_idx()[0])
    tpb = dtypes.int64(cb.simt.thread_dim()[0])
    nblk = dtypes.int64(cb.simt.grid_dim()[0])
    start = blk * tpb + tid
    step = nblk * tpb
    for i in range(start, total_out, step):     # total_out = y.shape[0]（正向输出驱动）
        pw = i % out_w                           # NCHW 直除分解（DSL 无 UintDiv 函数族）
        t = i // out_w
        ph = t % out_h
        nc = t // out_h                          # n*C + c 合并商（首维整除降维，splitting §2）
        c = nc % channels
        n = nc // channels
        ...
```

- **整除/取模**：`//` 与 `%` 直接表达；生成路径的除法开销未登记（[capability-mapping.md](capability-mapping.md) §1 `CAP_INT_DIV_COST`），正向 THREADS 低档直除可接受（AscendC 正向直除先例同构）；反向 inSize 大是热点候选，实测后必要时 host 预计算 magic/shift 入 params Tensor 手工快除
- **索引全程 int64**：`dtypes.int64(...)` 承载坐标/偏移；批次基址乘加在 int64 域（`n*C*H*W` 大 shape 防溢出，AscendC 同款教训）
- **NCHW / NHWC 分解顺序不同**（c 在外 vs c 在内，[../../generic/splitting.md](../../generic/splitting.md) §2）：两布局各建独立编译实例（host 路径选择），不在 kernel 内做运行期布局分支
- 线程完全独立，尾块由步进覆盖；空载线程 `range` 零迭代自然返回

## 2 窗口边界与 dilation 负起点推进

```python
hspan = (kh - 1) * dh + 1                        # 有效窗口跨度（span 而非 k）
hstart = ph * sh - pad_h                         # 可为负（pad 区）
hend = min(hstart + hspan, in_h)                 # 运行期 min() 支持整数标量（staging.md:17「数值选择」行）
while hstart < 0:                                # 负起点按 dilation 推进——不是 clamp 到 0
    hstart += dh
```

- **推进次序与 golden 逐句同序**：先以未推进的 hstart 定 hend，再 while 推进 hstart（[../../generic/window-math.md](../../generic/window-math.md) §2「两序不可交换」；golden.py 同序）
- **dilation > 1 时 clamp 到 0 是错的**：窗口格点为 `start + i·d`，clamp 会把起点移到非格点、引入窗外元素（AscendC pitfalls 1.1 同源）；dilation = 1 时两写法等价
- 设备 `while`（运行期条件）属支持形态，但「推进变量循环外定义、循环内修改、循环后消费」的组合上机形态**待验证**（[capability-mapping.md](capability-mapping.md) §3 V3）；不可用 `break` 提前退出（设备控制流硬约束，cannbot-dsl `docs/zh/guide/programming/compilation/staging.md:72`/`:107`）
- **空窗**（推进后 `hstart ≥ hend`）：枚举 `for hh in range(hstart, hend, dh)` 空区间**零迭代自然表达**，无需分支短路（DSL 不能 `return` 提前退出）；输出 −Inf + mask 初值（§3），与 golden 空窗语义一致
- 窗口枚举双循环 `for hh in range(hstart, hend, dh): for ww in range(wstart, wend, dw):`——三参运行期 `range` 为样例先例形态（scatter_elements 运行期边界循环）

## 3 max 聚合与 argmax 双输出（DSL 表达）

```python
maxval = cb.simt.bitcast(dtypes.uint32(0xFF800000), dtype=dtypes.float32)  # −Inf 哨兵（待验证 V2）
maxidx = hstart * in_w + wstart                  # 空窗 mask 初值口径 = golden.py（推进后起点）
base = nc * in_h * in_w                          # (n,c) 平面基址，int64 域
for hh in range(hstart, hend, dh):
    for ww in range(wstart, wend, dw):
        val = cb.simt.cast(x[base + hh * in_w + ww], dtype=dtypes.float32)  # half→fp32 升位比较
        if (val > maxval) or cb.simt.isnan(val):  # NaN 优先 + 平局首遇（严格大于才替换）
            maxval = val
            maxidx = hh * in_w + ww              # winner 线性索引：批次内 h*W+w，不含 n/c 偏移
y[i] = maxval                                    # 出口按输出 dtype 落型（隐式 cast 路径待核对，V2）
argmax[i] = maxidx                               # 第二输出：int64 档（int32 档另建编译实例）
```

- **禁用 `simt.fmax` 做本聚合**：仅一个输入为 NaN 时返回另一个输入（NaN 抑制，fmax.md 返回值表），NaN 会**静默漏传播**且比 AscendC 侧更隐蔽（fmax 是看起来可用的文档化 API）；NaN 优先必须走 `(val > acc) or simt.isnan(val)` 比较链，运行期等价性**待验证**（[capability-mapping.md](capability-mapping.md) §3 V1）
- **平局 tie-break = 首遇**（严格大于才替换，window-math §3 契约）；反向路由依赖该契约
- **argmax 双输出无专用机制**：DSL 侧就是第二个输出 Tensor（int64/int32 档），窗口内线性索引是纯整数算术——无 AscendC 侧 mask/CycleUpdate 专用形态的对等物，语义全靠比较链写法钉死
- fp32 输入时 `simt.cast` 为恒等转换可省（`cb.const_expr(x.dtype != dtypes.float32)` 编译期分支裁剪，scatter_elements dtype 分支先例）
- **avg/sum 族差异**（同 AscendC 形态）：acc = 0 累加 → 收尾 `sum / divisor` 一次除法（divisorOverride / countIncludePad / 有效面积三分档，除子取值正向唯一定义）；累加项序与 golden 一致；无 mask 输出

## 4 反向路由三分支的 DSL 表达（本轮仅文档，无示例代码）

分支判定走通用层决策树（[../../generic/grad-routing.md](../../generic/grad-routing.md) §2），DSL 落地形态：

### 4.1 分支 B：argmax 路由（max_pool_grad_with_argmax 型，首选零原子）

```python
# 输入驱动 grid-stride（total = grad_input 元素数），单段 kernel 直写
pstart = 0 if (h + pad_h) < hspan else (h + pad_h - hspan) // sh + 1   # 反窗口区间（window-math §4）
pend = min((h + pad_h) // sh + 1, out_h)                                # poolSize 封顶
gradient = dtypes.float32(0)
for ph in range(pstart, pend):
    for pw in range(wstart_p, wend_p):
        o = ph * out_w + pw + out_plane_base
        if argmax[o] == h * in_w + w:            # winner 命中检查：纯整数比较，无分支发散代价
            gradient = gradient + cb.simt.cast(grad_output[o], dtype=dtypes.float32)
grad_input[i] = gradient                         # 逐位直写，零原子
```

- 反窗口端点整数域 `//` 直除（AscendC 侧 PStart/PEnd 快除的 DSL 对等；热点实测后决定是否 magic/shift 入 params）
- **公式与正向窗口公式同源核对**（window-math §4：互为逆运算）；span 用 `(k−1)·d+1` 不用 k
- mask 命中口径 = 正向 argmax 契约（批次内 `h·W + w`、同 dtype 档、tie-break 首遇），见 [kernel-entrance.md](kernel-entrance.md) §4 契约四条
- 无效扫描（mask 不命中）占比高：线程高档（AscendC 1024 档同构起评）靠并行隐藏
- 命中率过低时评估 **scatter-to-winner** 输出驱动形态（`grad_input[argmax[o]] = grad_output[o]`，每窗口唯一 winner 保证零冲突）——两形态等价但**不得混用**（grad-routing §4）

### 4.2 分支 A：反窗口枚举（avg_pool_v2_grad 型）

- 同 4.1 骨架，命中检查换成 `gradient += grad_output[窗口位] / 除子`（除子口径与正向**同值**，唯一来源声明）；无 mask 输入

### 4.3 分支 C：原子散射（无路由信息且不可反推时）

- **两段顺序 launch**（[kernel-entrance.md](kernel-entrance.md) §4）：零初始化 kernel（grad_input 全量填 0，幂等常量写；可用 SIMT 直写或 DMA `mem_copy` 轨）→ 散射 kernel；同 stream 排序免栅栏，**无需** AscendC 侧 `SyncAll + SetScheduleMode(1)` 成对项
- 散射写：`cb.simt.atomic_add(grad_input.ptr(off), g_w)`——dtype 域与 fp16/bf16 保守路线见 [capability-mapping.md](capability-mapping.md) §1/§2；`ptr(off)` 取有类型指针（不能传整数地址）
- 散射项若有乘积（`g × w`）先独立舍入再原子加（FMA 收缩行为未判定前分步绑定，Interpolation DSL 同款保守写法）
- **非确定性累加顺序**：浮点原子求和顺序可与 CPU 顺序参考不同（scatter_elements README 明示）→ golden 对拍走容差口径或排序无关判据（[../../generic/verification.md](../../generic/verification.md) §1 分支 C 行）；要求 bitwise 确定时分桶预归约路径单测
- 重算型路由（orig_input/orig_output 重推 winner）在散射段前完成重算（kernel 内直读），避免二次读

## 5 设计输出清单

- [ ] 坐标分解路径（`//` 直除 vs params Tensor 手工 magic/shift）与性能依据
- [ ] 窗口/反窗口公式与 [../../generic/window-math.md](../../generic/window-math.md) §2/§4 同源核对声明
- [ ] 聚合语义声明：−Inf 哨兵表示法（V2）、NaN 优先比较链（V1，禁 `simt.fmax`）、tie-break 首遇、空窗输出与 mask 初值口径
- [ ] argmax 输出口径契约（批次内线性索引、dtype 档）与正反向一致性声明
- [ ] 反向分支判定（决策树路径）、launch 形态（单段直写 / 两段散射）与同步声明
- [ ] 布局/索引 dtype 档的编译实例分派形态（host 路径 vs `cb.const_expr`）
- [ ] **（强制项，不可豁免）「待验证」项（V1~V5）逐条作为假设写入设计产物并附验证义务**（[capability-mapping.md](capability-mapping.md) §3，含对拍用例形状与 golden 口径）——**不得以 AscendC 侧实测替代**：同算子在 AscendC 侧的实测登记不构成 DSL 侧证据，不得据此宣称「未验证 API 清单：无」（[index.md](index.md) §1 硬规则）；设计产物缺本条视为不完整
