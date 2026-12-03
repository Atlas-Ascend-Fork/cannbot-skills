# 症状 → 优化点编号映射（引用 `triton-latency-optimizer/references/Index.md`）

> 本表只做**引用**：编号与名称必须与 `ops/triton-latency-optimizer/references/Index.md`
> 当前值一致，本 skill 不新增、不重排、不维护第二套编号。
> 一致性由 `tests/unit/test_triton_opt_point_map.py` 校验（Index 改号时该测试会失败，提示同步本表）。

| 症状（归因板块与判据） | 主编号 | 备选编号 | 不适用 / 终止 |
|---|---|---|---|
| Cube 空等 Vector：`trace.analyze` 的 `wait`/`blocking` 显示 Cube `WAIT_FLAG_DEVI` 高且 `MMAD` 占比低，跨核依赖串行化 | **18 Cube/MTE3 分阶段批量解耦优化** | 20 Workspace 物化解耦优化 | 已解耦仍空等 → 转编译器需求单 |
| SCALAR 标量降级：仿真 ratio 中 `SCALAR` > 30%，`CMPN`/`ADD` 调用数 ≈ tile 元素数 | **6 避免向量 API 标量降级** | 5 Scalar 转 Vector 优化、16 消除冗余的边界运算 | 元素本就标量语义 → 不适用 |
| 访存 bound：`trace.analyze` ratio 中 `MTE2`/`MTE3` 主导且 busy 高 | **7 Pass 消除合并优化** | 10 循环不变量外提、20 Workspace 物化解耦优化 | 带宽已到峰值缺口 ≤10% → 终止 |
| 冗余搬运：`sketch.traffic` 的 IR 逻辑搬运量 > 语义必需量 | **7 Pass 消除合并优化** | 15 连续拷贝聚合优化、11 Load 指令重排序 | 冗余来自语义必需重复读 → 不适用 |
| 同步开销：`trace.blocking` 中 `BAR` 占比高 | **18 Cube/MTE3 分阶段批量解耦优化** | 21 Latency-Bound 循环维度 Tile 合并 | — |
| 双流水未生效：`trace.dual-pipeline` 掩盖未达成、`overlap` 交集比低 | **21 Latency-Bound 循环维度 Tile 合并** | 2 Tiling 优化 | 编译器未开 multibuffer → 需求单 |
| 峰值缺口-离散访存：`sketch.peak-gap` 判为跳读 / burst 不足 / 地址不对齐 | **4 离散访存优化** | 15 连续拷贝聚合优化、22 Device-side Gather 连续化 | — |
| 峰值缺口-i64 模拟：缺口归因为 `i64 emu` | **9 Libdevice 函数使用** | 23 Matmul 链中间 buffer dtype 优化 | — |
| 峰值缺口-他 pipe 拖后腿：缺口归因为其他 pipe 抢占 | **18 Cube/MTE3 分阶段批量解耦优化** | 20 Workspace 物化解耦优化 | — |
| 计算 bound：`MMAD` > 50% 且峰值缺口 ≤10% | **32 Autotune 自动调优（终止步骤）** | 33 Block Size Scaling、2 Tiling 优化 | 32/33 均不可行 → 硬件极限，终止 |
| 负载不均：`busy` 板块 `completion_spread_us` 明显 | **3 分核优化** | 12 Grid 形状与多路径特化 | — |
| 输出预初始化冗余：IR 可见整块初始化后仅部分写入 | **24 输出预初始化** | 7 Pass 消除合并优化 | — |

## 使用规则

1. 总表「建议优化方向」列 = **方向描述** + **主编号（引用 Index.md）** + 依据章节；
   主编号判不出时才留空并写「待确认（缺 … 证据）」。
2. 只给一个编号：主编号。备选仅供报告正文说明，不进总表。
3. 症状命中多个板块时，按 空泡 > 冗余 > 峰值缺口 的优先级取主编号。
4. 编号为 32/33（终止步骤）时须在报告写明「优化空间已到上限」。
