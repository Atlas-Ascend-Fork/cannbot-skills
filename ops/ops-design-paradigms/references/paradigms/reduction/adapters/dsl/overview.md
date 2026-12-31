# Reduction 范式 DSL 概览

> **层级**：CANNBotDSL 语言适配层。模板分类的定义源在 [../../generic/scene.md](../../generic/scene.md)；本文只写 DSL 侧的术语、三层结构、模板摘要与 TilingKey/TilingData 对应机制。

## 1 范式术语

| 术语 | DSL 侧含义 |
|------|-----------|
| pattern | 合轴后的 A/R 序列；在 host 侧纯元数据计算，不触发设备计算 |
| Base / Group / Empty | 通用层三模板；DSL 用不同 kernel 实例或 `const_expr` 区分，不用 TilingKey |
| tail-R / tail-A | tail-R 用 `vreduce_*` 折 VL 内 R；tail-A 用 reducer 的逐 lane combine 沿外层 R 合并 |
| VL | kernel 用 `get_vf_len()` 查询向量长度，按目标 SDK 的单位折算为寄存器字节数。有效 lane 上限为寄存器字节数除以当前元素字节数。dav-3510 已实测 `get_vf_len()`=256，即 256 字节、64 个 f32 lane |
| 树缓存 | UB `Buffer`，存跨 chunk partial |
| VF 边界 | `vf(mode="simd")`；RawVReg 不能跨边界，搬运/选槽在边界外 |

## 2 三层知识 → DSL 三层结构

| 通用层知识 | DSL 落地 | 关键约束 |
|------|------|------|
| 轴折叠 A1/R/A0、场景判定（EMPTY/COPY/AR/ARA） | 普通 Python 入口校验 shape/dtype、归一化 axes、做 tiling 并分配输出/workspace，将 tensor 传给 `@host` 方法启动 kernel | 先判断 EMPTY，仅在逐元素结果等于输入且 dtype/布局允许时走 COPY |
| 选择/归约语义（sum/mean/max/min） | **Kernel 内 `vf(mode="simd")`**：tail-R 块内用匹配的 `vreduce_*`，跨块继续用同一 reducer 的 combine。tail-A 沿 R 逐 lane 合并（sum/mean 用加，max/min 用对应极值操作） | tail-R 标量取 lane 0。tail-A 保留全部有效 A lane。mean 合并全部 partial 后再除以有效 R 元素数 |
| 切分（UB 双切分、多核 A 分核、Group 2D） | Host 计算切分参数（compile-time 常量/按 shape 特化），kernel 用 `get_block_idx()/get_block_num()` 取坐标 | Buffer 形状必须静态；动态 tiling 需特化或 max-capacity + 动态 view |
| 二分缓存树 | UB `Buffer` 存 partial；跨 VF 通过 Buffer 传递，不传 RawVReg | 树缓存容量按物理行跨步和实际分配的行数计算 |
| 存活节点/融合 | `Buffer`/`RingBuffer` + VF 内寄存器链 | 跨 VF 的中间值必须落 UB；VF 内可链式融合 |
| 同步模型 | 核内自动同步；跨核 `all_vec_to_vec` 通知与等待 | 不手写 event id；Group 栅栏要求全部 block 参与 |
| 空 tensor | Host 短路或 kernel 早退；EMPTY_R 用空集合归约结果继续执行后处理并写出 | 不在 host 用 torch 补算 |
| Tuple Reduce | 多轮独立归约复用 Buffer/workspace；按 processIdx 分发 | N 不进模板键/预算；Group 每轮末尾栅栏 |

## 3 模板分类摘要

| 模板 | 适用 | DSL 落地 |
|------|------|---------|
| Base | 非空，A 轴可开多核 | A 分核；tail-R 走 `vreduce` + UB 缓存，tail-A 按 reducer 做向量合并；见 [scenarios.md](scenarios.md) §2 |
| Group | A 并行度不足，借 R 补 | R 拆组写 GM workspace，`all_vec_to_vec` 通知与等待 后二次归约；DSL 无 2D 调度，1D `block_idx` 手工编码；见 [scenarios.md](scenarios.md) §3 |
| Empty | 空 tensor | EMPTY_A host 短路；EMPTY_R 按 A 分核，用 DSL 写算子规定的空 R 结果并执行适用的后处理；见 [scenarios.md](scenarios.md) §4 |

模板 tiling 细则见 [templates/base/tiling.md](templates/base/tiling.md)、[templates/group/tiling.md](templates/group/tiling.md)、[templates/empty/tiling.md](templates/empty/tiling.md)。

## 4 TilingKey / TilingData

不涉及。DSL 没有 TilingKey/TilingData 结构；模板和切分差异用 kernel 实例特化（按 shape/dtype 生成独立 kernel 实例）或 `const_expr` 表达；切分参数由 host 计算后作为 Python 参数/编译期常量传入。

## 5 阅读顺序

```text
index.md
  → overview.md（本文：术语/三层结构/模板摘要）
  → tiling-preprocess.md（Host 预处理/合轴/模板选择/切分）
  → scenarios.md（Base/Group/Empty 组织）
  → reduce-primitives.md（tail-R/tail-A/dtype 配方）
  → binary-tree.md（树缓存/两遍法/吸收法）
  → tuple-reduce.md（多轮独立归约）
  → survival-node.md + vf-fusion-rules.md + buffer-sync.md（预算/融合/同步）
  → language-rules.md（硬规则）→ verification.md（验证）
```

## 6 与 AscendC 适配层的对应

本节只做概念对照，不加载 AscendC 适配层的资料；两边消费通用层同一套模型，差别在落地机制。

### 6.1 概念映射

| AscendC 落地 | DSL 落地 |
|------|------|
| `__global__` 入口按 TilingKey `if constexpr` 三路分发到 Base/Group/Empty 三个 kernel 类 | 普通 Python 入口按场景选择 launcher，每个模板是一个独立的 `@kernel` 类，见 [scenarios.md](scenarios.md) §6 |
| TilingKey（2 个 bool，3 个编译实例） | 不存在；模板差异即不同 kernel 类或编译期 `const_expr` 分支 |
| TilingData struct 运行时传参 | 切分参数经 `__init__` 作为编译期常量进入 kernel；Buffer 形状因此必须静态 |
| `DTYPE_X` 编译期实例化 | 按 dtype 构造不同 kernel 实例，或显式 `vcast` |
| `TPipe` + `TBuf`，`LocalTensor`/`GlobalTensor` | `Buffer`/`RingBuffer` + `Tensor` 视图 |
| `DataCopyPad` 搬运与排布 | `mem_copy(dst, src)` + `tile_slice`/区间切片（rank 一致、dtype 一致） |
| `ReduceSum` 等 ReduceXxx 高阶 API | `vreduce_sum/max/min`，结果取 lane 0 |
| `SetFlag/WaitFlag`、`Mutex Lock/Unlock` 手写同步 | 编译器按 Tensor 访问自动插入；特殊场景 `vec_pipe_barrier` 或配对流水事件 |
| `SyncAll()` + host `SetScheduleMode(1)` | `all_vec_to_vec` 通知与等待 + `block_dim ≤ vector_core_num`（单波驻留） |
| `SetBlockDim` + `PlatformAscendC` 查 coreNum | `op[blocks](...)` + `get_platform_info(stream=...).vector_core_num` |
| workspace = 用户部分 + `GetLibApiWorkSpaceSize()` | 普通 Python 入口 `torch.empty` 分配用户部分，作为 `Tensor` 形参传入 |
| `cacheBuf` 固定 16 KB | 按实际 L 行或 M 个 partial 分配 `Buffer` |
| `OP_ADD`/`REG_OP`/infershape/CMakeLists/`arch35` 目录 | 无；kernel 由 Python 直接启动 |

### 6.2 DSL 需要额外考虑

1. **VF 边界**：RawVReg 不跨 `vf(mode="simd")`；搬运和 `RingBuffer` 选槽在 VF 外。
2. **控制流**：运行期 `if` 内定义的值不能逸出 region；`for` 体即使 0 次迭代也被编译并静态校验。见 [language-rules.md](language-rules.md) §8。
3. **VL 的取值与单位**：`get_vf_len()` 是 kernel 内运行期值；host 规划静态布局要从同一编译目标的 SDK 配置取同宽度，单位以实跑校准。
4. **UB 对齐与整寄存器读**：访存按 32 字节对齐；`vload` 总读满一个寄存器，短行要留足空间。
5. **掩码**：`update_mask` 返回二元组；掩码位宽跟随元素位宽；datablock/pair 归约按各自布局写回。
6. **dtype 路径显式选择**：bf16 不在 `vreduce_*` 原生列表；f16/bf16 走 unpack + `vcast`，int16 走 `RegLayout` 扩位或 datablock 归约。
7. **Host 契约**：`@host` 是唯一入口；launcher 不做 torch 计算；输出/workspace 用 `torch.empty`。
8. **Buffer 静态**：tiling 参数一变就是新的 kernel 实例；或用 max-capacity 静态 Buffer + 动态 view。

### 6.3 DSL 不涉及

TilingKey/TilingData/TPL 实例数、ScheduleMode、手写同步原语与 event id、`TPipe`/`LocalTensor` 类型体系、`DataCopyPad` 的 pad 与转置参数、`DTYPE_X` 宏与 `if constexpr` 分发、算子注册与工程文件，以及 AscendC 的 RegBase 定量校验脚本（DSL 不套用该管线，见 [../../patterns.md](../../patterns.md) 消费规则 5）。
