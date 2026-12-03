# EleWise CANNBotDSL 实现指引

> **层级**：CANNBotDSL（下文简称 DSL）语言适配层叶子文档。通用场景与切分见 [../../generic/index.md](../../generic/index.md)；能力真值见 [capability-mapping.md](capability-mapping.md)。
>
> **适用范围**：CANNBotDSL **0.8.0 及以后版本**（Ascend 950PR/950DT，arch35）。本文资料已在 0.8.0 核对，后续版本须复核 API 兼容性。本文不复制具体算子的 API 签名；实际运算、dtype 组合和 Launch 形式按目标版本资料核实。

## 1 通用模型 → DSL 三层结构

| 层 | 职责 | 边界 |
|----|------|------|
| 公开入口 | 检查所有输入输出 shape 完全相同、dtype/layout/device 组合合法；准备输出并委托 Host/Kernel | 不包含 Broadcast；不在入口用 `torch` 运算、`.to(dtype)` 或隐式复制补全设备计算 |
| Host launcher | 从元数据计算 `dim0` 与切分参数，确定编译期 ComputePath 和 tile 配置，分配输出/workspace（如有），发起 Kernel | 只做元数据、分配、零拷贝视图和 Launch；设备值计算必须在 Kernel 内 |
| Kernel | 按核认领 block，循环搬入、逐元素计算、写回，处理尾块和空输入 | Host 与 Kernel 参数由 0.8 Python/DSL 调用契约确定；各核独立，不做跨核同步 |

## 2 切分参数与静态 Buffer 落地

通用公式定义源为 [../../generic/tiling.md](../../generic/tiling.md)，DSL 不改公式，只明确参数分层：

| 参数类别 | EleWise DSL 内容 | 约束 |
|---------|------------------|------|
| 编译期结构/配置 | dtype 组合、具体运算、ComputePath、`bufferNum`、K、`ubFormer`、Buffer shape、RingBuffer shape/depth | 直算/升精度按 [../../generic/scene.md](../../generic/scene.md) 判定；Buffer 和 RingBuffer 必须静态 shape |
| Host 运行参数 | `dim0`、`blockFormer`、`blockNum`、首/尾 block 的 loop/tail、实际 Launch 数 | 非空输入 `usedCoreNum=blockNum`；平台核数和 UB 容量按 [capability-mapping.md](capability-mapping.md) 获取 |
| Kernel 核内参数 | `get_block_idx()`、本核元素偏移、当前 loop/tail、有效元素数 | 偏移为元素而非字节；各 tensor 的地址换算按自身 dtype 处理 |

落地顺序：

1. Host/编译配置按 generic 公式确定 `blockFormer/blockNum` 与 `ubFormer`，零值守卫和失败条件保持不变。
2. 以编译期 `ubFormer` 声明 Buffer；运行时只传 block、loop/tail 和有效长度。**不得先声明运行时 `ubFormer`，再用它创建动态 shape Buffer**。
3. Kernel 使用 `offset = blockFormer * get_block_idx()`，按首/尾 block 选择 loop/tail，逐段调用 `ProcessTile(offset, validNum)`。
4. `mem_copy` 和写回均使用当前 `validNum`；最后一段不得按完整 `ubFormer` 越界处理。

空输入不进入普通公式：默认沿用 generic 的 Host 单核、Kernel 在数据访问和 Buffer 构造前早退；若目标 0.8 对空 Tensor 或 0 shape Buffer 有限制，可采用 Host 不 Launch 的等价早退，但必须记录该 DSL 边界并验证，不得强行创建 0 shape Buffer。

## 3 直算与升精度 ComputePath

| 路径 | Kernel 数据流 | UB 预算输入 |
|------|--------------|-------------|
| 原 dtype 直算 | 原 dtype 搬入 → `ops.reg` 逐元素计算 → 原 dtype 写回 | `bufferBytesPerElement = bufferNum * elemBytes`（同 dtype 简写） |
| FP16/BF16 升精度 | 原 dtype 搬入 → `vload_unpack(B16_TO_B32)` → 寄存器 `vcast` 到 FP32 → 计算 → `vcast` 回原 dtype → `vstore_pack(B32_TO_B16)` 写回 | 原 dtype Buffer + 实际 FP32 UB Buffer；混合 dtype 的逐元素总字节与公共对齐元素数按 generic 分别计算 |

两条路径共享 generic 切分算法，ComputePath 由编译期配置确定，运行参数由 Host 传递。

**K 与 ComputePath 独立**：

- `bufferNum` 由具体 Kernel 的同时存活输入/输出 Buffer 规划提供，本适配层不预置份数。
- K 只表示**实际 FP32 UB 中间 Buffer 份数**，由 Compute 的存储与别名方案提供。
- 如果 Cast、算术和中间值均留在寄存器，升精度路径可以 **K=0**，此时没有额外 FP32 UB Buffer，但仍属于升精度 ComputePath。
- 只有实际把 FP32 中间值落到 UB 时才令 K>0，并按 generic 的 `K * sizeof(float)` 加入每元素预算；使用 RingBuffer 时还需计入 depth。

## 4 Buffer / RingBuffer 与同步

1. 阶段内可反复读写的临时量使用 Buffer；只有真实异步生产/消费交接才使用 RingBuffer，不为简单逐元素数据流硬建交接结构。
2. Buffer 的 shape、RingBuffer 的 shape/depth 均在编译期确定；Buffer 容量覆盖对应 dtype 的实际存活份数（`bufferNum` / K），RingBuffer 还需乘以 `depth`。
3. `mem_copy`、`ops.reg`、`vcast` 及核内流水线同步按 0.8 数据依赖和 `cannbotdsl.ops.sync` 资料确定；EleWise 不使用跨核同步。
4. EleWise 不同核处理互不重叠的元素区间，不使用 `global_sync_all` 或其他跨核栅栏。

## 5 尾块、空输入与数值边界

- **尾块**：只读写有效元素，覆盖最小合法 `ubFormer`（即 `ubFormer=alignFactor`）、非对齐尾长、`blockTail < blockFormer` 和末核只有一个元素等情况。
- **空输入**：不计算普通除法/向上取整公式，不访问输入输出数据；Host/Kernel 早退形式按 §2 的边界确定。
- **升精度**：覆盖 FP16 与 BF16、大数加小数、正负抵消和舍入路径；Unpack/Pack 与两次数值 Cast 均须保留，`B32_TO_B16` 使用 32 位槽对应的 Mask，并覆盖相应掩码约束下的尾块；具体 API 未证实的 dtype 组合不得宣称已支持。
- **直算**：至少覆盖一个一元和一个二元运算；乘法/除法沿用原 dtype 直算，不擅自扩展到升精度分支。
- **混合 dtype**：不得继续使用 `bufferNum * elemBytes` 和 `ubAlignBytes / elemBytes` 简写；按 generic §3 分别计算 `bufferBytesPerElement = Σ_i(bufferNum_i * sizeof(dtype_i)) + K * sizeof(float)` 与 `alignFactor = max_i(ubAlignBytes / sizeof(dtype_i))`，禁止把逐元素总字节数当作 `elemBytes`。

## 6 设计自检与验证义务

| 检查项 | 通过标准 |
|--------|---------|
| 场景边界 | 所有输入输出 shape 完全相同，无 Broadcast、无跨元素依赖 |
| 开核与偏移 | 非空 `usedCoreNum=blockNum`；元素偏移、首/尾 block 和 loop/tail 可代入复算 |
| UB 与静态 shape | `ubFormer` 为编译期配置；Buffer 容量覆盖 `bufferNum`、K，使用 RingBuffer 时另乘 `depth`，无动态 shape Buffer |
| ComputePath | 直算/升精度在编译期互斥确定；K=0 寄存器升精度未被误判为直算 |
| 设备计算归属 | Cast、算术、尾块和输出写回均在 Kernel；Host 无 `torch` 小算子补全 |
| 版本与证据 | 具体运算、dtype、平台能力和 API 均具有 0.8 证据；未确认项列入待验证清单 |
| 验证用例 | 覆盖一元/二元、FP16/BF16 升精度、空输入、单核/多核、对齐/非对齐尾块及 K=0/K>0（若实现含 UB 中间值） |

每个 DSL 实现决策按以下格式记录：

```text
适用前提（含待验证假设）→ 最小代码位置/伪代码 → Buffer 生命周期或同步不变量 → 对应测试
```
