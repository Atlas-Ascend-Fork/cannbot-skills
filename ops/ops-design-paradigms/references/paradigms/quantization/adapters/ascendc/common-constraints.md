# Quantization 类算子公共约束与已知陷阱

> **范围**：所有量化类算子（静态量化、反量化、动态 MX 量化、动态其他）的**通用约束与已知陷阱**。
>
> **使用方式**：设计生成器按 spec.category 路由到本文件 + 场景独有文件。本文件中的约束对所有 quant 场景均生效。
>
> **配套文档**：
> - [vf-microapi-patterns.md](vf-microapi-patterns.md)：VF MicroAPI 用法模式（三段式骨架、LoadDist、Cast 链等）
> - [debug-experience.md](debug-experience.md)：按现象反查根因的完整调试经验库
>
> **跨范式公共层对应主题**（本目录约束与公共层的重叠主题，公共层为跨范式权威版）：VF 编码/LoadAlign/StoreAlign 见 [../../../common/vf-programming-rules.md](../../../common/vf-programming-rules.md)、Cast 见 [../../../common/cast-rules.md](../../../common/cast-rules.md)、DataCopyPad/stride 单位见 [../../../common/datacopypad-rules.md](../../../common/datacopypad-rules.md)、TBuf 跨 pipe 同步见 [../../../common/sync-and-consistency.md](../../../common/sync-and-consistency.md)

---

## 一、VF 编码规则

以下规则在**具名 `__simd_vf__` 函数体内**（`asc_vf_call` 启动的 VF 体，含被内联的 `__simd_callee__`）强制生效，违反将导致编译失败或生成低效/错误代码。**`__VEC_SCOPE__` 内联块是 KERNEL-12 禁止的旧写法，新代码不得出现**；ops-nn 上游 kernel 中的 `__VEC_SCOPE__` 块只取其指令链，生成时移入具名 VF（见 [vf-microapi-patterns.md](vf-microapi-patterns.md) §0）。

| 编号 | 规则 | 说明 | 违反后果 |
|------|------|------|---------|
| VF-01 | **禁止运行时 if/else** | VF 体内只允许 `if constexpr` 编译期分支；运行时条件在 `Compute` 内分发到不同 VF 段 | VF 编译失败或生成冗余路径 |
| VF-02 | **禁止标量下标读取 UB** | 不允许 `ubAddr[i]` 逐元素读取 | 破坏向量化，性能劣化 |
| VF-03 | **禁止 GetValue/SetValue** | 减少 GM 标量读写，改用 DataCopyPad 批量搬运 | 标量访问瓶颈 |
| VF-04 | **`DIST_PACK4_B32` 仅用于 8bit** | fp16/bf16 必须用 `DIST_PACK_B32` | 打包粒度不匹配，输出错位 |
| VF-05 | **fp32→int8/uint8 必须三跳** | `fp32 → int16 → half → int8`，禁止一跳直 cast | 溢出且不做 round |
| VF-06 | **Round 模式按语义选** | PyTorch fake-quant = `CAST_RINT`；不可默认 | 数值与标杆不一致 |
| VF-07 | **`MicroAPI::Reciprocal` 不存在** | 除法/乘法选择按 scale 来源：scale 是 host 已知标量（属性或 host 计算值，写入 TilingData）→ kernel 以标量 `Muls`（AscendQuant 语义即 `x × scale + offset`）；scale 是输入张量 → PT/PC/PH 一律 `Div<float>`（ops-nn `fake_quant_affine_cachemask` 三模板均为 `Reg::Div<float>`），host 不能预算 `1/scale` | 编译失败或在 host 侧读取设备张量 |
| VF-08 | **CastTrait 集中定义在 base 类** | 禁止宏防护 `#ifndef`（constexpr 是变量不是宏） | 多处定义冲突或无效 |
| VF-09 | **half↔fp32 用 `ZERO+UNKNOWN`** | 无 round 语义，仅位宽变换；round cast 用 `CAST_RINT` | 引入不必要的精度损失 |
| VF-10 | **Mask 完整性：Select 后 Add 用 ALL mask** | `Select(vSrc, vZero, mask)` 确保 mask 外为 0，Add 用 `allMask` 安全累加 | 尾迭代 mask 外 lane 被清零，丢失前序累加数据 |

> 详细代码示例见 [vf-microapi-patterns.md](vf-microapi-patterns.md) §6（mask 陷阱完整示例）、§3（CastTrait 定义）。

---

## 二、对齐与内存约束

| 编号 | 约束 | 说明 | 违反后果 |
|------|------|------|---------|
| MEM-01 | **Align16 NDMA 对齐** | 所有 NDMA 搬入/搬出的 UB 行布局必须 16 元素对齐，使不同 dtype tensor 行跨距一致 | N 非 16 对齐时行布局错位，精度 FAIL |
| MEM-02 | **DataCopyExtParams stride 32B 单位** | `dstStride/srcStride` 对应 local tensor 时单位为 32B，非 byte | stride 偏大一个数量级，地址错位 |
| MEM-03 | **UB 行间地址 32B 对齐** | VF 循环中多行处理时 `segLen × sizeof(T)` 必须是 32B 倍数；否则强制 `baseN = 1` | `VEC_ERROR` |
| MEM-04 | **DataCopyPad 源 GM 32B 对齐** | GM 读以 32B granule 发起；小 segN 场景建议整张加载 + 全局 index 取值 | UB 数据起点漂移，精度 0% |
| MEM-05 | **Tiling baseN 与 Init buffer Align16 一致** | `baseN` 计算必须用 `Align16(baseLen) × bytesPerElem`；`pipe_.InitBuffer` 也用 `Align16(baseLen)` | baseN 高估→buffer 超 UB→kernel 挂死（NO_OUTPUT） |
| MEM-06 | **tileLength 动态化** | 按活节点 + 平台 UB 动态求 baseLen，禁止 magic number（如 `constexpr TILE_LENGTH = 2048`） | UB 越界或浪费 |
| MEM-07 | **RegTensor 不计入 UB 预算** | RegTensor 在寄存器，UB 只算 Queue + Workspace | baseN/baseLen 低估 |

---

## 三、多核切分约束

| 编号 | 约束 | 说明 | 违反后果 |
|------|------|------|---------|
| CORE-01 | **分核免 32 对齐** | `blockFactor = CeilDiv(M, coreNum)`，禁止加 32-element cache line 对齐 | M 小时核利用率极低（M=32：1 核 vs 32 核） |
| CORE-02 | **越界核保护** | Process 首行 `if (blockIdx >= numCore) return;`，必须存在 | 越界核读垃圾数据 |
| CORE-03 | **多 union tail 判定** | `blockUnion > 1` 时 tail 判定必须用 union 内相对 index，禁止全局 `blockIdx == numCore - 1` | 精度 94-99%，union 边界附近错位 |
| CORE-05 | **多核尾核约定：尾核式** | 前 `numCore − 1` 核各处理 `blockFactor`，最后一核处理 `blockTailFactor = total − blockFactor × (numCore − 1)`（保证 > 0）；kernel 以 `blockIdx == numCore − 1` 判尾核，`blockUnion > 1` 时按 CORE-03 用 union 内相对索引。ops-nn `ascend_quant` / `fake_quant_affine_cachemask` 与 Step 0 example 均为此式；Broadcast 模板的 mainTiles 式与 dev-rules §5.5.3 的均衡式（前 bigCoreCnt 核各多 1）不作为本目录算子的落地要求 | 尾核越界写或尾块漏算 |
| CORE-04 | **UB tile `baseLen` 按 max(cacheLineElems, VL=64) 对齐** | VF 整寄存器按 256B 加载，`baseLen` 对齐到 `tileAlign = max(cacheLineElems, VL_ELEMS)`（fp32/fp16 即 64 元素）才不越出 tile；**每核 `blockFactor` 仍按 cacheLineElems 对齐**（fp32 为 32 元素），两者不是同一粒度。来源：ops-nn `fake_quant_affine_cachemask_tiling_arch35.cpp` `TileAlignElems`（AscendQuant 的 real-quant PT 路径只按 cacheLine 对齐；fake-quant 系列与 example 均按 max(cacheLine, VL)，生成代码取后者） | `baseLen` 非 64 倍数时末段整寄存器加载越界（VEC_ERROR） |

---

## 四、平台与架构约束

| 编号 | 约束 | 说明 | 违反后果 |
|------|------|------|---------|
| PLAT-01 | **float8 输出关浮点溢出寄存器** | (hifloat8/fp8_e4m3fn/fp8_e5m2) 输出时 Init 中 `SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL>(0)` | fp8 输出 saturate 错误 |
| PLAT-02 | **TBuf 跨 pipe 必须 Mutex 临界区串行化** | 凡用 TBuf 承载跨 pipe 数据，CopyIn / Compute / CopyOut 各自包在 `AscendC::AllocMutexID()` + `AscendC::Mutex::Lock<PIPE_X>(id) … Mutex::Unlock<PIPE_X>(id)`（X = MTE2 / V / MTE3） 内；同一 Process 共用一个 `AllocMutexID()` 申请的 mutexId，结束 `ReleaseMutexID`；Lock/Unlock 成对且同 PIPE；不使用 `SetFlag` / `WaitFlag`（dev-rules §5.5.5，CANN 9.3.0 `kernel_common.h` 提供该 API） | 相邻行输出互换（XOR-1 配对），精度 12-50% |
| PLAT-03 | **bf16 golden 需特殊处理** | numpy 无法直接处理 bf16，用 `ml_dtypes.bfloat16` + `astype(np.float32)` 中转 | golden 计算失败 |

---

## 五、已知陷阱速查表

按 NPU 实测现象反查根因：

| 现象 | 大概率根因 | 详见 |
|------|-----------|------|
| `VEC_ERROR encountered`，无输出 | UB 行间地址未 32B 对齐（MEM-03） | [debug §陷阱1](debug-experience.md) |
| NO_OUTPUT（kernel 挂死） | Tiling baseN 与 Align16 buffer 不匹配（MEM-05） | [debug §陷阱6](debug-experience.md) |
| 精度 12-50%，相邻行输出互换 | TBuf 跨 pipe 缺同步（PLAT-02） | [debug §陷阱2](debug-experience.md) |
| 精度 0%，小 segN + 非对齐偏移 | DataCopyPad 源 GM 32B granule 漂移（MEM-04） | [debug §陷阱3](debug-experience.md) |
| 精度 94-99%，union 边界错位 | 多 union tail 判定遗漏（CORE-03） | [debug §陷阱4](debug-experience.md) |
| 非对齐 N 精度部分错，对齐 N 全对 | ReplicateRows gap 未零填充 或 StoreDist 误用（VF-04） | [debug §陷阱8/10](debug-experience.md) |
| 多核利用率远低于预期 | 分核 32 对齐过度（CORE-01） | [debug §陷阱11](debug-experience.md) |
| bf16 用例 golden 失败 | numpy 无法处理 bf16（PLAT-03） | [debug §陷阱5](debug-experience.md) |

> 完整调试通用心法与修复优先级见 [debug-experience.md](debug-experience.md) §三。
