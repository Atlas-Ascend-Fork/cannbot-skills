# Broadcast 范式 CANNBotDSL 能力映射

> **层级**：CANNBotDSL 语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部能力谓词给出 CANNBotDSL（下文简称 DSL）真值与 API 实体。
>
> **真值状态声明**：本表按 CANNBotDSL **0.8.4**（Ascend 950PR/950DT）的官方 API 文档（`cannbot-dsl/docs/zh/api/`）与安装包实际接口填写。**确定真值只采信官方 API 条款或可复核实测**；`ops/cannbot-dsl-best-practice/references/patterns/*` 与 VF 样例仅作例证，不单独把谓词从"待确认"升级为确定真值。资料未规定或未能实测的项标**待确认**并给出最小验证义务。
>
> **适用范围**：以下真值仅对 CANNBotDSL 0.8.4 + Ascend 950PR/950DT 成立；其他 DSL 版本或平台须重新核对，禁止外推。

## 1 谓词真值表

| 谓词 | DSL 真值 | 依据 / 验证义务 |
|------|------|------|
| `CAP_BROADCAST_IN_TRANSFER` | **true（需显式 `engine="nddma"`）**：GM→UB 的 NDDMA 支持源 Tensor 零步长布局（某维 stride=0 时循环重读同一位置），搬运时直接展开到目标形态，不额外占片上 buffer；默认 `auto` 不选择 NDDMA，普通 DMA 不能表达 replicated 布局。 | `cannbot-dsl/docs/zh/api/data-movement/copy-options.md` §NDDMA（广播）；`mem-copy.md` §GM→UB；0.8.4 安装包 `copy_options(engine="nddma")`/`mem_copy` 签名已核实 |
| `CAP_REG_CHAIN_FUSION` | **true（0.8.4 / Ascend 950）**：VF 内寄存器链，`vload → vmul → vadd → vstore` 的中间值可留寄存器传递，不强制落 UB。 | 官方 `cannbot-dsl/docs/zh/api/compute/vector/overview.md`（Reg 矢量计算在寄存器中完成、UB↔寄存器搬运）；`load/vload.md`、`store/vstore.md` 的 `RawVReg` 接口；VF01/VF10 仅作例证 |
| `CAP_FUSED_ARITH` | **`vmadd`、`vmula`、`vaxpy`、`vcast_exp_sub`、`vexp_sub`、`vabs_sub`、`vfused_mul_sub_dst`、`vfused_neg_mul_add_dst`、`vfused_neg_mul_sub_dst`**：VF 寄存器融合算术，一条指令完成乘加/减等两步运算，结果写回寄存器。 | `cannbot-dsl/docs/zh/api/compute/vector/reg_fused/` 对应接口文档；0.8.4 安装包 `cannbotdsl.ops.reg` 实际导出同名接口 |
| `ALIGN_GRANULARITY` | **32 B（访存对齐已确认；Buffer/RingBuffer 分配粒度待确认）**：`vload/vstore` 实际访问地址必须 32B 对齐；`vload_strided/vstore_strided` 的 `block_stride/repeat_stride` 以 32B DataBlock 计。 | 官方 `compute/vector/load/vload.md` 约束说明、`store/vstore.md` 参数说明、`load/vload-strided.md`、`key-features.md`；Buffer/RingBuffer 构造对齐粒度未在已核对条款中明确，设计按 32B 对齐并保留验证义务 |
| `TRANSFER_MAX_DIMS` | **5**（NDDMA GM→UB，`dim ∈ [1,5]`）：超过 5 维需在视图/切分层降维或分段搬运；普通 DMA 没有多维轴上限概念。 | `cannbot-dsl/docs/zh/api/data-movement/copy-options.md` §NDDMA（“最多支持5个维度”）；0.8.4 安装包 `copy_options(engine="nddma")` |
| `FUSION_CHAIN_MAX_LEN` | **待确认（资料未规定固定上限）**：未找到明确的链长上限；受寄存器压力、展开倍数和 VF 作用域约束，按 P trace 决定拆分。 | `ops/cannbot-dsl-best-practice/references/patterns/vf.md` VF04/VF05/VF08；需实测收敛 |
| `CONVERT_BREAKS_CHAIN` | **false（API 层不强制落 UB）**：`vcast` 的输入/输出均为 `RawVReg`，源寄存器不被修改，转换在寄存器内完成；因此不构成"必须物化到 UB"的断点。 | 官方 `compute/vector/reg_convert/vcast.md`（函数原型/参数/约束）；VF10/VF12 仅作例证。端到端链式融合行为保留验证义务 |
| `CONVERT_INPLACE` | **true（寄存器内完成，不占 UB 中转）**：`vcast` 的输入/输出均为 `RawVReg`，源寄存器不被修改，不产生 UB src/dst buffer；若设计显式落 Buffer，才按独立转换 buffer 计。注：DSL 的"原地"指不新增 UB 中转槽，不是同一寄存器原地改写。 | 官方 `compute/vector/reg_convert/vcast.md`、`load/vload.md`、`store/vstore.md`；VF10/VF12 仅作例证 |
| `COMPUTE_PRECISION` | **待确认（由算子规格/设计决定）**：VF best-practice 示例默认 FP32 计算域，但官方 API 的向量数据类型/接口支持列表包含 fp16、bf16、int32 等，并非统一 FP32；低精度输入是否扩到 FP32 由算子数值契约决定。 | `patterns/vf.md` 示例约定仅作例证；官方 `compute/vector/*` 的 dtype 支持列表。验证义务：按规格确认计算精度并在 `perBufElems` 公式中声明字节宽 |
| `BUFFER_MODEL` | **Buffer + RingBuffer 双原语**：阶段内临时量用 Buffer；跨阶段/跨角色多槽位交接待用 RingBuffer（`next_write()`/`next_read()`）；depth 计入容量。 | 官方 `data-structures/storage/buffer/overview.md`、`Buffer.md`、`ring-buffer/overview.md`、`RingBuffer.md`；`patterns/channel-buffer.md` 仅作例证 |
| `SYNC_PRIMITIVE` | **0.8.4 官方接口**：`vec_sync_intra_arrive/wait`、`vec_sync_block_arrive/wait`、`cube_sync_*`、`global_sync_all(flag_ids=...)`、`onchip_rewind`、`reg.vmem_bar(mode)`。`global_sync_all` 默认 `(0,1,2)`；`flag_id`/`sync_id` 计数器范围按各接口说明。**`vec_sync_notify/wait` 仅见于 best-practice patterns，官方 0.8.4 文档未确认，使用前须核对版本。** | 官方 `execution/synchronization/resource-management/*`、`execution/synchronization/onchip_rewind.md`、`compute/vector/reg_sync/vmem-bar.md`；patterns 仅作例证 |
| `EXEC_UNITS` | **搬运流水（`mem_copy`，搬入/搬出）/ V（向量）/ Cube（C）**：PIPE 枚举见官方 `execution/pipeline.md`；单核事件用官方 `vec_sync_intra_arrive/wait` 或 `cube_sync_*` 按 PIPE 配对；搬出方向的 PIPE 枚举按目标版本确认。 | 官方 `execution/pipeline.md`、`execution/synchronization/resource-management/*`；patterns 仅作例证 |

## 2 通用术语 → DSL 实体对照

| 通用层术语 | DSL 实体 |
|------|------|
| 片上 buffer（阶段内临时量） | Buffer（指定 MemLoc / dtype / layout / 生命周期，当前阶段可反复读写） |
| 片上 buffer（生产/消费交接） | RingBuffer（`next_write()`/`next_read()` 独立推进读写游标，同步由数据访问推导） |
| 设备侧计算 | `@kernel` / `@jit` 装饰的 DSL kernel 及其阶段方法 |
| Host 侧调度 | 公开入口 + Host launcher（torch 张量作公开接口） |
| 搬入 / 搬出 | 数据搬运类目（`ops.memcpy`：DMA、copy engine、layout/format transform、分块搬运、`mem_copy`） |
| tile / 切分 | tiler（`tensor-types-and-layout` 类目） |
| 寄存器计算 | `ops.reg` 类目（寄存器算术、比较、mask、load/store、规约） |
| 多核 / 架构参数 | `ops.arch` / `ops.info` 类目（block/core/subblock 索引、内存容量） |
| 编译期特化（RANK 分档） | constexpr / JIT / kernel 装饰器（`language-and-kernel` 类目）；具体特化机制按目标版本确认 |

## 3 真值使用与残余验证规则

1. **产出声明**：设计/代码产出引用任一"待确认"窄项支撑的通用层公式时，必须显式标注"该结论依赖待确认假设"并写出验证义务
2. **禁止虚假确定**：不得把"职责类目存在"或 best-practice 示例写成"能力已验证"——API 分类只描述代码职责，示例只证明特定前提下的用法，不证明硬件支持、算法适用性、所有目标版本或运行时行为（API 分类与示例的证据边界）
3. **证据分级**：确定真值只采信官方 API 文档条款或可复核实测；patterns、示例约定与 VF 样例仅作例证，不能单独把谓词从"待确认"升级为确定真值
4. **真值收敛**：CANNBotDSL 权威材料（wheel API 提取索引、官方文档、实测结论）就位后，逐项替换"待确认"项并删除对应验证义务；某谓词长期填不出真值时，按 [../../generic/capability-contract.md](../../generic/capability-contract.md) §1 规则 3 修订通用层抽象而非绕过
5. **真值优先与残余验证**：设计直接使用本表真值，不另行推导"默认分支"；仅本表标注"待确认"的窄项按 [implementation-guide.md](implementation-guide.md) §5.1 的残余验证义务处理。新增谓词先补本表真值再使用；禁止在同一设计的不同文档中对同一谓词采用不同取值。

## 4 关键语言级附加约束

1. **设备计算归属**：spec / DESIGN 规定在设备上完成的值计算、类型转换、布局搬运、掩码/尾块处理、最终输出合成，必须落在 CANNBotDSL kernel 内；禁止在公开入口、Host launcher 或其可达辅助函数中用 `torch` / `torch.nn.functional` 小算子（会触发设备算子或复制的操作，如 `torch.add`、`.to(dtype)`、`F.*`、隐式 copy 的视图变换）补全实现。Host 仅限：读取 shape/dtype/device 元数据、分配输出/workspace、建立零拷贝视图、发起 DSL kernel
2. **RingBuffer/Buffer 选择**：数据需要跨阶段多槽位流水交接才用 RingBuffer；仅为当前阶段可反复读写的临时量用 Buffer；`next_write()/next_read()` 的选槽位置须对应真实生产/消费事件、不越生命周期，临时量没有交接语义时不硬建 RingBuffer
3. **RingBuffer 深度非规范**：depth=1/2/3 是样例选择，按在飞任务数、资源预算与复用时序核定，不固定取值
4. **尾块纪律**：不把无效尾行写入输出；布局表面相同不等于 RingBuffer 兼容（NZ/ND 物理布局需逐项核对）
5. **平台参数获取**：核数、内存容量等经架构/平台信息类目 API 获取，严禁写死
