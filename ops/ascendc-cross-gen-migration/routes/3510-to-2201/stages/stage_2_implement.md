# 阶段 2：迁移改造

> **编码前强制准入门禁**：在编写第一行 `arch22` 内核代码之前，**必须**先通读本页「首版架构卫生检查」及 [A2 调优手册](../references/performance-tuning-a2.md) §4.1、§7.1–§7.10，并在设计说明中明确写出首版架构决策（切核轴、多槽位与 Cube 微流水、底层 `Mmad` vs 高阶 `Matmul`、确定性累加策略、批量 DMA 与零初始化），杜绝“先随便写个 `S=1` / 逐 tile 高阶 `Matmul` / 每 task `SyncAll` 慢骨架跑通再说”导致阶段 5 无预算推倒重来。

改造前检查[槽位、事件和数据身份](../references/dependency-checks.md)。按接口合法域列出各实现路径的容量和交叉边界，超容量须有正确的分段或回退路径。禁止用占位输出消除报错。冻结[性能方案](../references/performance-contract.md)和回归用例。

**目标**：严格按 `[GATE-1]` 裁定的 `ARCH_STRATEGY`（`REWRITE_A2_NATIVE` 或 `ADAPT_IN_PLACE`）交付**语义等价且结构健康**的 `arch22` 骨架与变更账本。本阶段不做超参微调（微调留待阶段 5），但**必须**在首版即满足预算/L2 容量约束并通过静态性能反模式门禁。

## 必读

- `[LOADED] api-migration-recipes`
- `[LOADED] resource-budget`
- `[LOADED] build-and-config`

## Step 2.0 硬件边界秒级微探针前置（大幅减少整包返工）

在把整套重写代码塞进 `build.sh`（单次构建常需数分钟）之前，先对本算子将用到的高风险 A2 硬件原语用独立单文件 `.asc` 探针做秒级真机验证：

- **Cube/Fixpipe 路径**：最小 `16×16` / `128×128` 核对 `LoadData2DParams`（L0A ZZ）、`FixpipeParamsV220`（`dstStride`、`reluEn`、`quantPre`）与 `CrossCoreSetFlag<2>` 配对；
- **大参数/排序/归约边界**：验证 `MrgSort`（单路 `≤4095`）、`Extract`（`repeat≤255`）与 `DataCopy` <32B 行为；
- **跨阶段 GM 标量读一致性**：凡存在 `MTE3 写 GM → Scalar 读 GM`（含 `SyncAll` 跨核读取），务必对照 [DCCI 探针](../references/probes/dcci_scalar_read_probe.asc) 确认已加 `DataCacheCleanAndInvalid`。
- **确定性原子累加 / 批量归约 / 跨核计数 / 稀疏 DMA**：涉及确定性散写累加时先确认 [MTE3 原子探针](../references/probes/mte3_atomic_determinism_probe.asc) 的 `int32` 定点无屏障方案；涉及多行归约或跨核通知时对照 [Level-2 归约探针](../references/probes/level2_reduce_sync_probe.asc) 与 [Mode-2 跨核计数探针](../references/probes/crosscore_counter_cost_probe.asc)，避免首版就踩中标量同步陷阱。

## Step 2.1 冻结语义基线

先选一条合法且非退化的小输入，锁定种子、预期分支和每个约定输出，准备独立 CPU 标杆。再写下：公式、dtype、layout、边界行为、精度口径、A5 侧的特殊处理（FTZ/eps/稀疏/int4）。后续每个改动都要能对上基线。

## Step 2.2 只在目标路径中移除不兼容构造

保留原架构代码和配置。共享文件按架构分发，以下改动限定在目标编译路径。

1. A5 专有**数据类型**：从 `_def.cpp`、`*_binary.json`、kernel 模板、测试里一起删/替。
2. A5 专有**同步与控制**：`SetCtrlSpr/GetCtrlSpr`、模式 4、BufferID 隐式同步 → 显式事件。
3. A5 专有**数据通路**：`isToUB`/`dualDstCtrl`/`subBlockId`/SSBuffer/NDDMA/CCU。
4. A5 专有**Cube 参数**：`FixpipeParamsArch3510`、`LoadData2DParamsV2`（若 A2 无）、双主配置。
5. A5 专有**精度规避**：`PRECISION_*FTZ_FALSE`、`XxxSpecificMode`、A5 专有 `XxxConfig` 模板参数。
6. A5 专有**工程接线**：`arch35`、`ascend950`、`IsRegbaseSocVersion`、40KB SIMT 预留。

删除时**同步删除其依赖的头文件、宏、tiling 字段**，避免"删了调用但配置还在"。

## Step 2.3 再建（按等级）

### D1 接线级

- 建 `op_kernel/arch22/`（或改现有目录），内容为 A2 可用实现。
- 改架构宏、soc、`AddConfig`、config 目录、CMake、构建命令。
- 核实 arch22 入口不再误选 A5 专用 `opFile`/`_apt`。

### D2 通路级

- **L0C→UB → workspace**：`Fixpipe` 写 workspace，`DataCopy` 回 UB；`GetWorkspaceSizes` 同步改。
- **UB→L1 → UB→GM→L1**（或改数据组织让 L1 从 GM 装）。
- **SSBuffer → GM 参数区**：分配固定偏移，写方 `SetFlag` 后读方 `WaitFlag`。
- **NDDMA → 循环搬运**：先在 GM 连续化再搬，或按维循环 `DataCopy`。
- **模式 4 → 模式 2**：重新核对参与集合，避免死锁。
- **Cube 参数重算**：`FixpipeParamsV220` 字段、NZ→ZZ、`LoadData` stride。
- **dtype 迁移**：按阶段 1 决策实现（反量化/量化/不支持）。

### D3 重写级

- 按 `api-migration-recipes.md` §2 把每个 `__VEC_SCOPE__` 段重写为 MemBase。
- SIMT 按决策树改 SIMD 或 AICPU。
- 重写后**逐段对照基线**（输入输出、边界、中间结果），不要整段"重写后再说"。

## Step 2.4 预算与 tiling

> 查 CANN 头文件或 A2 高频 API 约束时先用 `api-migration-recipes.md` §9 的路径映射与速查表（如安装有 devkit 亦可查阅 `references/devkit-path-map.md`）；若采用 GM workspace 跨核/分阶段中转，先用 `scripts/workspace_probe.py` 校验生产者与消费者字节区间一比一对齐。

1. 按 `resource-budget.md` 重算 UB/L0C/BT。
2. 删除 A5 的 40KB SIMT 预留；`ubSize` 用 `GetCoreMemSize`。
3. 重算 `tileElems`、`baseM/baseN/baseK`、`usedCoreNum`、`workspace`。
4. 用 `a2_ub_budget.py` 复核，超限则缩 tile（记录缩放比例与尾块占比）。

### 首编前按一块数据走查

1. 列出输入、局部计算、归约和写回各自的布局、逻辑尺寸、对齐尺寸与步长。对照 host 下发的 tile、临时空间和 kernel 实际消费范围，分别手算完整块、尾块和空任务核。整块改分块时重新检查归约范围与多核写回归属。
2. 逐个追踪在用缓冲区和队列槽，从申请到最后一次读取和释放。常驻区与循环暂存区分别计入预算。按字节核算每核 workspace 起止位置，检查相邻核、双缓冲和尾块是否重叠或越界。
3. 按 [同步排查表](../references/pitfalls.md#hang) 核对事件的生产者、消费者和复用时机，特别检查条件跳过、尾块、跨核等待和高阶 API 内部资源。生成调试探针时保留完整同步协议。
4. 有工作区交接时按[分支与地址探针](../references/branch-probes.md) 分别导出生产端和消费端的有效字节区间，覆盖第二组、首次复用、非整组和跨阈值输入。涉及新 API 时先做最小反例，再集成到完整路径。
5. 按[用例计划](../references/evidence-checks.md) 写入 `PLAN`。从阶段 1 的分支清单生成余数、相邻阈值及交叉条件，包含全部输出、已知回归和性能输入。优先准备首条非退化冒烟的独立标杆。不得将目标算子的历史结果写入任务提示词。

### 首版架构卫生检查（零额外工时避开 10× 级慢骨架）

本阶段虽不做反复参数调优，但**禁止**在首版就写出后期极难推倒重来的致命慢骨架；动笔写 arch22 kernel 时顺手核对以下 6 项通用卫生约束：

1. **全片并行切分**：切勿把可能取值为 `1` 的单一外层维度作为唯一分核轴（导致 20 AIC / 40 AIV 仅跑 1 核）；对小外层维或非均匀稀疏负载，按子任务 chunk 均匀分发至全片可用核。
2. **确定性累加不写内层 `SyncAll` + 全工作区清零**：避免在 task 循环内每步清零/归约整块大 workspace（$O(\text{tasks} \times W)$）；首版即采用"每核私有累加槽按 batch 末尾一次性固定序归并"或"可交换 `int32` 定点原子累加 + 末段批量反量化"（见 [performance-tuning-a2.md](../references/performance-tuning-a2.md) §7.4）。
3. **MIX 核预留多槽位与底层 Cube 微流水基座**：首次搭建 MIX 核即按 `S ≥ 2` 槽位与独立 slot flag 组织（flag ID 选 `0..7` 避开 `SyncAll` 保留位 `11..14`，`M_MTE1` 一律 `AllocEventID` 避开 `TPipe` 预占 `0..2`），不写死难以拆分的 `S=1` 锁步结构；**细粒度内层循环禁止逐 tile 调用高阶 `MatmulImpl::SetShape + IterateAll + End()`**（实测导致 `aic_scalar > 50%` 与 `2.05×` 吞吐损失，见 §7.10），优先直接基于底层 `ND2NZ DataCopy + LoadData + Mmad + Fixpipe` 编排，并预留 `L0A/L0B 2×32 KB` + `L0C 2×64 KB` ping-pong、多步 `L0C` 累加（`cmatrixInitVal=false`）及 `F322F16/F322BF16` Fixpipe 直接降精度（见 [performance-tuning-a2.md](../references/performance-tuning-a2.md) §7.8–§7.10）。
4. **避开逐行 Level-2 归约与逐行小 DMA**：循环内不直接逐行调 Level-2 `ReduceSum/ReduceMax`（改批量 `WholeReduceSum/Max` 或向量归约树），源行连续的散写直接按 8–16 KB 批量载入 UB。
5. **极小 Matmul 直接落向量侧**：A5 上依赖 `L0C→UB` 直通的极小维度外积/广播类子阶段，在 A2 首版即直接并入 AIV 向量管线，不留冗余 Cube + Fixpipe + GM 往返。
6. **`--cce-auto-sync=off` 同步、对齐与大块零初始化底线**：同 `PIPE_V` 依赖链加 `PipeBarrier<PIPE_V>()`；UB 覆写复用在 `MTE3→MTE2` 间加 `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>`；全局输出/工作区零初始化尽量在主计算 `InitUB` 之前（或独立临时 UB 段）以 `≥ 16 KB/次` 大块突发写零完成（见 §7.7），偏移严格 32B 对齐；AIC 与 AIV 共享的任务遍历序由同一 tiling 字段驱动。

## Step 2.5 工程接线

按 `build-and-config.md` §1 核对主算子与伴随接口的注册、构建配置和目标分发。保留源架构入口，并记录受共享文件影响的 A5 回归项。

## Step 2.6 静态自检

对照 CMake、入口分发和条件编译，确定目标可达源码。示例仅适用于已确认 `arch35/` 是源架构独占目录的工程。

```bash
python3 "${ROUTE_DIR}/scripts/scan_a5_only.py" --root "${OP_DIR}" \
    --exclude '(^|/)arch35/' --fail-on blocking --format md --out migration_scan_after.md
```

检查退出码、共享头文件、配置和 `skipped` 清单。扫描器的 `--fail-on blocking` 也会命中 `verify`，逐项核对目标头文件或编译条件并保留行号证据。禁止通过排除共享路径消除告警。目标路径的真实阻塞项必须清零，未查证项不能放行。

### Step 2.6b A2 性能反模式静态门禁（强制脚本校验）

在触发首次全包构建之前，对全部 `arch22` 内核与 host tiling 源码运行静态性能反模式扫描器，尽早拦截会在阶段 5 导致 2×–5× 锁死的慢骨架：

```bash
python3 "${ROUTE_DIR}/scripts/scan_a2_perf_antipatterns.py" \
    --root "${OP_DIR}" --exclude '(^|/)arch35/' --arch-strategy "${ARCH_STRATEGY}" \
    --fail-on high --format both --out a2_perf_lint
```

- 命中任一 `high` 规则（`A2-PERF-01` 含 helper 封装的 `PIPE_M` 与紧贴 `SetFlag+WaitFlag<MTE2_MTE1>` 串行 L0、`A2-PERF-02` 内层高阶 `Matmul::IterateAll/End`、`A2-PERF-03` 循环内 `SetAtomicAdd+Fixpipe`、`A2-PERF-04` 循环内 `SyncAll`、`A2-PERF-08` 非法 `PipeBarrier<PIPE_S>()`、`A2-PERF-09` 循环内逐行 `Nd2NzParams(nValue=1)`、`A2-PERF-10` `Fixpipe` workspace 未 512B 对齐、`A2-PERF-11` `REWRITE_A2_NATIVE` 下多跳引用或把含高危串行/原子反模式的遗留模块整目录迁入 `arch22/`）时，**必须立即按报告给出的 `routed_pattern_cards` 修复**；
- **不可豁免与重写期探针硬约束**：`A2-PERF-08`（0x10 非法指令）与 `A2-PERF-11`（违背 `REWRITE_A2_NATIVE` 偷懒套壳遗留串行模块）**严禁豁免**；在 `ARCH_STRATEGY=REWRITE_A2_NATIVE` 下，对其余 `high` 规则申请 `--waivers` 必须附非空 `probe_evidence` 硬件微探针实测依据，否则扫描器仍判阻断。
- 同时在 Host Tiling 核对 **`usedCoreNum × perCoreWorkspace < 0.5 × GetCoreMemSize(CoreMemType::L2)`**（防止百 MB 级 per-core 工作区溢出 A2 `192 MiB` L2）；如算子含 `deterministic` 属性，首版即分离 `det=False` 与 `det=True` 路径，严禁让 `det=False` 误走重型定点量化/串行归并路径。

## Step 2.7 变更账本

用表格记录：文件 → 改动类型（删/改/新增）→ 原因 → 对应清单项 → 验证方式。交付报告要用。

## 完成判据

- 目标编译路径 `RESIDUAL=0`，非目标命中有排除依据。
- 预算表通过（或明确记录了超限后的缩放）。
- 工程接线、分块与同步走查完成。
- 变更账本完整。

## Gate

```
[GATE-2] MIGRATION=PASS FILES=<修改文件数> RESIDUAL=0 PERF_LINT=0|WAIVED=<n>
```

`RESIDUAL>0`（仍存在 blocking）时输出 `MIGRATION=INCOMPLETE RESIDUAL=<n>`，不得进入阶段 3。

通过后先读 [阶段 3](stage_3_build.md)，再运行首次构建。支持 `build.sh --pkg` 且输出 `build_out/*.run` 的工程使用 [build_target.sh](../scripts/build_target.sh) 保存构建证据，首编传 `first`，同配置重试传 `retry`。首个用例必须限时执行并记录同步结果。

## 队列与常驻区

记录每个队列同时存活的张量数，核对实际分配的缓冲块数与入队深度，不能用模板深度替代实际分配数。常驻数据优先评估独立 `TBuf`，逐块数据核对分配、入队、出队、释放的路径。出现无返回时先定位停在哪一步，再判断是否由队列引起。

## DAV_2201 设备侧数学函数（易踩）

- A2 设备代码**没有 libm 标量** `expf/exp/logf/sqrtf/powf`；
- `#include <cmath>` 调 `expf` → `use of undeclared identifier 'expf'`；
- 改用 `__builtin_expf` 也无效，会在链接期报 `ld.lld: error: undefined symbol: expf`；
- 正确做法：把标量搬到 32B 暂存区，用 `AscendC::Exp/Sqrt/Log` 的**单元素向量指令**计算（`AscendC::Exp(dst, src, 1)`），再 `GetValue(0)` 取回。

## A2 标量暂存区（GetValue/SetValue 路径）

设备侧做 `alpha=exp(...)`、`score=dot/rms` 这类标量运算时：

- **每个标量用独立 TBuf**（各自 `Get<float>()`），不要把一个 `LocalTensor<float>` 切成多个小平面（如每 8 元素一段）再 `SetValue/GetValue`；小平面未按 32B 对齐或跨段共享基址时，`SetValue` 写到的位置与 `Exp` 读到的位置可能不一致，表现为 **数据通路（如 p）正确、标量加权通路（如 h）全错**；
- 标量平面建议 ≥64 个 float（256B），保证对齐与 `Duplicate` 余量；
- 顺序必须是：`Duplicate(plane,0)` → `SetValue(0,x)` → `SetFlag<S_V>`/`WaitFlag<S_V>` → `Exp(plane,plane,count)` → `SetFlag<V_S>`/`WaitFlag<V_S>` → `GetValue(0)`；
- 若出现“p 对、h 错”且公式核对无误，优先怀疑标量暂存区的别名/对齐问题，而不是公式。
- **高阶 API 隐式标量写**：关闭 auto-sync（`--cce-auto-sync=off`）时，部分高阶 API（如 `ArithProgression` 在 `count > BLOCK_NUM` 分支）内部通过 `PIPE_S` 写种子块但省略前置 `V_S`。复用 UB 缓冲调用前必须显式加 `SetFlag/WaitFlag<HardEvent::V_S>`，详见 `references/device-lifetimes.md`。
- **多槽流水回绕**：引入 `S` 槽预取/双缓冲时，核对预取与主循环不会双重推进槽号，并在阶段 3/5 必测 `steps ∈ {1, S, S+1, 2S+1}`。

## 尾块与非对齐 D

- 分块循环里 `count = min(chunkD, dSize-offset)`；对 `LocalTensor` 做 `ReduceSum`/`Duplicate`/`Cast` 前先把 `[count, chunkD)` 清零，否则尾块脏数据会进入归约；
- D 不一定是对齐值的倍数：验证集必须包含 `D=511`、`D=513` 这类非对齐 shape，以及 T 的尾核（`lastTPerCore`）；
- 出现“主用例过、边界用例挂”时，优先检查尾块清零与 `count` 传递，而不是公式。
