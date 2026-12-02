# 参考资料：核数、配对、同步与任务几何

Stage 2 涉及 AIC/AIV 数量、配对、同步、slotIdx 时必读。1:2→1:1 不只是宏替换：核间协作语义整体变化。

## P1 核数事实

| 架构 | npuArch | AIC:AIV | 校验基准 |
|---|---|---|---|
| DAV_3510（950PR/DT） | 3510 | 1:2 | `aivNum == aicNum * 2` |
| DAV_9201/9202（960DT/PR） | 9201/9202 | 1:1 | `aivNum == aicNum` |

## P2 host 侧核数获取与对齐

样板（mhc_pre_sinkhorn_backward_arch92_tiling_base.cpp:143-156）：

```cpp
auto coreNumAiv = ascendcPlatform.GetCoreNumAiv();
auto coreNumAic = ascendcPlatform.GetCoreNumAic();
// Ascend960系列(960DT/960PR) 的 AIC:AIV 为 1:1（KERNEL_TYPE_MIX_AIC_1_1），AIV 核数按 AIC 核数对齐
if (ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_9201 ||
    ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_9202) {
    coreNumAiv_ = coreNumAic_;
}
```

要点：
1. host 一律经 `platform_ascendc::PlatformAscendC` 接口取核数（`GetCoreNumAic/GetCoreNumAiv/GetCurNpuArch`），不写死硬件规格。
2. 1:1 模式下 blockDim 以 AIC 数为基准；原 1:2 假设推导的"AIV 数 = AIC 数 × 2"逻辑必须有 920 分支。
3. 平台校验样板（rotate_quant_tiling.cpp:132-148）：920 分支校验 `aivNum == aicNum`，3510 分支校验 `aivNum == aicNum * AIC_AIV_RATIO_950`，不符合直接报错。
4. blockDim 一致性校验（mhc_pre_tiling.cpp:615-619 样板）：920 分支要求 `aivBlockDim_ == blockDim_`（1:1 下 AIV 数即 blockDim 即 AIC 数），不等报错：

```cpp
if (npuArch == NpuArch::DAV_9201) {
    OP_CHECK_IF(blockDim_ == 0U || aivBlockDim_ != blockDim_, ...);
}
```

5. 比例判断统一封装 helper：`IsDav920Series(npuArch)`（rotate_quant_tiling.cpp:121）。

## P3 比例透传（tiling data 字段）

当 kernel 内部行为依赖配比时，host 将比例写入 tiling data 而非在 kernel 内重复判架构（rotate_quant 样板）：

```cpp
// host: rotate_quant_tiling.cpp:760
tilingData_.aivNumRatio = IsDav920Series(compileInfo_.npuArch) ? 1 : AIC_AIV_RATIO_950;
// kernel: rotate_quant_tiling_data.h:52
uint32_t aivNumRatio = 2; // AIC:AIV核配比（3510=2即1:2, DAV_9201/DAV_9202=1即1:1），
                          // 驱动AIC↔AIV同步flag路由与fixpipe subBlockId路由
```

衍生参数同样随比例变化：`l0BufferDiv = 920 ? 1 : DOUBLE_BUFFER`（1:2 时 L0 缓冲按 2 路双缓冲，1:1 单路）。

## P4 任务几何（最重要的语义差异）

950（1:2）：每个 AIC 配 2 个 AIV，AIC 每轮消费 **2 个 tile**（对齐两个 AIV 的产出）：

```cpp
// 950 分支（mhc_pre_sinkhorn_backward_one_stage.h:509-516）
for (int32_t taskOffset = blkIdx_ * 2 * tile_; taskOffset < totalTasksAligned_;
     taskOffset += aicNum_ * 2 * tile_) { ... }
```

960（1:1）：AIC i 与 AIV i 一一配对，逐轮锁步、单 tile 消费：

```cpp
// 960 分支（同文件:496-507）
// Ascend960 (MIX_AIC_1_1, AIC:AIV = 1:1)：AIC i 与 AIV i 一一配对，
// AIV i 第 k 轮产出段 [i+kA, i+kA+1)*tile_，AIC i 第 k 轮消费同段，
// 逐轮锁步、单 tile 消费，避免 AIC_1_2 的"每迭代聚 2 tile"几何
for (int32_t taskOffset = blkIdx_ * tile_; taskOffset < totalTasksAligned_;
     taskOffset += aicNum_ * tile_) { ... }
```

改写规则：
1. 任务起点/步长公式中"×2"（每 AIC 的 AIV 数）在 920 分支改为 ×1；同步等待次数相应减半。
2. 凡"按 AIV 对数聚合/拆分"的几何（聚合 2 tile、双 tile 缓冲、成对 flag）必须按 1:1 重排。
3. AIV 侧任务分配同步改：原"AIV 2×AIC 分摊"改为"AIV 与 AIC 等量分摊"。

## P5 同步 flag 路由

1:2 时 AIC 需要区分两个 AIV 组（VEC0/VEC1），flag id 空间按组偏移；1:1 只有一组。样板（mat_mul_v3_common.h:66-71）：

```cpp
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
const uint8_t AIC_SYNC_AIV_MODE_4 = 4;
const uint64_t VEC0_FLAG_ID_OFFSET = 0;
const uint64_t VEC1_FLAG_ID_OFFSET = 16;   // 仅 1:2 双 AIV 组需要；1:1 不使用 VEC1 组
#endif
```

**守卫完整性**：每个比较必须带 `__NPU_ARCH__ ==` 前缀。`defined(__NPU_ARCH__) && ((3510) || (9201))` 这类漏写比较的守卫在预处理中恒为真，会使常量在 910B/310 等所有架构生效——照抄前逐项核对。

改写规则：
1. 逐条推演每个 `SetFlag/WaitFlag/CrossCoreSetFlag/CrossCoreWaitFlag` 的生产者/消费者在 1:1 下的对应关系；flag id 不复用、不遗漏。
2. `CrossCoreWaitFlag<0x2>(ping)` 等轮转 ping-pong 在 1:1 下轮转深度与 1:2 不同，按配对语义重排（mhc 样板：960 单 tile 锁步，`ping = (ping+1) % 10` 保持但等待节拍减半）。
3. `aivNumRatio` 字段若存在，同步 flag 路由与 fixpipe `subBlockId` 路由按该字段分派（rotate_quant 契约注释）。

## P6 AIV 核定位（逻辑核号 vs workspace 槽位）

`GetBlockIdx()` 返回**当前核类型内**的逻辑索引，与 workspace 槽位布局无关：AIC 恒为 `[0, blockDim)`；AIV 在 1:2 时为 `[0, 2*blockDim)`，1:1 时为 `[0, blockDim)`。不要把"AIC 区在前、AIV 区在后"的统一槽位编号当作硬件编号规则。

若参考框架确实用统一 workspace 槽位（AIC 区在前、AIV 区在后），偏移基址必须取 host tiling 下发的**实际参与 AIC 数** `aicBlockDim`，不得用物理核数（如 32）：

| 配比 | AIV 槽位公式 | 槽位范围（aicBlockDim=N） | AIC i 对应 AIV 槽 |
|---|---|---|---|
| 1:2 | `aicBlockDim + GetBlockIdx()` | `[N, 3N)` | `N+2i`、`N+2i+1` |
| 1:1 | `aicBlockDim + GetBlockIdx()` | `[N, 2N)` | `N+i` |

- workspace 槽位总数按 `aicBlockDim + aivBlockDim` 预留；`aicBlockDim < 物理核数`（小 shape 裁剪）时用物理核数偏移会越界。
- kernel 侧断言 `slot < slotTotal`（或由 host tiling 保证），并补小于满核数的 1:2/1:1 映射用例。
- 未采用统一槽位布局的场景，直接按 `GetBlockIdx()` 在各核类型区内寻址，不做跨类型偏移。

## P7 fixpipe / 子块

1:2 时一次 fixpipe 输出可能服务 2 个 AIV 消费者（subBlockId 0/1）；1:1 时单一消费者。检查 `Fixpipe` 参数、`subBlockId`、L0c→GM/UB 路由是否含 1:2 假设。

## P8 检查清单（每处同步代码）

- [ ] 该 flag 的生产者是 AIC 还是 AIV？1:1 下配对对象是谁？
- [ ] 该等待在 1:1 下是否多等/漏等？
- [ ] 任务起点/步长公式的 ×2 是否已按架构分支？
- [ ] workspace 槽位数是否随核数变化（槽位 = 核数 × 每核份数）？
- [ ] 槽位偏移是否按实际参与核数（非物理核数）计算，且小于满核数时不越界？
- [ ] UT 是否覆盖 920 分支的核数与同步路径，以及小于满核数的 1:2/1:1 槽位映射？
