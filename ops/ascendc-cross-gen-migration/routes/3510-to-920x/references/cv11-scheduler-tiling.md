# 参考资料：调度器与 tiling 数据的架构差异

Stage 2 涉及调度器选择、tiling 字段、host 决策时必读。950 与 960 的 matmul 类算子常用不同调度器，核型切换往往伴随调度参数变化。

## S1 调度器家族与架构绑定

| 调度器 | 3510(950) | 9201/9202(960) | 证据 |
|---|---|---|---|
| Blaze StreamK | 使用（不消费 `usedCoreNum`） | 不使用 | quant_batch_matmul_v3_tiling_data.h:172 "DAV_9201/9202 CMCT StreamK scheduler使用；3510 Blaze StreamK不消费该字段" |
| CMCT StreamK | 不使用 | 使用（消费 `usedCoreNum`） | 同上 |
| ASW（自适应滑窗） | window=4（常量） | window=GetAswWindowLen(npuArch, aicNum) | quant_batch_matmul_v3_tiling_data.h:91-93 |
| resplit controller | MxA8W4 使用 | 不使用（换 ASW 分支） | grouped_matmul_swiglu_quant_v2_apt.cpp:35 "3510 MxA8W4 uses the resplit controller; 9201/9202 uses the ASW branch" |

## S2 host 计算替代 kernel 判架构（推荐模式）

kernel 侧 `__NPU_ARCH__` 推导改为 host 计算后经 tiling data 下发（quant_batch_matmul_v3 样板）：

```cpp
// ASW block scheduler window length (non-DAV_9201/9202: 4; DAV_9201/9202: derived from the AI core
// count), computed by tiling via GetAswWindowLen(npuArch, aicNum) and delivered to the kernel,
// replacing the kernel-side __NPU_ARCH__ based WINDOW_LEN derivation
```

规则：架构相关的调度参数（window、核数、比例）由 host 依 `npuArch/aicNum` 计算写入 tiling data，kernel 只消费字段——新增架构时 kernel 不再改。

## S3 常见架构分支字段

| 字段 | 950 | 960 | 说明 |
|---|---|---|---|
| `aivNumRatio` | 2 | 1 | 同步 flag 路由与 fixpipe subBlockId 路由（rotate_quant） |
| `usedCoreNum` | 不消费 | CMCT StreamK 消费 | StreamK 实际用核数 |
| ASW window | 4 | GetAswWindowLen(npuArch, aicNum) | ASW 滑窗长度 |
| `l0BufferDiv` | DOUBLE_BUFFER | 1 | L0 缓冲分路 |

## S4 host tiling 分支样板

matmul_all_reduce_tiling_base.cpp 的 host 分支（供检索）：
- `:298 if (npuArch_ == Ops::Base::DAV_9201) { ... "TileCnt enter 9201 branch." }` — tile 计数分支
- `:472 GetCoreNumAic()` — 核数获取
- `:503 if (npuArch_ == DAV_3510 || npuArch_ == DAV_9201)` — 部分策略 950/960 共用
- `:829 (npuArch_ == DAV_9201) { // A6与950一致，校验commQuantScale }` — 部分 950 行为 960 直接复用

注意：**不是所有 host 差异都由 CV 配比引起**。先确认该分支与核数/配对/调度相关才纳入本专项，纯能力差异（dtype 支持、commQuantScale 校验）走 3510-to-920x 主路线。

mc2 算子常见的非本专项 920 分支（识别后转主路线，勿在本包实施）：
- 通信组网差异：matmul_reduce_scatter_v2 的 `reduce_scatter_comm_algo_table.cpp:116,152`（"A6(DAV_9201) 的 CCU 通信不区分 ReduceScatter/AlltoAll，统一使用 sole[mesh]；组网仅允许单层纯 fullmesh 1D"，且**仅 960dt 进组网白名单**）
- 平台门控：allto_all_matmul_tiling_base.cpp:172 `npuArch != DAV_3510 && npuArch != DAV_9201` 类校验

## S5 workspace 与数据约定差异

调度器切换（Blaze→CMCT）常伴随 workspace 约定差异，需在 920 分支显式保持约定（rotate_quant.cpp:47-48 样板注释 "Preserve the upstream CMCT workspace convention on DAV_9201/9202"）。核对 workspace 布局、对齐、槽位在两架构下分别成立。

## S6 920 能力裁剪与扩展

920 分支常伴随模板空间收窄，须同步裁剪：
- grouped_matmul non_quant：920 只支持无激活组合（见 cv11-adaptation-patterns.md Pattern C）
- rotate_quant：`DT_HIFLOAT4` 仅 920 系支持，3510 分支显式拒绝（rotate_quant_tiling.cpp:407）
- mat_mul_v3：920 分支启用 `MAT_MUL_STREAM_K / MAT_MUL_SK_SPLIT_K` 模型（mat_mul_tiling_key.h:71-79），3510 分支不含

## S7 二进制与配置

1. `op_host/config/ascend960dt/`、`op_host/config/ascend960pr/`：simplified_key.ini + binary.json（mhc_pre_sinkhorn 样板）。Pattern B 宏映射不改 tilingKey 时，配置通常可复用 ascend950 条目核对后复制。
2. `*_tiling_arch92.cpp` / `op_host/arch92/`：Pattern D 需要独立 host tiling 类（如 `MhcPreSinkhornBackward960Tiling`）与 `REGISTER_TILING_DEFAULT(MhcPreSinkhornBackward960TilingData)`。
3. UT：`tests/ut/op_host/arch35/test_*.cpp` 中按 npuArch 参数化补 920 用例（rotate_quant UT 样板）。
