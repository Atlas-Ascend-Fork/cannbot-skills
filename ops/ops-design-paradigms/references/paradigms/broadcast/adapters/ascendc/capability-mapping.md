# Broadcast 范式 AscendC 能力映射

> **层级**：AscendC 语言适配层。对 [../../generic/capability-contract.md](../../generic/capability-contract.md) 中全部能力谓词给出 AscendC 真值与 API 实体。

## 1 谓词真值表

| 谓词 | AscendC 真值 | API 实体 / 规则文档 |
|------|------|------|
| `CAP_BROADCAST_IN_TRANSFER` | **true** | NDDMA `DataCopy<T, ND, cfg>`，B 轴 `srcStride=0` 原地重读；规则见 [common/nddma-rules.md](../../../common/nddma-rules.md) |
| `CAP_REG_CHAIN_FUSION` | **true** | `asc_vf_call` + RegBase（`Reg::Mul→Reg::Sub→Reg::Add` 链式中间值留 VF 寄存器）；规则见 [common/vf-programming-rules.md](../../../common/vf-programming-rules.md) |
| `CAP_FUSED_ARITH` | `MulAddDst, FusedMulAdd, AddRelu, SubRelu, FusedMulAddRelu, MulCast` | 一条指令完成两步，dst 就地覆写省 1 个中间 buffer；存在性以 [API 白名单](../../../../knowledge/api/regbase_api_whitelist.md)为准 |
| `ALIGN_GRANULARITY` | **32 字节** | `ONE_BLK_SIZE = 32`；`perBufBytes = ((UB - reservedBytes) / N_slots) & ~31` |
| `TRANSFER_MAX_DIMS` | **5** | NDDMA `dim ∈ [1, 5]`；超出的维度走 outer iters 逐段搬运（见 [kernel-helpers.md](kernel-helpers.md) §3） |
| `FUSION_CHAIN_MAX_LEN` | **7（项目复核阈值，非硬件上限）** | 静态指令口径与超阈证据要求见 [统一规则](../../../common/vf-split-fusion-rules.md)；不自动增加 VF 调用 |
| `CONVERT_BREAKS_CHAIN` | **true（当前独立转换模板）** | 独立 Cast 落 UB，前后断链；经验证改为链内 Reg::Cast 时按 [Cast 转换与物化](../../../common/vf-split-fusion-rules.md#cast-转换与物化) 重新判定，不能仅凭 API 名改为 false |
| `CONVERT_INPLACE` | **false（当前独立 b16↔fp32 转换模板）** | 物化路径保留不重叠的源/目标空间；不用于判定是否物化，不意味着纯寄存器转换要加槽，见 [Cast 转换与物化](../../../common/vf-split-fusion-rules.md#cast-转换与物化) |
| `COMPUTE_PRECISION` | **FP32（4 字节）** | VF 函数始终以 `<float>` 实例化；`perBufElems = perBufBytes / 4` |
| `BUFFER_MODEL` | **TBuf 显式单缓冲**（禁 TQue） | Broadcast 算子一律 TBuf 管理 UB，禁止 TQue 和裸指针 |
| `SYNC_PRIMITIVE` | `AscendC::Mutex::Lock<PIPE_XXX>(mutexId)` / `Unlock<PIPE_XXX>(mutexId)` 成对使用；`mutexId` 经 `AscendC::AllocMutexID()` 获取、`ReleaseMutexID()` 释放，不可硬编码；同一 kernel 禁止与 SetFlag/WaitFlag 混用 | [kernel-template.md](kernel-template.md) §7.1 |
| `EXEC_UNITS` | MTE2（搬入）/ V（计算）/ MTE3（搬出） | Mutex 临界区按 `PIPE_MTE2` / `PIPE_V` / `PIPE_MTE3` 选择 |

## 2 通用术语 → AscendC 实体对照

| 通用层术语 | AscendC 实体 |
|------|------|
| 片上 buffer / 片上容量 | UB / `GetCoreMemSize(CoreMemType::UB)` |
| 搬入（随路广播） | NDDMA `DataCopy<T, ND, cfg>`（B 轴 srcStride=0） |
| 搬出 | `DataCopyPad`（`blockLen = count × sizeof(T)`） |
| 寄存器链融合 | VF 寄存器链（`asc_vf_call` + `LoadAlign`/`StoreAlign`） |
| 硬件融合指令 | `MulAddDst` 等（`CAP_FUSED_ARITH` 表） |
| 精度转换 | `Cast(dst, src, roundMode, count)`，第 4 参数不可省略 |
| 单缓冲管理 | `TBuf<TPosition::VECCALC>` + `pipe_.InitBuffer` |
| 正向/反向同步 | `Mutex::Lock/Unlock`（`PIPE_MTE2` / `PIPE_V` / `PIPE_MTE3` 临界区） |
| 编译期特化（RANK 分档） | `ASCENDC_TPL_*` 模板参数（禁 `TILING_KEY_IS`） |
| dtype 注入 | `DTYPE_IN0` 编译宏（不进 TilingKey） |

## 3 关键语言级附加约束

1. 所有 API 可用性判定的唯一入口是 [API 白名单](../../../../knowledge/api/regbase_api_whitelist.md)；不得把"待验证"写成"已验证"
2. 交叉编译器限制：宏参数里不能有 `<>`（用 `using` 别名）；`reinterpret_cast` 跨地址空间禁用——详见 [pitfalls.md](pitfalls.md)
3. 平台参数（coreNum/ubSize/blockSize 等）严禁写死，必须通过接口获取并做零值守卫
