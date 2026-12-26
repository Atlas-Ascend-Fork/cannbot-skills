# 迁移专属故障模式

> 按"现象 → 根因 → 处置"组织。阶段 3/4/5 出错时先查这里，再查 `ascendc-runtime-debug` / `ascendc-precision-debug` / `ascendc-crash-debug`。

## 1. 编译期

| 现象 | 根因 | 处置 |
|---|---|---|
| `__VEC_SCOPE__`/`RegTensor`/`MicroAPI` 未定义 | 残留 RegBase 代码进入 arch22 编译 | 按 `api-migration-recipes.md` §2 重写，不是加 include |
| `FixpipeParamsArch3510` 未声明 | A5 Fixpipe 结构体残留 | 改 `FixpipeParamsV220`，字段逐项重算 |
| `CrossCoreSetFlag<4,...>` 模板失败 | 模式 4 仅 A5 | 改模式 2 或普通事件 |
| 大量 `undefined reference` 指向 arch35 | CMake/`SUPPORT_TILING_DIR`/include 路径残留 | 全仓 `grep arch35`，改目录与 CMake |
| `DT_FLOAT8_*`/`hifloat8` 未定义 | A2 ge 枚举/头文件无该 dtype | 按 dtype 决策去掉或替换；同步改 kernel 模板 |
| 编译通过但运行"算子未注册" | `AddConfig` 字符串 ≠ `--soc`；config 目录缺失 | 三处对齐：`--soc`、`AddConfig`、`config/<soc>` |
| 模板实例化爆炸导致 OOM | A5 的 dtype 组合仍全开 | 先按 A2 支持的 dtype 收敛列表再编 |

## 2. 运行期

| 现象 | 根因 | 处置 |
|---|---|---|
| `UB out-of-range`（507035 / error 340） | tile 仍按 A5 预算；40KB SIMT 预留未删；buffer 峰值算错 | `a2_ub_budget.py` 重算；删 40KB 预留；按峰值申请 |
| L0C 溢出 | `baseM×baseN` 按 A5 的 256KB L0C 设计 | 减半 base 块或分段 Fixpipe（A2 L0C 128KB） |
| 结果整体错位 / 数值乱 | L0A 分形 NZ→ZZ 未重算；`LoadData` 参数照抄 | 用 16×16 最小矩阵打通，逐参数核对 |
| 结果部分行/块错 | L0C→UB 直通改为 GM 中转后，workspace 大小或偏移没改 | 检查 `GetWorkspaceSizes`、每 tile 偏移、`DataCopy` 长度 |
| 发射后无返回 | 可能涉及异步报错、队列、事件、核间等待或访存 | 按 [分段定位](#hang) 先确定最后完成的步骤 |
| AIC 核 `Fixpipe` 后 `WaitFlag<FIX_S>` 等标量等待永久挂死 | A2 `TPipe::Init()` 预占 `HardEvent::M_MTE1` `EVENT_ID0..2`，用户硬编码同编号导致三流水环形死锁 | 改用 `pipe.AllocEventID<HardEvent::M_MTE1>()` 动态分配并 `ReleaseEventID`（见 [device-lifetimes.md](device-lifetimes.md)） |
| 偶发错误（重复跑不一致） | 竞争、workspace 复用未同步、跨核顺序假设；或并发跨核原子累加 1-ULP 顺序波动 | 重复执行定位；加必要同步；若为多核原子累加导致容差内非 bitwise 波动，在验证矩阵区分冲突索引与确定性指纹用例 |
| `MTE3` 重写 GM 后标量读取到旧值 / 跨段归并错乱 | A2 标量数据 Cache 不自动失效，仅靠 `WaitFlag<HardEvent::MTE3_S>` 不保证标量可见性（[DCCI 探针](probes/dcci_scalar_read_probe.asc) 实测 40 AIV × 64 轮脏读 **`161,280 / 163,840`**，加 DCCI 后 **`0 / 163,840`**） | 每次 `MTE3` 写 GM 后、标量 `GetValue` 读取前显式执行 `DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>` |
| 大 `K` / 大分段下触发 `VEC invalid` 或跨段排序乱序 | 触碰 `MrgSort` 单路长度硬限 `4095` 或 `Extract` `repeat ≤ 255` 上限 | 超过 `4095` 须切段做 4-list 分段归并；`Extract` 按 `≤ 255` repeat 分块发射，前置微探针验证边界 |
| 等值/零分场景索引顺序与标杆不一致，或变长多布局越界 | ① 负权乘零产生 `-0.0` 及归并比较 `<` vs `<=` 破坏“等值取较小索引”；② 混合布局下误把逐 batch 长度当累积前缀 | ① 统一 tie 归并优先级并加全等/负零专项用例；② 逐布局核对 `actual_seq` 是累积前缀还是逐 batch 长度，先对齐官方容差与比对规则再跑全量 |
| 精度大范围偏差 | Cast 舍入/饱和映射错；尾块越界；索引错误 | 最小 shape 二分；打印中间张量比对 |
| 仅在 subnormal 域偏差 | A5 FTZ 规避（eps/algo）未删干净，或删了但用例没覆盖 | 检查残留 `PRECISION_*`/eps；补 subnormal 用例 |
| 特定 dtype 输出全 0 | dtype 迁移时转换缺失（如 fp8 当 bf16 读） | 补显式转换；禁止 reinterpret |
| 改了代码但行为完全不变 / 特性开关无效 | 公共 torch API 回退到内置算子，custom 包未被调用 | 核对绑定、实际加载路径与分发日志（`verification-harness.md`） |
| 文档/静态扫描说“A2 不支持”，实际直调能跑通 | 文档版本差异、目录名误导（`arch35`/`arc35`）、扫描只看了目录 | 先构建 + 直调验证缺口（`stage_1` Step 1.0）；能跑就改做性能/边界任务，不要按迁移做 |
| 直调报 dtype 不符（如 `DT_INT32 should be DT_UINT64`） | ACL dtype 枚举写错（INT64=9、UINT64=10、BF16=27） | 按 `verification-harness.md` 的枚举表核对，别按常见枚举猜 |
| 结果整体错乱但不报错 | 辅助张量 dtype 与文档不符 | 逐项核对 dtype/shape，用最小 case 对齐 CPU 参考 |
| 仓库 pytest 跑不起来（缺 pytest/pandas/openpyxl/tensorflow） | 离线环境依赖不全 | 按实际依赖补齐同平台兼容包，使用真实 dtype。独立端诊断不能替代框架验收 |
| 反复编译未改动文件 | 构建入口默认清理、配置变化、共享依赖变化 | 查 [增量契约](build-and-config.md#build-retry)，核对实际命令与重编日志 |
| 性能远低于预期（一倍以上） | 单核启动/负载不均；多绕一次 GM（冗余小 Cube）；停留在 `S=1/2` 逐块同步；未开 Fixpipe `reluEn`/直写；循环内逐行调 Level-2 `ReduceSum/ReduceMax` 或 `PipeBarrier`/`V_S`；确定性路径每 task `SyncAll` + 全工作区清零；稀疏逐行 512B DMA；超 L2 原子写未切遍历序 | 按 `performance-tuning-a2.md` §4.1（6 分支决策树）、§7.1–§7.7 先跑秒级微探针定上限，再做 ≥2–4 轮结构级单变量 A/B |
| 确定性模式下重复运行出现 1-ULP 抖动或哈希漂移 | DAV_2201 同核在飞 MTE3 FP32 原子加会被硬件重排；或 `--cce-auto-sync=off` 下同 `PIPE_V` 缺 `PipeBarrier<PIPE_V>()` / UB 覆写缺 `MTE3_MTE2` | 确定性原子累加改用每核私有槽按 batch 末固定序归并或可交换 `int32` 定点原子累加（§7.4）；补齐 `PIPE_V` 屏障与 `MTE3_MTE2` 等待 |
| `DumpGmZero` / 零初始化后输出局部残留脏值 | 非 32B 对齐偏移触发静默漏清零 | 保证零初始化起点偏移与分区长度严格 32B 对齐，清零前后补齐 MTE3 同步 |
| `bisheng` / `ccec` 编译报 `'cstdint' / 'cstdlib' file not found` | 宿主存在残缺的高版本 GCC 目录（如空 GCC-12 目录）被编译器优先选中，而完整头文件在低版本 GCC 目录 | 阶段 0 先跑 `preflight_env.py` 自检，按提示导出 `CPATH=/usr/include/c++/<ver>:/usr/include/aarch64-linux-gnu/c++/<ver>` |
| 同一物理机并发跑多个独立 `unshare -r -m` 沙箱报 `EL0020 / -8020 / EBUSY` | Ascend `davinci` 驱动禁止不同挂载命名空间容器并发持有同宿主机设备句柄 | 同机多卡并发隔离任务须共享同一个挂载命名空间，仅以 `ASCEND_RT_VISIBLE_DEVICES` 隔离独占物理卡 |
| 修改 `TILING_DATA_FIELD_DEF` 或手跑 `asc_opc` 后增量编译仍运行旧二进制或报死锁 | 缺 `ASCEND_CUSTOM_OPP_PATH` 手跑 `asc_opc` 会留下错误 tiling 结构与 `compile_stop.flag`；AIC/AIV 遍历序未使用同一 tiling 字段导致 slot 错位 | 一律走 `build_target.sh first/retry` 清理 `autogen`/`*.done`/`compile_stop.flag`；任何遍历序切换由同一 tiling 字段同步驱动 AIC 与 AIV |
| 偶发 `0x800000: MTE accesses an invalid GM address` 或复用 UB 后精度间歇性崩坏 | DAV_2201 上 `PIPE_S/MTE2/V/MTE3` 完全独立，`WaitFlag<V_MTE3>` / `WaitFlag<MTE3_V>` **不会**阻塞 `PIPE_MTE2`；别名复用的 UB（如索引区与浮点临时区重叠）在缺 `V_MTE2` / `MTE3_MTE2` 时被在飞 `PIPE_V` 踩脏 | 任何 `PIPE_V→PIPE_MTE2` 或 `PIPE_MTE3→PIPE_MTE2` 的 UB 复用边界必须显式配对 `SetFlag/WaitFlag<V_MTE2>` 与 `<MTE3_MTE2>`；索引 UB 优先分配独立非别名切片 |
| 核函数运行报非法指令异常 `0x10` | 在 DAV_2201 核内调用了 `PipeBarrier<PIPE_S>()` | DAV_2201 不支持 `PIPE_S` 硬件屏障，严禁调用 `PipeBarrier<PIPE_S>()`（标量有序，跨管线改用 `S_MTE2`/`S_MTE3`/`S_V`/`V_S` 事件）；可用 `scan_a2_perf_antipatterns.py` `A2-PERF-08` 静态拦截 |
| 给设备辅助函数加 `__attribute__((noinline))` 后核函数永久卡死 | DAV_2201 CCE 编译器在跨 `noinline` 边界传递局部 `TBuf` 或 `CrossCore*Flag` 时易生成异常同步/指令 | 禁止对持有 `TBuf` 或调用 `CrossCore*Flag` 的函数使用 `noinline`；缩减热循环 I-Cache 体积改用精简单循环与 `if constexpr` |
| 大幅值输入（`dist='large'`）精度超标（~`1e-2`），常规输入正常 | DAV_2201 硬件 `Reciprocal<float>` 仅约 10-bit 精度；或高动态范围中间结果先 `Cast` 为 FP16 再乘小缩放因子触发饱和/精度损失 | `Reciprocal<float>` 后补 1 步 Newton-Raphson（`y = y * (2.0f - x * y)`）恢复 24-bit FP32 精度；缩放 `Muls` 放在 FP16 `Cast` 之前 |

<a id="hang"></a>

### 2.1 发射后无返回的分段定位

**先区分超时和根因**。在目标 Linux 环境用 `timeout 1s sleep 3` 校准，立即读取 `$?`，预期为 124。它只验证计时器。真实任务按 [阶段 3 的探针](../stages/stage_3_build.md) 分开记录构建、安装、运行的退出码。同一条命令里串联多步时不能把最后的 124 归到编译器或 kernel。

| 最后完成的位置 | 下一项检查 |
|---|---|
| 未完成加载或工作区申请 | 核对目标包、动态库、接口参数、tiling 返回码与日志 |
| 发射未返回 | 区分首次编译、host 计算、运行时调用，先定位耗时区间 |
| 发射返回，流同步未完成 | 收集运行时错误与设备日志，确认前一任务已退出和设备可用，再按下表缩小区间 |
| 同步已完成 | 检查读回、输出视图和标杆耗时，按精度失败分诊 |

固定包摘要、种子和分支。在合法范围内对照单块与多块、整块与尾块。先用已有日志，必要时对完整的搬入、计算、写回区间逐段打点。每次只改变一个条件，记录最后完成的位置和首个未完成的位置。不要让部分核提前退出仍需全员参与的同步，也不要截断成对事件。

| 核查对象 | 对照依据和判据 |
|---|---|
| 事件 | 列出事件类型、ID 来源、生产与等待位置、每次循环的次数和释放点。核查跳过分支、双缓冲首尾、固定编号与高阶 API 内部分配是否重叠。只发现编号相同不足以判冲突 |
| 流水与核间同步 | 按 [同步改写配方](api-migration-recipes.md) 核对依赖方向。分别检查同流水保序、跨流水 Set/Wait、跨核参与者集合和迭代次数。不能靠插入全局屏障证明问题已修复 |
| 队列和内存 | 逐步核算未释放块数、申请容量、workspace 字节区间、尾块有效长度和循环步长，检查空任务分支是否漏释放或跳过通知 |

核实事件来源时，在项目和本机 CANN 头文件中定位实际调用与实现，按版本核对，禁止猜测预留 ID。

```bash
grep -rnE 'SetFlag|WaitFlag|FetchEventID|ReleaseEventID|AllocTensor|FreeTensor|SyncAll' "${OP_DIR}/op_kernel"
```

若分段打点改变了时序，结果仅作为线索。删除调试宏与提前返回，重建并验证原失败例、相邻边界和完整回归。没有对照证据时把事件冲突等保留为待证假设。

## 3. 流程性坑（最常导致返工）

| 坑 | 后果 | 正确做法 |
|---|---|---|
| 把 `arch35/` 改名成 `arch22/` | 目录名说谎，后续维护者误判 | 内容重写后再建目录 |
| 把 SIMT 函数体注释掉留空 | 功能静默缺失，精度测试可能"通过"（输出未写） | 明确 SIMD/AICPU/不支持三选一 |
| 保留 `#if __NPU_ARCH__ == 3510` 死分支 | 死代码腐化，误导后续读者 | 删除；确需跨代则改成两端都可编 |
| 直接复制 `config/ascend950/` 到 `ascend910b/` | 字段（dtype/format/key）与 A2 不匹配 | 从 A2 现有算子复制再改 |
| 看平均值或按最忙流水选门槛 | 掩盖慢项、误判重叠流水 | 逐例复算同机加速比与 MFU，或用源端关键路径确定硬件比值 |
| 只看编译通过就进入性能 | 精度未过的性能数据无意义 | 先 GATE-4 |
| 为"让测试过"放宽阈值/删用例 | 交付即埋雷 | 根因分析；条件接受需用户签字 |
| 忽略尾核/尾块 | 大数据量下偶发越界或结果错 | 专门设计非整除 shape 用例 |
| 把 workspace 当 UB 用 | 性能幻觉（实际走 GM） | 区分 UB/workspace，按 `TPosition` 确认 |
| 同一轮改多处再测 | 无法归因 | 一次一改，A/B 记录 |
| 反复 `rm -rf build` / 每改一行就重建 | 构建次数翻倍，耗时明显超过裸 agent | 批量改完再构建；S 类 ≤3 次、M 类 ≤6 次；只有切换 arch 或缓存损坏才清理 |
| 绕过 `build_target.sh retry` 直调 `build.sh --incremental` | Make 规则无头文件依赖，静默跳过复制与重编导致反复测旧核 | 一律走 `build_target.sh retry`（自动清理删改头文件与 `op_host` 过期 `autogen/gen`，见 [build-and-config.md](build-and-config.md) §2.2） |
| 简单算子直接复用 A5 通用 kernel 类 | 功能对但核时比专用实现慢 20%–30% | 简单搬运/scatter 类优先写专用 arch22 kernel；用 msprof 核时对比后再定 |
| 改共享 tiling/头文件触发另一 soc 全量重编 | 日志出现大量 ascend950 的 `opc.py`，会话被拖到超时 | 改动限制在目标 soc 专属文件；或接受代价但保留 A2 包先评测 |
| 新建 arch22 文件但只 include 通用类 | 形式上有专用 kernel，核时与通用路径相同甚至更慢 | 专用文件内必须自己写搬运/计算主循环；验收以核时为准 |
| 小拷贝用 TQue 双缓冲/批量预取 | 每 token 固定开销大，2KB 拷贝反而比单 TBuf 慢 30%+ | 小 token 用单 TBuf + DataCopyPad + PipeBarrier |
| 用户磁盘配额满 | 编译报 `Disk quota exceeded`/`No space left`，被误判为代码问题 | 构建前 `quota -s`，清理旧 build 或 TMPDIR 指到 /tmp |
| 简单算子复用大 tiling 结构/入口 | 同一算法实测 11.0 µs vs 专用小结构 8.9–9.7 µs | A2 定义小的专用 tiling 结构 + 独立 kernel 入口，只读少量字段 |
| 用 `sleep 90–180` 轮询后台构建 | 单次工具调用就是 1–3 min，累计可占会话 80% 时间 | 前台构建 + timeout；或后台构建后先做别的，用 pgrep 查一次 |
| 全盘 `find /` / 全盘 grep | 单条命令可达 2 min，且输出大 | 限定仓库/安装目录并加 -maxdepth、| head |
| 队列分配后无进展 | 常驻张量占用槽位或某分支未释放 | 对照实际分配块数与生命周期，检查每条控制流 |
| 手工在 gen 目录调 opc.py/bisheng | `cstdint not found` / `libplatform.so` 找不到 | 统一用 build.sh；先 source set_env、带 CPLUS_INCLUDE_PATH/LD_LIBRARY_PATH |
| 构建无关算子 | 额外耗时、占用配额 | 仅保留主算子和必要伴随算子 |
| 构建被 kill（Error 137）后反复 clean 重试 | 每次仍 OOM，浪费时间 | 先降 -j、错开其他构建会话，再重试 |
| 缺目标 tiling 注册 | 打包成功但缺目标 kernel | 对照目标仓检查 tiling、入口、AddConfig 和打包范围 |
| 两个架构共用输出目录 | 安装时可能选错包 | 分开构建、安装与回归，校验摘要和实际加载路径 |
| 设备代码调用 `expf/sqrtf` 等 libm 标量函数 | 编译报未声明，或链接报 `undefined symbol: expf` | 改用 AscendC::Exp/Sqrt/Log 单元素向量指令 |
| 工具链坏了还反复重跑 build.sh | 每次同错，浪费时间 | 构建前先编译空文件自检 cc/c++，先修环境 |
| 把一个 LocalTensor 切成多个 8 元素标量小平面做 SetValue/GetValue | 数据通路对、标量加权通路（h）全错，难定位 | 每个标量独立 TBuf，平面 ≥64 float，按 S_V/V_S 顺序 |
| 多输出只测主结果 | 辅助结果可能单独失败 | 按接口逐项核对，记录每项误差与失败输入 |
| 反向算子以 `getws/run=0` 当精度通过 | 反向梯度输出可能全错但接口正常返回 | 必须跑仓库 pytest 或梯度 golden 比对（反向算子实测） |
| 反向输出偏差 | 归约口径或中间量语义错误 | 对照前向定义、布局和缩放逐项检查，分离输入误差与反传误差 |
| 只迁移主算子、漏掉伴随 metadata op | 运行期报 `aclnnXxxMetadata ... not found`，主算子无法调用 | 构建前 grep 伴随接口，`--ops=<op>,<op>_metadata` 一起构建并验证符号 |
| 直接平移计算模板 | 可能引入额外同步、访存或低利用率 | 按阶段 5 采集瓶颈证据后决定是否调整流水 |
| 对离散/跨步索引做 2D strided DMA（`stride>1`）或过细拆块（`blockCount=8`） | 910B3 实测 2D 跨步慢 `~2×`、256B 拆块单行开销涨 `~2.7×` | 仅对 `stride==1` 长段（AIV `≥4` / AIC `≥8`）合并；随机行用整行或 `≥512B` 直搬 |
| AIV 循环内写 `DataCopy→SetFlag→WaitFlag→Compute` 假双缓冲 | `MTE2` 与 `PIPE_V` 100% 串行，双缓冲形同虚设 | 在独立向量运算前预取首块 `0`，循环内消费 `bi` 前预取 `bi^1` |
| `SetFlag<MTE2_V>` 放 `for` 外而 `WaitFlag<MTE2_V>` 留 `for` 内无匹配 `SetFlag` | `bisheng` 静态同步保守插屏障，内存吞吐退化 `1.3×–2.3×` | 保持循环内外 `SetFlag/WaitFlag` 完整配对，单遍场景直接消除循环 |
| 互斥 tiling key 用运行期 `if` 且热路径含 `WEAK`/`noinline` | `mix_aiv/mix_aic` 撑爆 16KB I-Cache，`aiv_icm` 达 1%–5% | 互斥路径用编译期 `if constexpr` 裁剪，并用 `readelf -sW` 确认 `WEAK FUNC == 0` |
