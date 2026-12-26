# 单核临时区复用与批量指令

出现多轮才错、部分长度错、可选输出改变另一输出、设备同步异常或标量开销高时，先选相符的对照。只读一遍单次结果不能证明安全。下列数据仅支持列出的微测，不能当作整算子性能。

## 改变块宽前逐缓冲区查容量

先核对每个视图，再算整个 UB。任一运行时分支都应满足 `起始字节偏移 + 最后一行起点偏移 + 实际写入字节数 ≤ 该视图容量`。复杂步长按最大访问位置计算，不能只看有效元素总数。改了块宽或计算类型时同时检查所有累加区、转换区、尾部填充与临时区。多份队列的总容量不能充当单份可用字节数。

[源码扫描器](../scripts/local_capacity.py)查同文件内形如 InitBuffer 常量字节数、Get 显式类型、向量指令按元素数直接写入的路径。构建前输出 `local-capacity.jsonl`。动态计数默认列出每个视图的元素上限。把独立推导的每个动态表达式最大值写入 JSON 字典，例如 `{"width":97}`，运行 `python3 scripts/local_capacity.py src --counts counts.json --strict`。严格模式在无匹配、有未解计数或已知越界时返回非零。构建时可导出 `MIGRATION_LOCAL_COUNTS` 指向该文件，已知越界将阻断编译。未提供上限时扫描结果仅作提示。它不解析 C++ 作用域、宏、动态分配、切片、间接别名、复杂重载或跨文件访问，无命中不表示安全。

[单 AIV 探针](probes/slice_probe.asc) 在物理容量充足的 UB 内从偏移 32 个 float 起写入，每次读回 1024 个元素。对同一次调用分别检查固定 384 B 和按实际字节数向上对齐至 32 B 的逻辑边界。各长度重复 10 次，有效值和前缀都正确。表内给出每次调用被改写的哨兵元素数。

| 写入元素数 | 固定 384 B 改写数 | 动态容量 B | 动态改写数 |
|---:|---:|---:|---:|
| 96 | 0 | 384 | 0 |
| 97 | 1 | 416 | 0 |
| 127 | 31 | 512 | 0 |
| 160 | 64 | 640 | 0 |
| 192 | 96 | 768 | 0 |
| 224 | 128 | 896 | 0 |

其余 7 种长度为 31、32、33、63、64、65、95，均未改变哨兵。固定容量下有 5 种长度越过逻辑边界，共 50/130 次，动态容量下为 0/130。仅检查有效值会漏掉这些越界。探针没有写出物理分配范围。

## 连续初始化和搬出

两个 GM 目标互不重叠也可能共用 UB 临时区。CANN 9.2.0 的 `init_global_memory_v220_impl.h` 从栈取得临时区，Duplicate 之后等待 V → MTE3，再 DataCopyPad，末尾为同流水的 MTE3 屏障。**若随即写同一临时区，要验证反向的 MTE3 → V 依赖**。从已完成的搬出发事件，在后一次覆盖之前等待。不要靠在同一流水上多加屏障来保护不同流水。

[探针](probes/stack_fill.asc) 先把 int32 各元素初始化为 −1（0xffffffff），再给不重叠的 uint16 区写入 `0x1234`、`0xfc00` 或 `0xff80`。长度 32、64、128、512、4096，三模式轮换，各组合 30 次，逐元素检查。对其他使用栈空间的 API 也先查本机实现，不直接外推。

| 模式 | 首输出错误调用 | 次输出或哨兵错误 |
|---|---:|---:|
| 0 连续调用 | 449/450 | 0/450 |
| 1 在两次调用间用 MTE3_V 事件 | 0/450 | 0/450 |
| 2 只初始化第一个目标 | 0/450 | 0/450 |

连续调用组按上述长度分别有 90、90、89、90、90 次出错，每种长度共 90 次。434496 个错元素全部命中第二常量的重复位型。例如第二常量为 `0xfc00`、长度为 32 的第 0 轮，模式 0 首值变成 `0xfc00fc00`，32/32 个值错。模式 1、2 首值均为 `0xffffffff`，0/32 错。相邻输出、整块与尾部、启用与关闭额外输出须配对复测，并区分有效区、契约填充与未定义区域。

## 矩阵流水跨轮复用

[单 AIC 探针](probes/reuse_probe.asc)使用单槽，A 保持全 1，B 每轮在 +1 与 -1 间交替，K 固定 128。每次执行 12 轮，写不同 GM 段，逐元素校验 ±128，能查出读到上一轮数据的情况。M 取 16、64，N 取 128、256，B 分 1 或 2 次 LoadData。每种配置独立启动进程，最多执行 10 次，同一二进制切换依赖边。

| late | B 槽释放顺序 | 实测结果 |
|---|---|---|
| 0 | Mmad 后 M_MTE1 通知下一次装载 | 22 次完成但结果错误，6 个进程在同步时报告 507015 和 L0B 同址读写冲突 |
| 1 | 同一轮 Fixpipe 下发后由 FIX_MTE1 通知下一次装载 | 8 组全部完成，80/80 调用正确 |

下表列出一次调用的校验元素数及各配置的结果。异常指同步时的 507015，立即停止该进程，后续未执行轮次不计入分母。

| M × N | 每次元素数 | late=0，单次装载 | late=0，两次装载 | late=1，两种装载 |
|---|---:|---|---|---|
| 16 × 128 | 24576 | 首轮错 6144，随后异常 | 首轮异常 | 各 10/10 正确 |
| 16 × 256 | 49152 | 首轮异常 | 首轮异常 | 各 10/10 正确 |
| 64 × 128 | 98304 | 每次错 81920 | 每次错 81920 | 各 10/10 正确 |
| 64 × 256 | 196608 | 首轮错 163840，随后异常 | 首轮异常 | 各 10/10 正确 |

拆成两次装载也会失败。上述现象只针对探针中的事件序列，不能断言 M_MTE1 普遍失效或增大块必然出错。

当存在 M → FIX 路径且后续写回不依赖下一次装载时，可先用 late=1 建立保守对照。若要重叠，逐槽列出最后一个读者、最早覆盖者、事件编号、初次许可、末次回收，画出依赖环后再改。分开核对 MTE2 写 L1、MTE1 读 L1 和写 L0、矩阵读 L0 及 FIX 读 L0C。先保留已验证的槽数与分块，单独切换释放时机。对没有 FIX 路径的实现另按真实消费者验证。禁止照搬事件编号、在未配对路径上等待或把全流水屏障当通用修复。

## 多核生产与消费的通知频率

[混合核探针](probes/channel.asc)用 1 个 AIC、2 个 AIV 对同一份 12 轮工作只改变每次通知覆盖的块数。每轮 32×64 的输出，归约长度为 128。输入幅值随轮次改变且正负交替，两个消费者各写半块，分别加 1 和 2。逐元素检查，能识别前一轮数据、错分区和漏写。探针只验证两个消费者都有数据的情况。

- 每一组把多个互不重叠的块写入临时 GM。组内槽位按组内偏移计算，组尾在 FIX 完成数据发布后通知消费者。消费者在组首等待，在本组最后一次搬出后归还使用权。生产者覆盖下一组前等待一次，结束时回收最后一次通知。组数为向上取整，最后一组不足时仍须发送和接收。所有工作核参与次数一致，包括数据量为零但仍承担同步的路径。
- 用表列出每次发出和等待的物理核、流水、事件编号、逻辑组号与读写范围。流水内事件和跨核事件分别配对，不能互相替代。将分工、分组、槽数、预取距离拆开验证。切换同步批量后重新计算空间和峰值并发量。更大的组可能压缩重叠窗口。

| 每次通知块数 | 每方向组数 | 临时 GM | 五组中位数（µs） | 汇总（µs） |
|---:|---:|---:|---|---:|
| 1 | 12 | 8 KiB | 14.49 / 13.99 / 13.98 / 14.03 / 14.09 | 14.03 |
| 2 | 6 | 16 KiB | 12.01 / 11.98 / 11.90 / 11.94 / 11.95 | 11.95 |
| 4 | 3 | 32 KiB | 11.06 / 11.09 / 11.06 / 11.05 / 11.05 | 11.06 |
| 5 | 3 | 40 KiB | 11.27 / 11.30 / 11.25 / 11.21 / 11.27 | 11.27 |

800 条 MIX_AIC 任务按 5 轮轮换顺序采集，每组 40 次去前 10 次，取各组中位数的中位数。每次回读主机校验，全部通过。4 块比 1 块降低约 21.2% 设备耗时，计算为 `1 − 11.06 / 14.03`。增至 5 块后组数仍为 3，耗时升至 11.27 µs。没有验证其他芯片、其他形状、多生产者或某个实际算子的最优分块。

## 带索引的局部排序与归并

[单 AIV 探针](probes/merge_probe.asc)对同一批 float 数据携带原始 uint32 索引，比较 Sort32 后逐组四路归并、一次下发多组等长 MrgSort、SDK 全排序。每次都 Extract，逐元素检查降序、原始索引是排列、数值与来源一致。包含重复值，未要求相等值稳定排序。调用需要稳定次序时另设并列标杆。

| 元素数 | 归并方式 | 五组中位数（µs） | 汇总（µs） |
|---:|---|---|---:|
| 128 | 逐组 | 2.05 / 1.31 / 1.32 / 1.32 / 1.32 | 1.32 |
| 128 | 批量 | 1.32 / 1.32 / 1.31 / 1.32 / 1.32 | 1.32 |
| 128 | SDK | 1.40 / 1.34 / 1.34 / 1.34 / 1.33 | 1.34 |
| 512 | 逐组 | 1.78 / 1.76 / 1.79 / 1.78 / 1.79 | 1.78 |
| 512 | 批量 | 1.78 / 1.76 / 1.78 / 1.74 / 1.76 | 1.76 |
| 512 | SDK | 1.82 / 1.84 / 1.82 / 1.82 / 1.82 | 1.82 |
| 2048 | 逐组 | 4.10 / 4.08 / 4.08 / 4.08 / 4.08 | 4.08 |
| 2048 | 批量 | 3.96 / 3.97 / 3.98 / 3.96 / 3.98 | 3.97 |
| 2048 | SDK | 4.16 / 4.18 / 4.17 / 4.17 / 4.16 | 4.17 |

1,800 条任务耗时来自 msprof 的 Task Duration，每组 40 次去前 10 次，取 5 组中位数的中位数。每轮轮换顺序。一次下发要求同长度、相邻四路、完整层级，实测长度为 `32 × 4^k`，k 取 1、2、3。每个 float 记录占 2 个 float 槽，层间交换两个独立区，每层一次依赖屏障。短尾、非齐整层、跨块截断、不同类型和越界填充没有在此验证。优先用 SDK 正确性对照，先算 UB，确认热点后再优化。最大长度时批量相对逐组仅节省 0.11 µs。核对关键路径总调用数，避免为微小收益改动不相关的流水。

## 复核环境和命令

2026-12-14，Linux aarch64，Ascend 910B3，物理卡 2 映射为可见设备 0，CANN 9.2.0，bisheng clang 15.0.5（clang-5c68a1cb1231），dav-2201，O2，单流。矩阵和混合核探针显式关闭 auto-sync，其他探针使用默认值。SDK 初始化头文件 SHA-256 为 `2f4f586ff9e2d4d6286a54d7e65847da462a76a63894476c7990ee96e3d74575`。

在路线目录运行 `python3 references/probes/review.py`，从表中复算任务中位耗时和边界改写数。逐次采样只保存在实验目录。设备复测从已加载 SDK 的 shell 和空闲的隔离设备开始，令设备 0 对应所选卡。反例会产生设备异常，须在独占测试环境逐配置、独立进程运行，失败后核对设备状态再继续。

```bash
set -e
# 从路线根目录进入临时实验目录，避免将采集文件留在技能内。
src="$PWD/references/probes"
cd "$(mktemp -d)"
for p in stack_fill merge_probe reuse_probe channel slice_probe; do
    extra=()
    if [[ $p == reuse_probe || $p == channel ]]; then extra+=(--cce-auto-sync=off); fi
    bisheng --npu-arch=dav-2201 "${extra[@]}" -xasc -O2 -std=c++17 "$src/$p.asc" -o "$p" \
      -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
done
./stack_fill > stack-fill.csv
./slice_probe 0 > slice.csv
./channel 0 > channel-order.log
msprof --application="./channel 0" --task-time=on --aic-metrics=PipeUtilization --output=./channel-profile
./merge_probe 0 > order.log
msprof --application="./merge_probe 0" --task-time=on --aic-metrics=PipeUtilization --output=./profile
# 设备、M、N、分段数、late。先测正例。修改最后一项为 0 可复核反例。
timeout -k 5s 35 ./reuse_probe 0 64 128 1 1
```

按 order.log 中的轮次、长度、模式顺序将 op_summary 的 merge_probe 任务每 40 条分为一组。矩阵输出逐行包含 M、N、分段数、试次、校验元素数和错误数，同时检查退出码及标准错误，不能仅凭正常退出判断正确。

## 高阶 API 隐式标量写与 `--cce-auto-sync=off` 下的 V→S 冒险

关闭编译器自动同步（`--cce-auto-sync=off`）时，不仅手写 `SetValue`/`GetValue` 需要 `V_S` 与 `S_V`，部分 AscendC 高阶 API 内部会在 `PIPE_S` 写入首块种子再由 `PIPE_V` 展开（例如 `ArithProgression`），且不同长度分支的内部同步可能不对称：CANN 9.3.0 的 `arithprogression_common_impl.h` 在 `count <= BLOCK_NUM` 分支插入了前置 `V_S` 与后置 `S_V`，但在 `count > BLOCK_NUM` 分支仅含后置 `S_V` 而**省略了前置 `V_S`**。当目标 UB 缓冲在循环或连续调用中被前序 `PIPE_V` 指令读写复用时，后续隐式 `PIPE_S` 种子写入会与前序 `PIPE_V` 竞争，破坏首 32 B 并随向量展开扩散到整段；事后追加 `PipeBarrier<PIPE_V>()` 无法消除跨流水竞争，必须在调用**之前**显式插入 `SetFlag<HardEvent::V_S>` + `WaitFlag<HardEvent::V_S>`。

[单 AIV 探针](probes/implicit_pipe_s_race.asc) 在同一 UB 缓冲上循环 16 轮执行“向量读写 → `ArithProgression` 覆写 → 向量消费搬出”，对比仅事后 `PipeBarrier<PIPE_V>()`（`safe_sync=0`）与调用前显式 `V_S`（`safe_sync=1`），每个长度各 20 轮、逐元素校验：

| 长度 N | `safe_sync=0`（无前置 `V_S`）错轮/总轮 | `safe_sync=0` 错元素数 | `safe_sync=1`（前置 `V_S`）错轮/总轮 | `safe_sync=1` 错元素数 |
|---:|---:|---:|---:|---:|
| 64 | 20/20 | 19,584 | 0/20 | 0 |
| 256 | 20/20 | 81,920 | 0/20 | 0 |
| 1024 | 20/20 | 327,680 | 0/20 | 0 |
| 2048 | 20/20 | 655,360 | 0/20 | 0 |

四组长度共 80/80 次无前置 `V_S` 调用全部出错（1,084,544 个错误元素，首错均出现在第 0 轮偏移 0），加前置 `V_S` 后 80/80 全部正确。**实操要求**：① 在关闭 auto-sync 下调用任何内部含标量种子/索引生成的高阶 API 覆写已复用 UB 前，核对本机实现头文件并在调用前补 `V_S`；② 冒烟验证必须同进程连续执行 ≥5 次调用并逐次核对结果确定性，避免仅单次调用放过跨次状态竞争。

## 多槽片上预取的回绕边界（`1 / S / S+1`）

引入深度为 `S`（如双缓冲 `S=2`）的片上多槽流水/预取时，若循环步数 `steps <= S`，每个槽位至多使用一次，**完全不会触发槽位释放等待与索引回绕**；因此预取与主循环双重递增槽号、或回绕时写错目标槽位等缺陷，在 `steps <= S` 的小用例上可能 100% 通过，直到 `steps >= S+1` 首次复用槽 0 时才暴露为数据损坏或 `WaitFlag` 永久挂死（超时 `rc=124`）。

[单 AIV 回绕探针](probes/slot_wrap_probe.asc) 在 `S=2` 双槽预取流水中对比正常槽索引（`bug_mode=0`）与回绕后槽位错位（`bug_mode=1`），各步数运行 20 轮（每步 256 个 float）：

| 迭代步数 `steps` | 与槽数 `S=2` 关系 | `bug_mode=0` 错轮/总轮 | `bug_mode=1` 错轮/总轮 | `bug_mode=1` 错元素数 |
|---:|---|---:|---:|---:|
| 1 | `< S` | 0/20 | 0/20（完全掩盖） | 0 |
| 2 | `= S` | 0/20 | 0/20（完全掩盖） | 0 |
| 3 | `= S+1`（首次回绕） | 0/20 | 20/20 | 5,120 |
| 5 | `= 2S+1` | 0/20 | 20/20 | 15,360 |
| 8 | `= 4S` | 0/20 | 20/20 | 30,720 |

**实操要求**：凡含 `S` 槽流水的实现或优化，冒烟与回归测试必须同时覆盖 `steps ∈ {1, S, S+1, 2S+1}` 且限时运行；若发生 `steps <= S` 通过而 `steps = S+1` 超时挂死，优先逐槽核对初始许可次数、循环内/尾槽索引推进次数与结束回收次数是否一一配对。

## A2 `TPipe` 预留 `HardEvent::M_MTE1` 冲突与三流水死锁

在 CANN 9.3.0 的 `kernel_tpipe_impl.h` 中，`#if __NPU_ARCH__ == 2201` 分支（A5 `3510` 无此分支）会在 AIC 核执行 `TPipe::Init()` 时**无条件申请并预先置位 `HardEvent::M_MTE1` 的 `EVENT_ID0`、`EVENT_ID1`、`EVENT_ID2`**（预留给内置 matmul/bias 宏），并在 `~TPipe()` 析构时分别 `WaitFlag<HardEvent::M_MTE1>(0/1/2)` 回收。因此 A2 上调用 `pipe.AllocEventID<HardEvent::M_MTE1>()` 返回的第一个空闲编号是 **`3`** 而非 `0`。

由于 DAV_2201 硬件事件标志位为 1-bit，在已置位的标志上再次执行 `SetFlag<HardEvent::M_MTE1>(0/1/2)` 会令 `PIPE_M` 阻塞等待 `PIPE_MTE1` 消费该标志。若随后无标量阻塞等待，标量核继续发射 `WaitFlag<HardEvent::M_MTE1>` 可偶然解除阻塞（让小测试表面通过）；一旦在 `SetFlag<M_MTE1>(0/1/2)` 与 `WaitFlag<M_MTE1>(0/1/2)` 之间存在**任何标量阻塞等待**（如 `WaitFlag<HardEvent::FIX_S>`、`WaitFlag<HardEvent::M_S>`、`CrossCoreWaitFlag`），就会形成不可解的**三流水环形死锁**：`PIPE_M` 卡在 `SetFlag<M_MTE1>` → `M_FIX` 无法发射 → `Fixpipe` 不执行 → `FIX_S` 永不触发 → `PIPE_S` 卡死在 `WaitFlag<FIX_S>` 导致永远发射不到后续 `WaitFlag<M_MTE1>`。

[探针](probes/tpipe_event_reserve_probe.asc) 在空闲 Ascend 910B3（`--cce-auto-sync=off`，单 AIC，`timeout 12s`，`aclInit` 后打印 `LAUNCHED`，每配置连续 10 次发射）上复现了该现象与修复对照：

| `M_MTE1` 事件分配方式 | 期间含标量阻塞等待（`WaitFlag<FIX_S>`） | `AllocEventID` 首空闲号 | 实测结果（10 次发射） |
|---|---|---:|---|
| 硬编码 `EVENT_ID0` | 否（无标量阻塞） | 3 | `10/10` 表面通过（风险被掩盖） |
| 硬编码 `EVENT_ID0` | **是** | 3 | **100% 死锁**（`rc=124`，卡在 `LAUNCHED` 后） |
| 硬编码 `EVENT_ID1` | **是** | 3 | **100% 死锁**（`rc=124`，卡在 `LAUNCHED` 后） |
| 硬编码 `EVENT_ID2` | **是** | 3 | **100% 死锁**（`rc=124`，卡在 `LAUNCHED` 后） |
| 硬编码 `EVENT_ID3` | **是** | 3 | `10/10` 通过（`c0=143.44`） |
| `pipe.AllocEventID<HardEvent::M_MTE1>()` | **是** | 3 | **`10/10` 通过**（自动跳过 `0/1/2`，返回 `3`） |

**强制规范**：在 `DAV_2201` 上只要作用域内存在 `TPipe`，**禁止硬编码 `HardEvent::M_MTE1` 的 `EVENT_ID0/1/2`**（以及任何与 `TQue`/`TQueBind` `freeBufEvtID` 共用的编号）；统一通过 `pipe.AllocEventID<HardEvent::...>()` 动态申请并在结束后 `ReleaseEventID` 归还。

## Mode-2 跨核 Flag 保留位与计数信号量约束

在 DAV_2201 MIX（1 AIC : 2 AIV）核中，`SyncAll` 内部占用 Mode-2 跨核 flag `11..14`，**自定义 `CrossCoreSetFlag<2, PIPE_...> / CrossCoreWaitFlag` 必须避开 `11..14`（推荐限定在 `0..7`）**。[跨核计数与粒度探针](probes/crosscore_counter_cost_probe.asc) 实测证实 Mode-2 flag 具备计数信号量语义（连续 `N` 次排队 `Set` 可被对端 `N` 次 `Wait` 精确消费，不丢信号），因此可按 2/4 tile 聚合通知以兼顾流水重叠与标量成本（单次 AIC↔AIV 往返实测约 `1.14 µs`），但 AIC、AIV 子核 0 与子核 1 的每批 Set/Wait 计数必须严格一致（特别注意尾批 `n=1` 分支）。

## `--cce-auto-sync=off` 下的同流水与 UB 复用冒险、同核 MTE3 原子重排

1. **同 `PIPE_V` 依赖链与 UB 覆写冒险**：在 `--cce-auto-sync=off` 下，同一 `PIPE_V` 上对重叠 UB 缓冲的连续依赖运算（如 `Muls → Cast/Add → Muls`）必须显式插入 `PipeBarrier<PIPE_V>()`，否则可能出现尾部列未生效或读到旧 UB 的静默数值错误；在 MTE3 写回 UB 后下一轮 MTE2 覆写同一 UB 槽位前，必须显式插入 `SetFlag/WaitFlag<HardEvent::MTE3_MTE2>`。
2. **同核在飞 MTE3 FP32 原子加硬件重排**：[MTE3 原子确定性探针](probes/mte3_atomic_determinism_probe.asc) 实测证实，即便单 AIV 核向同一 GM 地址连续发射多条在飞 FP32 原子加，硬件仍可重排执行顺序并引发 40 轮中 38–40 轮哈希各异的 1-ULP 抖动。确定性路径禁止依赖硬件 FP32 原子保序，须改为**每核私有槽按 batch 末固定序归并**或**可交换 `int32` 定点原子累加**（详见 [performance-tuning-a2.md](performance-tuning-a2.md) §7.4）。

### 补充探针复核环境与命令（CANN 9.3.0）

2026-12-15，Linux aarch64，空闲 Ascend 910B3（物理卡映射为可见设备 0），CANN 9.3.0 weekly，bisheng clang 15.0.5（clang-5c68a1cb1231），`--npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17`，单流。

```bash
set -e
src="$PWD/references/probes"
cd "$(mktemp -d)"
for p in implicit_pipe_s_race slot_wrap_probe; do
    bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 "$src/$p.asc" -o "$p"       -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
done
timeout -k 5s 60 ./implicit_pipe_s_race 0
timeout -k 5s 60 ./slot_wrap_probe 0
bisheng --npu-arch=dav-2201 --cce-auto-sync=off -xasc -O2 -std=c++17 \
    -DPROBE_SCALAR_WAIT=1 -DPROBE_USE_ALLOC=1 "$src/tpipe_event_reserve_probe.asc" -o tpipe_ok \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
timeout -k 5s 15 ./tpipe_ok 0 10
```
