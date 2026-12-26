# 分支、地址与性能探针

限时任务使用[验证与回退入口](../references/timed-cycle.md)，每次构建后先验证再计时。同步、缓冲区复用和排序的[实测探针](../references/device-lifetimes.md)可离线复核。

本页给出独立于目标算子的最小实验。先在目标平台核对契约，再用正反例区分根因。以下数字只适用于列出的探针，禁止将微测加速比作为业务算子收益。

## 1. 同一数据在两个阶段能否定位到同一地址

**触发条件**　分组、按核切片、工作区复用、非整块或第二组后才出错。先别改核数或屏障。按同一份逻辑输入，独立推导写入端与读取端的字节区间。

| 字段 | 需要写下的表达式 |
|---|---|
| 逻辑行 | 全局行号、组首行、组内行、核内行及其转换。实际组长取剩余长度和额定长度的较小值 |
| 槽与行距 | 槽基址、每行实际有效字节、对齐后的跨度、元素字节数。不要把工作区容量当成实际分工 |
| 生产者 | 由实际写入端参数计算起点、有效长度、完成事件和最后一次写入 |
| 消费者 | 由实际读取端参数独立计算起点、有效长度、等待事件和最后一次读取 |
| 生命周期 | 同时存活的范围共用 epoch。复用需能证明上一轮的最后一个读已完成，不能靠换 epoch 掩盖冲突 |

[工作区探针](../scripts/workspace_probe.py) 检查一对一的有效字节区间。一个物理行跨多段时拆成独立逻辑 ID。合法广播、别名、格式转换或原地归约须按实际读写契约单独验证。两端参数都从写入端复制，无法检验读端公式。

```bash
python3 "$ROUTE_DIR/scripts/workspace_probe.py" --demo
python3 "$ROUTE_DIR/scripts/workspace_probe.py" --trace "$TRACE"
```

`TRACE` 的最小格式如下。expected 由语义标杆生成，读写两列分别从实际实现或独立镜像取得，offset 和 bytes 均为字节。

```json
{
  "capacity_bytes": 128,
  "expected": [{"epoch": 0, "id": "row-a", "bytes": 12}],
  "writes": [{"epoch": 0, "id": "row-a", "offset": 32, "bytes": 12}],
  "reads": [{"epoch": 0, "id": "row-a", "offset": 32, "bytes": 12}]
}
```

**对照数据**　Linux aarch64、Python 3.10.12，CPU 算术自检，无 NPU 调用。demo 设每组 8 行、双槽、两路分工、行距 32 字节，枚举长度 1–24。写端按实际行序连续排列。读端固定按满组半长定位时有 15/24 个输入错误，长度余数为 2、3、4、5、6。改为按实际组长取半长后为 0/24。保留同一行的两个版本，验证工具能抓到读错位置和漏写。该结果只证明地址公式，不证明同步时序。

设备复核时使用可区分组、行、槽位的输入，预填不同哨兵，先看第一处与 CPU 标杆不一致的中间结果。分别覆盖单组、第二组和首次槽复用，最后恢复完整路径重测。对于输出集合恰好覆盖全部有效位置的场景，另加截断输入，逐项核对索引指向的数值，防止集合相同掩盖错行。

## 2. API 契约的最小反例

迁移前记录版本、具体重载、头文件位置、适用架构和约束。按 `knowledge-query` 的 API 查证路线检索，结合 `ascendc-api-best-practices` 和本机头文件复核。下表给出实验设计，未在目标环境执行的项仍标为未验证。

| 问题 | 最小探针 | 可复核证据 |
|---|---|---|
| DataCopyPad、Fixpipe 改型后行距异常 | 两行独立递增序列，源和目标行距不同，前后填哨兵。逐参数记录单位是元素、字节还是数据块，分别验证整行与合法尾部 | 参数结构、类型、首尾元素和未覆盖区。不要将一个重载的单位套用到另一个 |
| Gather 偏移或索引携带错误 | 用乱序、重复和非首位置索引，以类型宽度换算偏移，两种解释都必须在分配范围内。逐个核对来源 | 原始逻辑索引、转换后的偏移、期望与实测。越界解释只做 CPU 推演 |
| 排序、选择和合并 | 构造全负数、并列、分界两侧、第二块只剩少量元素的输入。候选和来源索引同时保留，单独验证是否初始化索引、输出排列和无效位 | host 的 tiling 入参、临时区字节、设备实际处理范围、选中值与原始位置映射。内部 tiling 字段与逻辑元素数的关系须按版本复核 |
| 同步与缓冲区生命周期 | 画出每个槽的“生产完成、允许读取、读取完成、允许覆盖”四个事件。空分工、提前返回、最后一块分别统计 set/wait 次数和参与核 | 有界调用日志、读回哨兵、事件对账。单核诊断只用于定位，多核完整路径另验 |

### 2.1 Gather 与 DataCopyPad 的设备实测

[核心探针](probes/offset_test.asc) 使用 §3 的 910B3、工具链与设备映射。单 AIV 单次发射，数据为 FP32，输入 `x[i]=100+i`。下列设备和主机命令均从独立实验目录执行，`ROUTE_DIR` 指向路线根目录的绝对路径。输出三列分别是位置、期望和读回值。探针逐项比较，出现差异时返回非零。

```bash
set -eo pipefail
source "$CANN_SET_ENV"
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
bisheng --npu-arch=dav-2201 -xasc -O2 -std=c++17 "$ROUTE_DIR/references/probes/offset_test.asc" -o offset_test \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lascendc_runtime -ldl -lm
timeout -k 3s 30s ./offset_test 0 > offset.log
grep -Fx "mismatches=0" offset.log
```

实测输出覆盖下列全部位置。范围两端均包含在内。

| 输出位置 | 实际读回 | 验证点 |
|---|---|---|
| 0–7 | 103, 100, 102, 101, 103, 102, 100, 101 | 原始偏移为 12, 0, 8, 4, 12, 8, 0, 4 |
| 8–15 | 112, 100, 108, 104, 112, 108, 100, 104 | 同组偏移乘以 4 |
| 16–28、32–44 | 100…112、118…130 | UB 两行有效值 |
| 29–31、45–47 | 每段 3 个 −1 | 显式右填 |
| 64–76、84–96 | 100…112、118…130 | 回写的两行有效值 |
| 48–63、77–83、97–127 | 全为 −99 | 未写区域的哨兵 |

- 对 `Gather(y, x, ids, 0, 16)`，输入与索引均在 UB。首个偏移 12 读到 103，改为 48 后读到 112。此重载的偏移为字节，count 为元素数。不能推到 GatherMask 或其他重载。
- `DataCopyExtParams{2,52,20,0,0}` 从 GM 读两行，每行 13 个值，源行间跳过 20 字节。UB 每行显式右填 3 个 −1，第二行以 118 开始。反向用 `{2,52,0,28,0}`，目标行首在下标 64、84，间隔区 77–83 全为 −99。该试验核对了块长和 GM 侧间隙的字节单位，UB 侧间隙为零，不能据此判断非零时的单位。
- 共 128 个位置，错误 0。头文件位于 `$ASCEND_HOME_PATH/include/ascendc/basic_api/interface/` 下的 `kernel_operator_vec_gather_intf.h`、`kernel_struct_data_copy.h`。本试验只检查语义。

### 2.2 TopK 临时区与索引来源

[主机探针](probes/topk_tiling.cpp) 调用 CANN 9.2.0 中带平台参数的 `GetTopKMaxMinTmpSize` 和 `TopKTilingFunc`。平台参数 Ascend910B3，系统同 §3，g++ 11.2.0。固定外轴 1、TOPK_NORMAL、取最大值、不复用源。下表每行覆盖 k 为 8、17 与两种索引来源的四个组合。16 组主机实测的 min_tmp 均等于 max_tmp，在两种 k 下临时区相同。未执行设备 TopK。

```bash
set -eo pipefail
source "$CANN_SET_ENV"
g++ -std=c++17 -O2 "$ROUTE_DIR/references/probes/topk_tiling.cpp" -o topk_tiling -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -ltiling_api -lplatform -lregister -lexe_graph -lgraph_base -lascendcl -lunified_dlog
timeout 15s ./topk_tiling Ascend910B3 > topk-tiling.csv
cat topk-tiling.csv
```

| 内轴 | 元素字节 | innerDataSize | sortRepeat | 内部生成索引的临时区 B | 传入索引的临时区 B |
|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 256 | 2 | 1280 | 1024 |
| 64 | 4 | 128 | 2 | 1280 | 1024 |
| 256 | 2 | 1024 | 8 | 5120 | 4096 |
| 256 | 4 | 512 | 8 | 5120 | 4096 |

- `include/ascendc/highlevel_api/lib/sort/topk.h` 的 `isInitIndex=true` 表示调用者传入索引，false 由 API 生成。外部索引本身也占空间。内轴 256 时，256 个 int32 索引占 1024 B，恰好等于该组临时区差额。不能把临时区差额直接算为总 UB 节省。
- 本次 k 从 8 变成 17，`kAlignFourBytes/kAlignTwoBytes` 从 8/16 变为 24/32。设备实现 `asc/impl/adv_api/detail/sort/topk/topk_v220_impl.h` 用 innerDataSize 定位临时缓冲。禁止直接把该字段当输入长度，也不要从表中拟合换算比例写入代码。按 `topk_tiling.h` 的对应重载重新取值，分别核对真实有效长度、对齐容量和输出行距。
- 分段合并时用非连续来源编号测试带索引路径，内部生成局部编号时独立验证全局映射。保留原始并列规则及无效位，单独对照一个短末段，不能只验值的集合。

### 2.3 Fixpipe 的格式分支

按 `ascendc-api-best-practices` 中的 `api-cross-gen-fixpipe.md` 和目标版本实现交叉核对。CANN 9.2.0 的 `$ASCEND_HOME_PATH/asc/impl/basic_api/dav_c220/kernel_operator_fixpipe_v2_impl.h` 中，`GetGMLength` 对 FixpipeParamsV220 的两条路径使用不同单位。以下为源码复核与算术示例，未做设备写回实验。

- NZ→NZ 时，相邻 Z 块贡献 `dstStride × 32` 字节。NZ→ND 时，相邻行贡献 `dstStride × sizeof(dstType)` 字节，跨矩阵另算 dstNdStride。
- 例如目的 FP32、两行、有效列 16、ND 行距 24 元素、单矩阵，GM 跨度为 `(2−1)×24×4 + 16×4 = 160` 字节。若只分配 128 字节即遗漏行间空隙。先在 host 核算容量，再用两行哨兵探针验证。不要把行距当作行间空隙。

## 3. 单核标量循环与向量调用

**问题**　同样的内存搬运下，逐元素标量处理、分段向量处理和整段向量处理各需多少设备时间。

**核心探针**　[ub_path.asc](probes/ub_path.asc) 在单个 AIV 上执行连续 FP32 加一，三个模式共用同一入口、两块各 32 KiB 的 UB 和同样的 GM 读写。每组改变输入，末次同步后对所有元素逐一比较。标量模式使用 GetValue/SetValue，分段模式每 64 元素一次 Adds 和向量屏障，整段模式一次 Adds。后两者同时改变调用粒度和屏障数，不能拆解为单条屏障的代价。只对独立元素成立，存在别名或数据依赖时必须先证明可重排。

**环境**　2026-12-14，Ascend 910B3，物理卡 2 映射到逻辑卡 0，采集前无其他进程，CANN 9.2.0，驱动与 npu-smi 26.1.1，bisheng clang 15.0.5，Linux 5.15.0-94-generic aarch64，Python 3.10.12。设备单流同步，未锁频。独立采集使用应用模式 msprof 的 PipeUtilization，指标为 op_summary 的 Task Duration，单位 µs。不要与主机端到端耗时相除。

```bash
set -eo pipefail
source "$CANN_SET_ENV"
export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
src="$ROUTE_DIR/references/probes/ub_path.asc"
sha256sum "$src"
bisheng --npu-arch=dav-2201 -xasc -O2 -std=c++17 "$src" -o ub_path \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -lascendc_runtime -ldl -lm
npu-smi info
# 使用新的输出目录，以免匹配旧 CSV
out=$(mktemp -d "$PWD/ub-profile.XXXXXXXX")
timeout -k 5s 150s msprof --application="./ub_path 0" --output="$out" \
  --task-time=on --aic-metrics=PipeUtilization > "$out/run.log" 2>&1
python3 "$ROUTE_DIR/scripts/profile_probe.py" \
  "$out"/PROF_*/mindstudio_profiler_output/op_summary*.csv --ub-log "$out/run.log"
```

若导出失败先检查日志及 Python 动态库解析。本次环境额外提供了本机 libsqlite3.so.0 的私有 libsqlite3.so 链接和主机编译库搜索路径，未更改系统库。没有 CSV 或任务顺序不明时不得用估计值补录。

**采样**　4 种长度 × 3 个模式 × 5 轮，按轮次轮换首个模式。每组 40 次，前 10 次预热，后 30 次取中位数。共 2,400 条任务记录、60 组末次结果校验。下列为五组原始中位数和中位数的中位数。

| 元素数 | 路径 | 五组中位数（µs） | 汇总（µs） |
|---:|---|---|---:|
| 64 | 标量 | 3.70 / 2.17 / 2.16 / 2.16 / 2.16 | 2.16 |
| 64 | 分段 | 1.16 / 1.16 / 1.15 / 1.14 / 1.16 | 1.16 |
| 64 | 整段 | 1.14 / 1.15 / 1.16 / 1.14 / 1.15 | 1.15 |
| 512 | 标量 | 9.16 / 9.18 / 9.16 / 9.16 / 9.16 | 9.16 |
| 512 | 分段 | 1.29 / 1.28 / 1.29 / 1.28 / 1.29 | 1.29 |
| 512 | 整段 | 1.17 / 1.19 / 1.19 / 1.18 / 1.17 | 1.18 |
| 4096 | 标量 | 65.21 / 65.01 / 65.00 / 65.02 / 65.02 | 65.02 |
| 4096 | 分段 | 2.24 / 2.24 / 2.25 / 2.22 / 2.24 | 2.24 |
| 4096 | 整段 | 1.31 / 1.34 / 1.32 / 1.33 / 1.33 | 1.33 |
| 8192 | 标量 | 129.12 / 128.90 / 128.91 / 128.91 / 128.90 | 128.91 |
| 8192 | 分段 | 3.37 / 3.37 / 3.36 / 3.35 / 3.37 | 3.37 |
| 8192 | 整段 | 1.53 / 1.53 / 1.54 / 1.54 / 1.53 | 1.53 |

取首轮去预热后 30 个耗时的第 15、16 小值求平均，可核对上表第一组。64 元素标量首轮的波动也保留在内。

| 元素数 | 路径 | 第 15 小值（µs） | 第 16 小值（µs） | 首轮中位数（µs） |
|---:|---|---:|---:|---:|
| 64 | 标量 | 2.80 | 4.60 | 3.70 |
| 8192 | 标量 | 128.98 | 129.26 | 129.12 |
| 8192 | 分段 | 3.36 | 3.38 | 3.37 |
| 8192 | 整段 | 1.52 | 1.54 | 1.53 |

运行 `python3 "$ROUTE_DIR/references/probes/review.py"` 即可从表格复算。需要逐次核验时，用上面的采集命令和 `profile_probe.py --ub-log` 按真实发射顺序复测，保留新生成的 CSV 和日志在实验目录中。

本次源码 SHA-256 为 `b145ed20489d906f847bb9eae3c27993420ce3e6f2a46b632b687bbe52babfb4`，原始 op_summary CSV 为 `ef08dd5050ab8d7d3d26b9085d8178605ea0db6a4d1b9ab3aa68e97266623fd9`。按 LF 换行计算。新运行的时间戳会改变 CSV 摘要。

**可迁移结论**　较大连续输入上，先查是否随元素数增长的标量读写，再试合并独立向量调用。64 元素时两种向量路径仅差 0.01 µs，不据此认定稳定收益。微测没有覆盖跨核归并、随机索引或并列值处理，不能据此替换业务语义。

## 4. 在目标工程中寻找性能突变

在阶段 2 列出实际 dispatch 和 tiling 分界，填入 [覆盖计划](evidence-checks.md)。若长度 L 跨分块线 B 后才启用第二个阈值 K，做四个组合 `(B,K)、(B,K+1)、(B+1,K)、(B+1,K+1)`。再选长尾和满块各一个，固定其余条件。不可达的组合列出约束。各输入先验精度。

1. 在迁移包内比较跨线时的设备耗时差，记录 AIV 标量、向量、搬运指标及有效工作组数。出现突变时定位对应分支。改变布局时保持长度、阈值、类型、有效长度和种子不变。
2. 恢复索引携带、有效位、尾部和掩码后，再比较分段有序合并、向量选择或批量搬运。重新核算临时区。单独提高阈值可能越过 UB 预算。计数器比例不是独占耗时分解，须用同形状单变量改动验证。
3. [profile_probe.py](../scripts/profile_probe.py) 支持单流、每次调用恰好一个同名任务的 op_summary。传入 `--plan plan.json`，格式如 `{"op":"Example","skip":11,"samples":30,"order":["below","above"]}`。这里每组有 1 次正确性调用和 10 次预热。order 必须来自实际发射顺序，标签包含版本、输入和分支，不能只靠相同 shape 推测不同参数。工具核对总行数、算子名、流、设备、时间和组内形状。多任务算子或多流 trace 请按 `ops-profiling` 关联后另算。
