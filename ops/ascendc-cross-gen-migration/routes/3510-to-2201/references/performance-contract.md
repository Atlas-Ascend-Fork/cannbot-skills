# 双场景性能验收

阶段 0 核实资源，阶段 2 固定用例、代码版本、硬件依据与模式，首次冒烟前冻结到完整计划。全量精度通过后才能测迁移版本。所有 performance 用例逐一判定，等号通过，保留离群样本。任一证据缺失、错误未归因或合法功能未覆盖均为 blocked。全部可核验时，有慢项为 not-met，全部通过为 met。

| 可用条件 | 选用模式 | 每例目标 |
|---|---|---|
| 没有 A5 性能标杆 | torch | 仅 A2 910B，**强制同时覆盖短序列（`≤8K`）与长序列（`8K–256K`）**，按统一 Roofline 理论最快耗时核算物理效率 $\eta = T_{\text{ideal}} / T_2$：默认 **长序列计算受限 `≥ 80%`、访存受限 `≥ 70%`（910B3 STREAM 实测上限 `~77.8%`）、短序列 `≥ 50%`**（存在可复核定量证据时可调整交付系数）。同卡 Torch NPU 小算子加速比（`Ttorch / T2`）仅作参考汇报指标，不作硬性通过门槛 |
| 有 A5 性能标杆 | a5 | T5 / T2 ≥ 关键路径对应的 A2 与 A5 理论能力比 |

T 表示十组目标样本的中位耗时，单位 µs。禁止跨模式拼凑、事后降低门槛、按总均值抵消慢项。用户指定 A5 时由用户提供设备访问方式，或使用获准的同版本、同协议原始数据。已选定的标杆缺证据时保留缺项。禁止把主机名、网络地址、用户名、连接配置、私人绝对路径、原始终端输出或设备序列号放入技能或共享样例。仅记录复现需要的匿名化信息。

## 无 A5 标杆时先交付可执行的 Torch 组合

**仅在 A2 910B 实测 Torch NPU 标杆。** 选定一张空闲健康卡，在启动进程前设置 `ASCEND_RT_VISIBLE_DEVICES` 为该卡的物理编号，进程内只见逻辑设备 0。采集脚本在执行组合前比对运行时和 npu-smi 的具体型号。复算再比对目标规格、实测报告和逐例文件。仅有 2201 架构号、型号未知、设备不一致或其他型号均阻断。不得在 A5 上采集 Torch 标杆或用其数据代替。

1. 按输入契约编写独立单文件 `reference.py`。按语义顺序列出每个 eager ATen 小算子、轴、广播、掩码、累积精度、类型转换、输出顺序和并列规则，审查没有冗余操作、CPU 回退、融合整算子替代或额外同步。保留合理的向量化分解。CPU 高精度期望单独生成，性能标杆也必须逐输出通过它。每个任务都要提交与任务等价的实际代码。
2. 在目标机预检基本调用、完整组合、同步与回读。仅导入成功不能证明算子库可执行。环境初始化失败先检查运行时与算子包的配套、路径及支持范围，修复后重验。无可执行组合时报告 blocked。设备输入驻留同卡同流。固定随机种子、参数、布局和输出开关，实际张量内容参与摘要。
3. 用 [torch_reference.py](../scripts/torch_reference.py) 预先取得组合清单和摘要。将其写入计划，保留原文件。计时前再核对真实调度轨迹和版本，确认同一候选调用确实进入当前安装包。每组两个实现分别预热，随后交替先后顺序各测一次，且每次事件计时前自动在同流做 1 次即时预热，防止前一项 CPU `validate()` 回读校验对 `<500 µs` 短核引入冷缓存/降频偏置。用同流 NPU 事件覆盖完整调用，排除输入准备、框架首次初始化、期望计算和结果验证。多流或异步子任务未收齐时不能套用。若 `Event/Dev > 1.25`，报告中须并列 `msprof` 纯设备核时、独立预热 Event 与 paired Event 三口径对照。

   ```python
   from torch_reference import measure
   from reference import eager
   # args 为已在目标设备上的张量元组，params 还要包含固定参数与开关。
   # validate 对所有启用输出与独立期望逐一比较，返回 Python bool。
   fixed = measure(eager, None, args, params, validate)  # 冻结前
   # 全量验证后在受保护的性能驱动内运行，按例保存整份 JSON。
   paired = measure(eager, migrated, args, params, validate)
   assert all(paired[k] == v for k, v in fixed.items())
   ```

4. 用实际热点决定优化。查看组合中的重复读写、中间张量、类型转换、发射间隙和计算热点。按一个变量一次对照记录前后耗时、理论/实测效率与参考加速比，记录回归结果。不得故意选慢的组合或移出必要工作。
5. **统一 Roofline 物理效率（唯一硬性门槛）**：对每条性能用例，按接口数学语义客观推导两个量并保存推导证据（`cost_evidence`），禁止把字节或比较次数算成浮点运算，也禁止用实现冗余中转放大字节数：
   - 必要有效计算量 $F$（`useful_flops`，FMA 按两次，排除 padding、冗余重算和多余转换；零浮点纯搬运算子填 `0`），对应同精度与引擎理论峰值 $P_2$（FLOP/s）；
   - 必要最小 HBM 读写字节数 $D$（`hbm_bytes`，算法最小必要读写流量），对应理论 HBM 带宽峰值 $B_2$（B/s）。
   - 由目标硬件理论规格自动算出两项硬件物理耗时下界与理论最快耗时（单位 µs）：
     - $T_{\text{compute}} = F \times 10^6 / P_2$（$F=0$ 时取 $0$）
     - $T_{\text{memory}} = D \times 10^6 / B_2$
     - **$T_{\text{ideal}} = \max(T_{\text{compute}},\ T_{\text{memory}})$**，主瓶颈自动判定为 `compute`（$T_{\text{compute}} \ge T_{\text{memory}}$）或 `memory`（$T_{\text{memory}} > T_{\text{compute}}$）
     - **物理效率（理论/实测）**：**$\eta = T_{\text{ideal}} / T_2$**
   - **物理边界防作弊拦截**：若 $T_{\text{compute}} / T_2 > 1$（MFU 超 1）或 $T_{\text{memory}} / T_2 > 1$（实测有效 HBM 带宽超理论峰值 $B_2$，常见于工作集落入 L2 Cache 命中虚高或 $D$ 夸大），脚本直接判定 `blocked`。
6. **默认性能交付系数与按证据调整条款**：
   - **默认交付系数**：
     - **长序列档（`scale_regime = "long"`，`8K ≤ S1, S2 ≤ 256K` 或非序列主维 `8K ≤ T ≤ 256K`）**：**计算受限（`compute`）$\eta \ge 0.80$（80%）**、**访存受限（`memory`）$\eta \ge 0.70$（70%，对齐 910B3 超 L2 STREAM 实测上限 `~77.8%` 理论峰值）**；
     - **短序列档（`scale_regime = "short"`，`S1, S2 ≤ 8K` 且不同时落入 `long` 区间，或非序列主维 `T < 8K`）**：**$\eta \ge 0.50$（50%）**；
     - **极短 / 单步小任务（`scale_regime = "tiny_or_decode"`，可选补充用例）**：默认同短序列 `0.50`，且**不得替代 `short` 或 `long` 的必测覆盖**。
   - **可按证据适当调整性能交付系数（严格防滥用）**：允许在存在**可复核定量证据**时，对特定算子/用例将 `min_efficiency` 调整至低于默认值，但须同时满足以下硬性约束：
     1. 必须提供书面定量依据 `efficiency_basis` 与带 `sha256` 校验的本地证据文件 `efficiency_evidence`（基于本机独立微探针实测的物理上限推导，例如 [STREAM 带宽探针](probes/stream_bandwidth_probe.py) 超 L2 稳态带宽上限、[Fixpipe 带宽探针](probes/fixpipe_epilogue_probe.asc) 单 AIC/整片中转带宽上限、[AIV 向量探针](probes/vec_sync_reduce_probe.asc) 实测吞吐上限，结合 `msprof` 各 pipe 占比核算）；**严禁拿当前未充分优化核的实测效率乘以系数（如 `0.8×`）倒推门限**；
     2. **深降门限必附多轮优化证据**：凡将 `min_efficiency` 下调至低于所属档位默认值一半（即长序列 `compute < 0.40` / `memory < 0.35` 或短序列 `< 0.25`），[check_performance.py](../scripts/check_performance.py) 强制要求额外提供带 `sha256` 校验的 `.json` **`optimization_evidence`** 文件引用，其中 `rounds` 列表须记录至少 **3 轮**含实测正数 `before_us` / `after_us` 的不同维度 `msprof` 瓶颈驱动结构级 A/B 试验（禁止纸面建议、整数占位或非 JSON 绕过，并附 pipe 转移及退化回退记录）；
     3. **同包禁止降门限重冻**：`check_performance.py` 在 `.migration-build/perf-floor-ledger/` 持久化记录每个构建产物（按 `objects + libraries + package_sha256` 标识）已判定 `not-met` 的最高冻结门限。**严禁在不改动并重新构建内核代码的情况下，复制同一产物到新 run 目录仅调低 `min_efficiency` 以把 `not-met` 刷成 `met`**（会被脚本直接 `blocked`）；未改代码且未达冻结门限时，须诚实输出 `TARGET=not-met` 与根因/上限证据，或真正优化内核重新构建后再复验。
   - **参考加速比（非硬性门槛）**：`torch` 模式仍须保留经精度验证的独立 `reference.py` 并通过 `torch_reference.py` 完成同卡配对计时，在 `performance.json` 与交付报告中如实汇报 `reference_us`、`migrated_us` 与参考加速比 `speedup = reference_us / migrated_us`，但**不以加速比数值拦截通过判定**。

### 性能代表用例的规模泛化（强制同时覆盖短序列 `≤8K` 与长序列 `8K–256K`）

性能代表用例**强制同时覆盖短序列与长序列**，**严禁仅使用极短或短序列通过验收**，也不能只选刚好整除核数的理想尺寸：

1. **短序列与长序列双区间强制覆盖**：
   - **短序列档（`short`）**：序列长度满足 **$S_1, S_2 \le 8\text{K}$** 且不与 `long` 边界重叠（`short_max == long_min == 8192` 时，双轴均 `≥ 8K` 的 `(8K, 8K)` 用例归入 `long`，禁止单条边界用例同时重复计入 `short` 与 `long`；非序列算子对应主 Token/行维 $T < 8\text{K}$）。优先覆盖非发射主导的常规短序列（如 `1K / 2K / 4K` 或非方阵 `(4K, 8K)`）；**若某短序列用例实测 `Event / msprof_device > 1.5`**，说明工作量过小已被主机发射缝隙主导，应增大有效批量或尺寸，**禁止把过小用例的主机发射税作为大幅下调 `min_efficiency` 的依据**。极短或单步边界（如 `128 / 512` 或单步 $S_1 \le 16$）可单列为 `scale_regime="tiny_or_decode"` 补充用例（**不得替代 `short` 或 `long` 档**）。
   - **长序列档（`long`）**：序列长度满足 **$8\text{K} \le S_1, S_2 \le 256\text{K}$**（非序列算子对应主 Token/行维 $8\text{K} \le T \le 256\text{K}$）。强制**跨度与形状多样性**（由 `check_cases.py` 机审）：
     - 当 `long_max ≥ 65536` 时，默认要求至少 1 条长序列用例任一序列轴 **`≥ long_high_min`（默认 `32768`，覆盖 `32K–256K` 中超长区间）**，防止全部长序列用例扎堆贴在 `8K` 下沿（确受硬件/契约限制时须填 `no_long_high_reason`）；
     - 当 `min_long_cases ≥ 2` 时，强制至少覆盖 **2 种不同的长序列轴形状组合**（禁止把同一 `(8192, 8192)` 重复两次仅换 dtype 充数，确受限时须填 `no_long_diversity_reason`）。
   - **双轴长序列防松弛**：对双序列轴算子（如 `["S1", "S2"]`），`scale_coverage.long_match` 默认强制为 `"all"`（要求双轴同时落入 `8K–256K`，禁止用 `320×16384` 等单边短序列冒充长序列）；仅当算子本身为单步自回归/单边长序列语义时，才允许设为 `"any"` 且必须填写书面 `long_match_reason`。
   - **显存墙处置与严禁缩水非序列维（分块参考原则）**：
     - 长序列 `reference.py` 与独立 CPU golden **必须沿输出外轴做分块流式计算（chunked reference/golden）**，消除大尺寸中间张量的显存/内存爆炸；性能驱动校验优先走**设备侧全等快路径**（仅对存在差异的少量行拷贝回 CPU 复核容差），避免校验拖慢整体流程；
     - 仅当输入/输出张量本身仍超单卡 HBM 容量时，优先将 `Batch` 缩减至 `B=1`；**严禁为绕过未分块参考实现的 OOM 或慢速，而把头数、隐藏维、通道数等非序列典型维缩水到 `1`/`2` 等导致 Cube/Vector 严重欠饱和的畸形值**（可在 `scale_coverage.min_dim_floors` 显式锁定非序列代表维下限，由 `check_cases.py` 机审）。确因算子接口契约或硬件上限无法覆盖至 `256K` 时，须覆盖至可达最大长度并在 `plan.json` 中书面登记 `no_long_reason` / `no_long_sequence_reason`。
   - **访存受限用例的超 L2 要求**：对主瓶颈为 `memory` 的长序列用例，工作集（总读写字节）必须显著超出目标芯片 L2 Cache 容量（910B 典型 `192 MB`，建议 `≥ 256 MB` 缓冲 / `≥ 512 MB` 总流量），避免循环预热命中 L2 造成带宽超理论峰值被脚本阻断。
2. **均衡与尾块双覆盖**：对多核切分算子，代表用例须同时包含**整除目标芯片物理核数（均衡波次）**与**非整除（存在 wave tail）**的典型尺寸，禁止仅用单一整除尺寸替代泛化覆盖。
3. **冻结机审与跨轮防漂移锁定**：代表性能用例集须在首版正确性通过前一次性冻结到 `plan.json`。只要 `performance=true` 且配置了 `benchmark`，[check_cases.py](../scripts/check_cases.py) 在 `freeze` 阶段**强制校验** `scale_coverage`（确非序列/Token 轴算子须书面填写 `no_scale_coverage_reason`），[check_performance.py](../scripts/check_performance.py) 在 `torch` 模式下**默认强制校验**同时包含 `short` 与 `long` 两档性能用例（`tiny_or_decode` 不计入其中）。后续优化构建复验时应复用同一组代表用例 ID 与输入规模，**禁止在调优后新建运行目录并静默把用例替换成更易整除核数或更友好的尺寸**。确因基线用例超出契约、显存限制或凭定量证据调整交付系数必须修订计划时，须保留原冻结目标及前后对照数据并重新冻结重验。

   ```json
   "scale_coverage": {
     "axes": ["S1", "S2"],
     "short_max": 8192,
     "long_min": 8192,
     "long_max": 262144,
     "long_match": "all",
     "long_high_min": 32768,
     "groups": ["performance"],
     "min_short_cases": 2,
     "min_long_cases": 2,
     "min_dim_floors": {"N": 16}
   }
   ```

   *(单步 Decode 等真实单边长序列场景如 `S1=1, S2=16K..256K` 才可将 `long_match` 设为 `"any"`，并须同时填写 `long_match_reason`；单序列轴算子 `axes` 填 `["T"]` 或 `["S"]`。)*

4. **Event 与设备核时双视角及有效工作量口径**：
   - 使用 [derive_target_spec.py](../scripts/derive_target_spec.py) 直接从 CANN `platform_config/<SoC>.ini` 生成并校验 `target_spec.json`（单位严格为 **FLOP/s** 与 **B/s**），避免手写将 TFLOP/s 或 GFLOP/s 少乘量级导致 `MFU exceeds 1` 返工。
   - 若中小规模用例出现单次 NPU Event 中位耗时显著高于 `msprof` 设备 `Task Duration`（如 `Event_us / Device_us > 1.25`），在按主契约报告配对 Event 指标的同时，应并列给出同用例设备核时与设备 MFU，区分“主机发射空洞”与“核内计算效率”。
   - 对含结构化掩码/稀疏域的用例，`useful_flops` 应按接口定义的有效计算域核算（如同时估算规则块稠密工作量，须在 `cost_evidence` 中同时列明两项并以有效域口径核对门槛）。

#### 规模与波次对 Event MFU / 设备 MFU 的实测影响（通用 GEMM 探针）

[规模探针](probes/scale_mfu_probe.py) 在空闲 Ascend 910B3（20 Cube 核，理论 FP16 峰值 `294.912 TFLOP/s`；Linux aarch64，CANN 9.3.0 weekly，torch 2.7.1+cpu，torch_npu 2.7.1.post11）上用纯框架 `torch.mm`（FP16，种子 413，10 组配对事件 + 同用例 `msprof` 设备核时）扫描短/小、非整除尾块、均衡中等与长/大稳态六档规模：

| 规模档位（`M×N×K`） | 有效 FLOP | Event 中位数（µs） | `msprof` 设备中位数（µs） | `Event/Dev` | Event MFU | 设备 MFU |
|---|---:|---:|---:|---:|---:|---:|
| 小/短 `64×2048×2048` | 0.537 G | 68.91 | 8.81 | 7.82× | 2.64% | 20.66% |
| 短 `256×2048×2048` | 2.147 G | 27.96 | 13.93 | 2.01× | 26.04% | 52.27% |
| 中·非整除尾块 `1000×2048×2048` | 8.389 G | 68.19 | 42.64 | 1.60× | 41.71% | 66.71% |
| 中·均衡 `1280×2048×2048` | 10.737 G | 47.91 | 43.79 | 1.09× | 75.99% | 83.14% |
| 长/大稳态 `4096×2048×2048` | 34.360 G | 131.33 | 131.25 | 1.00× | 88.71% | 88.77% |
| 长/大稳态 `8192×2048×2048` | 68.719 G | 254.95 | 255.21 | 1.00× | 91.40% | 91.31% |

可见：仅测小/短规模（如 `64`）时，主机发射空洞将耗时放大 7.82×，Event MFU 仅 2.64%（设备 MFU 20.66%）；非整除尾块（`1000`）虽少算 22% 工作量，设备核时却与 `1280` 基本持平导致 MFU 跌落 16+ 个百分点；只有在长/大稳态规模（`4096/8192`）下，`Event/Dev` 收敛到 1.00× 且硬件真实稳态 MFU（88.7%–91.4%）才能充分呈现。复现命令：

```bash
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_CARD"
python3 -B "$ROUTE_DIR/references/probes/scale_mfu_probe.py" --mode event
mkdir -p /tmp/scale_msprof
msprof --output=/tmp/scale_msprof --task-time=on python3 -B "$ROUTE_DIR/references/probes/scale_mfu_probe.py" --mode profile
```

#### 访存带宽天花板与 L2 Cache 溢出实测（通用 STREAM 拷贝探针）

[带宽探针](probes/stream_bandwidth_probe.py) 在同型号空闲 Ascend 910B3（192 MB L2 Cache，理论 HBM 峰值 `1600 GB/s`；Linux aarch64，CANN 9.3.0 weekly，torch 2.7.1+cpu，torch_npu 2.7.1.post11）上执行纯框架 `dst.copy_(src)`（BF16，10 组配对事件 + 同用例 `msprof` 设备核时），扫描 32 MiB–1024 MiB 单缓冲区规模（每轮总流量为读 + 写 `2 × buffer`）：

| 单缓冲大小（总读写流量） | Event 中位数（µs） | `msprof` 设备中位数（µs） | `Event/Dev` | Event 有效带宽（GB/s） | 设备有效带宽（GB/s） | 物理状态 |
|---|---:|---:|---:|---:|---:|---|
| `32 MiB`（64 MiB） | 44.23 | 18.99 | 2.33× | 1517.27 | 3533.81 | 命中 L2 Cache + 发射空洞 |
| `64 MiB`（128 MiB） | 53.08 | 29.31 | 1.81× | 2528.59 | 4579.17 | 命中 192 MB L2，表观超 HBM 理论峰值 |
| `256 MiB`（512 MiB） | 434.32 | 434.99 | 1.00× | 1236.12 | 1234.22 | 溢出 L2，进入 HBM 稳态 |
| `512 MiB`（1024 MiB） | 867.10 | 866.12 | 1.00× | 1238.31 | 1239.72 | HBM 实测稳态天花板 |
| `1024 MiB`（2048 MiB） | 1724.63 | 1725.01 | 1.00× | 1245.19 | 1244.91 | HBM 实测稳态天花板（~77.8% 理论峰值） |

可见：工作集低于 L2 容量时（`32/64 MiB`），循环热身会命中 L2 Cache 并把表观带宽抬高至 `3534–4579 GB/s`（远超 `1600 GB/s` 理论 HBM 峰值）；只有单缓冲 `≥ 256 MiB`（总流量 `≥ 512 MiB`）溢出 L2 后，`Event/Dev` 收敛至 `1.00×`，有效带宽稳定在 **`1234–1245 GB/s`（约 77.8% 理论峰值）**，可作为访存受限算子评估超 L2 实际带宽天花板及按证据调整交付系数的可复现锚点。复现命令：

```bash
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_CARD"
python3 -B "$ROUTE_DIR/references/probes/stream_bandwidth_probe.py" --mode event
mkdir -p /tmp/stream_msprof
msprof --output=/tmp/stream_msprof --task-time=on python3 -B "$ROUTE_DIR/references/probes/stream_bandwidth_probe.py" --mode profile
```

### 工具自检

[独立示例](probes/torch_smoke.py) 使用种子 413，FP16 与 BF16 各跑一次 64×128、128×64 的矩阵乘、加偏置、ReLU，对照 addmm 后 ReLU。含 CPU 期望、BF16 原始位校验、冻结与实测清单对账。2026-12-15，空闲 Ascend 910B3，Linux 5.15 aarch64，驱动 26.1.1，CANN 9.3.0 weekly（20261021，含配套基础算子包），torch 2.7.1+cpu，torch_npu 2.7.1.post11。

下表按组号列出同流事件计时，组间交替执行顺序，保留全部 40 个样本。显示值四舍五入到 0.01 µs。每行第 5、6 小值的均值可复核中位数。

| 类型 | 框架组合 | 十组耗时（µs） | 中位数（µs） |
|---|---|---|---:|
| FP16 | mm + add + ReLU | 48.14 / 181.74 / 160.44 / 165.10 / 162.36 / 187.54 / 174.22 / 170.82 / 180.16 / 186.18 | 172.52 |
| FP16 | addmm + ReLU | 146.66 / 144.12 / 141.26 / 142.16 / 141.14 / 142.56 / 144.96 / 139.22 / 140.00 / 152.88 | 142.36 |
| BF16 | mm + add + ReLU | 195.96 / 184.74 / 167.98 / 168.94 / 189.70 / 174.22 / 181.42 / 173.52 / 167.16 / 181.00 | 177.61 |
| BF16 | addmm + ReLU | 147.62 / 154.22 / 146.82 / 145.10 / 161.88 / 143.38 / 150.62 / 136.64 / 146.00 / 156.12 | 147.22 |

两组都使用框架调用，只验证计时和回读流程。具体任务须用与目标语义相同的组合和迁移版本重新采集。缺少基础算子包时，即使自定义内核能运行，普通 add 与 mm 也可能在初始化时失败。在独立实验目录运行以下命令。

```bash
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_CARD"
PYTHONPATH="$ROUTE_DIR/scripts" python3 -B "$ROUTE_DIR/references/probes/torch_smoke.py" > torch-smoke.json
python3 -B "$ROUTE_DIR/references/probes/review.py" --torch torch-smoke.json
python3 -B "$ROUTE_DIR/references/probes/review.py"
```

## 有 A5 标杆时先定限制资源

1. 对每例保留 A5 源版本、包、正确性、可比目标样本、算法阶段和实际流水。按时间线标出串行区间、重叠区与关键路径。结合有效字节、运算量、缓存命中、各核尾差、等待和忙碌度，做控制变量对照，例如固定访存而改变计算量或固定计算而改变读写量。对照为诊断用，正式计时仍用完整原版本。不能把 MTE2 忙直接等同于 HBM 饱和，也不能把流水占比相加。
2. 查两端实际 SKU 的同口径理论能力。注明单设备或分区、启用的核心数、规格频率、精度、稠密性、读写方向和单位，给出可核验规格出处与原文依据。HBM 取相同方向 B/s，Cube 取相同 dtype 与模式的 FLOP/s。缓存带宽与 HBM 分开，禁止拿整机、单核、不同精度或稀疏加速数据交叉换算。字段解释可查[华为 msProf 采集文件说明](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2620/TITools/msProf/docs/en/user_guide/profile_data_file_references.md)。
3. 单一资源 r 的门槛 k = P2(r) / P5(r)，要求 T5/T2 ≥ k，等价于 T2 ≤ T5/k。带宽限制取 B2/B5，Cube 限制取 C2/C5。性能比方向相同，时间上限取倒数。
4. 多个阶段可分离时，用源端代表性完整轨迹上互不重叠的关键区间时长 dᵢ。每个区间指定一个经证实的限制资源，k = Σdᵢ / Σ(dᵢ × P5ᵢ / P2ᵢ)。同一时间只归一次，分段从 0 连续覆盖到该轨迹末端，保留原始起点和总时长供复核。并行且无法区分关键链、控制或同步占主导、规格缺失或同段限制资源会切换且不能分解时标记 blocked，禁止挑最小比例代替。
5. 两端各用 msprof application 记录同一流上十组预热与目标调用。一调用一个同名设备任务时保留每例完整 20 行 op_summary CSV，按原始时间顺序取第 2、4、…、20 行数据。多任务或多流须先建立等价的整调用时间线复算，现有脚本会阻断，不能只取最快的子任务。

## 可执行数据契约

所有文件放入运行目录。以下“文件引用”均为含相对路径 `file` 及原始文件 `sha256` 的对象。计划与报告的 cases 均以全部性能用例 ID 为键。禁止以手填汇总值代替样本。各字段约束按以下契约表构造并由 `scripts/check_performance.py` 校验。

| 位置 | 必填信息 |
|---|---|
| plan.json 内 benchmark | mode、operator、target（目标理论规格文件引用）、interface_review（契约合法域到分支与用例的核对表文件引用）、cases。计划顶层还需写 `crossings`（确无合法交叉时填 `no_crossing_reason`）与 `scale_coverage`（强制覆盖短序列 `≤8K`、长序列 `8K–256K`；确非序列/Token 轴算子时填 `no_scale_coverage_reason`）。每例含 `input_sha256`，覆盖真实输入与参数 |
| 规格文件 | arch 为整数 2201 或 3510，kind 为 theoretical，soc 为运行时具体型号，scope 为资源范围，source 为出处，evidence 为规格依据文件引用，rates 以资源名为键、正数为值。例 `hbm:read`、`cube:fp16`、`vector:fp32`、`l2:read` |
| torch 的 benchmark | `reference` 为独立程序文件引用，`torch`、`torch_npu` 为版本。默认强制同时覆盖 `short` 与 `long` 两档用例（确受契约/硬件上限限制时须填 `no_short_sequence_reason` / `no_long_sequence_reason`）。每例必填：`ops`、`cost_evidence` 文件引用、`scale_regime`（`short` / `long` / `tiny_or_decode`，其中 `tiny_or_decode` 不可顶替 `short`/`long`）、`useful_flops`（非负数，零浮点算子可为 `0`）、`engine`（`useful_flops > 0` 时必填）、`hbm_bytes`（正数）、`bandwidth`（`hbm:...`）。默认交付系数 `min_efficiency` 为 `long(compute): 0.80`、`long(memory): 0.70`、`short/tiny_or_decode: 0.50`；若按证据下调 `min_efficiency` 至低于该档默认值，必须同时提供书面 `efficiency_basis` 与带 `sha256` 校验的文件引用 `efficiency_evidence`；若依据独立硬件微探针上限下调，须同时填写 `probe_efficiency`（脚本强制防二次打折：`long ≥ 0.65 × probe_efficiency`、`short/tiny_or_decode ≥ 0.45 × probe_efficiency`，禁止如 `0.05×` 任意打折）；存在 `perf_handoff.json` 且含未修复 `static_lint.high > 0`（如未 512B 对齐或逐行 `Nd2Nz`）时禁止下调 `min_efficiency`；下调至低于默认值一半（长 `compute < 0.40` / `memory < 0.35` 或短 `< 0.25`）时再强制要求 `.json` `optimization_evidence`（`rounds` 列表含 `≥ 3` 轮带实测正数 `before_us`/`after_us` 的实质结构 A/B 且无停滞未跃迁），且同构建产物 `not-met` 后禁止不改代码仅降门限重冻；`scale_coverage` 在 `≥4` 条性能用例时默认强制覆盖非对齐尾块（优先按显式 `tail_alignment`、`coverage.period ≥ 32` 或 `coverage.cuts ≥ 32` 校验，缺省按主序列轴 mod-64 兜底，否则须书面记录 `no_nonaligned_tail_reason`），且禁止稀疏/索引性能用例全部退化为跨行共享索引（如 `random_batch`/`shared`）或仅测大块粒度（支持 `block_size=1` 时必含粒度 `1` 性能用例）；阶段 6 归档前须通过 `check_performance.py --require-stage5-closure`（仅承认含实测正数 `before_us`/`after_us` 的改码轮次，拒绝 `after_us=null` 纸面评审）。`speedup` 仅作参考汇报指标，不作为通过门槛 |
| a5 的 benchmark | source 为源端规格文件引用，source_sha256、a5_package_sha256 为源代码和包的摘要。每例另含 a5_task、migrated_task、analysis 文件引用及 phases 列表。每段含 start_us、end_us、bound（资源名）、basis（证据位置及判断依据） |
| measurements.json | mode、operator、plan_sha256、package_sha256、soc、cann、driver、functional_gaps、unresolved_failures、cases。两个缺陷列表必须如实登记并为空才能通过 |
| 每例实测 | reference_correct、candidate_correct 均为 true，input_sha256 与 reference_input_sha256 相同，profile 为实际采集证据文件引用 |
| torch 实测 | 每例 paired 为配对脚本输出文件引用，含两个版本、设备、参考文件和输入摘要、ops、十组交替 samples |
| a5 实测 | 顶层另含 a5_soc、a5_cann、a5_driver、source_sha256、a5_package_sha256。每例的 a5 与 migrated 各为原始 CSV 文件引用，加 op 和 device 两字段 |

在工程根运行。计时驱动读取已冻结计划、执行采集，并在本次命令内写出 measurements.json。脚本重验全量精度、包及计时命令的记录，校验文件摘要、样本顺序和逐例阈值。人工复核任务与输入的实际绑定、规格真实性、标杆语义及关键路径覆盖范围。

```bash
export PYTHONPATH="$ROUTE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
python3 "$ROUTE_DIR/scripts/cycle.py" perf "$RUN_DIR" python3 "$DRIVER" || exit $?
python3 "$ROUTE_DIR/scripts/check_performance.py" "$RUN_DIR" > "$RUN_DIR/performance.json"
```
