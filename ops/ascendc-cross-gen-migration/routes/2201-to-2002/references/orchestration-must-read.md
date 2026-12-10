# Agent 编排与可重入执行（2201→2002 路线专属）

> **MUST READ BEFORE STAGE**：主会话在进入**任一** Stage 前 MUST READ 本文件；分派任务时 MUST 把本文件及当前 stage 文件的绝对路径一并交给 subagent。
> 本文件只规定「谁执行、如何协作、如何接续」，不放宽任何 stage 的 LOADED、精度、确定性、构建或性能证据要求。全新迁移按 Stage 0→5 顺序执行；直接入口是 Gate 证据复用，不是跳过门禁。

## 1. 调度与监控 subagent（防挂死、防耗死）

### 权责边界

| 角色 | MUST | 禁止 |
|---|---|---|
| 主会话 | 选择入口与 NPU lane；分派并给出完整 brief；**持续监控 subagent 进展**；可直接执行一次性、确定性的证据命令（环境检查、构建、测试执行、profiling 采集、只读扫描）并对其原始输出负责；核验磁盘产物与实际命令输出；输出权威 Gate token；决定继续/补证/回退/停止 | 亲自修改/修复算子源码；编写本应由非 kernel 作者完成的独立验证产物（CPU golden、测试设计、对抗评审、硬件探针）；凭 subagent 的 PASS 自述放行；把未核验的历史报告绑定到新源码/新构建；并发占用同一 NPU lane |
| subagent | 按 brief 读取指定文件；完成分析/写码/构建/测试/profiling；返回实际命令、退出状态、失败签名、产物路径与进度信号 | 自我宣布权威 Gate、自行进入下一阶段、扩大改动范围、换 lane、派生/转派其他 agent、隐瞒失败、用静态分析替代实测 |

**执行权边界（强制，按作品归属划分）**：主会话 MUST NOT 亲自修改/修复算子源码；MAY 直接执行一次性、确定性的证据命令（环境检查、构建、测试执行、profiling 采集、只读扫描），执行结果 MUST 落盘并绑定当前候选身份，主会话对其原始输出负责。独立验证产物（CPU golden、测试设计、对抗评审、硬件探针）MUST 由非 kernel 作者的 subagent 完成；主会话不得既写 kernel 又独自签发该候选的精度/形式 Gate。单 agent 独立环境按下方运行形态表执行。权威 Gate 只能由主会话输出。

**运行形态区分（先判定再执行）**：

| 运行形态 | 判定 | 执行要求 |
|---|---|---|
| 多 agent 编排环境 | 当前环境存在下方执行分工所列角色或等效 subagent 工具 | 源码修改与设备迭代 MUST 委派 worker；独立验证产物 MUST 委派非作者 subagent；主会话可执行一次性证据命令、分派、监控、独立核验与 Gate 决策 |
| 单 agent 独立环境 | 本 skill 作为独立 skill 使用，无可用 subagent/角色 | 主会话可执行全部工作（含源码修改、构建、精度测试与性能采集），但 MUST 保持与本文件相同的证据纪律（实际命令、原始日志、产物路径、独立核验、fail-closed），并在报告中声明「单 agent 执行」 |

两种形态的 LOADED、精度/确定性/性能证据与 Gate 判据完全相同；单 agent 不降低任何证据标准。

**多 agent 编排环境下的逐 Stage 执行分工（对应角色存在时强制委派）**：

| Stage | 多 agent 环境下的执行者（角色存在时强制委派） | 主会话允许 |
|---|---|---|
| Stage 0 | 环境异常诊断：worker/probe；正常采集无需委派 | 直接执行环境检查命令、核验 lane/证据 |
| Stage 1 | researcher | 核验分析摘要和方案 |
| Stage 2 | kernel-worker（源码修改与调试） | 核验 diff 和源码指纹 |
| Stage 3 | 构建失败诊断/修复：kernel-worker；构建命令本身无需委派 | 直接执行构建、核验日志/DSO/加载结果 |
| Stage 4 | 测试脚本与标杆：precision-probe（须为 kernel 非作者）；测试执行可主会话 | 直接执行测试、独立检查全量结果、输出 Gate |
| Stage 5 | 瓶颈归因/优化分析：kernel-optimizer；采集命令可主会话 | 直接执行 msprof 采集、核验 profiler/性能/快照、输出 Gate |
| Stage 6 | optimizer 主导，worker 实施源码修改与迭代 | 每轮独立复核并决定继续或停止；可执行一次性证据命令做独立重验 |

**证据命令与只读边界**：主会话执行证据命令和只读检索仅用于监控与独立核验，不得扩张为亲自修改 kernel 源码，或代替 subagent 编写独立验证产物（CPU golden、测试设计、对抗评审、硬件探针）。

**权威 Gate 只能由主会话输出。** subagent 的“阶段完成/建议 PASS”只是待核验输入。

### 监控硬要求（主会话 MUST）

1. **分派即带检查点**：brief 中写明预期产物、预期耗时量级和进度信号（日志文件/产物路径）。长时间任务（构建、回归、profiler 采集）必须按日志/mtime/进程状态确认其仍在推进，不得“发了就忘”。
2. **挂死处置**：subagent 长时间无产物更新、无日志增长或进程已退出但无返回时，主会话 MUST 终止该 subagent、回收其 lane/工作区，然后重新分派。多 agent 环境中对应角色持续不可用时：源码修改或独立验证类工作可切换为单 agent 独立环境（主会话执行并在报告中声明），或保持 BLOCKED 并上报 owner；一次性证据命令主会话可直接执行，不因角色不可用而阻塞。**禁止无限等待。**
3. **防单方向耗死**：同一假设/同一报错连续多轮无进展时，subagent 必须返回 handoff；主会话换方向（换 agent、回退 stage、上报 owner），禁止任何 agent 在一个方向上无限迭代。Stage 6 每轮优化必须回到主会话核验，不得连环自迭代。
4. **串行/并行约束**：同一源码树修改串行；同一 NPU lane 上构建、安装、精度、确定性、profiler 与性能测量串行，测量前确认设备独占；lane 由主会话分配，subagent 不得改选。多 agent 结论不一致时，以可复现实测裁决，不得投票放行。

### 常用角色（示例，非硬依赖；与上方执行分工配合；一个 subagent 可覆盖多个 stage，但每个 stage 边界必须暂停待主会话 Gate）

| agent（示例名） | 适合工作 |
|---|---|
| `aog-kernel-worker` | 源码改造、绑定/构建修复、精度修复 |
| `aog-kernel-optimizer` | profiling、瓶颈归因、优化迭代与复测 |
| `aog-researcher` | 源码/资料研究、结构性替代方案探索 |
| `aog-precision-probe` / `aog-hardware-probe` | 精度最小复现定位 / 硬件行为最小实验 |

`aog-*` 为多 agent 环境中的示例角色名，实际可用性取决于当前已安装的 agent；单 agent 独立环境不要求这些角色存在，按上方运行形态表由主会话承担执行。

## 2. MUST cannbot-knowledge

- **每个 Stage 开始前** MUST 通过 `knowledge-query` skill（配置 `CANNBOT_KNOWLEDGE_ROOT`）检索 cannbot-knowledge 中与当前算子/阶段相关的 runbook 卡并加载，输出 `[LOADED] knowledge-query` 及具体卡片路径；各 Stage 的 LOADED 检查点均包含该 Token（Stage 0 以 Step 0.9 + GATE-0 检查项落实）。
- **Stage 0 MUST 完成检索环境验证**：确认 `CANNBOT_KNOWLEDGE_ROOT` 可用、`knowledge-query` 可调用并完成一次 310p 卡冒烟检索，结果写入 `.env_info.md`；未配置或冒烟失败时 GATE-0 BLOCKED，不得进入 Stage 1。
- 检索无命中：记录检索词与“无命中”结论，不得省略检索动作本身。
- 知识卡与 stage 文件/路线包 errata/实测证据冲突时，以演练实证更新更晚的一方为准；无法比较时以本路线实测与 stage 文件为准，冲突记入当阶段报告。

## 3. 性能采集：ops-profiling `--quick`（唯一口径）

- 所有算子的性能对比 MUST 走 `ops-profiling` skill 的 `scripts/msprof_profile_run.sh --quick`（**310P 一律 `--quick`**：`--compare` 的 7 组 aic-metrics 含 310P 非法枚举，不可用）。产物三件套 `performance.json` / `performance.log` / `perf_report.md` 落 `${OP_DIR}`；口径为 msprof kernel 级 Task_Duration 整轮求和，与既有标杆同方法可比。
- **禁止各算子自造采集脚本**；wall-clock 仅作端到端附列，不得作主口径或硬门。
- 瓶颈定位补充可用 torch_npu.profiler 逐 case 采集（配置见 stage_5），不入加速比表。
- 共享/繁忙设备上，msprof 读数与 wallclock 或加速机理明显矛盾（含数据截断坏行）时，MUST 交叉验证并对存疑 case 孤立重测；剔除与替换过程留痕入报告。

## 4. 入口模式与证据接续

| 模式 | 适用条件 | 执行范围 |
|---|---|---|
| `FULL_MIGRATION` | 无可复用证据或用户要求完整迁移 | Stage 0→5；Stage 6 仅在 owner 明确指令+目标值后进入 |
| `RESUME` | 有本路线历史产物与 Gate 证据 | 核验后从最早缺失/失败项接续 |
| `PERF_ONLY` | 已有可信完整精度证据，只需性能 | 入口预检后 Stage 5（→6 需 owner 指令） |
| `OPTIMIZE_ONLY` | 已有可信 Gate-5 基线与精度回归套件 | 入口预检后 Stage 6（需 owner 指令） |

直接入口公共检查（MUST 核验并写入 `${OP_DIR}/perf/<op>/entry_evidence.md`）：①对象/版本身份一致（源码+构建指纹，路径相同不算）；②环境满足 stage_0 复用检查、lane 明确；③产物可独立调用，禁止 CPU/旧二进制冒充；④证据可追溯到实际命令与原始日志/CSV；⑤实现形式合规（核心计算非原生、非胶水 kernel、无 fallback——违规即 `IMPLEMENTATION_FORM=FAIL`，禁止接续，回 Stage 1/2）；⑥直接 Stage 5 追加：Gate-4 无条件通过等价证据（N_PASS==N_TESTS、无未解决 FAIL/NaN/Inf、覆盖达标）+ 本次重新采集性能与双跑确定性；⑦直接 Stage 6 追加：Gate-5 完整证据包 + 不可变 baseline snapshot + owner 指令与目标值。核验通过后记录 `[ENTRY] MODE=<模式> EVIDENCE=<entry_evidence.md 路径>`；不得倒填未经核验的 Gate。

缺证据时只补最低必要项（环境不一致→重做 Stage 0；身份不一致→重建+全量精度；精度缺项→补齐 Stage 4；仅缺快照→归档现有证据即可；性能数据缺失→重走 Stage 5；owner 无优化指令→Stage 5 后停止）。

## 5. Brief 与返回契约（最小集）

分派 MUST 含：op_slug 与任务范围；路线根、本文件与当前 stage 的绝对路径；OP_DIR、环境记录、lane、入口证据与候选身份；允许/禁止改动范围；必加载 reference、必执行命令、预期产物与返回格式；自研实现硬门（禁止原生计算图/胶水 kernel/fallback）；“不得自行输出 Gate、进入下一阶段、换 lane、派生 agent”。

返回 MUST 含：实际改动与候选指纹、执行命令与退出状态、原始日志与产物绝对路径、失败/未执行项、lane/工作区释放状态、建议下一步。主会话独立核验后才输出权威 token。

## 6. Fail-closed

- 证据缺失、过期、身份不一致或无法独立核验时，状态保持 `NOT VERIFIED` / `BLOCKED`，不得输出 PASS。
- subagent 数量、Todo 完成、静态审阅、历史 token 字符串均不构成当前产物有效的证据。
