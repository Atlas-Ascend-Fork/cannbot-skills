# msprof op simulator 采集

> 通用说明：本文档描述 `msprof op simulator` 的采集流程与产出结构，适用于任意 Triton-Ascend 算子。不绑定具体算子/shape。
> 本文档只覆盖**采集**（数据生产）；CSV 解析方法（pipe 占比/热源码行）与瓶颈诊断见 `triton-simulator-optimizer`。
> 采集对象为**真实测试 case 的典型代表**（select_sim_case.py 按工作量中位数选定）；
> mini 几何仅在无真实 task/cases 或策略 A/B/C 均失败后显式降级使用，且必须标注「非真实 case」。
> 策略顺序与交付边界以 [SKILL.md](../SKILL.md) 步骤 4 和「降级与交付边界」为准。

## 环境准备

> ⚠️ **CANN 路径不要硬编码版本号**（不一定是 `cann-8.5.0`）。优先用环境变量 `ASCEND_HOME_PATH`，否则自动探测 `/usr/local/Ascend/cann-*` 下最新的存在目录；显式路径无效时不静默回落到另一安装。

```bash
# SOC_VERSION 按目标芯片替换，如 Ascend910B1 / Ascend910B2 / Ascend910B3 / Ascend910B4 等
export SOC_VERSION=Ascend910B1

# CANN 安装根：与采集、dispatch 探测及 sim_index 使用同一解析实现
CANN_HOME="$(python3 "<skill_dir>/scripts/cann_env.py" --resolve-home)"
[ -z "$CANN_HOME" ] && { echo "未找到 CANN 安装"; return 1; }
source "$CANN_HOME/set_env.sh"
export LD_LIBRARY_PATH="$CANN_HOME/aarch64-linux/simulator/${SOC_VERSION}/lib:$LD_LIBRARY_PATH"

# Triton 侧：simulator 采集必须开启，确保 kernel 强制重新编译且携带行号信息便于指令级定位
export TRITON_DEBUG=1
export TRITON_ALWAYS_COMPILE=1
export TRITON_DISABLE_LINE_INFO=0
```

要点：

- `CANN_HOME` 决定实际版本路径（如 `cann-8.5.0` / `cann-9.1.0` 等），不要写死。
- simulator lib 在 `$CANN_HOME/aarch64-linux/simulator/${SOC_VERSION}/lib`（库文件名为 `libruntime_camodel.so` / `libpem_davinci.so` 等，"simulator" 在**目录路径**而非文件名，故 `find -name '*simulator*.so'` 找不到——须按目录定位）。
- `${SOC_VERSION}` 须与 `--soc-version` 保持一致。

`capture_status`、dispatch 矩阵及 `sim_index` 的 `cann_version` 统一由
`scripts/cann_env.py` 生成，格式为 `cann-metadata-v1:<sha256>`。哈希覆盖安装包内的
`version.info`（包括 compiler/runtime/opp 与架构目录）和安装信息文件的相对路径及内容，
包含构建时间等字段；不以 `latest`、`cann` 等目录名或绝对安装路径代替版本证据。
同一安装的软链别名不改变指纹，同版本号但元数据不同的构建会得到不同指纹。
无效路径、缺失/不可读或无法识别版本的元数据返回 `unknown`，跨轮校验拒绝放行；
旧的目录名指纹也不再作为可比证据，需重新探测并采集，禁止手工给历史产物补填当前指纹。

## 采集命令

```bash
msprof op simulator \
  --application="python prof_small.py" \
  --output=prof_out \
  --kernel-name=<kernel 函数名> \
  --launch-count=1 \
  --soc-version=${SOC_VERSION} \
  --timeout=60
```

关键参数：

- `--kernel-name=<func>`：**只采集指定 kernel 的指令级统计**（过滤辅助 kernel 如 `ZerosLike`/`Empty`/`OnesLike`，否则 `launch-count=1` 会采到先启动的辅助 kernel）。编译后 kernel 名可能带后缀（如 `_mix_aic`），`--kernel-name` 用源码函数名做**子串匹配**即可。
- `--launch-count=N`：采集 N 个目标 kernel 实例。采集 1 个实例即可。
- `--soc-version=${SOC_VERSION}`：指定仿真芯片，需与 `LD_LIBRARY_PATH` 中的 `${SOC_VERSION}` 一致（如 `Ascend910B1`、`Ascend910B2` 等，按目标 arch 填写）。
- `--aic-metrics=...`：**可选，非必填**。不传时默认即产出 `instr_exe.csv`（per-instruction 统计）与 `code_exe.csv`（per-source-line 统计）两张核心表；仅在需要更细的 pipe-utilization 汇总时按需添加（如 `PipeUtilization`、`MemoryUB`）。**禁止当成必填前提**——加与不加不影响两张核心表的有无，徒增参数面。

⚠️ **simulator 不支持 `--launch-skip-before-match`**（那是 board 模式参数）。要跳过辅助 kernel，只能用 `--kernel-name`。

### ⚠️ 关键行为认知（避免误判，必读）

1. **整应用都被仿真，不止 `--kernel-name` 指定的 kernel**：`--kernel-name` 只过滤**采集**哪个 kernel 的统计，**不限制执行**——脚本里 `forward()` 触发的**所有** kernel 都在 simulator 里逐指令执行。因此总仿真时间取决于**整个应用**（所有 kernel × 各自 shape），而非仅目标 kernel。即使只采集其中一个 kernel，若脚本含多个重 kernel 或 case 偏大，仍会很慢/超时。对策：驱动脚本只跑**单个典型 case 的单次 forward**（无 warmup 循环）；真实 case 过大时按「超时与真实 case」的策略 A/B 处理，**不要**靠缩小到 mini 几何来绕（那会改变 workload 语义）。

2. **多 kernel 算子须逐个采集（硬门禁）**：完整门禁流程（AST 枚举全部 `@triton.jit` kernel → 逐个 `--kernel-name` 采集 → 产出采集状态表）见 SKILL.md「采集流程」，此处不重复。**关键原因**：不同 kernel 的流水特征可能不同，只采第一个就交付数据包会漏。

3. **子进程退出码非 0 不一定失败**：目标 kernel 跑完（脚本打印独立行 `DONE`）后，profiler 拆解阶段偶发崩溃（典型如退出码 134 / `std::bad_weak_ptr`），日志出现 `Running task failed, data parsing start`——但 `OPPROF_*/.../` 产物**仍已落盘**。最终判据是**存在的核侧**各自的 instr/code CSV（纯 V/C 算子另一侧无核目录，记 absent 不算缺失）、`trace.json`、`visualize_data.bin` 均存在且非空，日志含独立 `DONE` 行，并由 `capture_status.json` 同时记录 `artifacts_complete=true`、`execution_complete=true`、`verdict=complete`；不要只看进程退出码、四类文件或 Cube/Vector 两侧各自的 instr/code CSV 判成功。缺 `DONE` 时即使 trace 看似完整也判 fail，不用 trace 尾段替代执行完成证据。

## 驱动脚本要求（典型 case 驱动）

驱动脚本由 `select_sim_case.py` 自动生成（`sim_case__<kernel>.py` / `sim_case_shrunk__<kernel>.py`），
其结构即手工编写时的模板：

```python
import importlib.util, torch
spec = importlib.util.spec_from_file_location("task", "<op.py>")   # 任务模块（.json 同目录）
task = importlib.util.module_from_spec(spec); spec.loader.exec_module(task)
torch.manual_seed(0); torch.npu.manual_seed(0)                     # 与 verify/benchmark 同约定
inputs = task.get_input_groups()[CASE_IDX - 1]                     # 典型 case 原样入参（1-based）
# （策略 B 时在此应用 overrides：仅改张量 shape，attr 不动；数值可安全重建）
spec = importlib.util.spec_from_file_location("impl", "<impl.py>")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import torch_npu  # noqa
dev = torch.device("npu")
inputs = [move_to_device(x, dev) for x in inputs]
mdl = m.ModelNew().to(dev)
out = mdl(*inputs)          # 单次调用（无 warmup 循环）
torch.npu.synchronize()
print("DONE")
```

要点：

- **真实 case 原样入参**（策略 A）：通过任务模块的 `get_input_groups()/get_inputs()` 加载，
  禁止自行 randn 构造冒充；seed(0) 与 verify.py 一致，保证 dispatch 与真实 benchmark 观测相同。
- **单次调用**（无 warmup 循环）。注意"单次 forward"仍会触发算子的**所有** kernel（见上文"整应用都被仿真"）——驱动脚本针对单一典型 case，仿真时长由该 case 的真实大小决定。
- 若 kernel 用 `torch.zeros_like`（atomic 累积的输出需零初始化），会产生 `ZerosLike` kernel launch，必须用 `--kernel-name` 跳过。
- 采集是**只读观测**：驱动脚本只构造输入，禁止为"好测"而修改 kernel 逻辑。
- **构建期成本归 `--cpu-construct` 管**（`select_sim_case.py` 可选开关）：选 case 写法
  `get_input_groups()[CASE_IDX-1]` 须先**全量构建所有 case**（Python 语义：取下标前函数
  必须执行完），而采集态下每次 launch 都带逐指令统计开销（实测放大约百倍）——多 case
  任务的构建期 randn 发射会吃满采集窗口，且**策略 B 的 spec 只缩选中 case 的 forward
  工作量、缩不到构建期发射**。开关生成的驱动在构建段 monkeypatch `torch.randn` 强制
  `device='cpu'`、仅选中 case 上 NPU、进 forward 前还原拦截：任务模块零改动、verify
  契约（seed(0)/全量列表语义）不变、复验门禁照常强制；数值安全性同「策略 B 重建」契约
  （dispatch 由 shape/attr 决定）。判别方法：裸跑驱动（不经 msprof）秒级 DONE 而采集态
  超时 → 即此症。实测（950PR/20 case）：构建裸跑 2.6s、采集态 720s 未完成（卡在构建期），
  加开关后数分钟 complete。附带收益：HBM 从"全量 case 驻留"降为"仅选中 case"。
  ⚠️ 只拦截 `torch.randn`：任务模块若用 `torch.rand/randint` 等其他工厂在 NPU 构建，需按需
  扩展拦截面；kernel 内含数据相关分支（如 `tl.where(x>0)` 路径）时数值源差异的风险与策略 B
  重建同级。

### 驱动加速改造（可选）：单 case 构建 + 仿真预算自定时

采集窗口统计**整个应用墙钟**（import/构建/编译/仿真全在内）。两项驱动改造可把窗口全部
留给 kernel 仿真（约束、接入闸门、模板、完整性裁决与 round_meta 记录要求见
`driver-acceleration.md` 与 `examples/`，SKILL.md 认知 9 为摘要）：

- **单 case 构建**：task 加法式提供 `get_input_case(idx)`（前提：每 case 独立播种
  SEED0+下标，单 case 结果与全量构建取 [idx-1] 逐字节一致；接入闸门=torch.equal 双路
  对拍 PASS），驱动改调该接口——消除全量构建墙钟；`--cpu-construct` 治构建期 NPU 发射
  放大，本改造治构建墙钟，二者正交可叠加。
- **仿真预算自定时**：forward 前启动 Timer，到点自发 SIGINT（与外部 SIGINT 同通路：
  KillBinaryProcess → existing data saved），`SIM_BUDGET_S` 全部留给仿真；
  collect.sh `--timeout` 退化为兜底（建议放大至 900s）。只有预算内自然完成并输出
  独立 `DONE` 行才判执行完整；无 `DONE` 一律 fail，trace 尾段只能辅助排查，不能替代完成证据。
- **指纹提示**：task 文件改动 → task_sha256 变化 → 与改动前历史轮 `comparability=false`；
  建议一次性接入并保持稳定。

## 采集策略：A 窗口采集 / B 收缩复验 / C 缩分核

真实 case 的 shape 可能远超 simulator 舒适区（如 N=5041 的 attention case，全量仿真 40min+）。
按 A → B → C（先 4 后 1）应用；仍失败才显式降级 board 或 mini。

**策略 A：窗口采集（默认，仅完整执行可交付）**

- 真实 case 原样仿真，`--timeout`（默认 180s）为部分采集窗口：到点由 **collect.sh 对 app
  python 进程发 SIGINT** 强杀、保存已仿真部分并继续 parse。源码机制：
  `csrc/op_runner/runner_impl/exec_binary_runner.cpp` 的 `KillBinaryProcess()` →
  `Profiling::Task::inExitMode` → "existing data has been saved for subsequent
  analysis"——本质是模拟终端 CTRL-C。
- ⚠️ 触发用**外部 SIGINT**（`pkill -INT -f <驱动脚本名>`），不用 msprof 内置 `--timeout`
  ——910B 实测内置 timeout 不按设定秒数生效（设 180s，模型实跑 547s）。
- **交付门槛 = 产物完整 + 执行完整**：`*_instr_exe.csv` 与 `*_code_exe.csv`
  非空 + `trace.json` + `visualize_data.bin`，且日志含独立 `DONE` 行。
- **成功判据（两态）**：complete（两项完整性均满足）/ fail（缺产物、缺 DONE 或窗口截断
  → 转策略 B）。判读结果写 `<out>/capture_status.json`，包含 `soc_version`（实际使用的
  仿真目标，已按 `platform_config` 规范化）、`artifacts_complete`、
  `execution_complete`、`done_seen`、`window_interrupted` 与 `failure_reason`，
  `build_sim_index.py` 透传为 `sim_index.json` 的 `capture` 字段。
- ⚠️ **偏置警示（不交付部分数据的依据）**：部分仿真的 pipe 占比代表**已仿真前段，非稳态
  主循环**。实测对照（同一 kernel）：5min 部分采集得 VECTOR 88%，43min 全量得 SCALAR
  75%——截断数据会给出完全不同的占比结论，因此即使四类文件齐全，缺 DONE 或窗口截断也
  一律 fail，偏置占比不得流入诊断；缺口由策略 B 的完整收缩仿真补齐。

**策略 B：收缩副本（策略 A 失败时——保单迭代工作量，缩 program 数 × 迭代次数）**

把算子仿真工作量抽象为：**program 数 × 单 program 内循环迭代次数 × 单个迭代工作量**。

- **冻结单个迭代工作量**（语义与负载特征不变的关键）：dtype、head_dim、BLOCK 相关参数
  （由 ≤128 的维度、head_dim 等决定）、group_size / feature_shape / mask 存在性等
  路径决定 attr。
- **只收缩 program 数与迭代次数**：>128 的大维度（seq_len / batch / 组数等）。
  例：深 K attention 的 `N=5041 → 256`（迭代次数 40→2），`d=640` 不动（单迭代工作量不变）。
  ⚠️ 收缩前先读 forward 的分派代码确认路径门槛（如 staged 链的 `progs = B×win×heads×nmb
  ≥ 256` 类阈值）——缩过头会掉进 fallback 分支，触发 UB 编译错或路径改变。
- **强制复验（硬性要求）**：`select_sim_case.py --shrink-spec` 对缩小几何重新探测，
  kernel 集合与各 kernel launch_count 必须与源 case 完全一致才采纳；否则自动回退真实 case
  并记录 `shrunk_rejected`；随后以真实 case 为基准进入策略 C，不沿用失败副本。
  **禁止跳过复验，禁止采纳改变 dispatch 语义的副本，也不能从 B 直接跳到 board/mini。**
- 收缩规格由 Agent 依据 dispatch 矩阵中捕获的 grid / arg_shapes 证据编写
  （哪些轴是 program 维/迭代维、哪些是单迭代工作量维），脚本只负责机械执行与复验。
- **spec 复用约定**：`--shrink-spec` 缺省时只自动复用当前 output-dir（本轮 roundsN）
  下已有 `shrink_spec.json`，不会寻找上一轮。跨轮须先显式拷贝上一轮 spec 到本轮，
  同一 spec 只是同版本归因对比的必要条件，还须校验 impl/task/同名 JSON、SOC、CANN
  及仿真模式。优化前后允许 impl 不同，但须记录各版指纹并在相同真实 workload 下另测收益；
  完整规则见 [SKILL.md](../SKILL.md)「跨轮对比：复现与优化收益」。

**策略 C：缩分核阶梯采集（A/B 失败后，先 4 后 1）**

- 以真实 case 为基准，只缩 grid 来源的分核维度（head/batch/q_chunk 等）到 4，再到 1；
  保留迭代维度和单迭代工作量，用策略 B 同款 `--shrink-spec` 机制复验 kernel 集合及 launch_count。
- 使用 `--timeout 0` 等待自然完成，但仍受整体硬上限保护；缺 DONE、截断或缺产物均失败。
  驱动生成、上限与产物完整性细节见 SKILL.md 步骤 4/5。
- 两档仍失败才降级；board 标注缺指令级数据，mini 标注「非真实 case」。两者都将原因、
  方式、实际 workload 和产物位置写入采集状态表，不能冒充完整 simulator 数据包。

## 产出结构

```
prof_out/OPPROF_<timestamp>_<id>/
└── simulator/
    ├── core0.cubecore0/        # Cube 核（每核一个子目录）
    │   ├── core0.cubecore0_instr_exe.csv   ← per-instruction 统计（哪种指令热）
    │   ├── core0.cubecore0_code_exe.csv    ← per-source-line 统计（哪一行热）
    │   └── trace.json
    ├── core0.veccore0/         # Vector 核 0
    ├── core0.veccore1/         # Vector 核 1
    └── ... core1..coreN
```

> **路径定位用 `find`，不要硬编码层级**：不同 msprof 版本/参数下，CSV 可能在 `OPPROF_*/simulator/coreN.*/` 下，也可能多一层（如 `device0/` 或 `<kernel_name>/0/`）。统一用：
> ```bash
> find prof_out -name "*_instr_exe.csv" -o -name "*_code_exe.csv"
> ```
> 拿到实际路径后再判定/交接，避免路径假设错误。

910B 系列每个物理核含 1 cubecore + 2 veccore（Cube:Vec=1:2，不同代际核结构可能不同，以实际芯片为准）。

> **⚠️ 数据包完整性 = Cube + Vector 核各自两张 CSV 都在（共 4 张）**：每个核目录下都有 `*_instr_exe.csv` + `*_code_exe.csv` 两张表。Cube 核（`core0.cubecore0/`）和 Vector 核（`core0.veccore0/`）的表都要采集齐全——两核数据**互补**（Cube 侧记录空等类指令分布，Vector 侧记录 load/store/逐元素/标量分布），缺 Vector 侧的数据包对下游解析/诊断方不完整，须在采集状态表标注。

轮级交付统一放在 `<workdir>/simulator/roundsN/`：产物目录为 `roundN__<kernel>/`，日志为
`log/roundN__<kernel>.log`，总清单为 `sim_index.json` 的 `rounds.roundN`。`collect.sh`、
`collect_all.sh` 和 `build_sim_index.py` 在轮目录内会自动推导 tag，显式 tag 与轮号不一致即失败。
清单只有同时满足 `capture.verdict=complete`、`artifacts_complete=true`、
`execution_complete=true` 和磁盘四类非空产物才记 `status=collected`，并记录
`trace_json`、`visualize_data`、`capture_status` 等 POSIX 相对路径。旧格式仅兼容明确
`mode=full`、`verdict=complete` 且非 partial 的记录；旧 `partial + complete` 不予交接。

交给 `triton-simulator-optimizer` 时执行其 `profiling.py archive import-simulator` 整轮交接，
目标为 `output/opt_iter_N/profiling/collections/simulator/roundsN/`；默认相对软链，`--copy`
生成自包含副本。不得绕开清单逐 kernel 拷贝，也不得交接 failed/pending 或代码指纹不一致的轮次。

## 多 kernel 并行采集

- **实例独立性**：每个 kernel 的 `msprof op simulator` 是独立进程，产物目录
  （`<tag>__<kernel>/`）天然隔离——并行采集不改变语义、不改变产物布局、不引入相互覆盖。
- **并发度约束**：每个 simulator 实例约占 **24 个仿真 worker 线程 + 数 GB 主机内存**
  （驱动脚本会构建全部 case 的输入张量）。`--jobs` 建议取 `min(kernel 数, nproc/24,
  可用内存/单实例峰值)`；并发过高只降低单实例速度，不会损坏采集。
- **失败粒度**：单个 kernel 失败（超时/无 CSV）不影响其他实例；用 `collect.sh --kernel <k>`
  单独重采即可，无需整批重跑。`collect_all.sh` 结束时输出逐 kernel 汇总表。

## 仿真卡死/超时排查

- **症状**：`msprof.log` 停在 "Extract N relations from kernel" 不动，python 子进程 CPU 飙高（1h+），只产出 `dump/` 无 `simulator/`。
- **原因 1**：kernel 含 `atomic_add`（跨核写竞争），simulator 串行化仿真极慢。
- **原因 2**：shape 过大，或脚本含多个重 kernel（整应用都被仿真，见上文）。
- **原因 3**：**采集态构建期逐发射统计开销**——多 case 任务 `get_input_groups()` 全量构建
  （发射次数 = case 数 × 每 case 张量数，单次成本放大约百倍），窗口耗在目标 kernel 发射
  之前。特判：日志只有输入构造 kernel（如 `StatelessNormal`）的 skip 行、目标 kernel 从未
  出现，且**裸跑驱动（不经 msprof）秒级 DONE** → 即此症（实测 20 case：裸跑 16s，
  采集态 240s/720s 两轮均未完成）。
- **处理**：杀进程；按序——① 原因 3 症状 → `select_sim_case.py --cpu-construct` 重建驱动
  重采（构建发射落 CPU），仍慢再叠加策略 B 收缩（注意 spec 缩不到构建期发射，顺序不能反）；
  ② 其余原因 → 先确认 `--timeout` 足够（策略 A），超时/卡死则走策略 B 生成收缩副本并复验
  路径一致后重采。B 复验失败先回退真实 case 并记 `shrunk_rejected`；B 未完成采集时转
  策略 C（先 4 后 1，均强制复验）。C 仍失败才显式降级 board 或 mini，并在采集状态表
  标注降级原因、方式、实际 workload、产物位置及数据限制。

## board 模式（降级备选，快但粗）

```bash
msprof op --application="python script.py" --output=out --aic-metrics=PipeUtilization,MemoryUB
```

board 模式跑真实 NPU，通常秒级完成，给 kernel 总时间 + pipe 概览，但**无 per-instruction CSV**。
在 A/B/C 均失败后可保留真实 workload 做 board 降级采集；在采集状态表标明缺失能力，
原 simulator 记录仍为失败，不得将 board 结果通过 `archive import-simulator` 冒充完整 trace 交接。
board 不等于非真实 case；只有 mini 使用构造负载，必须标注「非真实 case」。
