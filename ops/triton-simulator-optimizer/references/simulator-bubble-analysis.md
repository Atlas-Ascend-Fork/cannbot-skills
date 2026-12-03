# 仿真数据分析：pipe 气泡定位

> 来源：profiling 方案（用户提供）。仿真数据用于定位 pipe 中气泡出现的原因，
> 尽可能消除气泡，让某个 pipe 达成 bound 条件（占比超过 50%）；理想终止是所有
> 管线实现掩盖、某 pipe 形成绝对 bound（占比超过 80%）。

数据输入：`triton-simulator-optimizer` 仿真产物 `trace.json`（Chrome Trace Format）。先经
`profiling.py archive import-simulator` 整轮交接，再从
`profiling/collections/simulator/roundsN/sim_index.json` 的目标 kernel
`artifacts.trace_json` 定位。只消费 `status=collected`、`capture.verdict=complete`、
`artifacts_complete=true` 且 `execution_complete=true` 的数据包（Cube/Vector 两侧各自的 instr/code CSV 非空 +
trace.json + visualize_data.bin 齐全，且日志含独立 DONE 行）——缺 DONE、窗口截断
及其他部分仿真的占比代表已仿真前段而非稳态，偏置数据不得流入诊断。

## trace.json 结构与分析口径

```json
{
  "traceEvents": [{
    "ph": "X", "ts": 3.568, "dur": 0.001,
    "pid": "core2.veccore1",     // 计算核.子核（coreN.cubecoreN / coreN.veccoreN）
    "tid": "SCALAR",             // 指令队列（PIPE）：SCALAR / MTE2 / MTE3 / VECTOR / CUBE / FIXP / ...
    "name": "MOV_XD_IMM",        // 指令名
    "args": { "code": "/path/kernel.cpp:22", "pc_addr": "0x10d0d000" }
  }]
}
```

- **两种结构分别识别**：子核文件通过 metadata `process_name` 建数字 pid→pipe 映射；
  上例为合并文件，`pid=coreN.子核N` 标识子核，`tid` 标识 pipe，不能把两种结构都视为 pipe=tid。
  相应基础形态（**1C+2V**：1 个 Cube 子核 + 2 个 Vector 子核）有 **18 个 pipe**；
  这不是所有架构的固定数量。实际 pipe 清单从 trace 的 metadata 事件
  （`ph="M"`, `name="process_name"` / `name="thread_name"`）**动态发现**，禁止硬编码。
- **有效活跃区间（eff）**：筛 `ph="X"`，剔除 WAIT_FLAG/BAR，再归并 `[ts, ts+dur)` 区间；
  含同步等待的队列占用单独记 queue，不能替代 eff。
- **空泡**：在声明的统计窗口内取 eff 的补集；空泡率 = 1 − eff 并集时长 / 窗口时长。
  物理 idle 与等待驻留须分别解释，不能对重叠事件直接求和。
- **WAIT_FLAG 事件**：trace 中的等待标志事件，指明空泡期间在等哪个 pipe/资源——
  这是空泡**成因**归因的直接证据。

## 解析步骤（用 `scripts/profiling.py trace analyze` 执行）

脚本一次解析完成下述第 1-5 步并输出（pipe 活跃 / 掩盖矩阵 / WAIT_FLAG 归因，
落统一 trace_analysis.json 的 overlap 板块）：

```bash
# 单个子核 trace（快速定位）
python3 {skill_path}/scripts/profiling.py trace analyze <OPPROF_*/simulator/coreN.veccoreM/trace.json>

# 整目录自适应分析：只聚焦第一个核心的 1C+2V（vector 型无 cubecore、cube 型无
# veccore、mix 型全有——按 core0.* 实际存在者自适应选取，pipe 个数动态发现）
python3 {skill_path}/scripts/profiling.py trace analyze --dir <OPPROF_*/simulator> \
    --json trace_analysis.json
# 可选：--threshold 10（掩盖失效阈值%）、--min-activity 1（噪声 pipe 过滤）、--top 8
# 人工核对：打印 pipe 的原始/归并活跃区间与源事件原文（对照 trace.json 验证用）
python3 {skill_path}/scripts/profiling.py trace analyze <trace.json> \
    --show-intervals MTE2 VECTOR --max-show 10
# 完整区间数据导出（raw_intervals 与 ph=X 事件一一对应，可逐条对照 trace.json）
python3 {skill_path}/scripts/profiling.py trace analyze <trace.json> \
    --export-intervals intervals.json
# pipe 间依赖图：flow(s/t 按 id 配对) × WAIT_FLAG × SET_FLAG 三源交叉 + 传播时延
python3 {skill_path}/scripts/profiling.py trace analyze --dir <OPPROF_*/simulator> --deps
```

**依赖证据（trace.json 内三份显式编码，语义已实测标定）**：
- flow 事件（`ph="s"/"t"`，按 `id` 配对）：`cat="AToB"` 表示 **B 依赖 A**（A=SET_FLAG/
  触发方，B=WAIT_FLAG/等待方；**s 事件在触发方 A、t 事件在等待方 B**——源码
  `GetFlowEvents`：`cat = setPipe + "To" + waitPipe`），两端 ts 差 = 依赖传播时延；
- WAIT_FLAG 指令（等待方视角）：`args.detail = "PIPE:A,TRIGGERPIPE:B,FLAGID:n"`；
- SET_FLAG 指令（置位方视角）：detail 同编码。

合并 trace 的 SET_FLAG/WAIT_FLAG 可被转换为 B/E 配对事件和 s/t flow，不能只筛 X 或只找
WAIT_FLAG；需结合 SET 与 WAIT 两端解释依赖，B/E 按同线程配对。子核 detail 与合并
flow 的读法须区分；有效工作区间仍按下述 eff 口径计算，不能把同步等待当作工作。
三源对同一条边的计数应一致（实测 recur：VECTOR 依赖 SCALAR 边 flow/WAIT/SET
均 892）——不一致时以 detail 为准并核查解析。

脚本内部口径（修改脚本前必读）：

1. 加载 trace.json，从 metadata（`ph="M"` 的 `process_name`）建 pipe 映射并枚举全部
   pipe——**动态发现，禁止硬编码**；两种结构自动识别（子核文件 pid=数字 pipe ID /
   合并文件 pid="coreN.子核N"+tid=pipe 名；掩盖度是子核内 pipe 对的属性，优先用子核文件）。
2. 逐 pipe 收集 `ph="X"` 事件 → 活跃区间序列；**pipe 内并发区间先归并为互不相交集合**
   （否则交集按在途份数重复计数）；原始忙碌和 >100% span = pipe 内在途并发，
   即双缓冲已生效的证据（与 pipe 间掩盖度是两个独立指标）。
3. **pipe 活跃四口径**（`ph="X"` 是事件类型过滤，剔不掉空等——WAIT_FLAG/BAR 本身
   就是占队列的 X 事件，须按 `name` 剔）：`merged%` 物理队列占用（含等待/汇合）→
   空泡率 = 100 − merged%；`wait%` 其中 WAIT_FLAG 空等占比（**逻辑空泡**）；`bar%`
   其中 BAR barrier 汇合占比（同步，非计算）；`eff%` 剔除 WAIT_FLAG 与 BAR 的有效
   计算。屏蔽集 `SYNC_BLOCK_INSTR = {WAIT_FLAG, BAR}`（SET_FLAG 为置位方、1 cycle，
   不屏蔽）。实测示例（recur core0.veccore0）：VECTOR 队列占用 96.2% 但 wait 49.9% →
   有效仅 46.3%——「队列假忙」会把空等误判成计算，诊断递推类 kernel 必看 eff%。
4. **活跃区间与掩盖矩阵（v3 口径，强制）**：**活跃区间 = pipe 全部 `ph="X"` 事件
   剔除等待类指令（`SYNC_BLOCK_INSTR = {WAIT_FLAG, BAR}`）后的归并区间**；
   掩盖矩阵的重叠度与空泡归因的覆盖率**一律基于活跃区间**——等待指令占队列但
   非工作，用队列占用口径会把「双方同时在等」误计为掩盖（实测 recur：
   MTE2×VECTOR 占用口径 53.93% vs 活跃口径 6.75%——搬运躲在了 VECTOR 的等待
   时间里，与有效计算实际串行）。重叠度 = **max(交集/活跃A, 交集/活跃B)**（=
   交集/min(活跃A,活跃B)，即「用时较少一方的活跃被对方覆盖的比例」）——分母
   不用并集：并集会惩罚用时少的 pipe（短 pipe 即便被完全覆盖 Jaccard 也低）。
   **<10% 命中掩盖失效**；活跃 <1% span 的噪声队列不进矩阵。注意：PPT 六对以外
   的 pipe 对（如 SCALAR×SCALARLDST，同一标量单元的两队列）低重叠属结构必然，
   不构成掩盖失效结论。

   **pipe 对与整体重叠分别说明，不套用同一分母和阈值**：

   | 指标 | 区间与分母 | 用途/阈值 |
   |---|---|---|
   | 普通 pipe 对 | 两 pipe 的 eff 交集 / min(活跃A,活跃B) | 适用 pipe 对 <10% 为掩盖失效 |
   | `cv_union.overlap_pct` | C 侧 CUBE/MTE1/MTE2/FIXP 与 V 侧 VECTOR/MTE2/MTE3 各自 eff 并集，再取两侧交集/并集 | 展示整体有效工作重叠，不直接套 ≥30% 达成线 |

   C 内双流水取 `max(C_MTE1_MAC, C_MTE2_MAC)`，V 内取 `V_MTE2_VEC`，均以 ≥30% 判定；
   详见 `dual-pipeline-judgment.md`。`cv_union` 只描述整体有效工作重叠程度，不能独立
   证明跨核流水生效或性能收益；缺少对应 C/V 侧时记不适用。跨核归因应检查迭代级
   执行区间与 SET/WAIT 依赖关系，不能仅凭一个重叠百分比下结论。

   **`cv_union` 偏低不等于未生效**：该比例受 C/V 两侧**工作量不均衡**（一侧只做少量
   搬运/计算）和**非重叠搬运段**影响，两侧有效区间大小差一个量级或搬运与计算本就错位时，
   Jaccard 会天然偏低。因此 20% 只能说明“整体重叠不多”，不能据此判定跨核流水未生效；
   须用迭代级执行区间与 SET/WAIT 依赖/阻塞证据归因，**性能收益另用同 workload 的实测耗时
   确认**（pipe 占比与重叠率都不能替代 wall time）。同理也不能由该比例直接宣称收敛或加速。

   **单维达成 ≠ 整体收敛**：任一 pipe 对（C 内 `max(C_MTE1_MAC,C_MTE2_MAC)`、V 内
   `V_MTE2_VEC`）达到 ≥30% 只说明该侧掩盖达成，不得据此宣称 converged / exhausted。
   整体收敛仍须四项同时成立：稳态 busy ≥95%、C 掩盖达成、V 掩盖达成、无★阻塞点；
   其余维度未达或存在阻塞证据时，按未收敛继续定位。跨核是否流水另查迭代级执行区间
   与 SET/WAIT 依赖，不能用一个整体重叠百分比（`cv_union`）代替。

5. **每 pipe 空泡率与成因（默认输出第 3 段，自动合成）**：空泡(P) = 活跃区间(P)
   的补集 = 物理空闲(100−队列占用) + 等待驻留(WAIT_FLAG 记录在 P 队列的部分)；
   覆盖率 (Q,空泡) = |活跃(Q) ∩ 空泡| / |空泡|（只算他人真干活）。成因合成规则
   （按优先级）：「P 等谁」（detail 的 PIPE:=P，等待方视角，>15% span 判依赖链
   主导）→「谁等 P」（TRIGGERPIPE:=P，**被依赖方=瓶颈供给**）→ 物理空闲为主
   （附空泡期间活跃 top，判节拍/碎片）→ 近饱和(<5%)。⚠ detail 缩写须归一
   （VEC→VECTOR，PIPE_ALIAS），否则等待边接不到 pipe 上。
6. **WAIT_FLAG 归因**以事件 `args.detail`（`PIPE:x,TRIGGERPIPE:y,FLAGID:z`）为准——
   事件自身 pid 与等待方/触发方不保证一致，**禁止按 pid 归因**。
6b. **阻塞点 → 代码位置归因（重点输出，缺一不可）**：WAIT_FLAG / BAR 事件的
   `args.code` 携带源码位置（`/path/kernel.py:LINE`）——按（code 行, 边）聚合
   Σdur 与次数，产出「哪一行代码在等谁、等了多久」的阻塞点清单，与空泡率表
   互相定位。**脚本化**：`scripts/profiling.py trace blocking <trace>` v3 直接产出
   三张带 **源文件:行 + 源码语句** 的表——按执行行（独占执行期归因到执行方指令行）、
   按等待行（哪一行在等）、执行→等待 联合定位（依赖链可视化）。注意：
   - `args.code` 可能多行（`\n` 分隔），取用户源文件行、弃 `internal:0`；
     脚本取首个非 internal 帧为主帧，其余计为内联帧数展示；
   - **WAIT_FLAG_DEVI 的 code 是编译器内部标签**（常指向 host 侧函数行），
     不参与代码归因（DEVI 只有边级统计）；脚本统一标记为 `internal`；
   - 行标签存在错位噪声（跨 kernel 区间 / host 行），与源码区间核对，
     越界行一律隔离（同 SKILL.md 认知 1c）；脚本以事件占比最高文件为
     主源文件，非主源文件的行自动标 `⚠外部`。
6c. **根因 → 代码位置强制规则（所有 trace.json 根因结论缺一不可）**：从 trace.json
   得出的每一类根因都必须落到代码位置（`args.code` 的 源文件:行），否则结论不得进入报告：
   - 等待边（WAIT_FLAG/BAR）→ 等待指令自身的 code 行（口径 6b）；
   - 阻塞点（独占执行期：1 pipe 执行 + 其余等待）→ **执行方**当前指令的 code 行
     （`scripts/profiling.py trace blocking <trace>`）；
   - 掩盖失效对（重叠度 <10%）→ **双方各自的主导代码行**（活跃区间按 code 聚合
     Σdur top，`profiling.py trace blocking <trace> --pairs`；噪声管道活跃 <1% span 不进矩阵）；
   - 空泡 / Top 气泡 → 归因到该 pipe 等待边的 code 行（等待类）或物理空闲期间的
     他方执行行（节拍类）；
   - DEVI / `internal:0` / host 行标签 → **显式标注「编译器插入，无用户行」**，
     以 `pc_addr` 或所在循环体代定位，禁止硬配一个用户行充数。
7. 输出两个粒度的结论（见下表 + 报告格式）。
8. **每 pipe 内部空泡分位数**（`gap_stats`，2026-11 吸收官方案例口径）：
   相邻归并活跃区间 `gap = next.start − cur.end`（只算内部空泡，不含窗口首尾
   填充/排空段），报 p50/p90/p99/max——**p50 是稳态节拍间隙，p90+ 暴露病态
   长空洞**（来源：msopprof example/sample_sim_analysis：优化前 Vector MTE2
   空洞 p90=11.318µs、RVECEX p99=3.276µs，优化后 p99 收敛到 0.015µs；
   优化前后同 pipe 同分位数对比是收敛验证口径）。

> V_C 掩盖（整体 C 流水 × V 流水）需跨子核聚合 C/V 侧 pipe，脚本不自动判定，
> 由分析者基于各子核结果聚合。实测样例见 `profiling` 报告 §4（ChunkGatedDeltaRule
> opt_iter_4 活跃口径：MTE2×VECTOR 6.75%★、MTE3×VECTOR 46.57%、VEC←SCALAR 等待 57% span）。

## 气泡问题定位表

| 气泡问题定位 | 判定条件 |
|---|---|
| C_MTE2_MTE1 掩盖失效 | 计算两个 pipe 的重叠度，重叠度 <10% 命中 |
| C_MTE1_MAC 掩盖失效 | 同上，重叠度 <10% 命中 |
| C_MAC_FIXPIPE 掩盖失效 | 同上，重叠度 <10% 命中 |
| V_MTE2_VEC 掩盖失效 | 同上，重叠度 <10% 命中 |
| V_VEC_MTE3 掩盖失效 | 同上，重叠度 <10% 命中 |
| V_C 掩盖失效 | 整体 C 流水和 V 流水的重叠度，重叠度 <10% 命中 |
| PIPE 数据阻塞 | 等待标志为 `MTE*_WAIT`（等待数据搬运） |
| PIPE 标量计算阻塞 | 等待标志为 `SCALAR_WAIT` |
| PIPE 资源竞争 | 需要结合 ResourceConflictRatio.csv 分析 |
| PIPE CV 阻塞 | 等待标志指向其他计算核心 |
| PIPE 多核合作阻塞 | 代码中涉及多核规约，且多核出现 idle 事件 |

判定优先级建议：先查掩盖类（结构性问题，决定整体排布）→ 再查阻塞类（WAIT_FLAG
直接归因）→ 资源竞争与多核合作需结合 CSV 与代码，证据不足如实标注。

## 成因 → 消除方向

| 成因 | 消除方向 | 可优化性 |
|---|---|---|
| 掩盖失效（C_MTE2_MTE1 / C_MTE1_MAC / C_MAC_FIXPIPE / V_MTE2_VEC / V_VEC_MTE3 / V_C） | **使能双流水（双缓冲）**，重叠搬运与计算；增加并行度 | ★ 可优化（本表主要目标） |
| 数据阻塞（MTE*_WAIT） | 双缓冲；增大单次搬运量、访存连续化减少搬运次数 | ★ 可优化 |
| 标量计算阻塞（SCALAR_WAIT） | 简化标量逻辑、参数预取、输入标量常量化 | ★ 可优化 |
| 资源竞争 | 按上板 ResourceConflictRatio.csv 子表处理（改 stride / 调调度） | △ 结合上板 |
| CV 阻塞 | 调整 Cube/Vector 任务配比（AIC:AIV），或流水重排 | △ 视依赖结构 |
| 多核合作阻塞 | 合理化分核、减少/异步化跨核规约 | △ 视代码 |
| 正常发射间距 / 首尾 tile 填充排空 | 结构性开销 | ✗ 基本不可优化 |

> 「是否可优化」必须逐 pipe 给出：可优化空泡占比高 → 消气泡收益大；以结构性
> 开销为主 → 消气泡无益，回到占比靠前的 pipe 做计算优化或重排流水。

## 输出格式（并入报告 §4）

以下“18 pipe”仅指相应架构的 **1C+2V 基础形态**；实际分析必须按 trace 动态发现
子核与 pipe，不得为凑满 18 条编造缺失泳道。`VRF*/VREG*` 仍未证实，不得列为必需输出。

```markdown
### pipe 空泡情况（示例：1C+2V 基础形态共 18 pipe；以实际发现为准）
| 子核 | pipe | 活跃占比 | 空泡率 | 空泡原因（定位表条目） | 代码位置（源文件:行） | 是否可优化 |

### 每核心空泡统计
| core | idle 空泡占比 | 主导原因 | 是否可优化 |

### 掩盖矩阵（pipe 对重叠度，仅列 <10% 命中项）
| pipe 对 | 重叠度 | 判定 | 双方主导代码行（各自 Σdur top） |

### 阻塞点 → 代码位置（WAIT_FLAG/BAR 按 args.code 聚合，Σdur 降序）
| 源码行 | 等待边（PIPE←TRIGGERPIPE,FLAGID） | 次数 | Σdur | 所属 pipe |

### Top3 空泡（按时长降序；根因必须带代码行）
#1 [类型] gap=XXus @ coreX.pipeY | 根因：WAIT_FLAG=... @ kernel.py:LINE | 优化：...

### 阻塞点（独占执行期：1 pipe 执行 + 其余等待）
| 执行 pipe | 代码行 | Σdur | 期间等待的 pipe |
（DEVI 等编译器插入的同步在此表标注「无用户行」并给 pc_addr/循环体定位）
```

## 注意事项

- **单位校验（实测标定，CANN 9.0.0 msprof op simulator）**：trace 文件头声明
  `displayTimeUnit: "ns"` 但 **ts/dur 实际单位是 µs**。标定证据：dur 100% 量化在
  **1.85GHz 仿真时钟周期**（1 cycle = 1/1850 µs ≈ 0.5405ns）上——`dur × 1850`
  恒为整数，最小非零 dur 恰为 1 cycle；span 按 µs 解释与板级时长覆盖率自洽
  （实测 143.9µs ≈ 板级 668.7µs 的 21.5%，部分采集），按 ns 则物理不可能。
  查看器若忠实按声明单位显示会差 1000 倍；结论一律按相对比例采信。
  （对比：cannsim/npusim 家族 ts 单位是 ns——两族工具声明与实际相反，勿混用。）
- **ts 不从 0 开始**：trace 时间轴含 app 启动偏移（实测起点 ≈124.3µs）；绝对 ts
  无意义，区间长度与相对位置才有意义。timeline 查看器常把 track 起点归零显示。
- **覆盖校验**：trace 覆盖时长应与 kernel 量级相符；碎片 trace（只覆盖启动段）
  不采信。
- **口径一致**：跨轮对比气泡率变化前，确认 sim_index.json 的 comparability
  （impl/task 指纹一致），否则无对比意义。

## 口径对齐注记（外部来源：msagent pipeline-analysis）

- **等待 ≠ 空泡**：同步等待区间另做并集，等待总量与空泡总量不是互斥分解，禁止相加。
- **重叠/覆盖率占比必须声明分母**（观察窗口 W 或某 pipe 忙碌时间），跨口径对比无效。
- **A5 新泳道**：PUSHQ / RVECLD / RVECEX / RVECST / RVECLP / RVECSU（RVEC* 归并进
  VECTOR，VF 父级范围与内部 RVEC 不重复统计；PUSHQ = VF/SIMT 类指令泳道（官方
  文档释义），非工作 pipe，按辅助队列剔除）。
- **gap 口径**：区间先归并为互不相交集合再算 next.start − current.end，原始相邻事件
  在区间嵌套时会造假空泡。
## A5 / SIMT trace 读法（**A5 专用**——A3 禁用本节）

> ⛔ **适用范围：仅 Ascend 950（A5）/ SIMT 路径**。A3（910 系）无 SIMT 执行路径，
> trace 恒为 SIMD 形态（MTE/VECTOR/CUBE/FIXP），判读用本文其余各节即可；
> 本节的一切形态（WARP 泳道、SIMT_* 指令、PUSHQ/RVEC 泳道、Warp 指标）在 A3 trace 上
> 不存在，误套用会得出错误归因。

（来源：msagent simt-optimization-map + pipeline-analysis；2026-11 经 msopprof /
msinsight 开源实现源码核对，源码依据逐条标注，路径均指 msopprof 仓 csrc/ 下）

A5 上 Triton 可走 SIMT 路径（`compile_mode` = `simd_simt_template`（混合，默认）/
`simt_only`（纯 SIMT）），此时 trace 形态与 A3 SIMD 显著不同，禁止套用 SIMD 判读习惯：

### 先判数据路径（三者之一，决定后续全部判读）
| 路径 | trace 形态 | 判读要点 |
|---|---|---|
| **SIMT 直接访问 GM** | GM load/store 在 VF 内发生，**MTE2/MTE3 可以没有有效搬运** | 「没有 MTE 重叠」**不能判为单缓冲/双流水问题**——先查线程地址合并、DCache、指令效率 |
| **UB 中转** | 外层 MTE2 → SIMT VF(UB) → MTE3 | 外层块依赖用共同口径；内部 SIMT 访存按 SIMT 形态表 |
| **SIMD/SIMT 混合** | 按 VF 片段分别归因 | 出现 PUSHQ/VECTOR/RVEC **不能单独证明是 SIMT**；AIC/AIV MIX 是核间协作维度，不等同 Warp 发散 |

### WARP 泳道：SIMT 指令的落点（源码：parse/data_visualizer/timeline_visualizer/ 下
### core_timeline / subcore_timeline 两个 visualizer）

- **判定**：指令带 `warpId` + `schId` 即为 SIMT 指令（camodel dump 字段，
  sim_dump_parser_task 透传）。
- **子核文件**（core*.json）：SIMT 指令进 `WARP_<warpId>` 独立泳道（pid 级，
  process_name 元数据登记）；同一 WARP 泳道内 **tid = 并发槽位**（按时间重叠分配）。
- **合并文件**（trace.json）：SIMT 指令 pid = coreN.xxxcoreN（与普通指令同核），
  **tid = `WARP_<warpId>`**——tid 才是泳道。按 tid=pipe 口径解析时 WARP_* 会混进
  pipe 集合：trace_core 已将 `WARP_` 前缀剔除出 bound 候选（pick_bound），
  SIMT 维度须单列统计，禁止与普通 pipe 混排占比。
- 事件字段：name = SIMT_* 指令名；args 含 pc_addr / code（调用栈，需 -g 或
  TRITON_DISABLE_LINE_INFO=0）/ detail；GM 相关指令另带 process_bytes（搬运字节数）。

### SIMT 指令分类 → 可反映指标（源码：utility.h instrToColorMap，官方归类）

| 类别 | 指令 | 能反映的指标 |
|---|---|---|
| 搬运·读 | SIMT_LD / LDG / LDS / LDK | GM/共享/常量域读指令密度；配 process_bytes 得**每指令有效字节 = 合并访存效率**；LDG 缺席 = 未直接访 GM |
| 搬运·写 | SIMT_ST / STG / STS / STK | 写回密度；LDG:STG 指令比 = 读写比 |
| 同步 | SIMT_BAR.THREAD BLOCK / SIMT_JOIN / SIMT_MEMBAR / SIMT_FSETP | BAR 次数 = 块内同步频率；**JOIN 密度 = 分支发散汇合频率**；MEMBAR = 内存序开销（时长被脉冲化，只能计次，见下方红线） |
| 原子 | SIMT_ATOM / SIMT_RED | 原子密度 → 争用风险 |
| 浮点 | FFMA / FMUL / FADD / FDIV / FMNMX / MUFU | FFMA 占比 = 计算密度；**FDIV / MUFU（超越函数）= 昂贵指令占比** |
| 整数 | IMAD / IADD / IMUL / SHF / LEA | 整数/寻址开销（LEA、SHF 高 = 地址计算重） |
| 位运算/谓词 | LOP3 / PLOP3 / ISETP | ISETP/FSETP 占比 = 分支条件求值开销（发散前兆） |
| 转换 | F2I / I2F / F2F / FEXPDIF / FMULSCVT | 数值重铸开销 |
| 特殊 | SIMT_S2R / MOVI / SIMT_END | S2R = 特殊寄存器读（threadIdx 类），密度异常高 = 索引计算未外提 |

衍生指标口径：指令混部 = 各类别在 WARP 泳道的指令数/时长占比；warp 间倾斜 =
各 WARP 泳道忙时 max/min；同 WARP 泳道 tid 槽位数 = 该 warp 同一时刻在飞指令数
（ILP 实测下界）；热点定位 = pc_addr + code 调用栈落到源码行。

### trace 文件形态红线（2026-11 源码实锤）

- **合并文件（trace.json）中 SET_FLAG/WAIT_FLAG 不是 X 事件**：被生成器转成 B/E 配对
  事件 + s/t 依赖连线，SET_FLAG 脉冲化为 1 cycle。**等待/空泡/掩盖分析必须用子核
  文件**（core*.json 中 WAIT_FLAG 是保留真实时长的 X 事件）；合并文件上 wait 口径
  恒空，禁止在合并文件上做 WAIT_FLAG 归因。
- **BAR 在两种文件中均被脉冲化为 1 cycle**（startTick = endTick − 1）：BAR 真实时长
  被生成器丢弃，bar 占比恒≈0——同步开销只能计次、不能计时。
- WAIT_FLAG startTick 被截断到同 pipe 前序指令结束之后（两种文件同）——等待区间
  已被生成器预修剪。
- **A5 块内同步指令（WAIT_INTRA_BLOCK / SET_INTRA_BLOCK(I)）两种文件形态不对称**：
  IsIntraBlockInstr 分流只存在于 core_timeline（合并文件中被转成块内 flow 连线，
  不成 X 事件）；**子核文件中不做分流，以真实时长的普通 X 事件出现**——
  trace_core 的 is_wait_instr 已将 `WAIT_INTRA_BLOCK` 前缀并入等待口径
  （其 detail 无 PIPE/TRIGGERPIPE 字段，边级归因按指令名单列，不挂依赖边）。
- **cache_time / ccu_time 头段事件（两种文件同）**：生成器为几乎每条指令附带两个
  额外 X 事件——`cache_time`=[icacheTick, ccuTick)（取指段）、`ccu_time`=[ccuTick,
  startTick)（译码段），挂在指令同 pipe 上、name 不是 WAIT/BAR（仅 BAR/CACHEMISS
  泳道豁免）——**若不剔除会把指令间隙填成「活跃」，pipe 占用虚高、空泡被压缩**
  （SCALAR 域指令最密、失真最大）。trace_core 已统一剔除（HEAD_EVENT_NAMES），
  自研解析必须同步处理。
- displayTimeUnit 字段不可信实锤：合并文件写死 "ns"，实际数值为 cycles÷MHz = µs
  （utility.cpp GetMicrosecond）——沿用「不能凭 displayTimeUnit 推断」红线。

### RVEC / PUSHQ 泳道（RegBase，≠ SIMT）

A5 新泳道完整清单（源码 laneOrderMap）：**RVECEX / RVECLP / RVECST / RVECLD /
RVECSU + PUSHQ**（6 条）。官方文档（msopprof simulator 用户指南「关键字段说明」表）
释义：**RVECLP = vector 寄存器 LOOP 指令；RVECSU = vector 寄存器 ASU 指令（含跳转和
标量数据处理）；RVECLD = LOAD；RVECEX = EXECUTE；RVECST = SET**。
RVEC* 归并进 VECTOR 口径不变（trace_core DEFAULT_PIPE_MAP），禁止按 pipe 相加。
- PUSHQ：官方文档释义为 **VF/SIMT 类指令泳道**（非「发射队列」——旧存疑项已由
  官方文档解开）；非工作 pipe，剔除出 busy/bound 口径不变。
- 「VF 父级范围与内部 RVEC 不相加」：开源解析器中无 VF 泳道/父级区间生成逻辑，
  **无源码依据**，按内部经验口径保留。
- VRF*/VREG* 泳道名：开源解析器中不存在（可能闭源 camodel 产出），未证实。

### RVEC 空洞的 IDU 阻塞归因（第三证据源，归因-only）

trace 上 RVEC* 泳道出现空洞时，成因分两类，解法完全不同：
**A. 发射/寄存器资源压力**（指令发不出来）；**B. 供数等待**（等 MTE 搬运）。
B 类走子核 trace 的 WAIT_FLAG 口径（§依赖证据）；A 类的直接计数证据是
camodel 原始 dump `OPPROF_*/dump/*rvec.IDU.dump`——**RVec 发射/寄存器/VF
阻塞原因的硬件记录**（来源：msopprof 仓 example/sample_sim_analysis/README.md
GroupedMatmul 仿真案例，2026-11 吸收；闭源 camodel 产物，开源仓无解析代码）。

- **获取前提**：Ascend 950 默认 camodel 在线解析**不落 dump**，需采集时显式
  `--dump=true` 保留指令回调 dump；无 dump 时本节不适用，RVEC 空洞只能停在
  「有空洞 + WAIT_FLAG 供数归因」层。
- **已公开行形态（仅此两种，格式未完整公开——解析保守、不猜字段）**：
  `PERF IDU_BLOCK ...` 阻塞记录行（官方案例实测优化前 14641 → 优化后 586）；
  逐周期 `instr blocked` 行（20546 → 1107）。阻塞原因以自由文本随记录行给出，
  官方案例实测高频原因：`OOO no avail phy vreg`（物理向量寄存器耗尽）、
  `VEC dispatch number reached`（VEC 发射槽位打满）。
- **归因判读（脚本 `scripts/profiling.py trace rvec-idu`）**：按原因原文聚合计数 →
  分类「寄存器压力 / 发射压力 / VF 相关 / 未分类」，单类 ≥60% 判主导，否则
  「混合压力」；未分类原文保留不猜语义。结论形态示例：「寄存器压力主导：
  寄存器压力 830 (56%)，发射压力 600 (40%)」。
- **证据链闭环**：RVEC 泳道空洞（trace 定位哪里）→ IDU_BLOCK 原因分类
  （判定资源压力 vs 供数等待）→ 与 trace WAIT_FLAG 口径互证——
  IDU 阻塞高 + RVEC us 级空洞 = 资源压力型（官方案例对应 AIC:AIV 并行度
  不足，14641 → 586 的优化前后计数差可作归因验证）；IDU 阻塞低而空洞大 =
  回 WAIT_FLAG 查供数。**优化前后的 IDU_BLOCK 计数差是归因是否正确的量化
  验证**（资源压力型优化后应大幅下降）。
- **红线**：本脚本只输出归因分类，不给优化建议；`instr blocked` 行数是
  发射压力趋势参考，不等于周期级精确分解（camodel 内部口径未公开）。

### 泳道与指标语义（口径红线）
- **PUSHQ / VECTOR / RVEC 泳道名不能单独证明编程模型**；SIMT 的直接证据是 WARP
  泳道/SIMT_* 指令存在 + 源码与启动接口确认（`__simt_vf__` / 独立 SIMT kernel /
  SIMD 调用 SIMT VF）+ 实际 gridDim/线程数
- **Warp 活跃数量 ≠ lane 有效率 ≠ occupancy**（不同层级指标，禁止互推）
- 上板 Warp 数据来自**独立重放**，不能与仿真 trace 对齐成同一时间轴
- 采样类数据（PCSampling/Warp Stall）占比**不是精确周期分解**

### SIMT 形态候选表（现象 → 补证 → 方向；无证据只列候选）
| 现象 | 补证 | 方向 |
|---|---|---|
| 少数核持续工作 / 短任务反复调度 | 全核覆盖、线程块数 vs 物理核数、每线程工作量 | grid-stride 摊薄调度（勿预设固定核数） |
| VF 内大量栈 load/store | 编译器资源报告 Stack size、反汇编栈访问（≠ 动态 spill 代价） | 调整最大线程数/寄存器需求/活跃范围 |
| GM 访问段长算术少、MTE 不活跃 | 同 Warp 同指令各 lane 地址/stride/有效字节（WARP 泳道 SIMT_LDG + process_bytes） | 线程→连续数据映射重设计（coalescing） |
| GM 连续但 UB/转置阶段拖长 | 目标型号 bank/group/subbank 低位映射 + 并发地址 | padding/布局/线程映射（SIMD bank 指标 ≠ SIMT subbank） |
| VF 忙但有效 lane 少、Warp 寿命分散 | 同 Warp 真实分支条件/控制流掩码；WARP 泳道 SIMT_JOIN 密度 | 减分支分歧/predicate 化（Warp 寿命差不是发散证明） |
| 整数除/取模/循环寻址是热点 | 除数固定性/类型/符号/输入范围（SIMT_FDIV/MUFU 计数） | 快除预计算 + 循环不变量外提 |
| 原子更新集中拖住线程 | SIMT_ATOM/RED 指令/地址分布/返回值使用 | 局部聚合后 GM 汇总（验证累加顺序/溢出） |

### 上板 SIMT 数据源（独立于仿真 trace，勿对齐时间轴）

- **Warp 流水图**（仅 950）：每 warp start/end 时间戳（DBI 在 simt entry 首尾插桩
  `__msopprof_report_simt_start/end`，lane0 写 WarpRecord{startTime,endTime,coreId,
  coreType}）→ warp 寿命、warp 间倾斜、块内 warp 数；**插桩有开销 + 独立重放**，
  禁止与仿真 trace 数值互比。
- **Warp Stall 热点图**（`--aic-metrics=PcSampling`，仅 950）：官方 stall 分类——
  Scoreboard_Not_Ready（依赖未掩盖，近似 GPU long scoreboard）/ Divergence_Stack_Spill
  （分支发散栈溢出）/ IBuf_Empty（取指空）/ Register_bank_conflict / Resource_conflict /
  Warp_Level_Sync / Nop_Cycles / Others / **active（成功发射，作分母参照）**。
  **All Samples 口径含 active、Not Issue 口径不含**——跨口径对比无效。
- **950 热点图增量字段**：GPR Count（寄存器用量 → occupancy 上限证据）、GPR Status
  （Read/Write/ReadAndWrite/InUsed）、Stall Sampling、Process Bytes。
- 能力边界：上板指令流水图（InstrTimeline）**SIMT VF / SIMD VF 内指令不可见**；
  SIMT 函数内不支持 MarkStamp 打点；950 不支持 PMSampling / Overhead。

### trace 字段读法补充
- `X` 事件 = `[ts, ts+dur)`；`B/E` 按同线程嵌套配对；同步事件核对 ID；
  **缺失端点不补造结束时间**
- `s/t/f` 是依赖连线，不计入流水有效执行区间；`M` 是元信息
- 时间单位以本次工具字段说明为准，**不能凭 `displayTimeUnit` 或数值大小推断**
- SET/WAIT 区间归同步；部分产品显示为 `set_event/wait_event`；
  C API 的 `asc_lock/unlock` 可能只在原始 dump（GET_BUF/RLS_BUF，含 PIPE/bufId/cnt）
  出现——只有完成 tick 或顺序记录时**不能反推完整等待区间**
