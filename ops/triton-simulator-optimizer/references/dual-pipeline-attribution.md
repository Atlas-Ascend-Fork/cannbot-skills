# 双流水归因方法论（pass 驱动）

> 与 `dual-pipeline-judgment.md`（判定口径：能不能、算不算）和
> `dual-pipeline-compilation-chain.md`（机制参考：每个 pass 做什么）配套。
> 本文回答：**判定失败之后，如何按编译关卡逐级归因到根因，并迭代修复直到双流水
> 完全形成为止。**
>
> 实证基线：`_w_trans_u64_kernel` 七变体全链路（CANN 9.1.0 / bishengir，
> 950PR + 9372 双机互证）；pass 源码行号以本地 bishengir 源码仓检出为准（路径因环境而异）。

## 0. 绝对收敛纪律（最高优先级）

**每个算子必须迭代到两种终态之一，不允许第三种结局**：
**A. converged / 完全形成**（busy ≥95% + C/V 掩盖达成 + 无★阻塞点）；
**B. blocked / 未收敛停止**（关卡归因穷尽后输出《编译器需求单》或《拓展接口需求单》，
格式见 §0.3）。终态 B 不是收敛，也不满足 exhausted；只有终态 A 进入后续 pipe 上限审计。

### 0.1 前置两步法（每个算子的入口判定）

**第一步：确认本算子会在哪个 pipe 上 bound。** 两个信息源，须互证：

1. **性能上限分析**（= §1.6 计算草图推导的产出）：逐 pipe 每元素工作量
   （搬运字节数 / 计算量），工作量最大的 pipe 是理论 bound 候选；
2. **当前占用率**：取占用率最高的 pipe 为候选，**但排除 SCALAR**
   （发射域，不作 bound 候选）。

两源一致 → bound pipe 定案；冲突时以上限分析定方向、占用率佐证。

**第二步：检查 busy 是否达到 95%。** 去空泡口径：剔除一次性流水填充
（首个工作事件之前的 prologue）后，量稳态 merged busy。busy ≥95% 只通过 busy 闸，
还需结合 §0.2 的 C/V 掩盖与阻塞证据；busy <95% → 进入 §1 关卡归因树继续消泡。

### 0.2 完全形成的证据检查（以下条件均须核验，口径见 judgment 文档）

1. C/V 各侧内部掩盖按 judgment 文档判定：C 侧 `max(C_MTE1_MAC,C_MTE2_MAC)`、
   V 侧 `V_MTE2_VEC` 分别达到 30%；跨核归因另查迭代级执行区间与 SET/WAIT 依赖，
   不用整体重叠百分比判定跨核流水生效；
2. pc 级乒乓成立（同一 pc 的 WAIT_FLAG 跨迭代 ≥2 个 FLAG ID 交替）；
3. 无「恒定 ID × 长等待 × 等待期第三方 pipe 空闲」的阻塞点。

### 0.3 终态只有两种（不允许第三种）

**终态 A：converged / 完全形成**——busy ≥95% + C/V 掩盖达成 + 无★阻塞点，
仅剩开头填充空泡（prologue fill）。达成后进 pipe 上限审计（主流程第三步）。

**终态 B：blocked / 未收敛停止**——关卡归因树穷尽（每关都有 IR/trace 实证）后
仍无法完全形成时，输出《编译器需求单》或《拓展接口需求单》，**最终归因必须落成
给编译器（bishengir）或给 Triton/框架的接口需求**，禁止写成"做不到"的结论，
也不得把该状态记为 converged 或 exhausted：

```json
{
  "type": "compiler_request | interface_request",
  "target": "bishengir | triton-ascend | torch_npu",
  "stuck_at": "关卡②/③a/③b/③c/④（pass 名）",
  "evidence": {"ir": "路径#行号", "trace": "路径", "pass_source": "文件:行号"},
  "current_behavior": "编译器当前行为（sync 链/IR 原文）",
  "requested_behavior": "期望行为（如：该形态允许 multi_buffer 深度>2；该边允许轮换 ID）",
  "blocked_gain": "打通后预计收益（busy 缺口/带宽缺口）"
}
```

未达终态 → 必须产出下一轮的「关卡定位 + 修复动作 + 证据」，继续迭代。
**禁止以"硬件极限/编译器不支持/收益太小"作结**——这些说法只能作为需求单
的 current_behavior 描述，不能作为收敛理由。

## 1. 归因总流程

```
判定失败（侧内掩盖未达成、存在跨核依赖阻塞或 pc 级无乒乓）
  │
  ▼
L0 trace 症状定位（哪条边在真阻塞）          ← scripts/profiling.py trace wait §4
  │     三判据交集：恒定 ID × 长等待 × 等待期第三方空闲
  ▼
L1 关卡④ 依赖边形态归因（sync solver 层）     ← npuir 的 set/wait_flag 链
  │     形态甲（标量交接边）/ 形态乙（同代排序边）/ 着色失败 barrier-all
  ▼
L2 关卡③ 标记与地址归因                       ← npuir 的 mark / pointer_cast
  │     未打标 / 深度不足 / 同址复用 / 计划失败摘标
  ▼
L3 关卡② 循环结构归因                          ← autoblockify.subloop 形态
  │     块体内容不纯（归约尾声 / 标量落盘 / store 截断计算）
  ▼
修复（§3 映射库）→ 重编 → 重新判定 → 未完全形成则回到 L0
```

**顺序纪律**：先 L0 定症状边，再往编译关卡回推；禁止跳过 trace 直接凭 IR 猜
（结构 ≠ 运行态，见 judgment §5 证据优先级）；禁止跳过 IR 直接改代码
（无关卡定位的修改 = 盲改）。

## 2. 关卡归因树

### L0：trace 症状定位（先知道"哪条边"在堵）

工具：`scripts/profiling.py trace wait <trace.json>`（本 skill scripts/；
输出 §4 即「双流水阻塞 flag 定位」）。

| 判据 | 含义 |
|---|---|
| pc 级 FLAGID 时序 | 交替 ≥2 个 = 乒乓（缓冲护栏正常工作）；恒定 = 单代同步点 |
| 等待时长 | 该 pc 总等待（⚠ SCALAR 管道 dur 恒 0 是口径坑——其等待看 §2 空档分析） |
| 等待期第三方覆盖率 | 排除等待方/被等方后其它工作 pipe 忙 ≥50% = 已被掩盖（健康背压），不判阻塞 |

**症状边 → 关卡映射**：
- `VECTOR←MTE2`（等装载）长等待且全场闲 → 装载发射晚 → 查 L3（块尾是否有标量交接钉住发射流）；
- `MTE3←VEC`（store 等计算）长等待且全场闲 → 计算被截断 → 查 L1 形态乙；
- `VECTOR←MTE3`（计算等 store 排空）长等待 → 缓冲释放晚 → 查 L2（同址复用）或 MTE3 饱和（bound 已成，健康）；
- 标量域大空档 + 空档结束于归约行 → L3 形态甲。

### L1：关卡④ 依赖边形态（sync solver 层）

读 npuir 块循环体内的 `hivm.hir.set_flag/wait_flag` 链（`grep -n "set_flag\|wait_flag"`），
对照形态表：

| 形态 | IR 签名 | sync solver 机制（源码） | 实测后果 |
|---|---|---|---|
| **甲：标量交接边** | 块尾/循环内出现 `[V→S]` 或 `[MTE3→S]` 边 + 标量 GM store；`multi_reduction` 循环读数据 tile | 跨 pipe 前向边拿不到多 ID（`SyncSolverBase.cpp:1074` 只发后向边）；标量消费点焊死发射流 | 块间全串行（实测重叠 ~11%） |
| **乙：同代排序边** | store 插在两个 `func.call vf_*` 之间；vf_前 `wait[…, 恒定 ID]` | 同键冲突对复用同一 EventIdNode（`memorizeSyncedPair`，`SyncSolverBase.cpp:1288-1327`）→ 恒定 ID | 每代真等本代 store 排空（实测 0.9~1.7µs/代） |
| **丙：着色失败** | `pipe_barrier` 出现 / `PIPE_ALL` | `isColorable()=false` 硬兜底（`SyncSolverBase.cpp:2248-2260`） | 全 pipe 停齐，最坏形态 |
| 健康 | 缓冲护栏边 ID 为**变量**（`wait_flag[…, %v]`，由 `select(奇偶,ID1,ID2)` 驱动） | 后向边拿到多 ID + CodeGen 轮换（`SyncSolverCodeGen.cpp:412-566`） | 代际 WAR 实测等待 ≈0 |

### L2：关卡③ 标记与地址（mark / plan-memory 层）

| 失败形态 | IR 签名 | 机制（源码） | 修复方向 |
|---|---|---|---|
| 未打标 | 无 `annotation.mark {hivm.multi_buffer}` | `enable-auto-multi-buffer` 默认 false；copy 两端皆 GM；alloc 不在 for/while 内（`MarkMultiBuffer.cpp:432-490`） | 打开开关；把搬运写进 scf.for |
| 深度不足 | 标记 = 2 但分析需要 3（生产链延迟 > 消耗服务时间 ×(N−1)） | 深度 = 层级 mode.N，默认 2 | **`--ub-multi-buffer-num=3` / `--multibuffer-mode` 显式加深**（源码级旋钮，:580-640） |
| 同址复用 | 归约副本（`hir.copy` 对大）与装载缓冲地址相交 | 生命周期互补被压同址（`PlanMemory.cpp:2638-2647`） | 消副本（向量累加器替代独立归约 pass）/ 缩 tile / 腾 UB |
| 计划失败摘标 | 首轮有 mark、终态无 | AIV 第 4 次尝试摘除全部非 preload 标记（`PlanMemory.cpp:3310-3339`） | 减 footprint 让计划成功 |
| 乒乓未落地 | 有 mark 但 pointer_cast 单参（无双地址） | `EnableMultiBuffer.cpp:279-308`：单地址/GM/父循环不合法 → 跳过 | 修循环结构后重查 |

### L3：关卡② 循环结构（块体纯度）

`{autoblockify.subloop}` 总会被造出来（`AutoBlockifyParallelLoop.cpp:394-421`），
所以"没有循环"不是断流理由——**块体内容不纯才是**：

| 不纯形态 | 后果 | 修复 |
|---|---|---|
| 块尾归约尾声（multi_reduction 循环读数据 tile + 标量落盘） | 发射流每块尾部硬停顿（形态甲温床） | **向量累加器**：循环内 `tl.minimum/maximum`（向量⊙向量），标量提取挪到循环外一次 |
| 每块标量产出落 GM（mn[pid] 类） | 每块强制 VEC→S 交接 | 扩大 program 覆盖（更大 BLOCK × 子 tile 循环），摊薄交接频率 |
| store 插在两段计算之间 | 同代排序边（形态乙温床） | **计算前置**：load → 全部向量计算 → 连续 store |

## 2.5 pipe 上限审计（双流水 converged 后，必做）

流水打满（稳态 busy ≥95%）≠ 达到性能上限。busy 只说明 pipe 没闲着，
不说明它以多快的速率干活。对 bound pipe（及 MTE2/MTE3 双侧）做速率审计：

### 审计方法

**上限数字不重复推导——直接取 §1.6 计算草图推导的产出**
（`references/design-ceiling-derivation.md` 七步法的 S5 结构时间 / S6 速率代入，
逐 pipe 已有；本步只做对拍）：

```
实测速率 = 每元素搬运量 × n / 该 pipe eff 时间（或 board active_bw 字段）
缺口 = 1 − 实测速率 / 1.6 草图速率；>10% 即须归因
（带宽常数需要时查 dual-pipeline-judgment.md §5.6 实测表 / profiling.py collect chip-spec）
```

### 未达上限的原因分类（每条必须带证据）

| 原因类 | 判据/证据 | 实证锚点 |
|---|---|---|
| **跳读**（strided/gather） | 地址非连续（IR: `addptr` 链 stride>1；trace: 指针张量 gather 签名） | 本 skill 标量降级形态表 |
| **单次搬运块太小** | 单笔 DMA < 阈值（i64 4KB 以下实测掉速；trace: Copy1D 次数×单笔字节） | 本案例 BLOCK 扫描：2048 比 4096 慢 17% |
| **地址不对齐** | 基址/步长非 32B 对齐（IR offset 表达式） | — |
| **数据类型仿真开销** | i64/i16 等非原生宽度的 VecOpI64 类模板多指令展开（code_exe 热行） | 本案例 VecOpI64 热行 |
| **L2 命中率低** | board `l2_read_hit_rate` / `l2_write_hit_rate` 异常 | board L2Cache.csv |
| **另一 pipe 拖后腿** | bound pipe 的等待归因指向某 pipe（WAIT_FLAG 表） | MTE3←VEC 类 |
| **队列深度/代际不足** | 生产链延迟 > 瓶颈服务时间 ×(N−1)（深度账） | 本案例 (L+C+S)/2>S，需深度 3 |

输出格式：每 pipe 一行「实际速率 / 上限 / 缺口% / 原因类 / 证据」，
可行项进修复建议（跳读→连续化；块小→加大 BLOCK；不对齐→对齐处理；
仿真→改写宽度或绕行；深度不足→`--ub-multi-buffer-num` 加深）。

## 3. 修复映射库（形态 → 已验证解法 → 证据）

| 断流形态 | 解法 | 验证证据（本案例） |
|---|---|---|
| 形态甲（块尾标量交接） | 向量累加器 + 循环外一次提取 | natkh：重叠 10.6%→47.3%/83.8%；kC 对照（删归约）7.9%→66.2% |
| 形态乙（同代排序边） | 计算前置、store 连续殿后 | natki：63.6%/92.5%/90.3%，同代边消失 |
| 深度 2 不够（环线 L+C+S > N×瓶颈 stage） | `--ub-multi-buffer-num=3` | 推导：深度 3 时 (L+C+S)/3=1.04 < S=1.35（待实测） |
| 归约副本同址（容量） | 向量累加器直接消副本（省 2×tile） | npuir 地址表：副本单地址 @32/32800 vs 主组双地址 |
| 循环内标量累加器 | 同形态甲（换向量累加器） | kF 对照：标量累加器断流 2.2% |
| 循环内标量直写 GM | 同上 | kG 对照：断流 11.8% |

**对照反例（不可走方向）**：i32 交错视图重写（split/join 代价过高）、手动预取双缓冲
（UB 溢出或更慢）、`num_stages`（够不到 mark 深度）、`multibuffer=True` 单独使用
（只转地址不救边形态）。

## 4. 每轮迭代的强制产出（机读纪律）

每轮必须落盘：

```json
{
  "round": N,
  "verdict": "formed | not_formed",
  "overlap": {"v_mte2_vec": 0.636, "mte2_mte3": 0.925},
  "pc_pingpong": true,
  "blocking_edges": [],
  "attribution": {
    "level": "L0|L1|L2|L3",
    "pattern": "形态甲|乙|丙|mark缺失|深度不足|同址|摘标|...",
    "evidence": {"ir": "路径#行号", "trace": "路径"},
    "fix_applied": "...",
    "next_action": "..."
  }
}
```

`verdict=formed` 且 §0 三条全过才允许停止；否则 `next_action` 必填。
历史轮次只增不删（`simulator/roundsN/` 轮次约定）。

## 5. 文档分工

| 文档 | 职责 |
|---|---|
| `dual-pipeline-judgment.md` | 判定：C/V 侧内掩盖、mark 决策树、双地址、pc 乒乓、A/B/C 可实现性分类、证据优先级 |
| `dual-pipeline-compilation-chain.md` | 机制：每个 pass 的作用与源码（②③④ 关卡的实现细节） |
| 本文 | 归因与收敛：判定失败后按关卡定位根因、修复映射、绝对收敛纪律 |
