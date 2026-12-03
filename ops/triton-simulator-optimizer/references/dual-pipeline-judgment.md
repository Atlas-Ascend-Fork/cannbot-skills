# 双流水判定参考（判定逻辑固化）

> 本文档固化双流水（多缓冲/软件流水）判定的全部口径，来源：bishengir 源码
> 与官方文档（本机检出 bishengir 源码仓，下称 NPIR——
> docs/source/en/developer_guide/features/{CVPipeline/CVPipelining.md,
> PlanMemory/PlanMemory.md}、bishengir/lib/Dialect/HIVM/Transforms/
> {MarkMultiBuffer.cpp,CVPipelining.cpp}，行号以该检出为准）与多个实测算子
> 实测双向验证。分析时**无需再查文档/源码**，按本文档口径执行即可。

## 1. C/V 侧内掩盖判定（运行时）

| 维度 | 定义 | 指标 | 成功线 |
|---|---|---|---|
| **c 内双流水** | cube 子核内 搬运×CUBE 计算重叠 | max(C_MTE1_MAC, C_MTE2_MAC) | 重叠 ≥30% |
| **v 内双流水** | vector 子核内 搬运×VECTOR 计算重叠 | V_MTE2_VEC | 重叠 ≥30% |

- 重叠 = 活跃区间交集 / min(活跃A, 活跃B)；活跃区间 = X 事件**剔除 WAIT_FLAG\*/BAR** 后归并
- 上表 ≥30% 只作用于 C/V 各侧内部的搬运与计算掩盖。`cv_union.overlap_pct` 描述
  C/V 整体有效工作区间的交集/并集，不套用成功线，也不独立判定跨核流水生效；定义见
  `simulator-bubble-analysis.md`。跨核问题结合迭代级执行区间与 SET/WAIT 依赖关系归因。
- 纯 cube / 纯 vector kernel 对应维度记"—"（不适用）
- 未成功位置 = 该侧子核等待驻留 Top1 行（断流点）+ 主导单缓冲变量（结构佐证）

## 1.5 掩盖可实现性分类（哪些 pipe 对的重叠无法达成）

> 可实现前提：两 pipe 物理独立 + 跨迭代依赖可消（WAR 可消 / RAW 可错拍）+ 涉及资源
> 不互斥 + 迭代数 ≥2——任一不满足即无法实现。**读矩阵前先过此表，防止对不可能的对立项。**

### A. 物理不可能（禁止立项）

| 对 | 原因 |
|---|---|
| 同 pipe 自身 | 无意义，不在矩阵 |
| CACHEMISS × 任意 | 计数事件，非执行单元 |
| FLOWCTRL × 任意（eff 口径） | 活跃 = 空等，eff% = 0；活跃 <1% span 已被矩阵剔除 |
| SCALAR × SCALARLDST（低重叠时） | 同一标量域两条队列，结构必然，不构成失效结论 |
| 迭代数 = 1 的一切跨迭代对 | 无第二迭代；≤2 迭代时重叠被首尾摊薄到接近无意义 |

### B. 当前编译器/硬件表达下不可能（各有判定证据）

| 对 | 卡点 | 出路 |
|---|---|---|
| MTE1 × MAC 完全重叠 | **L0A/B 单份且不在 multibuffer 覆盖范围**（mark 只覆盖 L1/L0C/UB/GM，limit 选项无此项） | 分形粒度部分重叠；完全重叠只能双 dot 链交织，无开关 |
| CUBE × FIXP（默认配置） | L0C 默认 `no-l0c` 不标 → 算一块排一块 | `--limit-auto-multi-buffer-of-local-buffer=no-limit`；L0C/UB 容量不足（overflow 回退）则物理不可 |
| 跨核依赖阻塞（源码/文档已核） | **四种形态**：①编译期进位拒转——CVPipelining.md Constraints#2 原文："CV-pipelining is not applied when `v0` and `v1` cannot be in the same work item (due to a Cube between them) but `arg0` is defined in `v1` and used by `v0`"（v1 尾部定义→arg0 迭代携带→v0 头部使用，中间隔 Cube；Cube 不用 v0 则同 WI 可流水）；实测递归型算子 RAW 递推**字节级拒转**。②编译期跨核悬垂引用——CVPipelining.cpp `checkWorkItemDependencies`（L119-131）："Reject loops whose work-item partition has a cross-core data dependency that migrateOps cannot honor"——单核定义的值喂给复制到双核的标量链→悬垂 use，pass 先检后改防崩溃。③**内存复用跨 PIPE 依赖**——PlanMemory.md L99："reusing C with A would introduce an extra dependency between op1 (DMA PIPE) and op4 (Vector PIPE), so MTE_PIPE and V_PIPE could not run in parallel"（复用同一 buffer 给不同 PIPE 会**制造**依赖→串行；三级分配/L2 同 PIPE 复用为其缓解，L80）。④运行期串行——pass 变换成功但跨核 GM 物化交接 + WAIT_FLAG 边运行时仍串行（实测案例：cv-pipelining pass diff 成功（数百行变换），运行时仍存在跨核串行依赖） | ①换算法结构（被证伪即穷尽）；②无用户出路（pass 安全自保）；③分配侧缓解——避免跨 PIPE 复用同一 buffer，PlanMemory 分层策略自动处理；④换算法结构（前序融合尝试已证伪）。**pass diff "成功"≠运行时重叠达成——跨核结论必须落迭代级执行区间与 SET/WAIT 依赖证据** |
| A2 上 UB 侧 MTE2 × VEC 的缓冲支撑 | 默认 `only-cube`，UB 不标 → 装载槽位不轮转 | 显式传 `no-limit`（默认值绕不过改写法） |
| 任意片上空间 multibuffer：**tile 太大放不下**（容量溢出） | 单 tile × multibuffer 深度（默认 2）> 空间容量 − 既有驻留；证据 = 该空间 mark 缺失 + 枝 5 整组关闭（§2.3）或 replay diff 显示 overflow 回退。**是"当前 tile 配置下"不可能，非绝对物理不可能** | 缩 tile（BLOCK 减半）/ 腾空间（削减其它驻留）/ 显式 `no-limit` 试探——回退即证伪。⚠️ 缩 tile 降 MMA 效率，可能把瓶颈转给 CUBE，出路须连代价一起报 |

### C. 可实现但有硬上限（报数字必须带口径）

| 情形 | 上限 |
|---|---|
| MTE2 × MTE3（C/V 两侧合计） | HBM 共享 1.15 TB/s 封顶，重叠不增加带宽 |
| 任意对的重叠度数值 | 分母 = min(活跃A, 活跃B)；一方活跃 10% → 重叠度再高也只藏 10% 时间 |
| 整体掩盖收益 | max-vs-Σ：瓶颈线之外的时间才可隐藏 |

**候选原因申报纪律**：容量溢出行在逐 case 报告中引用前必须有该 case 的证据（mark 缺失 + 枝 5 组关闭 / replay 回退实测），禁止无证据时把"tile 太大"当默认归因。

实测锚点（某 mix 型双相 kernel @910 系，某优化轮）：FIXP×MTE1=89%、
FIXP×MTE2=82%（B 类之外可实现且已实现）；含 CUBE 的对全 <3% = L0A/B + L0C
双重单份叠加（B 类前两行）。同任务多轮只改写法，重叠 2.83%→2.99%，
B 类四个开关无一试过。

### 归因用法

**已迁移**：判定失败后的根因归因与修复迭代（关卡归因树 / 修复映射库 /
收敛纪律）见 `dual-pipeline-attribution.md`；本文只保留判定口径
（C/V 侧内掩盖 / mark 决策树 / 双地址 / pc 乒乓 / A·B·C 可实现性分类 / 证据优先级）。

## 2. IR 证据链（编译器侧）

### 2.1 mark 决策树（MarkMultiBuffer.cpp，五条件全过才打标）

```
0. 编译旋钮 enable-auto-multibuffer 关 → 全不标
1. 挂钩类型：必须是 ND2NZ / Fixpipe / Load / Store 四类搬运 op 的片上侧
2. 回溯根必须 isAllocLikeOp（独立 alloc）——原地物化(materialize_in_destination
   借用视图)在此出局
3. alloc 必须在循环内（getParentLoop）
4. 祖先循环必须全是 scf.for / scf.while（scf.forall/parallel 破坏
   per-iteration slot rotation 不变量，源码注释明确）
5. 该缓冲的地址空间未被溢出回退整组关闭（disableMultiBufferOnL1/L0C/UB）
全过 → mark(深度默认 2)
```

### 2.2 双地址形态（结构落地的直接证据）

`bishengir-compile --mlir-print-debuginfo` 重放后，多缓冲缓冲表达为：

```mlir
pointer_cast(%cA_i64, %cB_i64) : memref<shape, #hivm.address_space<space>>
    loc("file.py":LINE:col)          ← 同一 op 两个偏移 + 源码行
```

- 双参数且 offA≠offB = 编译器乒乓对（仅在 multibuffer=True 重放出现，False 口径 0 个）
- 变量级判据：**≥2 个互不相同地址**才算双缓冲成立（同址双参数/单地址不算）
- 源码行 → 变量名：取该行左值（`var = ...`）

### 2.3 枝 5 识别（空间组关闭，实测最常见的"应双未双"根因）

**判据**：本 kernel 有标记但全落其它空间，而未标大缓冲在本空间 →
该空间被溢出回退整组关闭。

实测案例（递归门控类算子）：中间态变量（UB 紧张）标记 100% 落 cbuf、
UB 零标记——⚠ 名单变量全是 ub 空间；
对照组变量（UB 宽松）ub 标记 ×140 正常。⇒ UB 组被
`disableMultiBufferOnUB` 关闭（源码注释："surgically turn off the
multi-buffer of just the overflowing address space"）。
**含义**：这类未双缓冲是容量物理约束，需先腾出该空间，改写法绕不过。

### 2.4 未双缓冲变量的原因分类（dual_buffer_vars 固化规则）

| 分类 | 判据 | 呈现 |
|---|---|---|
| **⚠ 应双未双** | 搬运/物化上下文 + ≥8KB + 访问≥5 次，未获标（枝 5 或循环类型） | 重点节 |
| 无需：小缓冲 | ≤4KB | 紧凑+原因 |
| 无需：循环外不变量 | 小搬运缓冲（归一系数类） | 紧凑+原因 |
| 无需：计算型/标量 | 无搬运 op 挂钩（枝 1），值不可预取 | 紧凑+原因 |
| 无需：原地物化（小） | 根非独立 alloc（枝 2）且不热不大 | 紧凑+原因 |

## 2.5 变量级双缓冲结论产出流程（固化——双流水分析的强制子步）

> 实例来源：实测 mix 型算子——10 变量 7 成立 / 3 不成立，据此证伪容量溢出候选、修订两条 §5 建议前提，固化为 SOP。

1. **输入形态（强约束）**：`<kernel>_last_pass_mb.mlir.full`（profiling.py collect ir-replay 的 multibuffer 回放全量 dump，`--mlir-print-debuginfo`）。**禁止喂 `last_pass.mlir`**——该文件无 debug loc、无 mark、无双参对，必得 0/0 假象；**看到 0/0 先查输入形态，不得直接结论"全未双缓冲"**。`_mb.full` 缺失 = 采集缺口（失败块补采），不是跳过依据。
2. **执行**：`profiling.py ir dual-buffer <_mb.full> --src <同指纹 impl.py> --json`——`--src` 必须指纹匹配，行号才能映射变量名。
3. **源码行核对（防误名）**：输出表每个行号回源码核对左值；loc 解析失败显示 `?` 的行必须回源定性（如某算子 `?` 行 = 循环索引 → 计算型），不得留 `?` 进报告。
4. **逐变量分类**：按 §2.4 五类（⚠应双未双 / 无需×4），热路径变量标注"热路径 ✓"。
5. **反馈修订（强制，防报告内部矛盾）**：变量级结论属 §2.2 双地址硬证据（层级：双参数乒乓对 > 跨 op 多副本 > 单地址不成立），与管道对归因冲突时**以变量级修订归因**（例：s(cc) 有 2 副本 → "L0C 单份"分量不成立）；§5 建议前提被证伪 → 该行标注"前提被 §4.4 证伪"并改向或降级（例：手动双缓冲 k_tile → L0A/B 交错；L0C/UB 开关 → 穷尽性试探）；§6 下一轮路径同步。
6. **呈现**：报告 §4.4 表（变量/行/空间/副本/双缓冲对/判定/§2.4 分类）+「对归因的修订」小节；容量溢出等候选原因随本表证伪或维持。

## 3. pass 级验证（profiling.py ir diff-pass）

- 判定：pass 执行前后 IR **字节级**比较（滤警告行后）——相同=未成功，有改写=成功
- **重要 pass 名**：`hivm-mark-multi-buffer`（真正写 `hivm.multi_buffer=N` 注解的
  pass，信息量大）；`hivm-enable-multi-buffer` 不改 IR、无信息量，勿再测
- **已知坑**：编译器 warning 行（deprecated flag/target triple 提示）会混入
  dump 造成假阳性——profiling.py ir diff-pass 已内置过滤（曾致 gate/out 的 cv-pipelining
  假"成功"）；注解级小区块（6 行）pass 判定仍有非确定性，多缓冲结论以
  2.2 双地址证据为准
- cv-pipelining 对 mix kernel 的真实改写：循环/work-item 重排（实测 4~363 行）

## 4. 运行时乒乓签名（trace）

- **pc 级**（严格口径）：同一 pc 的同一 WAIT_FLAG 指令跨迭代交替使用 ≥2 个
  FLAG id = 一个同步点多份缓冲。注意：仅"同一依赖边上有多个 flag"不成立
  （可能是多条数据流各自的**单缓冲**同步点，实测 gate 边级口径全为假阳性）
- 在途并发：pipe 原始忙碌/归并占用 >1 = 传输自身多笔在飞

## 5. 证据优先级与已知局限

1. 结构是否落地：2.2 双地址（硬证据）> 2.1/2.3 mark 分析 > pass 字节 diff
2. 是否用上：运行时重叠（第 1 节）> pc 级乒乓
3. 局限：行级归因会把同一源码行多个张量合并（shape 取主导缓冲）；
   编译器 loc 偶落 docstring 区（如 L29），出现时人工识别
4. 相关旋钮（cache `<kernel>.json` 真值）：`multibuffer` / `num_stages` /
   `set_workspace_multibuffer`（文档写默认 2，**安装版实测默认 4，以
   `bishengir-compile --help` 为准**）

## 5.5 本机实测硬件参数锚点（Ascend910_9372）

> roofline / 带宽判定一律用实测值，不用推算。实测环境：本文档所附实测分析机。

| 参数 | 实测值 | 来源 |
|---|---|---|
| SOC 型号 | Ascend910_9372 | `profiling.py collect soc`（torch_npu get_device_name） |
| HBM 可持续带宽 | **1.11–1.17 TB/s** | copy/add 微基准（大张量 copy_ 读+写 / add 读2+写1） |
| HBM 容量 / 频率 | 64 GB / 1600 MHz | npu-smi |
| cube / vector 核数 | 20 / 40 | CANN platform_config + 实测 block_dim 互证 |
| cube 频率 | 1800 MHz | msprof OpBasicInfo |
| UB / L2 | 192 KB/核 / 192 MB | CANN platform_config |

（HBM 理论峰值 ≈ 1.6 TB/s 由 频率×位宽 推算，仅参考；实测可持续 ≈ 70% 理论。）

## 5.6 各搬运路径理论带宽推导（单位 B/Cycle，9372）

口径：`[AICoreMemoryRates]` 各字段单位 = **B/Cycle**（用户口径确认，与实测对拍一致）。
换算：**带宽 = rate × AIC频率(1800MHz) × 核数聚合**（cube 侧路径 ×20 cube 核，UB 侧 ×40 vector 核）。

| 路径 | B/cycle | 每核 GB/s | 聚合 TB/s |
|---|---|---|---|
| L1→L0A | 512 | 921.6 | 18.43 |
| L1→L0B | 256 | 460.8 | 9.22 |
| L0C→UB（fixpipe 出） | 256 | 460.8 | 9.22 |
| L1→UB | 128 | 230.4 | 9.22 |
| UB→L1 | 128 | 230.4 | 9.22 |
| UB→L2 | 64 | 115.2 | 4.61 |
| UB→DDR | 64 | 115.2 | 4.61 |
| L2 读 | 110 | 198.0 | 3.96 |
| L2 写 | 86 | 154.8 | 3.10 |
| **DDR(HBM)** | **32** | **57.6** | **1.15** |

**换算公式**：带宽(GB/s) = 速率(B/cycle) × AIC频率(1.8e9) × 核数（cube 侧×20 / ub 侧×40）。
例 DDR：32×1.8×20=1152 GB/s。频率域取 AIC 1800MHz 是由 DDR 行对实测对拍反推验证的；
L2 读/写两行作用域（是否共享聚合）最不确定；vector 18.4 TFLOPS 的 lane 口径无实测对拍（标假设）。

**交叉验证**：DDR 推导 1.15 TB/s ≈ 微基准实测 1.11–1.17 TB/s（偏差 <4%）——证明
"每核 @AIC 1800MHz"读法成立，DDR 行可直接当 roofline 的 HBM 带宽上限用。

**算力峰值（推导）**：cube 稠密 fp16/bf16 = 2×16×16×16×20×1.8G = **294.9 TFLOPS**；
cube INT8 = 2×16×32×16×20×1.8G = 589.8 TOPS（DtypeMKN）；vector fp32 ≈ 18.4 TFLOPS（假设 vec_calc_size=128 lane × FMA）。

## 6. 落地脚本

| 脚本 | 职责 |
|---|---|
| `profiling.py trace dual-pipeline` | C/V 侧内掩盖 + pc 级乒乓 + 旋钮/pass/地址层汇合 |
| `profiling.py ir dual-buffer` | 变量级双地址判据 + 原因分类（含枝 5 自动识别） |
| `profiling.py ir diff-pass` | pass 前后字节 diff（滤警告） |
| `profiling.py collect ir-replay` | C2 同指纹多缓冲全量重放 + pass diff，逐 kernel 落状态与失败原因 |
