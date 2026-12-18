# 阶段 1：评估定级（含 3002 风险扫描）

**前置条件**：`[GATE-0] ENV_CONFIRMED` 已输出。

## LOADED 检查点

| 序号 | MUST READ 文件 | LOADED Token |
|------|---------------|-------------|
| 1 | `references/m300-port-guide.md` | `[LOADED] m300-port-guide` |
| 2 | `references/m300-cube-guide.md`（**cube 类算子** MUST，见 Step 1.2） | `[LOADED] m300-cube-guide` |

**★ 本文件 MUST 在算子源码读取前加载。** m300-port-guide 定义平台事实卡（F1–F10）、dtype/预算/errata/同步四个维度的扫描程序与 TODO(实证) 登记表。2002 路线包（m200-port-guide / m200-cube-guide）、3510 路线包（l2-guide / api-mapping / l3-guide / api-diff-guide / cube-migration-guide）、`ascendc-regbase-best-practice` 在本路线**禁止加载**（跨路线取材；3002 无 RegBase 实现面）。

## Step 1.1：读取源码与契约资料

根据输入资料的实际构成读取以下适用文件，不虚构缺失构件，并同步完成契约交叉核对：

| 文件 | 检查内容 |
|------|----------|
| `_def.cpp` | SoC 列表、DataType 配置（**逐 dtype 登记支持矩阵状态——3002 dtype 有无未实证 T1，不预设**） |
| kernel `.cpp` / `.h` | API 使用模式（对照 `tikcfw/impl/dav_m300/` 实现面核对，见 route.md 决策树第一层）、条件编译、**跨核同步原语（CrossCoreSetFlag/WaitFlag、IBSet/IBWait、SyncAll、NotifyNextBlock/WaitPreBlock）**、AIC/AIV 分核分支（`ASCEND_IS_AIC`/`ASCEND_IS_AIV`——三合一核行为待实证 T7） |
| `op_host/CMakeLists.txt` | 是否已有 310B 分支；现有 soc/变体目录命名 |
| Tiling `.cpp` / `.h` | 核数/UB/L0C 是否硬编码来源平台值（核数以 stage 0 实证 CORE_NUM 为准，T4） |

接口与用例资料同样需要交叉核对：

| 资料 | 检查内容 |
|------|----------|
| 接口定义资料 | 输入输出、属性、调用链、条件分支、广播/索引、数学公式、累加顺序、cast 与特殊值语义 |
| 用例资料 | shape、dtype、layout、可选输入、属性组合与边界；与接口定义不一致时上报 |
| 拟实现数据通路 | 将契约语义逐项映射到 matmul、gather、sort、scan、load/store/cast/reduce 等目标原语，核对 `dav_m300` 可表达性；风险判断以契约与拟实现路径为准 |

候选 AscendC 源码与其他契约资料同时存在时，先评估能否作为主要实现基础，并记录授权搜索根、算子名/关键词、候选路径与 SHA-256，以及数学语义、dtype/layout、属性、API、同步和来源限制；采用、仅作算法参考或拒绝均须写明理由，禁止以一句“没有好源码”跳过审查。

### 工程形态判定（Step 1.0 前置分流）

来源工程形态决定后续各层改造清单的构件集（判定标准同 stage_3 形态分支）：

| 形态 | 判定特征 | Step 1.1 构件集 |
|---|---|---|
| ops-repo vendor 包 | 有 `_def.cpp` / `op_host/config/` / `build.sh` | 上表全项适用 |
| torch-extension raw-launch | 自带 setup.py/CMakeLists + tikcpp `ascendc_library`（npubench/TileLang2AscendC 产出形态） | **无 `_def.cpp`/`op_host` 构件**——`_def.cpp` 行改为：CMakeLists 的 `SOC_VERSION`/源列表 + 绑定注册文件（dispatcher 形态见公共 `pytorch-binding-build-guide.md` raw-launch 节）；dtype 支持从 kernel 源与绑定签名提取；`op_host/CMakeLists.txt` 行 N/A |

## Step 1.2：查阅全量仓参考（按需）

310B 路线下全量仓降级为按需（其迁移指南章节面向其他架构对；310B 平台知识真源是本包 `references/m300-port-guide.md`）：

- **API 声明核对**：`$DEVKIT_PATH/include/` 或 BUILD_HOST 8.5.1 安装目录头文件 grep API 名（引用其声明时核对版本与架构声明）
- **同类算子样例**：`$DEVKIT_PATH/examples/` 按编程模型分类查找
- **Cube 类算子**（Step 1.1 中发现 Mmad/mm/LoadData/Fixpipe 等 cube API）：MUST 先读 `references/m300-cube-guide.md`（输出 `[LOADED] m300-cube-guide`）

读取全量仓文件后输出：`[LOADED] $DEVKIT_PATH/<相对路径>`

### Step 1.2.5：★ 知识库卡检索（MUST）

经 `knowledge-query`（KB root 按 stage_0 Step 0.9 配置/降级）按 **算子族 + 平台 310b** 检索：

> **降级口径**：stage_0 记录 `KB_ROOT=SKIPPED_NO_KB` 时，本步输出「已检索，无 KB 环境（降级）」并仅执行本包内扫描——不算违规；KB 可用时恢复强制检索。

1. 命中卡逐张阅读，与 Step 1.3 扫描结果对照：**卡中有而本包没有的命中点 MUST 补入扫描结果**（分析摘要 §7 注明来源卡路径）
2. 未命中也要在分析摘要注明「已检索，无增量」，负结果如实记录
3. 命中 310p/3510 平台卡时只作通用方法论参考，**平台断言一律不采信**（对照纪律）

**证据**：分析摘要中含「知识库检索」小节（检索词、命中卡路径清单、增量结论）。

### Step 1.2.6：契约语义到目标原语的能力矩阵（MUST）

逐项记录「参考语义 / 所需原语 / 3002 候选 API 或 MemBase 实现路径 / 状态 / 缺失处置」，同时核对已有 API 与拟实现数据通路。每个待实证项给出证据来源与关闭阶段；必需原语缺失时给出满足数学语义、精度和预算的替代路径与验证计划，或明确声明不支持。无合法替代路径时保持 GATE-1 BLOCKED，禁止用 host 预处理、CANN/aclnn 计算或 CPU fallback 填补 device 原语缺口。

## Step 1.3：★ 3002 风险扫描

**基于已加载的 `references/m300-port-guide.md`，对已有实现、契约资料和拟实现数据通路做四维度风险扫描。** 扫描结果记入算子契约与实现分析摘要；未提供某类构件时按实际输入记录，不得以缺少扫描对象为由写成“风险零命中”。

### 1.3.1 dtype 扫描（P0，登记制——3002 矩阵未实证）

| 扫描项 | 检测方法 | 命中后的处理 |
|--------|---------|-------------|
| bf16 使用点 | grep `bfloat16_t` / `bf16` | 登记 T1 待实证项；stage 0 编译探针（逐 dtype 最小 TU）+ stage 4 用例实测后处置：支持→保留；不支持→移除或 host widen（经用户确认）。**不预设支持/不支持** |
| fp64 / fp8 / int4 | grep `double` / `fp8` / `hifloat8` / `int4b_t` | 同上；CPU fp64 golden 不受影响 |
| fp32 matmul | kernel 含 Mmad/mm 且契约 fp32 | cube dtype 范围实证（T1）后按门禁语义选型并记录依据；实证完成前不预置决策树 |
| 来源平台专有设施残留 | grep `RegTensor` / `__VEC_SCOPE__` / `MicroAPI` / `FixpipeParamsArch3510` | 命中说明来源混有 3510 构件——stop 并上报用户 |

### 1.3.2 errata 命中扫描（P0，空表登记制）

3002 errata 目录只登记经实机根因分析确认的条目（310B 是否存在静默 errata 群未知）。对算子源码 grep 下列高危特征（特征来自通用调试方法论，**不预设 3002 上成立与否**），命中即登记并要求 stage 4 覆盖触发/不触发两侧：

| 高危特征 | grep 特征 | 登记去向 |
|----------|----------|---------|
| 拷贝类静默风险 | `DataCopyPad` / `Copy<` | 分析摘要 §7.2 + m300-port-guide §6（实测异常回填） |
| cast 舍入模式 | `CAST_RINT` | 同上 |
| 标量 UB/GM 读写 | `GetValue` / `SetValue` / 标量指针解引用 | 同上 |
| 对齐敏感搬运 | `GatherMask` / 非对齐 stride 搬运 | 同上 |
| 裸 Mmad 长链 | `Mmad`（无 Matmul 对象管理） | 同上（cube 类另见 m300-cube-guide §2.1） |
| 移位 mask | `1UL <<` / `1UL<<` | 同上 |

命中项在 stage 4 出现实测异常时，根因分析后按"3002 errata 候选"登记 `m300-port-guide.md` §6 空表（T2）。

### 1.3.3 预算与核数重估（P0）

按 `references/m300-port-guide.md` §4：UB 253952B（248KB 用户）、L0C **128KB**（来源 tiling 凡按更大 L0C 设计的 C 块/base 块需按 128KB 重排/分段）、L2 4MB、L1 1MB。核数必须参数化并标注来源与验证状态：T4 已关闭时使用实测 CORE_NUM；未关闭时仅按 stage 0 落盘的 npu-smi 初值做初步分片并标注 `UNVERIFIED`，不得冒充实测值。T4 实测后 MUST 按新值重算 tile/block_dim 并回写。

### 1.3.4 同步与核型盘点前置（P0）

三合一核型（AICore+VectorCore+CubeCore 单核集成）下，来源算子的 AIC/AIV 分核分支与 CrossCore 模式语义**均未实证**（T7）——发现此类结构先登记，处置按 Step 1.5 四步法执行，未证项不沿用。

### 1.3.5 subnormal 扫描（标注待实证，不预设立场）

310B 是否裁剪 subnormal **未实证**（T6）。当算子使用 Exp/Ln/Sqrt/Div/Reciprocal/Rsqrt 时，MUST 基于证据链分析输入是否可能含 subnormal（含 eps/常量 dtype 可表示性检查——方法论通用）；但结论标注为「**待 stage 4 实证**」：不预设 FTZ 裁剪结论、不做预防性适配，stage 4 用 subnormal 用例实测后回写 `m300-port-guide.md`（§7 T6）。

## Step 1.4：判定迁移层级（310B 语义）

按本路线 `route.md` 的决策树判定 L1/L2/L3。★ 注意本路线层级语义与 2002/3510 路线**不同**：

| 层级 | 310B 语义 | 触发条件 |
|------|----------|---------|
| **L1** | 纯 host 适配（SOC_VERSION/BUILD_MODE + 变体目录 + 构建接线；变体目录名/拼写 T3 实证后落盘） | 已有 kernel 的 API 全部落在 dav_m300 实现面内、无 dtype 待实证命中、预算富余——同为 MemBase，kernel 可零改动 |
| **L2** | kernel 实现与适配：dtype 处置（按实证结果）+ UB/L0C 预算重算 + 同步语义盘点 + errata 登记项规避 | 命中任一 3002 风险项，或需按契约完善实现且无需 L3 深度重排。**3002 无 RegBase，L2 ≠ RegBase 重写** |
| **L3** | cube 深度重写（L0C 128KB 预算重排、dtype 范围处置、数据通路重排）或性能重写 | cube 类算子需深度重排 / 性能关键算子。**L3 ≠ SIMT**（无 SIMT 实现面） |

实现工作统一以契约与能力矩阵为依据，Gate-1 的输出形态保持 `LEVEL=L1/L2/L3`。

cube 类算子定级后 MUST 按 `references/m300-cube-guide.md` 处置程序执行；其他路线的 cube 指南（310P 的 m200-cube-guide、3510 的 cube-migration-guide）**不适用**。

## Step 1.5：同步协议盘点

**前置说明**：3002 为三合一核型（ini `core_type_list`，F7）。来源工程常见的 AIC↔AIV 分核握手结构在 3002 的行为未实证（T7）——**模式号相同 ≠ 语义相同**，参数写法按目标平台生效。核对途径：BUILD_HOST 8.5.1 安装目录头文件/平台文档 + `knowledge-query`；无法核对的一律按"禁用走标准路径"处置。

**MANDATORY**：Step 1.1 中发现任何跨核同步原语（CrossCoreSetFlag/WaitFlag、IBSet/IBWait、SyncAll、NotifyNextBlock/WaitPreBlock）时，MUST 执行本步；未发现时跳到 Step 1.6。

跨核同步协议**按原语逐个核对**，不要整体判定。四步法：

**① 枚举同步点**：列出 kernel 中所有核间同步原语调用，每个同步点记录：

| 字段 | 内容 |
|------|------|
| 同步点位置 | 文件 + 行号 + 所在函数 |
| 原语 | CrossCoreSetFlag/WaitFlag、IBSet/IBWait、SyncAll 等 |
| 模式号 | 如 `CrossCoreSetFlag<2, PIPE_MTE3>` 的模式 2 |
| flagId 表达式 | 含核身份索引（taskId/blockIdx/subblock 号参与索引）时重点标记 |
| 调用方角色 | AIC / AIV / 核内 subblock 序号（`ASCEND_IS_AIC`/`ASCEND_IS_AIV` 分支）——三合一核下该分支行为待实证（T7），重点标记 |

**② 推断参与集合假设**：写出每个同步点"谁等谁"的粒度——单对 / 组内全集合 / 全核。flagId 含核身份索引的，即隐式假设了"flagId 级配对粒度"。

**③ 对照目标平台语义**：以 BUILD_HOST 8.5.1 安装目录的平台文档/头文件为准核对：
- 所用模式在 3002 的参与集合定义与 flagId 计数器驱动条件
- 型号支持范围
- **模式号相同 ≠ 语义相同**：同一模式跨架构可能语义变化，不得假设与来源平台一致
- **参数写法按目标平台文档生效**：旧平台被忽略的参数在目标平台可能生效；无参调用的默认模式必须与配对 SetFlag 显式核对
- **参与集合恒定**：同一 flagId 的 Set/Wait 是否在所有参与核的**无条件路径**上执行——条件分支、循环 0 次、空闲核都可能造成参与核缺 Set
- **核对不到 3002 语义说明时**（文档缺位）：该同步点按"无法静态论证"处置（见 ④），不赌运行时行为

**④ 处置决策**：每个同步点给出结论——

| 结论 | 条件 |
|------|------|
| 沿用 | **4 项全部静态论证通过**：① 集合粒度 ≥ 目标平台文档定义粒度（含等号）② 模式在目标平台支持 ③ 参数写法按目标平台文档生效 ④ 参与集合恒定 |
| 禁用（走标准路径） | 4 项中任一项无法静态论证（含文档缺位）→ 死锁风险 |
| 登记待实证 | T7 关闭（最小双核同步 kernel 实测）后重新评估 |

**通用判定规则：假设集合粒度 < 目标平台文档定义的集合粒度 → 死锁风险 → 禁用该路径走标准流程，禁止原样移植。沿用是论证结论，不是赌注——禁止"沿用 + 运行时验证"式风险转移。**

## Step 1.6：生成算子契约与实现分析摘要

**MANDATORY**：无论算子有无文档，都 MUST 基于适用源码、接口/用例资料与拟实现数据通路生成摘要，在对话中展示完整内容，并写入 `${OP_DIR}/analysis_<op_name>.md` 持久化。

摘要内容：

```markdown
# 算子契约与实现分析摘要：算子名

## 0. 契约与候选证据
- 输入资料路径与 SHA-256（未提供项记 NOT_PROVIDED）
- 候选源码检索根、算子名/关键词、候选路径/hash、采用/参考/拒绝理由

## 1. 算子功能描述
- 计算逻辑（从已有 kernel 或 reference 提取）
- 算子类别：elementwise / reduction / attention / matmul / 其他

## 2. 接口签名
- 输入参数（名称、类型、shape 约束）/ 输出参数 / 属性参数

## 3. 支持的数据类型
- 从已有构件与输入资料提取（FP16 / BF16 / FP32 / INT8 …）
- ★ 3002 支持状态列：逐 dtype 标「实证支持 / 不支持 / T1 待实证」

## 4. 计算逻辑伪代码
- 按实际契约资料提取计算逻辑与拟实现数据通路
- 标注升精度路径、条件编译或契约分支

## 5. 关键 API 与目标原语
- 列出已有 CANN API 或拟使用的目标原语；标注是否落在 tikcfw/impl/dav_m300/ 实现面内
- 附「参考语义 / 所需原语 / 3002 实现路径 / 状态 / 缺失处置」能力矩阵

## 6. 边界条件与特殊值
- 输入域约束、NaN/Inf 处理

## 7. ★ 3002 风险扫描结果
### 7.1 dtype（登记制）
- bf16/fp64/fp8/int4 命中与实证状态（T1）：
- fp32 matmul 路线决策（T1 实证后补，含门禁语义依据）：
### 7.2 errata 高危特征命中（登记制）
- 逐特征：命中（stage 4 覆盖两侧）/ 未命中；实测异常回填 m300-port-guide §6（T2）
### 7.3 预算重估
- UB 253952B / L0C 128KB / L2 4MB 重算结论；block_dim 按 CORE_NUM 分片，并注明 T4 已实测或 `UNVERIFIED` 初值（实测后重算并回写）
### 7.4 subnormal（待实证）
- 是否使用 Exp/Ln/Sqrt/Rsqrt/Div/Reciprocal：是/否（是时标记「待 stage 4 实证」并附证据链）
### 7.5 知识库检索
- 检索词、命中卡路径、增量结论

## 8. 同步协议盘点结果（有跨核同步原语时）
- 同步点清单：位置 / 原语 / 模式号 / flagId 表达式 / 调用方角色（AIC/AIV 分支标 T7）
- 参与集合假设与目标平台语义对照结论
- 处置决策：沿用 M 个 / 禁用 K 个 / 登记待实证 R 个
- 输出格式：`[SYNC-AUDIT] 同步点 N 个：沿用 M 个 / 禁用 K 个 / 待实证 R 个`
```

### 逆向分析方法

> 完整五步逆向方法论见 `../../references/precision-testing/source-code-reverse-analysis.md`。

| 方法 | 适用场景 |
|------|---------|
| 代码逆向分析 | 所有算子——从 Compute 函数逐行提取 |
| 同类算子类比 | 算子名可推断功能时 |
| 测试用例反推 | 有已有 UT/ST 时 |
| PyTorch 对标 | 有 PyTorch 同名接口时 |

**有文档算子**：先从源码提取，再与文档交叉对比，记录差异。测试用例始终以源码为准。

## Step 1.7：输出迁移方案

基于 Step 1.4 判定的层级、Step 1.3 的风险扫描结果、Step 1.5 的同步协议盘点和 Step 1.6 的源码分析摘要，生成迁移方案并在对话中展示：

| 项目 | 内容 |
|------|------|
| 迁移层级 | L1/L2/L3 |
| 涉及文件 | 列出所有需要新增/修改的文件 |
| 改造范围 | 简述需要改什么（如"dtype 按 T1 实证结果处置"、"L0C C 块减半重排"） |
| 同步协议处置 | Step 1.5 各同步点的沿用/禁用/待实证结论（有同步点时必填） |
| 预期风险 | 如 dtype 实证不通过、UB/L0C 预算、同步语义待证、errata 未知面 |
| ★ 3002 风险适配项 | dtype/预算/errata/同步四个维度的适配清单（含 TODO(实证) 编号） |
| ★ 3002 风险回归 shape | 高风险 shape 清单（供阶段 5 回归使用） |
| ★ 双机执行计划 | 逐步骤标注执行主机（改码=编辑主机；build=BUILD_HOST；install/测试/采集=TARGET_HOST） |

迁移方案在对话中展示后即可进入阶段 2（展示供用户审阅留痕，无需等待确认）。

## Gate 输出条件

- [ ] 适用源码与接口/用例资料已全部读取；契约和拟实现数据通路分析完整，未虚构输入构件或写“风险零命中”
- [ ] 候选源码证据及采用/参考/拒绝理由已记录；契约语义到目标原语的能力矩阵已完成，缺失项有替代路径或明确不支持结论
- [ ] **★ `m300-port-guide` 已加载并输出 LOADED Token**（cube 类加 `m300-cube-guide`）
- [ ] **★ 3002 风险扫描（dtype 登记/预算重算/errata 空表登记/subnormal 待实证标记）已完成**
- [ ] 预算重算已记录核数来源与 T4 验证状态；未关闭时仅标 `UNVERIFIED` 初值，未冒充实测值，实测后已重算并回写
- [ ] 迁移层级已判定并标注理由（含决策树第一层 API 面核对结论）
- [ ] 同步协议盘点已完成（有跨核同步原语时：同步点已枚举、参与集合假设已推断、目标平台语义已对照或判"文档缺位"、处置决策已输出）
- [ ] 算子源码分析摘要（含风险扫描与同步盘点结果）已在对话中展示并写入文件
- [ ] 迁移方案（含风险适配项、双机执行计划）已在对话中展示
- [ ] 明确了算子支持的 dtype 和 shape 范围（未实证 dtype 标 T1）
- [ ] **★ 已列出 3002 风险回归 shape 清单**
- [ ] **★ 知识库卡检索已完成（Step 1.2.5），增量结论已入分析摘要**

**全部通过 → 输出 `[GATE-1] LEVEL=L1/L2/L3` → 进入阶段 2**
