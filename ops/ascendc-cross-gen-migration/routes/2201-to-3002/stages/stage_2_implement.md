# 阶段 2：代码改造（含 3002 差异适配）

**前置条件**：`[GATE-1] LEVEL=L1/L2/L3` 已输出。

## LOADED 检查点

| 序号 | MUST READ 文件 | LOADED Token |
|------|---------------|-------------|
| 1 | `references/m300-port-guide.md` | `[LOADED] m300-port-guide` |
| 2 | `references/m300-cube-guide.md`（cube 类算子 MUST） | `[LOADED] m300-cube-guide` |

**★ 本文件 MUST 在代码改造前加载。** 阶段 1 扫描出的 3002 风险项，在此阶段逐项适配。
**禁止加载**：2002 路线包（m200-port-guide / m200-cube-guide）、3510 路线包（l2-guide / api-mapping / l3-guide / api-diff-guide / cube-migration-guide）、`ascendc-regbase-best-practice`。加载即违规。

## 路由：根据层级加载改造清单

```
GATE-1 LEVEL 值
  ├─ L1 → Step 2.1（L1 改造清单）+ Step 2.4（3002 差异适配）
  ├─ L2 → Step 2.2（L2 改造清单）+ Step 2.4（3002 差异适配）
  └─ L3 → Step 2.3（L3 改造清单）+ Step 2.4（3002 差异适配）
```

所有实现先按 Step 2.0 核对契约规格与工程接线，再按 Gate-1 层级执行对应改造清单和 Step 2.4。

**工程形态分流**：下列清单中的 ops-repo 形态构件（`AddConfig`/`config/` 目录/变体目录）在 **torch-extension raw-launch 形态**下不存在——该形态（判定见 stage_1「工程形态判定」）的 L1 等效步骤为：CMakeLists `SOC_VERSION=Ascend310B1` + 绑定注册（公共 `pytorch-binding-build-guide.md` raw-launch 节）+ kernel 源零改动直编；L2/L3 清单中涉及 ops-repo 构件的行同样按形态替换。

---

## Step 2.0：实现规格与工程接线

以 Stage 1 的算子契约与实现分析摘要、候选采用/参考/拒绝结论、目标原语能力矩阵和实施方案为规格。**raw-launch 形态**按以下清单完成工程接线；**ops-repo 形态**按 Step 2.1 完成 `_def.cpp`、`config/` 与变体目录接线，绑定在 Stage 4 通过 `EXEC_NPU_CMD` 构建，不要求本阶段的 `torch.ops.npu` 注册已可用：

1. **真实 kernel**：以 dav-m300 MemBase kernel 承载全部契约语义、索引、归约、排序/scan 等已承诺原语；按 Gate-1 定级完成实现，cube 类 MUST 遵循 `m300-cube-guide`。
2. **完整接线**：完成 binding、纯 C++ CMake 和 npu 命名空间注册，使 Stage 4 通过真实 `torch.ops.npu.<op>` 调用被测实现；按公共 `pytorch-binding-build-guide.md` 的 raw-launch 节接线，不虚构 aclnn 接口。
3. **host 职责边界**：host 只做元数据校验、shape/stride/tiling、内存分配和 launch；所有算子计算与 device 原语均在真实 kernel 内完成。
4. **禁止委托与拼接**：禁止原生框架算子、CANN/aclnn、其他 vendor 库计算委托，禁止 CPU fallback、host-composite，以及由 host 循环调用多个小算子拼凑目标语义。
5. **契约不缩水**：输入、输出、属性、dtype/layout、可选输入、条件分支、特殊值与边界以 Stage 1 契约为准；无法实现的语义返回 Stage 1 上报，不得删 case、改输入或静默改语义。
6. **完整适配**：无论 L2/L3，均 MUST 完整执行 Step 2.4 与命名纪律检查点。

交付清单至少包括 kernel、binding、CMake/构建接线、注册入口和修改文件清单。host-composite/CANN/aclnn/CPU fallback 任一项存在即 Gate-2 BLOCKED，不得以“参考实现”或“临时验证”名义接入被测实现。

---

## Step 2.1：L1 改造清单

### 命名纪律（310B，已实证写死 / 未实证 TODO(实证)）

| 项 | 值 | 状态 |
|----|-----|------|
| 平台宏 | `__NPU_ARCH__ == 3002`（`__CCE_AICORE__ == 300` / `__DAV_M300__ == 1`） | 已实证，写死；禁止 `== 2002` / `== 3510` 残留误导 |
| cmake SOC | `ascend310b1`~`ascend310b4` → `BUILD_MODE=m300` | 已实证，写死 |
| tikcpp 形态 | `SOC_VERSION=Ascend310B1` | 已实证，写死 |
| bisheng 架构 token | `dav-m300`，**仅经 `--cce-aicore-arch` 传递** | 已实证，写死（两张接受表，见 stage_3 排障表） |
| ops-repo 变体目录 / `AddConfig` 配置名 / `build.sh --soc=` 拼写 | **TODO(实证)（T3）**——在 BUILD_HOST 以 build.sh 帮助/试构建实证后落盘 | 未实证，落盘前不得写进工程文件 |

### 改造步骤

| 步骤 | 文件 | 操作 |
|------|------|------|
| 1 | `op_host/<op>_def.cpp` | 添加 310B 配置分支（`AddConfig` 拼写按 T3 实证落盘值） |
| 2 | `op_host/config/<310b 配置目录>/` | 创建目录，复制 `binary.json` + `simplified_key.ini`（目录名按 T3 实证落盘值） |
| 3 | `op_kernel/<变体目录>/` | 按 T3 实证落盘值创建 kernel 变体目录 |

**L1 适用条件**：kernel API 全部落在 dav_m300 实现面内、无 dtype 待实证命中、UB ≤253952B、L0C ≤128KB。满足时纯 host 适配即可，kernel 零改动。

**cube 类算子**：追加 MUST READ `references/m300-cube-guide.md`，输出 `[LOADED] m300-cube-guide`。

---

## Step 2.2：L2 改造清单（kernel 适配，≠ RegBase）

**310B 的 L2 = dtype 处置 + UB/L0C 预算重算 + 同步语义盘点 + errata 登记项规避**（3002 无 RegBase/MicroAPI，其他路线的 RegBase 改造内容全部不适用）。

### L2 改造步骤

1. **先完成 L1 全部步骤**（`_def.cpp` + config/ + 变体目录，拼写按 T3 实证值）
2. **dtype 处置**：按 stage 0 编译探针与 stage 4 实证结果处置 T1 登记项（支持→保留；不支持→移除或 host widen，经用户确认）；dtype 矩阵与 def.cpp 同步裁剪
3. **预算重算**：UB ≤253952B、L0C ≤128KB（先核对来源 tiling 的 L0C 占用声明，仅当确认按 >128KB 设计——如 3510 的 256KB——才减半或分段；源平台 2201 的 L0C 同为 128KB，仅核对不重排）；核数按 T4 状态分置——已关闭时按实测 CORE_NUM，未关闭时仅按 npu-smi 初值并标 `UNVERIFIED`，T4 实测后重算并回写；`GetSubBlockNum()` 行为未实证——来源 `GetBlockNum()*GetSubBlockNum()` 分片逻辑在 T4 实证前不沿用其乘积假设，以实测为准
4. **errata 登记项规避**：按阶段 1 Step 1.3.2 登记清单，在 stage 4 用例覆盖两侧；实测异常回填 m300-port-guide §6（T2）
5. **保持 outer shell 不变**（Init/Process/CopyIn/CopyOut 结构），只改命中点

### L2 改造检查点

- [ ] L1 步骤全部完成（未实证拼写未提前写入）
- [ ] dtype 登记项已全部按实证结果处置，未实证项保留 T1 标记
- [ ] UB/L0C/核数已按平台卡数值与 CORE_NUM 来源状态重算；T4 未关闭时仅标 `UNVERIFIED` 初值，未冒充实测值，实测后已回写
- [ ] errata 登记项已列入 stage 4 覆盖计划
- [ ] 命名纪律检查点通过（无 `arch20`/`arch35` 等 310P/3510 目录名装 310B 代码，无 2002/3510 宏残留）
- [ ] 跨核同步点已按 Step 1.5 处置决策执行（未证项已禁用/登记，未原样移植）

---

## Step 2.3：L3 改造清单（cube 深度重写 / 性能重写）

**MUST READ**：`references/m300-cube-guide.md`，读取后输出 `[LOADED] m300-cube-guide`

### L3 改造步骤

1. 先完成 L1 全部步骤
2. L0C 预算重排：先按 `m300-cube-guide` §2.2 核对源 tiling 声明/实际占用的 L0C base 块（源平台 2201 同为 128KB，仅核对不重排；仅当确认按 >128KB 设计——如 3510 的 256KB——才减半或分段 Fixpipe 回写）；L1 操作数驻留按 1MB 重排
3. dtype 范围处置：cube 输入 dtype 按 T1 实证结果裁剪/降级；fp32 契约的精度路线在实证后选型并记录门禁语义依据
4. 同步处置：cube↔vector 交错的核内流水同步按 m300-port-guide §5 盘点（T7 未证项不沿用）
5. 性能重写算子：按 m300-port-guide §4 预算重排 tile/流水（核数以 T4 实测值为准）

**SIMT 不适用**（3002 无 SIMT 实现面，F8）——如确有索引并行需求，按 MemBase vector 路径或 AICPU 方案评估并经用户确认。

---

### 同步协议处置原则（适用于所有层级）

- **跨核同步机制按阶段 1 Step 1.5 盘点结果执行**：判定"沿用"的原样保留；判定"禁用"的**移除该路径，改用不依赖该同步的标准流程**；判定"登记待实证"的在 T7 关闭前不进入代码
- **无法验证跨核机制在目标平台模式下成立时，禁用该路径走标准流程，禁止原样移植**
- 核内事件同步（SetFlag/WaitFlag）语义以 8.5.1 安装目录头文件为准；异常首查 m300-port-guide §6 已登记 errata，无登记按新发现处理

---

## Step 2.4：★ 3002 差异适配（所有层级 MUST 执行）

**基于阶段 1 扫描结果和已加载的 `references/m300-port-guide.md`，逐项适配。**

| 维度 | 适配内容 | 参考 |
|------|---------|------|
| dtype | T1 登记项按实证结果处置（移除/保留/host widen）；矩阵与 def.cpp 同步 | m300-port-guide §3 |
| 预算与核数 | UB ≤253952B、L0C ≤128KB、L2 4MB、CORE_NUM 实测值分片 | m300-port-guide §4 |
| errata | 登记项规避 + stage 4 两侧覆盖计划 | m300-port-guide §6 |
| 同步 | Step 1.5 处置决策落地（未证不沿用） | m300-port-guide §5 |
| subnormal | **本阶段不做预防性适配**——310B 行为未实证（T6），由阶段 4 实证驱动；eps/常量 dtype 可表示性检查仍 MUST 执行（方法论通用） | m300-port-guide §7 T6 |

**适配检查点**：

- [ ] dtype 登记项已全部处置或保留待实证标记（矩阵与 def.cpp 同步）
- [ ] UB/L0C/核数已按平台卡与实测值重算（无来源平台硬编码残留）
- [ ] eps/常量 dtype 可表示性检查已完成（如适用）
- [ ] 未实证拼写（T3）未写入工程文件

---

## Gate 输出条件

- [ ] `m300-port-guide` 已 LOADED（cube 类加 `m300-cube-guide`）
- [ ] 所有改动文件已列出
- [ ] 代码改造检查点全部通过（含跨核同步点处置，无遗漏）
- [ ] Step 2.0 的契约规格与工程接线已落实：实现以 Stage 1 摘要、候选结论、能力矩阵和实施方案为规格，包含真实 MemBase kernel；raw-launch 形态具备 binding、CMake 与 `torch.ops.npu` 注册，ops-repo 形态具备 `_def.cpp`/`config/`/变体目录接线且绑定留待 Stage 4；无 host-composite、计算委托或 CPU fallback
- [ ] **★ 3002 差异四维度适配已完成并勾选检查点**
- [ ] 其他路线包资料（m200-*/l2-guide/api-mapping/regbase sub-skill 等）未被加载（加载即违规）

**全部通过 → 输出 `[GATE-2] FILES_MODIFIED=[file1, file2, ...]` → 进入阶段 3**
