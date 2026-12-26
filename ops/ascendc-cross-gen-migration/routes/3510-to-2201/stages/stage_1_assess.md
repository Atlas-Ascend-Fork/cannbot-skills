# 阶段 1：A5 依赖盘点与定级

**目标**：把"A5 算子"拆成可执行的迁移清单：哪些必须删、哪些要用户决策、哪些可以原样保留。

## 必读

- `[LOADED] a5-only-inventory`
- `[LOADED] api-migration-recipes`，按目标 API 检索并核对版本。
- `[LOADED] input-contract`
- 按需：`ascendc-regbase-best-practice`（识别 RegBase 形态）、`ascendc-simt-best-practices`（识别 SIMT 形态）

## Step 1.0 先证明“A2 缺口”真的存在

先区分工程缺口与运行时缺口，避免为同一结论反复构建。

- **A5-only / 隔离迁移**：检查目标注册、入口分发、配置和源文件，记录缺失项及证据。缺少实现时直接盘点，无须构建空包。只声明当前工作区缺失，不推断外部版本的支持情况。
- **已有目标实现**：优先核对可追溯到当前源码的目标包。没有可用包时按 [构建契约](../references/build-and-config.md#build-retry) 构建一次。确认目标 kernel 与实际加载路径后，用目标参数直调并同步、逐输出对照标杆。区分未注册、门禁拒绝和计算错误，不能凭 `getws/run=0` 宣布支持。

## Step 1.1 静态扫描

```bash
# OP_DIR 是目标算子的源码根目录，伴随算子分别扫描、单独保存报告
python3 "${ROUTE_DIR}/scripts/scan_a5_only.py" --root "${OP_DIR}" --format both --out migration_scan
```

产出：按类别分组的命中表 + 等级初判（D1/D2/D3）+ `blocking/decision/verify/advisory` 计数。

## Step 1.2 人工补盲（扫描器覆盖不到的）

1. **宏拼接**：`#define X MicroAPI::Add` 之类，扫描器只看字面量。
2. **`#if` 死分支**：A5 分支里的代码在 arch22 编译时被裁掉，但语义可能仍被其他地方引用。
3. **构建脚本/JSON/ini**：`ascend950`、`arch35` 字符串。
4. **注释里的设计承诺**：例如"这里依赖 L0C→UB 直通，否则性能不够"。
5. **测试代码**：A5 专用 dtype/shape 的用例要改还是删。

## Step 1.3 决策项处理

对每个 `decision` 项（FP8/HiF8/MX、SIMT 替代、eps 去留、dtype 缩减）产出：

| 项 | 原语义 | 候选方案 | 精度影响 | 性能影响 | 用户结论 |
|---|---|---|---|---|---|

- 每项最多 2–3 个候选，给出推荐项与理由。
- **用户未确认前不进入阶段 2**（可在报告里标 `PENDING`，但 GATE-1 要求决策项全部有结论）。
- 用户选择"不支持"时，记录为功能裁剪，并同步修改 `_def.cpp` 的 dtype 列表。

## Step 1.4 定级

按本路线 `route.md` 的决策树定级：

- 命中 RegBase/MicroAPI 或 SIMT → **D3**
- 命中 A5 专有通路/同步/dtype → **D2**
- 仅工程接线 → **D1**

定级是为了排计划，不是为了"少干活"：D3 也包含 D1 的接线，D2 也可能需要局部重写。

### Step 1.4b 能力下沉最小范围（D2-lite）

若 A5 已有该语义、A2 只是被门禁挡住（非新算法），范围收敛为四处，产出"门禁原条件 → 放开条件"表并作为 GATE-1 附件：

1. host tiling 门禁（`op_host/*_tiling.cpp`）
2. aclnn/metadata 门禁（`*_metadata/op_host/op_api/*.cpp`）
3. tilingKey 组合（`*_tilingkey.h` + 入口 `*.cpp`）
4. arch22 kernel 语义分支（`arch22/*_kernel*.h`）

**边界**：arch35 与公共模板不改；仅当接口签名必须同步时才动一行。不要用"先编译看报错"代替门禁盘点，也不要为四处门禁各跑一轮全量构建。

### Step 1.4c 骨架留弃决策闸门（Keep-vs-Rewrite Gate，防路径锁定）

Step 1.1 的 `scan_a5_only.py` 会自动扫描**整个算子目录（含与 `op_kernel/` 同级的 `basic_modules/` 等共享设备子目录）**并机算输出 **`recommended_arch_strategy`**。动笔前必须对照脚本结论与 [骨架留弃微卡片](../references/patterns/architecture_keep_vs_rewrite.md) 做量化裁定并写入分析报告（脚本已判 `REWRITE_A2_NATIVE` 时禁止无定量依据强行降级为 `ADAPT_IN_PLACE`）：

- 命中以下**任一条件** → 强制判定 **`ARCH_STRATEGY=REWRITE_A2_NATIVE`**（仅保留 A5 host 契约与数学语义，在 `arch22/` 从零搭建干净 A2 原生主循环，禁止在旧骨架上层层打补丁）：
  1. 移除 A5 独占通路（`L0C→UB`、`SSBuffer`、`NDDMA`、`SIMT`）后，旧骨架会在内层循环新增 `≥2` 次 GM 中转，或 `usedCoreNum × perCoreWorkspace > 0.5 × L2`（910B 典型 `>96 MiB`）；
  2. 旧内核由多文件串行子模块/包装类组成，内层将单次 `Mmad` 用 `PipeBarrier<PIPE_M>` 或 `SetFlag+WaitFlag` 紧贴串行化，或跨 5+ 文件耦合 A5 调度状态；
  3. 属于 D3（RegBase/SIMT）重写级，或简单搬运复用重型通用模板。
- 未命中上述条件 → 判定 **`ARCH_STRATEGY=ADAPT_IN_PLACE`**，但阶段 2 结束仍须通过 `scan_a2_perf_antipatterns.py --fail-on high`。

## Step 1.5 预算初算

```bash
python3 scripts/a2_ub_budget.py --scale-from-a5 --tile-elements <A5_tile> --dtype <T> --align-bytes <n>
```

把 kernel 内 buffer 清单（A5 原值）与 A2 预算差距落表；标记"预计会超限"的项，作为阶段 2 的重点。

列出实际分支条件、切分周期、阈值、有效长度、输出开关和对应源码位置。标明在什么条件下两个分支会同时命中。记录每项未知的最小验证方法和预计耗时，优先验证影响算法可行性或会触发整轮重编的假设。

## Step 1.6 风险清单

至少覆盖：

- 功能缺失风险（dtype/特性不支持）
- 精度风险（FTZ 回退、Cast 语义、量化语义）
- 性能风险（多一次 GM 往返、tile 缩小、scalar 化）
- 工程风险（构建系统不支持、无 A2 先例、CANN 版本 API 缺失）
- 验证风险（目标设备、合法分支组合、选定标杆与理论规格的证据缺口）。列出实现中的容量上限及同时越过多个上限的合法输入。

## 产出：`migration_analysis_<op>.md`

用 `assets/migration-analysis.md.template`，必含：扫描统计、清单表、决策记录、等级、预算对照、风险、计划（谁在什么阶段改什么）。

## 完成判据

- `blocking` 项全部有明确处置方式（改/删/替）。
- `decision` 项全部有用户结论。
- 等级、预算差距、风险、计划已落盘。

## Gate

```
[GATE-1] LEVEL=D1|D2|D3 ARCH_STRATEGY=REWRITE_A2_NATIVE|ADAPT_IN_PLACE BLOCKING=<n> DECISIONS=<n>
```

`BLOCKING>0` 是正常的（待改）；`DECISIONS` 必须已全部有结论，否则输出 `BLOCKED`。
