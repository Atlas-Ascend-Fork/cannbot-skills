# 路线 2201→3002：A2/A3（DAV_2201）→ 310B（DAV_3002 / dav-m300）

本文件是路线包 `routes/2201-to-3002/` 的入口，承载该架构对的全部路线专属内容，由 `../../SKILL.md`「Step R：迁移路线判定」路由进入。
**回退校验**：若实际源/目标平台不是 DAV_2201→DAV_3002，立即停止并退回 `../../SKILL.md` Step R 重新判定，禁止沿用本文件的差异清单与决策树。**310B ≠ 310P**：310B 是 `Ascend310B1~B4` / DAV_3002 / dav-m300（Atlas 200I / 500 A2 推理系列），310P 是 `Ascend310P3` / DAV_2002 / dav-m200——不是同一代架构，2201→2002 路线包的差异清单（m200 errata、"无 bf16"、8 核等 310P 事实）对本路线无效。
进入本路线后，本文件的约束与 `../../SKILL.md` 的全局约束、Gate 协议同等强制；阶段执行细则在本包 `stages/`、路线专属知识在本包 `references/`、路线无关公共资产在 `../../references/`。本包自包含，禁止引用其他路线包的内容（其他路线事实只允许作为明确标注的对照/先例出现）。

## 路线性质（先理解，再动手）

2201→3002 是**下移植**（down-port）。实证定位（8.5.1 工具链实现面证据）：**3002 = MemBase 编程模型**——8.5.1 `tikcfw/impl/dav_m300/` 为经典 MemBase API 全集（`data_copy / fixpipe(+v2) / mm / set_atomic / set_spr / 全套 vec_*`），无任何 RegBase / MicroAPI / SIMT 实现文件。因此：

- L2 语义 ≠ RegBase 重写（RegTensor/MicroAPI/`__VEC_SCOPE__` 在 3002 无实现面）
- L3 ≠ SIMT
- 与 2201 同范式：主要工作是**同范式适配 + 特性/dtype/预算差异处置**——路线性质与 2201→2002 同向，但**风险清单不可互搬**：310B 的 dtype 矩阵、errata、可用核数按"扫描 + 实证回填"程序确认（`references/m300-port-guide.md` §3/§6/§7）
- MemBase 定位保留真机小 kernel 复核一项（防 ini 工程样片偏差，T8）

**工具链约束是本路线的强先决**：编译唯一实证环境 = 远程 CANN 8.5.1 主机；本地 CANN 9.0.0 实证拒绝全部 310 系 token（无法编译 310B kernel）。这决定了本路线的**双机模式**（见下节）。

## 平台事实速查（详表与证据来源见 `references/m300-port-guide.md` §1/§2）

| 属性 | 值 |
|------|-----|
| SoC 名（npu-smi / torch_npu） | `Ascend310B1`~`Ascend310B4` |
| NpuArch / 平台宏 | `__NPU_ARCH__ == 3002` / `__CCE_AICORE__ == 300` / `__DAV_M300__ == 1` |
| SOC_VERSION / BUILD_MODE | cmake `ascend310b1`~`ascend310b4`（小写表）→ `BUILD_MODE=m300`；tikcpp 工程形态 `SOC_VERSION=Ascend310B1`；ops-repo `build.sh --soc=` 拼写 TODO(实证)（T3） |
| bisheng 编译（8.5.1） | `--cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17` + tikcfw include 根；bisheng 位于 `tools/bisheng_compiler/bin/`（8.5.x 布局） |
| kernel 变体目录 | tikcfw 实现层 `tikcfw/impl/dav_m300/`（实证）；ops-repo kernel 变体目录名 TODO(实证)（T3） |
| 内存层级 | UB 用户 253952B（248KB）/ 物理 262144B；L1 1MB；L0C 128KB（2002/3510 的一半）；L2 4MB（2002 为 16MB）；sparsity=1 |
| 核型 | 三合一 AICore + VectorCore + CubeCore（ini `core_type_list`）；**可用核数未实测——stage 0 实证 CORE_NUM（T4），不得写死** |
| dtype 矩阵 | bf16/fp8/fp64/int4 有无**未实证**（T1）——禁止从 310P"无 bf16"平移，也不得断言支持 |
| 工具链 | CANN **8.5.1（pinned）** 唯一实证编译环境；运行侧 torch 2.9.0+cpu / torch_npu 2.9.0（须先 source 8.5.1 set_env.sh）；本地 CANN 9.0.0 无法编译 310B |

## 阶段执行流程

**MUST 按顺序执行。每个阶段开始时先读取本包对应 stage 文件，完成时输出 Gate Token（判据见 `../../SKILL.md` Gate 协议）。**

| 阶段 | 文件（本包内） | Gate Token |
|------|------|------------|
| 0 环境验证（双机） | `stages/stage_0_env.md` | `[GATE-0] ENV_CONFIRMED` |
| 1 评估定级 | `stages/stage_1_assess.md` | `[GATE-1] LEVEL=L1/L2/L3`（层级语义见本文决策树，与 2002/3510 路线不同） |
| 2 代码改造 | `stages/stage_2_implement.md` | `[GATE-2] FILES_MODIFIED=[...]` |
| 3 编译安装（build 与 install 可分置两机） | `stages/stage_3_build.md` | `[GATE-3] BUILD=PASS INSTALL=PASS`（ops-repo：vendor 安装与符号证据；raw-launch：INSTALL 指 .so 部署至 TARGET_HOST 并通过 `torch.ops.load_library` 与 `torch.ops.npu.<op>` 调用验证——该形态无 vendor 安装步；证据均须含编译端与设备端两端） |
| 4 精度验证 | `stages/stage_4_precision.md` | `[GATE-4] PRECISION=N/N_PASS`（N_FAIL==0 时输出 PASS；存在失败时按 stage_4 Step 4.6.0 处置——未获用户接受输出 `PRECISION=N/M_PASS BLOCKED`，已获接受输出 `PRECISION=N/M_PASS CONDITIONAL`）。用例 ≥30、覆盖全部契约 dtype/layout，aclnn 形态通过 EXEC_NPU_CMD、raw-launch 形态通过 npu 注册绑定，均须以 `torch.ops.npu` 调用真实实现 |
| 5 性能验证 | `stages/stage_5_performance.md` | `[GATE-5] PERF=COLLECTED`（仅当 10 项证据全部存在时允许输出；否则输出 `PERF=NOT_COLLECTED BLOCKED`） |
| 6 性能优化（可选，owner 指令触发） | `stages/stage_6_optimize.md` | `[GATE-6] OPT=<达标/上限收敛/契约冲突升级> SPEEDUP=<最终几何平均加速比>` |

**Stage 6 语义（本路线定义）**：**性能优化循环**（达标导向，可选）。GATE-5 只保证"性能数据已采集"；进入阶段 6 MUST 有 owner 明确指令（含目标值），无指令则流程在阶段 5 结束。每轮优化以精度回归（含确定性）为硬门，形态与预算约束不退化；迭代上限、达标/收敛/冲突判据见 `stages/stage_6_optimize.md`。优化选型以路线约束 + profiler 归因驱动（负结果也是结论）。

## 迁移层级决策树（310B 语义，与 2002/3510 路线均不同）

```
kernel 使用的 API 是否全部落在 tikcfw/impl/dav_m300/ 实现面内
（阶段 1 目录学核对 + 编译探针，见 m300-port-guide §1 F8 / §2.2）？
  │
  ├─ 否（存在 dav_m300 无实现的专有/高阶 API）
  │     → 记入能力缺失清单：逐 API 给替代路径或"声明不支持"，上报 owner
  │       ——缺 API 的算子不允许直接进 L1
  │
  └─ 是 → 是否命中任一 3002 风险项（dtype 待实证项命中 / UB·L0C·L2 预算重算超限 /
          同步原语语义待证 / errata 扫描登记项）？
      ├─ 否 → L1: 纯 host 适配（SOC_VERSION/BUILD_MODE + 变体目录 + 构建接线）
      │        ——同为 MemBase，kernel 可零改动（与 2201→2002 同向，适用面宽）
      └─ 是 → 是否为 cube 类算子（Mmad/mm/LoadData/Fixpipe）且需按 L0C 128KB 预算
              或 dtype 范围深度重排数据通路？
          ├─ 是 → L3: cube 深度重写（按 references/m300-cube-guide.md 处置程序执行）
          └─ 否 → L2: kernel 适配（dtype 处置 + UB/L0C 预算重算 + 同步语义盘点）
                   ——明确：3002 为 MemBase，L2 ≠ RegBase 重写；L3 ≠ SIMT

  ★ 无论选择哪个层级，都 MUST 执行 3002 风险扫描与适配（见下节）
```

## 3002 风险适配（所有层级 MUST 执行）

无论算子判定为 L1/L2/L3，都 MUST 在阶段 1 评估时做 3002 风险扫描，在阶段 2 改造时逐项处置：

| 差异维度 | 扫描时机 | 适配时机 | 参考文件 |
|---------|---------|---------|---------|
| dtype 矩阵（bf16/fp8/fp64/int4——未实证，不预设立场） | 阶段 1 | 阶段 2（按实证结果处置） | `references/m300-port-guide.md` §3 |
| 预算与核数（UB 253952B / L0C 128KB / L2 4MB / CORE_NUM 待实证） | 阶段 1 | 阶段 2 | `references/m300-port-guide.md` §4 |
| errata（仅登记实证条目，扫描程序驱动新发现） | 阶段 1 | 阶段 2（命中即登记+处置） | `references/m300-port-guide.md` §6 |
| 同步语义（三合一核；CrossCore 模式语义待实证） | 阶段 1 | 阶段 2 | `references/m300-port-guide.md` §5 |

## 路线专属 Reference 索引

### m300 差异适配（★ 本路线所有层级 MUST READ）

| 文件 | 用途 | LOADED Token |
|------|------|-------------|
| `references/m300-port-guide.md` | 310B 平台事实卡（F1–F10，带证据来源）、编译链与 flag 陷阱、dtype/预算/同步/errata 扫描程序、TODO(实证) 登记表（T1–T11） | `[LOADED] m300-port-guide` |
| `references/m300-cube-guide.md`（cube 类算子 MUST） | cube 类算子处置程序：已实证 API 面与 L0C 128KB 预算约束 + 待实证清单 | `[LOADED] m300-cube-guide` |

**本路线禁止加载**（跨路线取材即违反自包含约定）：2002 路线包的 `m200-port-guide.md` / `m200-cube-guide.md`（m200 errata E1–E18、"无 bf16"、8 核 fuse 等是 **310P** 事实）；3510 路线包的 `l2-guide.md` / `api-mapping.md` / `l3-guide.md` / `api-diff-guide.md` / `cube-migration-guide.md`；`ascendc-regbase-best-practice` 知识 skill（3002 无 RegBase 实现面）。

## 双机模式（本路线默认执行形态）

编译唯一实证环境 = CANN 8.5.1 主机；运行验证 = 310B 设备。实证形态为**同机**（8.5.1 主机即 310B 设备机）；执行环境若无 8.5.1/310B（如本地 9.0.0 + 310P 机器），只承担改码/审查。细则：

1. stage_0 拆 **BUILD_HOST_\*** / **TARGET_HOST_\*** 两节环境变量落盘 `.env_info.md`（同机时两节字段一致并如实标注"同机"）
2. **远程主机连接方式由用户提供**——禁止自行探测远程路径（`find`/`locate`/扫描对远程同样禁止）；路径与连接方式检测不到 MUST 问用户
3. stage_3 的 build（8.5.1 主机）与 install+verify（310B 设备）允许分置两机；GATE-3 证据必须含两端
4. 远程产生的 Gate 证据记录**远程绝对路径** + 回传 `${OP_DIR}/evidence/`，否则 evidence-based Gate 无从审计
5. stage_4 的 CPU golden 可在本地/任意 fp64 环境生成；pytest 必须在 310B 设备侧执行
6. 公共 `build_and_install.sh` 模板不修改，按 stage_3 的双机使用方式执行（整体远程跑或拆段跑），禁止绕开模板自拼编译命令

## 路线专属约束（与 SKILL.md 全局约束同等强制）

1. **★ 工具链 pinned**——CANN 8.5.1 是唯一实证编译环境（本地 9.0.0 拒绝全部 310 系 token，见 m300-port-guide §2.3）；禁止在 9.0.0 侧尝试编译后以失败推断平台能力；设备侧 CANN 版本须与编译侧匹配（预检项）
2. **★ 命名纪律**——已实证部分写死：平台宏 `__NPU_ARCH__ == 3002`（`__CCE_AICORE__ == 300` / `__DAV_M300__ == 1`）、cmake `ascend310b1`~`ascend310b4` → `BUILD_MODE=m300`、tikcpp `SOC_VERSION=Ascend310B1`、bisheng 架构 token `dav-m300` 且**仅经 `--cce-aicore-arch` 传递**；未实证部分（ops-repo 变体目录名、`build.sh --soc=` 拼写、AddConfig 配置名，T3）以 stage 0/3 实证落盘为准，落盘前不得写进工程文件
3. **★ 两张接受表**——`--npu-arch` 与 `--cce-aicore-arch` 不通用：`dav-m300` 仅 `--cce-aicore-arch` 接受、`dav-2002` 仅 `--npu-arch` 接受；`--npu-soc` 拒绝 `Ascend310B1`/`ascend310b` 两种拼写；`-std=c++17` 是硬要求，缺该 flag 会触发 tikcfw 头内部 constexpr 错误（`kernel_event.h:324 statement not allowed in constexpr function`）。错误 flag 的"拒绝"不构成平台不支持的证据
4. **★ dtype 矩阵不臆造**——310B 的 bf16/fp8/fp64/int4 支持未实证（T1）：禁止从 310P"无 bf16"平移为 310B 事实，也禁止未实证就声明支持；dtype 处置一律以 stage 0/4 实证结果为准并回写 m300-port-guide §3
5. **★ errata 不臆造**——3002 errata 目录只登记实机根因分析确认的条目（T2）：禁止引入 310P 的 E1–E18 或任何编造条目；新发现在 stage 4 根因分析中登记回写
6. **★ 可用核数不写死**——CORE_NUM 以 stage 0 设备实证落盘（T4）；MIX 比例是算子配置项而非平台属性，禁止臆造"平台核比例"
7. **★ 远程纪律**——远程主机的 CANN/工具路径同样由用户提供，禁止远程 `find`/`locate` 扫描；所有远程命令使用 stage 0 记录的 `BUILD_HOST_*` / `TARGET_HOST_*` 变量，不写死路径
8. **★ 证据回传**——远程产生的 Gate 证据（构建日志、安装校验输出、pytest 输出、profiler CSV）记录远程绝对路径并回传 `${OP_DIR}/evidence/`
9. **★ MemBase 定位复核**——以最小 MemBase kernel 在真机复核编程模型定位（T8），结果回写 m300-port-guide §1 F8

## 路线专属「绝对不要做」（每条含替代方案）

| 禁止 | 应该做 |
|------|--------|
| **★ 在本地 CANN 9.0.0 上编译 310B kernel** | 编译在 8.5.1 主机执行（stage_3 双机形态）；9.0.0 安装只作只读参考（ini/头文件，F10 已证逐字段一致） |
| **★ 用 `--npu-arch=dav-m300` 或 `--npu-soc=Ascend310B1` 调 bisheng** | `--cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17` + tikcfw include 根（stage_3 排障表） |
| **★ 把 310P 事实（无 bf16、E1–E18、8 核 fuse、L2 16MB）当 310B 事实使用** | 310B 事实以本包 `references/m300-port-guide.md` 为准；未实证项走 TODO(实证) 程序 |
| **★ 断言 310B"支持/不支持 bf16（fp8/fp64/int4）"** | stage 0/4 实证（T1）后按结果处置并回写 |
| **★ 写死 CORE_NUM / 核比例 / GetSubBlockNum 行为** | stage 0 设备实证（T4）；tiling 用运行时接口取核数 |
| **★ 用未实证的 `build.sh --soc=` 拼写直接改工程** | stage_3 先在 8.5.1 主机实证拼写（T3）再落盘命名 |
| **★ 绕开公共 build_and_install 模板自拼编译命令** | 按模板分形态执行（整体远程 / 拆段，见 stage_3）；直调 bisheng 仅限工具链探针与排障复现（m300-port-guide §2.2） |
| **★ 加载 RegBase/SIMT 资料或 2002/3510 路线差异清单** | 层级语义见本包决策树；cube 类按 `references/m300-cube-guide.md` |
| **★ 远程证据只留在远程机器上** | 记录远程绝对路径 + 回传 `${OP_DIR}/evidence/`（约束 8） |
| **★ 编译通过即声称"实现无误"** | 310B errata 面未知（空表，T2）——精度用例是唯一暴露面；GATE-3 的 BUILD=PASS 不代表功能正确 |
