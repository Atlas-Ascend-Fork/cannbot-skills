# 310B（dav-m300 / DAV_3002）移植差异适配指南

> 本文件是 310B 路线的**平台事实真源与风险扫描程序**：平台事实注明来源与复核方法（§1/§2），未实证项以扫描程序 + TODO(实证) 登记表形态存在（§3–§7），**禁止把其他路线（310P/3510）的结论当作 3002 事实**。
>
> **使用时机**：
> - 阶段 0 环境验证时，按 §1 核对设备/工具链指纹、按 §7 登记表启动实证
> - 阶段 1 评估定级时，MUST 加载本文件做 3002 风险扫描（LOADED token：`[LOADED] m300-port-guide`）
> - 阶段 2 代码改造时，按扫描命中项逐条适配
> - 阶段 3/4 报错时，先查 §2 编译链排障与 §6 errata 空表；新发现**登记回本文件**（知识闭环）
>
> **性质提醒**：arch22→310B 是**下移植**（down-port）。实证定位：**3002 = MemBase 编程模型**（§1 F8）——凡是教你"改写 RegBase / 上 SIMT"的资料在本路线全部不适用。
>
> **实证途径**（本文件数值的验证方式）：CANN 8.5.1 主机编译探针与 `-dM -E` 宏转储；`Ascend310B1~B4.ini` 双版本（8.5.1/9.0.0）逐字段核对；复现命令见 §2.2。

---

## 0. 总体结论

| 维度 | 影响面 | 适配策略 |
|------|--------|---------|
| **工具链约束** | 大（先决） | 编译唯一实证环境 = CANN 8.5.1 主机；本地 9.0.0 拒绝全部 310 系 token（§2） |
| **dtype 矩阵** | 大（未实证） | bf16/fp8/fp64/int4 有无**未知**——不预设立场，扫描登记后按 stage 0/4 实证处置（§3） |
| **预算** | 中 | UB 用户 253952B、L0C 128KB、L2 4MB、L1 1MB；可用核数未实测（§4） |
| **errata** | 仅登记实证条目 | 按扫描程序登记新发现（§6，T2） |
| **同步语义** | 中 | 三合一核型；CrossCore 模式语义未实证（§5，T7） |

---

## 1. 平台事实卡（已实证，逐条带证据来源）

| # | 事实 | 值 | 证据来源 |
|---|------|-----|---------|
| F1 | 芯片/SoC 报告名 | `Ascend310B1`~`Ascend310B4`（产品 Atlas 200I / 500 A2 推理系列） | npu-arch 映射 + 平台 ini |
| F2 | 平台宏 | `__NPU_ARCH__ == 3002`、`__CCE_AICORE__ == 300`、`__DAV_M300__ == 1` | CANN 8.5.1 编译器预定义宏；可用 `-dM -E` 复核 |
| F3 | SOC_VERSION 串 | **两层 cmake 表分工**：① `config.cmake` 的 `ASC_VALID_SOC_LIST` 登记**家族名 `ascend310b`**（cmake 接受性判断层）② `host_config.cmake` 的 `ascend310b_list = ascend310b1~b4` 做 **SOC→BUILD_MODE=m300 映射**——引用时须指明在哪层。tikcpp 工程形态 `SOC_VERSION=Ascend310B1`；运行时名 `Ascend310B1`。ops-repo `build.sh --soc=` 拼写**未实证**（T3） | CANN 8.5.1 的 `config.cmake` 与 `host_config.cmake` |
| F4 | bisheng 编译调用 | `--cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17` + tikcfw include 根（`$CANN/aarch64-linux/tikcpp/tikcfw` 一级子目录，见 §2 复现命令）；8.5.x 布局 `tools/bisheng_compiler/bin/bisheng`；官方 cmake（`tikcpp/ascendc_kernel_cmake/legacy_modules/bisheng_intf.cmake`）用的正是这两个 flag | CANN 8.5.1 `bisheng_intf.cmake`；可用 §2.2 复核 |
| F5 | flag 陷阱 | `--npu-arch` 与 `--cce-aicore-arch` 是**两张接受表**：`dav-m300` 仅后者接受、`dav-2002` 仅前者接受；`--npu-soc=Ascend310B1/ascend310b` 被拒；CANN 9.0.0 无任何 310B 编译支持（语言 flag 在 9.0.0 改名 `--asc-aicore-lang`） | CANN 8.5.1 编译器参数校验；可用 §2.2 复核 |
| F6 | 内存层级 | UB 用户 **253952B**（248KB）/ 物理 **262144B**（两节均在 ini，差 8KB 预留，与 3510 口径同）；L1 **1MB**；L0C **128KB**（2002/3510 均为 256KB，减半）；L2 **4MB**（2002 为 16MB，对照）；`sparsity=1`（4:2 稀疏，可用性未实证 T9） | 平台 ini `Ascend310B1~B4.ini`（8.5.1 与 9.0.0 逐字段一致） |
| F7 | 核型 | 三合一 `AICore + VectorCore + CubeCore`（ini `core_type_list`；ai/cube/vector 核计数字段 1/1/1，字段含义随 CORE_NUM 实证一并核对）；**可用核数未实测——stage 0 实证 CORE_NUM（T4），交付物不得写死** | 平台 ini |
| F8 | 编程模型 | **MemBase**：`tikcfw/impl/dav_m300/` 为经典 MemBase API 全集（`data_copy / fixpipe(+v2) / mm / set_atomic / set_spr / sys_var / proposal / 全套 vec_*`），**无任何 RegBase / MicroAPI / SIMT 实现文件**（tikcfw/include 仅 adv_api+utils）。推论：L2 ≠ RegBase 重写、L3 ≠ SIMT。保留真机小 kernel 复核一项（T8，防 ini 工程样片偏差） | CANN 8.5.1 工具链目录学核对 |
| F9 | 工具链版本 | CANN **8.5.1（pinned）** 唯一实证编译环境；运行侧 `torch 2.9.0+cpu` / `torch_npu 2.9.0`，**须先 source 8.5.1 set_env.sh** 否则 torch_npu import 失败；msprof `aarch64-linux/bin/msprof` 在位 | CANN 8.5.1 安装布局与运行依赖 |
| F10 | 平台 ini 跨版本稳定 | 8.5.1 与 9.0.0 的 `Ascend310B1~B4.ini` **逐字段一致**（NpuArch=3002、三合一核型、UB 253952/262144、L1 1MB、L0C 128KB、L2 4MB）——9.0.0 安装可作只读参考源 | `Ascend310B1~B4.ini`（8.5.1/9.0.0） |

---

## 2. 编译链与工具链（阶段 0/3 MUST 核对）

### 2.1 编译矩阵（CANN 8.5.1）

| 调用方式 | 结果 |
|----------|------|
| `--cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17` | **ACCEPT**（正向核对项） |
| `--cce-aicore-lang --cce-aicore-arch=dav-2002` | REJECT：`Unsupported CCE architecture` |
| `--cce-aicore-lang --cce-aicore-arch=dav-NOSUCH` | REJECT：`Unsupported CCE architecture`（负控制成立） |
| `--npu-arch=dav-m300`（任意语言 flag） | **REJECT：`Unsupported NPU architecture or soc`**（8.5.1 与本地 9.0.0 均拒） |
| `--npu-arch=dav-2002` / `dav-3101` | 架构校验通过（`--npu-arch` 表接受的是这些） |
| `--npu-soc=Ascend310B1` / `ascend310b` | REJECT：`NPU soc is not supported` |
| 不带 `-std=c++17` | REJECT：tikcfw 头内部 constexpr 错误（`kernel_event.h:324 statement not allowed in constexpr function`）——**C++17 是硬要求** |

### 2.2 复现命令（工具链探针 / stage_3 排障复现用）

```bash
T=/usr/local/Ascend/cann-8.5.1; B=$T/tools/bisheng_compiler/bin/bisheng; K=$T/aarch64-linux/tikcpp/tikcfw
INCS=$(for d in $K $K/impl $K/include $K/interface $K/kernel_tiling $K/lib $K/op_frame; do printf -- "-isystem%s " "$d"; done)
$B --cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17 $INCS -c hello_kernel.cpp -o out.o
```

（路径按 stage_0 落盘的 `BUILD_HOST_*` 变量替换；`hello_kernel.cpp` 为最小空核函数 TU。本命令仅用于工具链验证与排障复现，**算子构建一律走 stage_3 的模板路径**，禁止以此替代。）

### 2.3 版本差异备忘（排障表素材）

| 项 | CANN 8.5.1 | CANN 9.0.0（本地） |
|----|-----------|------------------|
| 语言 flag | `--cce-aicore-lang` | `--asc-aicore-lang`（改名） |
| bisheng 布局 | `tools/bisheng_compiler/bin/` | `aarch64-linux/ccec_compiler/bin/` |
| `--npu-arch` 表 | 含 `dav-3101` | 无 `dav-3101`、含 `dav-m310` |
| 310B 编译 | **可行**（`--cce-aicore-arch=dav-m300`） | **不可行**（`dav-m300`/`dav-3002`/`dav-m310` 全拒，报错与 `dav-NOSUCH` 完全一致） |

---

## 3. dtype 与特性矩阵（扫描与实证登记）

3002 dtype 的支持范围必须通过编译探针与目标算子运行用例确认。禁止从 310P"无 bf16"或 3510 的能力清单平移；也禁止未实证就声明支持。

| 扫描特征 | 证据状态 | 处置 |
|---------|---------|------|
| `bfloat16_t` / `bf16` | 未实证（T1） | 命中即登记；stage 0 编译探针（逐 dtype 最小 TU）+ stage 4 用例实测后按结果处置：支持→纳入矩阵；不支持→移除或 host widen（经用户确认） |
| `double` / fp64 | 未实证（T1） | 同上；CPU fp64 golden 不受影响（golden 在 CPU 计算，与 NPU 有无 fp64 无关） |
| `fp8` / `hifloat8` | 未实证（T1） | 同上 |
| int4 / int8 cube 路径 | 未实证（T1/T9） | 量化需求出现时先实证，否则退 vector 点积路径 |
| 4:2 稀疏（ini `sparsity=1`） | ini 声明，可用性未实证（T9） | 量化/稀疏需求出现时实测 |
| fp32 matmul 精度路线 | cube dtype 范围未知，无法预置决策树 | cube dtype 实证（T1）后按契约语义选型并记录门禁依据 |

---

## 4. 预算与核数（迁移动作）

| 项 | 值（F6/F7） | 迁移动作 |
|----|------------|---------|
| UB | 用户 253952B（248KB）/ 物理 262144B | tile 尺寸按 253952B 重算；禁止按来源平台预算直接搬运；运行时用平台接口核对，禁止硬编码 |
| L1 | 1MB | cube 操作数驻留预算按此重排 |
| L0C | **128KB**（源平台 2201 同为 128KB；2002/3510 为 256KB） | C 分形/base 块预算核对：源与目标同为 128KB，默认只核对不重排；仅当源 tiling 实际占用（base 块×dtype+双缓冲份数）超过 128KB 时才减半或分段回写（256KB 级设计仅见于 2002/3510 来源） |
| L2 | 4MB | 访存局部性预算收紧（对照：2002 为 16MB）；L2 相关性能预期不外推 |
| 核数 | 未实测（T4） | block_dim 分片以 stage 0 实证 CORE_NUM 为准；来源硬编码核数必须参数化 |

---

## 5. 核型与同步语义

- **三合一核型**（F7）：单核集成 AICore + VectorCore + CubeCore。来源算子的 AIC/AIV 分核分支（`ASCEND_IS_AIC`/`ASCEND_IS_AIV`）在三合一核上的行为**未实证**——发现此类分支先登记（T7），按目标平台头文件/文档核对后处置，禁止假设沿用
- **CrossCore\* 原语**：模式语义（模式 0/1/2/4 的参与集合定义）在 3002 未实证（T7）——沿用"模式号相同 ≠ 语义相同"纪律，四步盘点法见 `stages/stage_1_assess.md` Step 1.5
- **核内流水同步**（SetFlag/WaitFlag/PipeBarrier/HardEvent）：语义以 8.5.1 安装目录头文件与 3002 平台文档为准；异常首查 §6 errata 空表是否已有登记，无登记按新发现处理（T2）

---

## 6. errata 扫描程序与空表（未实证）

**3002 errata 目录仅登记经实机根因分析确认的条目；空表不代表平台无缺陷**——310B 是否存在类似 310P 的静默 errata 群未知（多处静默、编译无感的先例在 310P 有实证，310B 无）。禁止引入 310P 的 E1–E18 或任何编造条目。

### 扫描程序（阶段 1 Step 1.3.2 执行，阶段 4 回填）

1. 对算子源码 grep 高危特征：`DataCopyPad` / `Copy<`（静默 no-op 先例族）、`CAST_RINT`（cast 垃圾先例族）、标量 UB 读写（`GetValue`/`SetValue`）、`GatherMask` 对齐、裸 Mmad 链、`1UL<<` 移位 mask
2. 命中项登记下表（先验来自通用调试方法论，**不预设 3002 上是否成立**），在 stage 4 精度用例中覆盖触发/不触发两侧
3. 任何"看起来调用了实际没算/搬错"的实测异常，根因分析后登记为 3002 errata 候选并回写本表

### 3002 errata 目录（空表，实机迁移与根因分析逐项回填）

| 编号 | 特征 | 症状 | 规避方案 | 实证来源 |
|------|------|------|---------|---------|
| （空——首条由实机迁移验证或 stage 4 根因分析登记） | | | | |

### 已知编译期陷阱（非 errata，已在 §2 实证，排障直接用）

| 陷阱 | 症状 | 规避 |
|------|------|------|
| 错 flag 传架构 | `Unsupported NPU architecture or soc` / `Unsupported CCE architecture` | 按 §2.1 矩阵：`dav-m300` 只走 `--cce-aicore-arch` |
| 缺 `-std=c++17` | tikcfw 头 constexpr 错误 | 编译命令必带 `-std=c++17` |
| 未 source 8.5.1 set_env.sh | torch_npu import 失败 / npu unavailable | 先 `source ${BUILD_HOST_CANN_SET_ENV}` 再跑 Python |

---

## 7. TODO(实证) 登记表（唯一未完成标记；每项带关闭途径）

| # | 待实证项 | 关闭途径（环境 + 动作） | 影响面 |
|---|---------|----------------------|--------|
| T1 | dtype 矩阵（bf16/fp8/fp64/int4 有无；cube dtype 范围） | 8.5.1 主机：逐 dtype 最小 TU 编译探针（§2.2 命令改 dtype）；310B 设备：stage 4 dtype 用例实测（编译+运行+精度三面） | §3 全表、L1/L2 定级、精度矩阵 |
| T2 | 3002 errata 目录 | 310B 设备：实机迁移验证（Vector+Cube 各 1 算子走 Stage 0–6）+ stage 4 根因分析逐项登记 §6 空表 | §6、stage_2 检查项 |
| T3 | ops-repo 变体目录名 / `build.sh --soc=` 接受拼写 / AddConfig 配置名 | 8.5.1 主机：`bash build.sh --help` 与试构建（`--pkg --soc=<候选> --ops=<op>`）；对照 host_config.cmake `ascend310b_list` 接受表 | 命名纪律（route.md 约束 2）、stage_2 L1 |
| T4 | 可用核数 CORE_NUM / GetSubBlockNum 行为 | 310B 设备：`npu-smi info` + kernel `GetBlockNum()`/`GetSubBlockNum()` 探针 + tiling env 守卫打印 | §4 核数、stage_1 预算重估 |
| T5 | msprof 采集口径（L2Cache 等深度组在 310B 是否合法） | 310B 设备：`msprof` `--quick` 冒烟 + 深度组试采（结论只对 310B 生效，不照搬 310P 先例也不预设合法） | stage_5 采集口径 |
| T6 | subnormal 行为（FTZ 与否） | 310B 设备：stage 4 subnormal 用例实测（不预设立场，方法论沿公共精度资产） | stage_1 扫描、stage_4 Part C |
| T7 | CrossCore 原语模式语义 / 三合一核的 AIC/AIV 分支行为 | 8.5.1 主机：头文件/平台文档核对；310B 设备：最小双核同步 kernel 实测 | §5、stage_1 Step 1.5 |
| T8 | MemBase 定位真机复核 | 310B 设备：最小 MemBase kernel（DataCopy + vec 计算）编译运行出正确结果 | 路线性质（F8 复核项） |
| T9 | 4:2 稀疏可用性 | 量化/稀疏需求出现时在 310B 实测 | §3 |
| T10 | profiler 冒烟（kernel_details 等 CSV 可产出性） | 310B 设备：stage_0 Step 0.8 最小自定义算子试采 | stage_5 证据链 |
| T11 | `--enable_host_tiling` 在 3002 的必需性 | 公共模板命令已含该 flag 且不得删除：stage_3 以带 flag 构建成功关闭；对照验证仅限脚本副本且不作为 GATE-3 证据；raw-launch 形态按工程实际记 N/A | stage_3 |

**登记纪律**：TODO(实证) 是本包唯一允许的未完成标记；每处 TODO(实证) MUST 引用本表编号或直接附途径。实证完成后：改写正文事实 + 本表移除条目 + 变更在阶段报告中留痕。

---

## 8. 检查清单（阶段 2 完成后逐项核对）

- [ ] dtype 命中项已全部登记并按实证结果处置（无实证的未预设立场）
- [ ] UB（253952B）/ L2（4MB）预算已重算；L0C（128KB）占用已核对（源 2201 同为 128KB，仅超限才重排），无来源平台硬编码残留
- [ ] 命名纪律：已实证拼写写死（宏 3002/300/DAV_M300、cmake ascend310b1~b4、BUILD_MODE m300、tikcpp Ascend310B1、dav-m300 经 `--cce-aicore-arch`）；未实证拼写（T3）未写入工程文件
- [ ] 编译命令无 `--npu-arch=dav-m300` / `--npu-soc=*` / 9.0.0 侧调用
- [ ] 同步原语盘点完成（T7 未证项未沿用）
- [ ] errata 扫描命中项已登记 §6 空表并在 stage 4 用例覆盖两侧
- [ ] 算子命中的 TODO(实证) 项已启动/关闭并回写
