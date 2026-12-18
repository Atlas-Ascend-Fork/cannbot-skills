# 阶段 3：编译与安装（build 与 install 可分置两机）

**前置条件**：`[GATE-2] FILES_MODIFIED=[...]` 已输出。

## LOADED 检查点

| 序号 | MUST READ 文件 | LOADED Token |
|------|---------------|-------------|
| 1 | `references/m300-port-guide.md`（平台事实卡 + 编译链矩阵 §2） | `[LOADED] m300-port-guide` |

**LOADED Token 输出后，方可继续。**

## 双机分置原则（本路线 MUST）

- **build 在 BUILD_HOST（CANN 8.5.1）**——本地 9.0.0 拒绝全部 310 系 token，不可编译（route.md 约束 1）
- **install + verify 在 TARGET_HOST（310B 设备）**——GATE-3 证据必须含**两端**
- 同机形态（8.5.1 主机即 310B 设备机）下，两端证据在同一台机器产生，`.env_info.md` 已标注"同机"即可
- 远程执行使用 stage_0 落盘的 `BUILD_HOST_*` / `TARGET_HOST_*` 变量与用户提供的连接方式；**远程证据记录远程绝对路径并回传 `${OP_DIR}/evidence/`**

## Step 3.1：准备构建安装脚本

**MUST 使用模板化脚本，禁止自行拼编译命令**。读取公共 `../../references/build_system/build_and_install.sh.template`，将阶段 0 的环境变量填入：

| 模板变量 | 填入值 | 来源 |
|---------|--------|------|
| `{{CANN_SET_ENV}}` | BUILD_HOST 的 CANN set_env.sh 完整路径 | 阶段 0 `BUILD_HOST_CANN_SET_ENV` |
| `{{CONDA_ENV}}` | BUILD_HOST Python 环境名（无 conda 时按 `BUILD_HOST_PYTHON_PATH` 直用并如实适配激活段——仅限环境激活段，编译命令行不得改） | 阶段 0 |
| `{{SOC}}` | **T3 实证落盘值**（stage_0 Step 0.8 #4 已实证或本阶段补实证，见 Step 3.3 工程形态分支） | 阶段 0 `SOC_BUILD_SH` |
| `{{OP_NAME}}` / `{{OP_DIR}}` | 算子名 / BUILD_HOST 上的工程根目录 | 阶段 0 |

填充变量以表格形式在对话中展示（供用户审阅留痕）后写入脚本。

### 双机执行形态（二选一）

| 形态 | 做法 | 适用 |
|------|------|------|
| **A. 整体远程（默认）** | 工程同步到 BUILD_HOST（rsync/scp，路径由用户提供）→ 模板脚本在 BUILD_HOST **原样整体执行**（build→install→verify 一体，同机形态时即此） | 编译与设备验证同机时 |
| **B. 拆段执行** | 模板 Step 2（编译，产出 .run 包）在 BUILD_HOST 执行 → .run 包与产物哈希传到 TARGET_HOST → 模板 Step 3/4（install + verify）在 TARGET_HOST 执行 | 编译机与设备机分置时 |

拆段约束：只按模板既有步骤边界拆（编译步 / 安装+验证步），**不得改写步骤内部命令**；两端各留执行日志与产物校验输出到 `${OP_DIR}/evidence/`（文件名含主机名与日期）。

模板中 tiling 库校验路径的 arch 子目录（模板按 x86_64 先例写）按 BUILD_HOST/TARGET_HOST 实际架构核对；公共模板命令已含 `--enable_host_tiling`，不得删除，T11 以带 flag 构建成功为默认结果。确需验证该 flag 的必需性时，只允许在脚本副本做一次对照构建，对照产物不得作为 GATE-3 证据；raw-launch 形态按工程实际记录 N/A。

## Step 3.2：全量仓编译参考（按需）

编译错误涉及 CMake 配置或编译选项时，可查阅 `$DEVKIT_PATH/cmake/`、`$DEVKIT_PATH/build.sh`，或 BUILD_HOST 8.5.1 安装目录内官方 cmake（`tikcpp/ascendc_kernel_cmake/`——310B 的 flag 组合实证来源，见 m300-port-guide §1 F4）。读取后输出：`[LOADED] $DEVKIT_PATH/<相对路径>` 或 `[LOADED] <8.5.1 安装目录相对路径>`。

## Step 3.3：处理编译错误

编译失败时：

1. 日志搜索错误：`grep -n "[Ee]rror" build.log`
2. 对照下方**310B 编译错误速查表**定位修复
3. 修复后重新执行脚本；最多 3 次排错循环，仍失败则停止并向用户报告详细错误

> **安装/构建类故障**（安装步路径拼接、runtime 回退内置 kernel、stub 库缺失、nm 不可见、依赖下载失败）见公共 `../../references/build_system/build-troubleshooting.md`；下表覆盖**编译期**常见错误。

### ★ flag 陷阱（两张接受表——本表核心，实证来源 m300-port-guide §2）

**`--npu-arch` 与 `--cce-aicore-arch` 是两张不同的接受表，token 不通用：**

| 错误特征 | 根因 | 修复 |
|----------|------|------|
| `Unsupported NPU architecture or soc`（8.5.1 或 9.0.0） | 用 `--npu-arch=dav-m300` 传架构——`dav-m300` **仅 `--cce-aicore-arch` 接受**（`--npu-arch` 表里是 `dav-2002`/`dav-3101` 这些，不含 dav-m300） | 改 `--cce-aicore-lang --cce-aicore-arch=dav-m300`（官方 cmake 即此组合）；对照 m300-port-guide §2.2 复现命令 |
| `Unsupported CCE architecture` | `--cce-aicore-arch` 传了该表不接受的 token（如 `dav-2002` 只在 `--npu-arch` 表、`dav-NOSUCH`） | 核对 §2.1 矩阵：310B 只用 `--cce-aicore-arch=dav-m300` |
| `NPU soc is not supported` | `--npu-soc=Ascend310B1` / `ascend310b`——两种拼写均被拒 | 不要用 `--npu-soc` 传 310B；SoC 经 cmake `ascend310b1~b4` / tikcpp `SOC_VERSION=Ascend310B1` 传递 |
| 在 CANN 9.0.0 机器上任何 310 系 token 全被拒 | **CANN 9.0.0 无任何 310B 编译支持**（`dav-m300`/`dav-3002`/`dav-m310` 报错与 `dav-NOSUCH` 完全一致）；且语言 flag 在 9.0.0 已改名 `--asc-aicore-lang` | 编译移到 BUILD_HOST（8.5.1）；9.0.0 侧失败不作为平台能力判据 |
| tikcfw 头 constexpr 错误（`kernel_event.h:324 statement not allowed in constexpr function`） | 编译缺 `-std=c++17`——**C++17 是硬要求** | 编译命令必带 `-std=c++17` |
| 找不到 tikcfw 头文件 | include 根错误——根是 `$CANN/aarch64-linux/tikcpp/tikcfw`（一级子目录 `impl/include/interface/kernel_tiling/lib/op_frame` 以 `-isystem` 引入） | 按 m300-port-guide §2.2 复现命令的 include 集 |
| `Error 137` | OOM Kill | 限制并行度 `-j4` |
| `sizeof(UbLayout)` 类断言 / UB 分配失败 | UB 超预算 | 按 253952B（用户 248KB）核算（m300-port-guide §4） |
| `--ops= xxx`（ops 名为空） | `--ops=` 后有多余空格 | 修正为 `--ops=xxx`（无空格） |

### 工程形态分支

| 形态 | 构建入口 | SoC 传递 |
|------|---------|---------|
| ops-repo vendor 包（默认） | 公共 `build_and_install.sh` 模板 → `build.sh --pkg --soc=<T3 实证值>` | `--soc=` 拼写以 BUILD_HOST 实测接受值为准（T3：`bash build.sh --help` + 试构建；cmake 侧接受表已实证 `ascend310b1~b4`） |
| torch-extension raw-launch（自带 setup.py/CMakeLists + tikcpp `ascendc_library`） | 工程自带构建（cmake + make），产物 .so；无 vendor 安装步 | `-DSOC_VERSION=Ascend310B1`（tikcpp 形态实证值）；GATE-3 验证改为 .so 存在 + `torch.ops.load_library` + `torch.ops.npu.<op>` 可调用 |
| 直调 bisheng | **仅限**工具链探针与排障复现（m300-port-guide §2.2）——**禁止以此替代模板/工程构建** | `--cce-aicore-lang --cce-aicore-arch=dav-m300 -std=c++17` |

### ★ 未知面警示（310B 门禁纪律）

310B errata 目录只登记经实机根因分析确认的条目；空表不代表不存在"编译完全无感的静默缺陷"。本路线下 GATE-3 的 BUILD=PASS **不代表搬运/cast/计算正确**，只能靠阶段 4 精度用例暴露。禁止以编译通过推断功能正确。

## Step 3.4：验证安装（两端证据）

安装脚本自动执行验证步；手动复核（在 TARGET_HOST）：

```bash
source ${TARGET_HOST_CANN_SET_ENV}
find ${ASCEND_OPP_PATH}/opp/vendors/ -name "libcust_opapi.so" -exec nm -D {} \; | grep -i "op_name"
```

**GATE-3 证据清单（两端，回传 `${OP_DIR}/evidence/`）**：

| 端 | 证据 | 形态 |
|----|------|------|
| BUILD_HOST | 编译日志（含 `--cce-aicore-arch=dav-m300` 成功行）、.run 包/产物哈希（`sha256sum`） | 远程绝对路径 + 回传副本 |
| TARGET_HOST | ops-repo：安装目录 `libcust_opapi.so` 存在性、`nm -D` 算子符号输出；raw-launch：.so 与 SHA-256、`torch.ops.load_library` 成功、`torch.ops.npu.<op>` 调用成功日志 | 远程绝对路径 + 回传副本 |

## Gate 输出条件

- [ ] 按所选工程形态构建成功；ops-repo 使用 build_and_install.sh 模板，raw-launch 使用工程自带 cmake/make，未自拼编译命令绕开对应路径
- [ ] 编译产物已生成（BUILD_HOST 证据在案）
- [ ] ops-repo：算子已安装到 TARGET_HOST CANN 运行环境；raw-launch：.so 与 SHA-256 已传至 TARGET_HOST
- [ ] ops-repo：`libcust_opapi.so` 中包含算子符号；raw-launch：`torch.ops.load_library` 与 `torch.ops.npu.<op>` 调用成功日志在案
- [ ] 两端证据已回传 `${OP_DIR}/evidence/`（同机形态注明"同机"）

**全部通过 → 输出 `[GATE-3] BUILD=PASS INSTALL=PASS`（raw-launch 形态的 INSTALL 即 .so 部署与 `torch.ops.load_library`/`torch.ops.npu.<op>` 加载验证，无 vendor 安装步）→ 进入阶段 4**
