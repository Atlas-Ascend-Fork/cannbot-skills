# arch22 工程接线与构建

> 阶段 2 末尾接工程、阶段 3 编译安装。**先核对目标仓的注册与打包约定**——不同算子仓（ops-nn / ops-math / ops-transformer / 自定义仓）的构建宏与目录约定不同，本文给通用形态，落地以目标仓先例为准。

## 1. 接线清单（逐项改完再编译）

| # | 位置 | A5 形态 | A2 形态 | 备注 |
|---|---|---|---|---|
| 1 | kernel 目录 | `op_kernel/arch35/` | `op_kernel/arch22/` | 内容必须只含 A2 可用实现；不要把 arch35 文件复制过来改名 |
| 2 | kernel 入口 | `xxx_apt.cpp` 等 A5 入口 | 复用/新建 arch22 入口（按仓约定） | 入口文件里的 include 与宏分发要一起改 |
| 3 | 架构宏 | `__NPU_ARCH__ == 3510`、`__CCE_AICORE__ == 310` | `__NPU_ARCH__ == 2201`、`__CCE_AICORE__ == 220` | 死分支删除；保留的跨代分支必须两端都真能编 |
| 4 | 原型定义 | `AddConfig("ascend950", cfg)` + `opFile.value` | `AddConfig("ascend910b", cfg)`（910_93 按仓约定另配） | 保留 A5 注册，按平台分发 |
| 5 | dtype 列表 | 含 FP8/HiFloat8 等 | 去掉 A2 不支持项，或按 §dtype 决策保留 | 列表改了 kernel 模板也必须跟着改 |
| 6 | config 目录 | `op_host/config/ascend950/` | `op_host/config/ascend910b/`（`*_binary.json`、`*_simplified_key.ini`） | 按目标配置规范生成，核对字段 |
| 7 | tiling | `*_tiling_arch35.cpp`、`SUPPORT_TILING_DIR "arch35"` | `*_tiling_arch22.cpp`（或公共实现）、`"arch22"` | A5 的 40KB SIMT 预留必须删 |
| 8 | CMake | `SUPPORT_COMPUTE_UNIT "ascend950"` | `"ascend910b"` | 检查是否有 `add_ops_compile_options` 的 arch 分支 |
| 9 | 构建命令 | `bash build.sh --pkg --ops=<op> --soc=ascend950` | `bash build.sh --pkg --ops=<op> --soc=ascend910b` | 双横线；910_93 用 `--soc=ascend910_93`（按仓先例） |
| 10 | 测试/脚本 | 写死 `ascend950`、`arch35` 的脚本 | 改 `ascend910b`、`arch22` | `grep -rn "ascend950\|arch35"` 兜底 |

### 1.1 核实构建支持

普通开发可检查仓内获准的相同平台接线。隔离任务只依据接口、仓库构建脚本和允许的工具链资料，缺少 arch22 目录本身不能证明构建系统不支持目标平台。

<a id="build-retry"></a>

## 2. 首次打包与增量重试

下列命令适用于 Linux 上的 `build.sh --pkg` 工程。在仓库根目录核对脚本行为，不能仅凭缓存目录存在推断增量生效。

```bash
bash build.sh --pkg --help | grep -E -- '--incremental|--ops|--soc'
grep -nE 'INCREMENTAL_BUILD|ensure_build_dirs|^function clean|^[[:space:]]*clean$' build.sh
```

**可核实的例子**：`ops-transformer@ba516241`，910B3、CANN 9.2.0。实验工作区 `build.sh` 的 SHA-256 为 `d842b8e38248b37569199cb10f31c728271b6544c0933d3ff27f1cc6fc4c4abf`。脚本默认 `INCREMENTAL_BUILD=FALSE`，走 `clean` 清理 build 与 output。传 `--incremental` 时走 `ensure_build_dirs`。用上述命令和 `sha256sum build.sh` 核对版本。保留目录只说明跳过默认清理，是否重编目标文件还要检查本轮编译日志。

| 条件 | 操作 |
|---|---|
| 新工作区、无 build 缓存 | 首次打包用 `first`，保留 build 和 output |
| 同一工作区、工具链、目标、算子集合和构建配置，仅修改源文件 | 用 `retry`，核对记录中的 `--incremental`、目标编译单元和打包结果 |
| 切换架构、工具链或构建图，缓存失效或外部进程改写过缓存 | 保留原包和日志，另开干净工作区做首次构建，禁止跨架构复用 |
| 未确认增量支持，或产物布局不同 | 按仓内文档核实等价命令。仅支持全量时记录原因和预估成本，合并同一修复的改动后再构建 |
| 仅重跑用例或修改文档 | 核对包摘要、源码版本和加载路径，未变则复用，不重编、不重复安装 |

在已加载 CANN 环境的仓库根执行 [build_target.sh](../scripts/build_target.sh)。`OP_NAME` 为主算子及必要伴随算子的逗号分隔列表。`BUILD_SECONDS` 是扣除验证预留后的本轮上限，`JOBS` 可选。两种调用按表选择其一。

```bash
bash "${ROUTE_DIR}/scripts/build_target.sh" first
# 后续同配置修复时单独执行下一行
bash "${ROUTE_DIR}/scripts/build_target.sh" retry
```

脚本在 `.migration-build/` 分次记录命令、构建日志、退出码和耗时，仅为唯一更新且非空的 `build_out/*.run` 写入 `package.sha256`。构建失败、超时、工具不支持或产物不明确时先查证，不得自动改为全量重试。对照[一致性检查](evidence-checks.md) 设置目录映射和预算，逐目标核对 `inputs.json`、`build.json`、`package.json`、`installed.json`。新包摘要不能证明目标代码已重编或已加载，继续按 [阶段 3](../stages/stage_3_build.md) 检查。

遇到 `Stop flag detected` 时回查上轮首个编译错误。部分工程会在 `build/binary/<soc>/gen/` 留下 `compile_stop.flag` 和 `compile_pids.txt`。修复原始错误并确认前次编译已结束后执行 `retry`。脚本在持锁期间核对 PID 并归档这两项，保留其余编译缓存。PID 仍存在或记录异常时停止核验，禁止按旧列表终止进程。

部分生成规则没有跟踪内核头文件依赖。针对 `build/binary/<soc>/` 布局，`retry` 会归档并移除本轮算子的 `src/<op>/<op>_<soc>_src_copy.done` 和 `gen/<op>_<soc>_<数字>.done`，让源码复制和目标编译都重新执行，复用第三方依赖及其他算子的缓存。若标记未重新生成则阻断。若改动涉及共享头文件，须核对编译副本与工作区文件一致，依赖集合变化时改用独立工作区。

对照 `previous-kernels.sha256`、`kernels.sha256` 和安装目录里的同名目标文件。仅修改 host 时内核可以不变。预期设备代码变化但摘要完全相同时，先查编译输入副本、生成规则和安装路径，查明前不能将该包计作新内核的验证。

### 2.1 离线环境 Python 构建隔离（`pip wheel`）排查与复现

部分仓构建脚本（如打包辅助 Python 子包阶段）会在内部执行 `pip wheel . --no-deps` 而未传 `--no-build-isolation`。在无外网或受限网络环境中，pip 会默认创建隔离构建环境并反复尝试访问 PyPI 下载 `setuptools`/`wheel`，导致单次构建在末尾白白卡死数分钟后失败。

**关键坑点（pip 布尔环境变量反转）**：pip 对 `--no-build-isolation` 的底层选项名是 `build_isolation`，因此：

- 设置 `PIP_NO_BUILD_ISOLATION=1` 反而**启用**构建隔离（离线必败）！
- 设置 **`PIP_NO_BUILD_ISOLATION=0`** 才能真正**关闭**构建隔离、直接复用当前环境已安装的 `setuptools`/`wheel`！
- 通用兜底方案：若子进程强制拉取 wheel，可将当前 Python 环境已安装的 `setuptools` 打包到本地目录并导出 `PIP_NO_INDEX=1 PIP_FIND_LINKS=<local_wheel_dir>`。

[离线探针](probes/pip_isolation_probe.sh) 在模拟离线环境（禁用代理连通 + `--no-cache-dir`，Linux aarch64，Python 3.10，pip 26.3）下实测 6 种配置：

| 配置方式 | 退出码 | 产出 `.whl` | 离线可用性 |
|---|---:|---:|---|
| 默认 `pip wheel . --no-deps` | 1 | 0 | 失败（尝试联网下载构建依赖） |
| 显式传 `--no-build-isolation` | 0 | 1 | 可用（需能改命令） |
| `PIP_NO_BUILD_ISOLATION=1` | 1 | 0 | **失败**（布尔反转陷阱） |
| `PIP_NO_BUILD_ISOLATION=0` | 0 | 1 | **推荐**（无需改仓内构建脚本） |
| `pip.conf` 写 `build-isolation = false` | 1 | 0 | **失败**（配置键名不匹配） |
| `PIP_NO_INDEX=1 PIP_FIND_LINKS=<localwheels>` | 0 | 1 | **可靠兜底**（隔离模式亦离线成功） |

首编前建议在离线环境下提前设置 `export PIP_NO_BUILD_ISOLATION=0`（或在 `preflight_env.py` 核对），避免首次完整构建耗尽时间后才失败。

### 2.2 增量构建缓存失效边界（删除头文件、`op_host` 改动与绕过脚本陷阱）

采用 `build/binary/<soc>/` 布局的工程在增量重试时存在三类高频静默缓存坑：

1. **禁止绕过 `build_target.sh retry` 直接执行 `build.sh --pkg --incremental`**：生成的 `*_src_copy.done` 与 `gen/<op>_<soc>_<数字>.done` Make 规则通常**没有头文件前置依赖**。直接调用 `--incremental` 会静默跳过源码复制和内核重编，把旧 `.o` 重新打进新 `.run`，随后在 `check_artifacts.py` 报 `compiler input mismatch` 或导致真机反复跑旧核。
2. **删除或重命名 `op_kernel/` 内头文件**：`cmake -E copy_directory` 是追加式拷贝、不会删除目标目录里的旧文件。`build_target.sh retry` 已在移除 `*_src_copy.done` 时同步清理 `build/binary/<soc>/src/<op>/op_kernel`，确保编译器看到精确镜像。
3. **修改 `op_host/`（如 `*_def.cpp` 增删 `AddConfig`/dtype/tiling key）或 `CMakeLists.txt`**：仅删 `.done` 不会刷新 `build/autogen/aic-<soc>-ops-info.json` 与 `build/binary/<soc>/gen/*.sh`。`build_target.sh retry` 已自动比对 `op_host`/`CMakeLists.txt` 摘要及 staged 目录完整性，变化时在确认无活跃编译进程后自动清理过期 `autogen`/`gen`/`bin/<op>` 触发重建。

[离线缓存探针](probes/incremental_cache_probe.sh) 在模拟工程中复现并验证上述 4 类场景（Linux Bash + Python 3，无需 NPU）：

| 场景 | 退出码 | 结果 |
|---|---:|---|
| `first_build`（首次干净打包） | 0 | PASS |
| `retry_deleted_header`（删改 `op_kernel/` 头文件后走 `retry`） | 0 | PASS（旧 staged 头文件自动清除并重编） |
| `retry_op_host_change`（改 `op_host/*_def.cpp` 后走 `retry`） | 0 | PASS（自动清理并重建 `aic-<soc>-ops-info.json`） |
| `direct_incremental_bypass`（绕过脚本直调 `build.sh --incremental`） | 2 | 拦截并提示改用 `build_target.sh retry` |

## 3. 常见构建错误 → 根因

| 现象 | 根因 | 处置 |
|---|---|---|
| `__VEC_SCOPE__` / `RegTensor` / `MicroAPI` 未定义 | arch22 编译链路没有 RegBase 头/宏 | 说明阶段 2 未删干净：按 `api-migration-recipes.md` §2 重写 |
| `'FixpipeParamsArch3510' was not declared` | A5 专有结构体 | 改 `FixpipeParamsV220`（或目标版本对应结构），字段重算 |
| `SetCtrlSpr` / `GetCtrlSpr` 未定义 | A5 SPR 接口 | 删除调用（A2 无此能力） |
| `CrossCoreSetFlag<4, ...>` 模板实例化失败 | A2 不支持模式 4 | 改模式 2 或普通事件同步 |
| `DT_FLOAT8_*` / `hifloat8` 未定义 | A2 的 ge 枚举/头文件无该 dtype | 按 dtype 决策去掉或替换 |
| `undefined reference to ...arch35...` | CMake/tiling/include 仍指向 arch35 | 全仓 `grep arch35`，改目录与 `SUPPORT_TILING_DIR` |
| 算子编译成功但注册表里没有 | `AddConfig` 字符串不是 `ascend910b`，或 config 目录缺失 | 对齐 `--soc` / `AddConfig` / `config/<soc>` 三处 |
| `Unsupported NPU architecture or soc` | bisheng/构建系统不认该 soc 拼写或版本不支持 | 查 `build.sh --help` 与仓内先例；必要时确认 CANN 版本 |
| 编译 OOM / 进程被 kill | 并行度过高、模板实例爆炸（A5 dtype 组合残留） | 降并行、先删 A5 dtype 组合再编 |
| 运行报 `UB out-of-range`（507035 类） | tiling 仍按 A5 预算 | 按 `resource-budget.md` 重算，用 `a2_ub_budget.py` 复核 |

## 4. 分步验证（不要一步到全量）

1. **单算子编译**：仅编目标与必要的伴随算子。
2. **空跑/最小 shape**：先用最小可运行 shape 验证 kernel 不崩、无 UB 越界。
3. **dtype 逐个开**：一次只开一个 dtype，定位模板分支问题。
4. **再全量**：全部 dtype/shape 打开，进入阶段 4。

## 5. 可复现命令清单（交付物）

报告写明工作区版本与差异、目标 soc、CANN 版本、实际执行的命令和退出码、安装目录变量、包摘要、冒烟与回归命令。`SOC_BUILD` 取 `ascend910b` 或 `ascend910_93`，以目标平台为准。干净复现使用首次构建命令，调试过程保存在本地工作区。
