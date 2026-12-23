# 阶段 0：环境信息获取与验证（双机）

**本阶段 MUST 在一切操作之前完成。未输出 GATE-0 前禁止执行编译、安装、测试等任何操作。**

## 核心规则（对两台机器都成立）

1. **CANN/工具路径 MUST 由用户提供**——禁止自行探测（`find`、`locate`、扫描 `/home` 等）；**远程主机同样禁止**远程 `find`/`locate` 扫描
2. **远程主机连接方式 MUST 由用户提供**（ssh 别名/跳板/端口等）——禁止自行探测远程路径或尝试枚举主机
3. **检测不到时 MUST 向用户询问**——不得猜测或使用默认路径
4. **所有后续 Shell 命令 MUST 使用本阶段记录的变量**（`BUILD_HOST_*` / `TARGET_HOST_*`），禁止在命令中写死路径与主机地址

## 双机角色定义

| 角色 | 承担工作 | 实证基线 |
|------|---------|---------|
| **BUILD_HOST（编译机）** | 算子编译（build.sh / tikcpp cmake） | CANN **8.5.1**（pinned，唯一实证编译环境；本地 9.0.0 拒绝全部 310 系 token，不可作编译机） |
| **TARGET_HOST（设备机）** | 安装、精度 pytest、性能采集 | Ascend310B1~B4 设备；设备侧 CANN 须与编译侧匹配（预检项，见 Step 0.8） |

同机形态：8.5.1 主机与 310B 设备为**同一台机器**（编译+运行同机）。两机一致时两节变量如实标注"同机"，分置时分别记录。

## Step 0.1：获取编译机（BUILD_HOST）环境

向用户确认编译机访问方式后获取（本机即编译机时直接执行）：

| 信息项 | 自动检测方式（在 BUILD_HOST 上） | 检测失败时向用户询问 |
|--------|-------------------------------|-------------------|
| CANN 安装路径 | `echo $ASCEND_HOME_PATH` | "请提供编译机 CANN 安装路径" |
| CANN 版本 | `cat $ASCEND_HOME_PATH/ascend_toolkit_install.info` | "请提供 CANN 版本号" |
| set_env.sh | `$ASCEND_HOME_PATH/../set_env.sh` | "请提供 CANN 环境激活命令" |
| bisheng 路径 | `$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng`（8.5.x 布局先例；不在该处时**问用户**，禁止 find） | "请提供 bisheng 路径" |
| 体系结构 | `uname -m` | — |

**工具链版本门**：CANN 必须为 **8.5.1**（pinned）。若编译机是 9.0.0 → 该机不可作编译机（实证拒全部 310 系 token），向用户说明并改用 8.5.1 主机；无 8.5.1 主机时 GATE-0 BLOCKED。

## Step 0.2：获取双机 Python 环境

**编译机（BUILD_HOST）**——stage_3 构建模板的 `{{CONDA_ENV}}` / Python 路径取值来源，MUST 落盘：

| 信息项 | 自动检测方式 |
|--------|------------|
| Python 路径 / 版本 | `which python3` / `python3 --version` |
| conda 环境名 | `echo $CONDA_DEFAULT_ENV`（非 base 且非空时有效；无 conda 记 NONE） |

**设备机（TARGET_HOST）**：

| 信息项 | 自动检测方式 |
|--------|------------|
| Python 路径 / 版本 | `which python3` / `python3 --version` |
| torch 版本 | `python3 -c "import torch; print(torch.__version__)"` |
| torch_npu 版本 | `python3 -c "import torch, torch_npu; print(torch_npu.__version__)"`（**须先 source 8.5.1 set_env.sh**，否则 import 失败） |
| pytest 版本 | `python3 -c "import pytest; print(pytest.__version__)"` |

## Step 0.3：获取设备机（TARGET_HOST）NPU 硬件

| 信息项 | 检测方式 |
|--------|---------|
| NPU 可用性 | source set_env.sh 后 `python3 -c "import torch, torch_npu; print(torch.npu.is_available())"` |
| 设备数量 | `python3 -c "import torch, torch_npu; print(torch.npu.device_count())"` |
| SoC 报告名 | `python3 -c "import torch, torch_npu; print(torch.npu.get_device_name(0))"`——MUST 为 `Ascend310B1`~`Ascend310B4` 之一，否则回退校验失败退回 Step R |
| 芯片健康度 | `npu-smi info`——多芯片注意 **chip 级 Health 列选 OK**；Health=Alarm 时先向用户确认是传感器读数还是真故障，确认前不得进入后续阶段 |
| 可用设备 | `npu-smi info` 选择空闲设备 |

## Step 0.4：执行验证脚本（TARGET_HOST）

```bash
source ${TARGET_HOST_CANN_SET_ENV} && ${TARGET_HOST_PYTHON_PATH} -c "
import torch, torch_npu
print(f'torch: {torch.__version__}')
print(f'torch_npu: {torch_npu.__version__}')
print(f'NPU available: {torch.npu.is_available()}')
if torch.npu.is_available():
    x = torch.randn(4, 4, device='npu:0')
    print(f'NPU tensor OK: {x.device}')
"
```

## Step 0.5：记录环境信息（两节结构）

将以下信息写入 `${OP_DIR}/.env_info.md` 并供后续阶段复用（文件已存在则**覆盖写入**；写入后在对话中确认路径与成功）：

```
## 环境信息记录（2201→3002 双机模式）

### 编译机（BUILD_HOST）
- BUILD_HOST_REMOTE: 本机 / <连接方式由用户提供，不落盘凭据>
- BUILD_HOST_ARCH: aarch64/x86_64
- BUILD_HOST_CANN_PATH: <path>            # 8.5.1 安装路径
- BUILD_HOST_CANN_VERSION: <version>      # 门：8.5.1（pinned）
- BUILD_HOST_CANN_SET_ENV: <path>/set_env.sh
- BUILD_HOST_BISHENG: <path>              # 8.5.x 布局 tools/bisheng_compiler/bin/bisheng
- BUILD_HOST_PYTHON_PATH: <abs_path>      # 供 stage_3 模板 `{{CONDA_ENV}}` 取值；无 conda 时按此路径直用
- BUILD_HOST_CONDA_ENV: <name 或 NONE>    # 有 conda 环境时记录环境名；无时记 NONE 并以 BUILD_HOST_PYTHON_PATH 直用

### 设备机（TARGET_HOST）
- TARGET_HOST_REMOTE: 同机（BUILD_HOST）/ <连接方式由用户提供，不落盘凭据>
- TARGET_HOST_SOC_NAME: Ascend310B1~B4    # get_device_name 实测值
- TARGET_HOST_CHIP_HEALTH: OK/Alarm(已确认性质)
- TARGET_HOST_CANN_PATH: <path>
- TARGET_HOST_CANN_VERSION: <version>     # 须与 BUILD_HOST 匹配（预检项）
- TARGET_HOST_CANN_SET_ENV: <path>/set_env.sh
- TARGET_HOST_DRIVER: <npu-smi 版本>
- TARGET_HOST_PYTHON_PATH: <abs_path>
- TARGET_HOST_TORCH_VERSION: <version>
- TARGET_HOST_TORCH_NPU_VERSION: <version>
- NPU_AVAILABLE: True/False
- NPU_DEVICE_COUNT: <count>
- NPU_VISIBLE_DEVICE: <device_id>

### 目标架构（310B 路线）
- TARGET: 310b
- NPU_ARCH: 3002                          # __NPU_ARCH__；__CCE_AICORE__=300、__DAV_M300__=1
- SOC_CMAKE: ascend310b1~b4 → BUILD_MODE=m300
- SOC_TIKCPP: Ascend310B1
- SOC_BUILD_SH: TODO(实证)（T3：build.sh --soc= 接受拼写，m300-port-guide §7）
- UB_BUDGET: 253952
- L0C_BUDGET: 131072
- CORE_NUM: <stage 0 实证值>（T4）
- PROFILER_SMOKE: PENDING                  # stage 5 首采后回填 CLOSED@stage5
- PROFILER_CSV_LIST: <冒烟实际产出的 CSV 清单>
- EVIDENCE_DIR: ${OP_DIR}/evidence        # 远程证据回传约定目录
- KB_ROOT: <cannbot-knowledge 仓根 或 SKIPPED_NO_KB>  # 知识库环境（Step 0.9）
```

与单机路线（如 2201→2002 的单套变量模板）的差异：本路线 `.env_info.md` 固定为两节结构；后续阶段引用变量时 MUST 带主机前缀，避免在错误主机上执行。

## Step 0.6：记录算子工程路径

| 信息项 | 说明 |
|--------|------|
| 算子工程根目录 | 如 `/home/user/code/ops-nn_reg`（含其在 BUILD_HOST 上的对应路径，分置时记录两端） |
| 目标算子名 | 如 `top_k_top_p_sample` |
| 目标 SoC | cmake `ascend310b1~b4`（tikcpp 形态 `Ascend310B1`；`build.sh --soc=` 拼写 T3 实证后回填） |
| 构建脚本 | 如 `build.sh`（在工程根目录下） |

## Step 0.7：全量仓初始化（asc-devkit，按需降级）

> **310B 路线注意**：asc-devkit 全量仓的跨代迁移指南章节面向其他架构对，本路线降级为**按需**（通用 API 文档有参考价值；310B 平台知识真源是本包 `references/m300-port-guide.md`）。用户环境无全量仓时 GATE-0 不因此阻塞，在 `.env_info.md` 标注 `DEVKIT_PATH=SKIPPED_310B`。

向用户询问是否已 clone [asc-devkit](https://gitcode.com/cann/asc-devkit)：已 clone → 记录 `$DEVKIT_PATH` 并按 `../../references/devkit-path-map.md` 顶部布局协议识别校验；未 clone 且用户需要时按用户指定路径 clone。**禁止在 BUILD_HOST/TARGET_HOST 上自行探测仓库路径。**

## Step 0.8：310B 目标实证检查（本路线 MUST）

| # | 检查项 | 方法 | 落盘变量 |
|---|--------|------|---------|
| 1 | SoC 报告名 | Step 0.3 的 `get_device_name`——MUST 含 `Ascend310B` | TARGET_HOST_SOC_NAME |
| 2 | CANN 版本匹配 | 两端 `ascend_toolkit_install.info` 一致且为 8.5.1（pinned） | BUILD/TARGET_HOST_CANN_VERSION |
| 3 | 编译探针 | 在 BUILD_HOST 按 `references/m300-port-guide.md` §2.2 复现命令编译最小 TU——MUST 产出 .o（同时验证 bisheng 路径、flag、C++17、include 根） | BUILD_HOST_BISHENG（附探针结果） |
| 4 | SOC 拼写三重核对 | ① `${ASCEND_HOME_PATH}/aarch64-linux/data/platform_config/Ascend310B1~B4.ini` 存在且 `NpuArch=3002`（8.5.1/9.0.0 逐字段一致，F10）② cmake 接受表 = `ascend310b1`~`ascend310b4`（host_config.cmake，小写）③ tikcpp 形态 = `SOC_VERSION=Ascend310B1`；`build.sh --soc=` 拼写登记 T3 TODO(实证)（在 BUILD_HOST 以 build.sh 帮助/试构建实证后回填） | SOC_CMAKE / SOC_TIKCPP / SOC_BUILD_SH |
| 5 | 平台常量 | 从 ini 读取核对：UB=253952（物理 262144）、L1=1MB、L0C=128KB、L2=4MB、核型三合一（`core_type_list`） | NPU_ARCH=3002、UB_BUDGET、L0C_BUDGET |
| 6 | **CORE_NUM 实证（T4）** | ① `npu-smi info` 读核信息（初值）② 与 ini 核计数字段对照 ③ 最小 kernel 打印 `GetBlockNum()`/`GetSubBlockNum()`（探针 kernel，编译走 Step 0.8 #3 路径；stage_0 无可运行探针工程时，允许先落盘"npu-smi 初值 + T4 复核待 kernel 实测"，但 **GATE-4 前必须以 kernel 实测关闭 T4**）——**实测值落盘，不写死先验** | CORE_NUM（附 GetSubBlockNum 实测值） |
| 7 | profiler 冒烟（T10，**允许延迟关闭**） | **时序口径**：stage_0 时点尚无已构建迁移 kernel（构建在 stage 3）——本项登记 `PROFILER_SMOKE=PENDING`，在 stage 5 首次以真实迁移 kernel 采集时关闭（回填 `CLOSED@stage5` + CSV 清单）；stage_0 已有可运行 kernel（复用既有构建）时可直接完成。MUST 用自定义算子/真实迁移 kernel，不用 torch 内置 op；深度组（L2Cache 等）合法性登记 T5 TODO(实证)，默认按 `--quick` 口径 | PROFILER_SMOKE: PENDING/CLOSED / PROFILER_CSV_LIST |
| 8 | MemBase 复核登记 | 仅当实际运行 DataCopy + vec 的最小 MemBase kernel 且输出正确时回写 T8；#6 的核数打印探针只能证明 grid 行为，不能充当 T8 证据。未覆盖该计算与输出验证时登记待实机复核 | — |

## Step 0.9：知识库环境（knowledge-query KB root）

知识库（cannbot-knowledge 卡仓）是 stage_1 Step 1.2.5 强制检索的依赖。使用知识仓内同版本的 `knowledge-query`；`KB_ROOT` 指包含 `knowledge/`、`governance/` 的**仓库根目录**，不是 `knowledge/` 子目录。不得将其他来源或版本的 Query 脚本与该知识仓混用。

1. **检查**：若 `${OP_DIR}/.claude/skills/knowledge-query/scripts/knowledge_query.py` 已存在，在 `${OP_DIR}` 执行 `python3 .claude/skills/knowledge-query/scripts/knowledge_query.py discover --json`——返回非空 `root` 且索引有效 → 记录 `KB_ROOT=root`，执行第 4 步的检索冒烟后完成
2. **未安装或校验失败 → 与用户交互**（沿用"检测不到 MUST 问用户"纪律，禁止自行扫描主机路径）：
   - 用户提供本地已有 cannbot-knowledge 克隆路径 → 将其仓库根记为 `KB_ROOT`
   - 用户同意联网 → `git clone https://gitcode.com/cann/cannbot-knowledge.git <用户指定目录>`（可选 `--depth 1`），将克隆仓库根记为 `KB_ROOT`
   - **项目级安装**：`bash ${KB_ROOT}/install.sh claude ${OP_DIR} consumer --platform 310b`。安装器准备同版本 Skill 链接、项目配置与检索索引；明确离线且只需知识卡检索时使用 `--skip-resources`
   - **落盘**：`.env_info.md` 记 `KB_ROOT`；项目配置由安装器写入 `${OP_DIR}/.cannbot/knowledge.env`，不依赖全局配置
3. **降级分支**（用户拒绝/无网络）：`.env_info.md` 记 `KB_ROOT=SKIPPED_NO_KB`（含原因）——stage_1 Step 1.2.5 按其降级口径执行，不构成违规
4. **配置后验证**：在 `${OP_DIR}` 再次执行 `discover --json`，返回 `root` 必须等于 `KB_ROOT`；再执行 `python3 .claude/skills/knowledge-query/scripts/knowledge_query.py search --query DataCopyPad --domain ops --technology ascendc --type apis --platform 310b --status stable --match literal -k 1 --json`。命令成功退出即完成查询链路验证（有效零命中也须如实记录）；参数、索引或 root 错误不得通过本步

## Gate 输出条件

MUST 同时满足：

- [ ] BUILD_HOST 环境全部确认（CANN 8.5.1 门通过、bisheng 路径确认）
- [ ] TARGET_HOST 环境全部确认（Python/torch/torch_npu、SoC 报告名为 Ascend310B1~B4）
- [ ] 验证脚本执行成功（NPU tensor 创建 OK）
- [ ] 环境信息已按两节结构写入 `${OP_DIR}/.env_info.md` 并在对话中展示
- [ ] 算子工程路径已记录（分置时含两端路径）
- [ ] 远程连接方式由用户提供（未自行探测任何主机/路径）
- [ ] asc-devkit 已验证记录 `$DEVKIT_PATH`（可 SKIPPED_310B，见 Step 0.7 注）
- [ ] **Step 0.8 八项 310B 实证全部完成并落盘**（含编译探针出 .o；CORE_NUM 已实测落盘，或已按 Step 0.8 #6 落盘「npu-smi 初值 + T4 待实测」并在 GATE-4 前关闭；profiler 冒烟允许 `PENDING`——按 Step 0.8 #7 时序口径于 stage 5 关闭；MemBase 复核（#8）允许登记待实机复核——以真实迁移 kernel 的 DataCopy+vec 路径于 GATE-4 前关闭）
- [ ] **KB 环境已确认**（已配置并验证，或 `SKIPPED_NO_KB` 已记录——见 Step 0.9）
- [ ] **所选芯片 Health=OK（chip 级，或 Alarm 已确认非故障）**

**全部通过 → 输出 `[GATE-0] ENV_CONFIRMED` → 进入阶段 1**

## 环境复用规则

| 场景 | 处理 |
|------|------|
| 同一迁移任务内再次需要 | 直接复用，无需重复获取 |
| 检测到路径变化 | 提示用户确认 |
| 新迁移任务 | 执行完整获取流程 |

## 常见环境问题

| 报错 | 原因 | 修复 |
|------|------|------|
| torch_npu `import` 失败 / npu unavailable | 未 source 8.5.1 set_env.sh | `source ${TARGET_HOST_CANN_SET_ENV}` 后重试 |
| `Unsupported NPU architecture or soc` | 用错架构 flag（`--npu-arch=dav-m300`） | 按 m300-port-guide §2.1 矩阵改 `--cce-aicore-arch=dav-m300` |
| tikcfw 头 constexpr 错误 | 编译缺 `-std=c++17` | 编译命令必带 `-std=c++17` |
| 在 9.0.0 机器上编译被拒 | 9.0.0 无 310B 编译支持 | 编译移到 8.5.1 BUILD_HOST |
| NPU tensor 创建卡住 | 设备被占用 | `ASCEND_RT_VISIBLE_DEVICES` 选空闲设备 |
