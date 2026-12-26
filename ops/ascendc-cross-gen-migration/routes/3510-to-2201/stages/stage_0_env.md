# 阶段 0：环境与输入确认

**目标**：确认"能不能开工、在什么平台上开工"。本阶段不写业务代码。

## Step 0.1 输入形态

按 `references/input-contract.md` §1 判定形态 A/B/C：

- A（有 A5 源码）→ 记录 `OP_REPO`、`OP_NAME`、构建入口。
- B（只有设计文档）→ 记录语义基线缺口清单，确认后才继续；基线确认属于阶段 1 的输入。
- C（信息不足）→ 按 §4 模板提问，**停止**。

## Step 0.2 目标平台

1. 确认目标芯片：`910B` 系列 → `SOC_BUILD=ascend910b`；`910_93` → `SOC_BUILD=ascend910_93`。
2. 在目标环境实测架构：

   ```bash
   source "${CANN_SET_ENV}"
   npu-smi info 2>/dev/null | head -20            # 设备型号
   python3 -c "import torch, torch_npu; print(torch.npu.get_device_name(0))" 2>/dev/null
   ```

3. 记录 `NpuArch`（应为 **2201**）。若目标机报 3510/2002/其他 → 停止：目标平台与技能范围不符。
4. 记录芯片子型号（影响核数/L2），但**不要**把核数写死到代码。

## Step 0.3 工具链

```bash
echo "${ASCEND_HOME_PATH}"                      # CANN 安装路径
which bisheng ccec 2>/dev/null
python3 --version
```

- 记录 CANN 版本（决定 API 是否存在、`--soc` 拼写、`Fixpipe` 结构体命名）。
- `preflight_env.py` 会自动执行 `bisheng` 的 `<cstdint>/<cstdlib>` 头文件自检；若宿主因残缺高版本 GCC 目录导致报错，立即按提示导出 `CPATH` 后再进入编译阶段。
- 在目标仓核对 `SOC_BUILD` 和打包选项。按 [构建契约](../references/build-and-config.md#build-retry) 确认默认清理行为、增量开关和产物位置。

## Step 0.4 工程入口

```bash
cd "${OP_REPO}"
ls build.sh CMakeLists.txt 2>/dev/null
grep -rn "AddConfig(" --include=*_def.cpp . | head
grep -rn "SUPPORT_TILING_DIR" --include=CMakeLists.txt . | head
```

核对算子、构建入口、安装方式与允许的接线资料。检查提示词、挂载、工作区和加载的技能，隔离算子先验、旧包和其他实现。按[性能契约](../references/performance-contract.md)选择模式。需 A5 真机时仅用用户提供的访问方式。无 A5 标杆时仅在 A2 910B 预检 Torch NPU 小算子、同步与回读。不得将任何连接信息、账号、私有目录或原始终端日志写入技能。

## Step 0.5 执行环境

| 项 | 要求 |
|---|---|
| A2 真机 | 可执行 kernel 与 `msprof`；无设备则 GATE-3/4/5 不能 PASS。**A5 机器不能替代 A2 验证**，A5 上的编译/安装/运行结果不作为 A2 证据 |
| 替代环境 | CANN simulator 等仅可用于编译/冒烟；其数值与性能不能作为验收证据 |
| 磁盘/内存 | 够放 build、算子包、profiling 归档（`PROF_GROUP_*` 可能数 GB） |

## Step 0.6 变量落盘

在报告中记录（不写死个人路径，用环境变量或占位）：

```bash
export CANN_SET_ENV=<CANN>/set_env.sh
export OP_REPO=<工程根目录>
export OP_NAME=<构建目标列表>
export OP_DIR=<当前扫描算子的源码目录>
export OP_DIRS=<按构建顺序以冒号分隔的目录>
export PLAN=<本次用例计划绝对路径>
export EXPECTED_OPP=<预期的目标OPP根目录>
export RUNNER=pytest  # 独立端已有 ACLNN 验证时才改为 aclnn
export SOC_BUILD=ascend910b  # A3 改为 ascend910_93
export ROUTE_DIR=<本路线包绝对路径>
export CANN_VERSION=<实际版本>
export PYTHON_PATH=$(which python3)
```

## Step 0.7 测试依赖自检

按[预检与预算](../references/evidence-checks.md) 在实际构建 shell 下执行。确认构建入口重载 SDK 后仍使用约定目录。限时任务先设置截止时间、预计构建耗时和验证预留。记录工具版本、设备映射、负载、依赖来源和各阶段起止时间。

```bash
cd "$OP_REPO" || exit 1
python3 "$ROUTE_DIR/scripts/preflight_env.py" --runner "$RUNNER" --strict \
    --expected-opp "${EXPECTED_OPP:?}" --workdir . --json > preflight.json || exit $?
```

按实际依赖追加 `--require` 并验证导入。缺失可选模块不阻断独立直调。若仓内测试依赖无法满足，先确认接口验收范围，再按[验证通道](../references/verification-harness.md) 准备独立标杆。不能用占位模块替代数值实现。

## 完成判据

- 输入形态明确，必需事实（`input-contract.md` §2）无缺失。
- 目标平台确认为 `DAV_2201`，`SOC_BUILD` 已定。
- CANN/Python/构建入口可用，已记录版本。
- 执行环境明确（真机 / 模拟器 / 无）。

## Gate

```
[GATE-0] ENV_CONFIRMED target=<SOC_BUILD> arch=2201 cann=<version> npu=<device|none>
```

任一缺失：输出 `BLOCKED` 并列出缺项，不进入阶段 1。
