# 安装与环境

先核对当前环境的版本和所需接口，已有环境满足任务时直接复用。用户提供了可信
wheel 和依赖时，优先用[离线安装](#离线安装)。需要联网安装或升级且用户尚未授权时，
先确认可用的包源、目标环境和是否允许预发布版本。默认联网命令使用华为云 PyPI 镜像，
选择兼容的最新版本，含预发布版本。仅允许稳定版时去掉 `--pre`。
Python 范围以包声明的 `Requires-Python` 为准，操作系统、架构和 ABI 支持
以发布的 wheel 标签为准。下面使用 Linux shell；运行前核对已安装包的实际接口。
软件仿真无需 NPU 或 C/C++ 编译器。

## 安装完整 skill

按客户端的安装方式选择一个入口，避免重复注册。已有目标目录时先比较用户改动。

- **随父技能安装**。安装整个 `ops-theoretical-performance-estimation` 目录。由父入口
  读取 `ops-opmodel-toolkit/SKILL.md`，无需客户端单独发现子技能。
  `OPMODEL_SKILL_DIR` 指向父技能内的 `ops-opmodel-toolkit` 子目录。
- **独立安装**。从 cannbot-skills 复制整个
  `ops/ops-theoretical-performance-estimation/ops-opmodel-toolkit/` 到客户端的技能目录，
  例如用户算子项目的 `.agents/skills/ops-opmodel-toolkit/`，保留所有子目录。
  通过客户端发现的 `ops-opmodel-toolkit` 同名入口调用，或让代理直接读取该目录的
  `SKILL.md`。`OPMODEL_SKILL_DIR` 指向独立安装的目录。

两种方式都需要另行安装 Python 包。pip 不会安装这些文档和示例。

## 设置资料路径和用户项目

代理从本次读取的 `SKILL.md` 定位 skill 的绝对目录，设置 `OPMODEL_SKILL_DIR`。
下面示例假设 skill 安装在当前用户项目的 `.agents/skills/`；安装在其他位置时，
将第一行替换为真实的绝对路径。后续所有命令从用户项目目录执行，勿在 skill
目录内创建模型、虚拟环境或结果。

```bash
export OPMODEL_SKILL_DIR="$PWD/.agents/skills/ops-opmodel-toolkit"
test -f "$OPMODEL_SKILL_DIR/SKILL.md"
export OPMODEL_WORKSPACE="$PWD/work"
mkdir -p "$OPMODEL_WORKSPACE"
export TMPDIR="$OPMODEL_WORKSPACE" TMP="$OPMODEL_WORKSPACE" TEMP="$OPMODEL_WORKSPACE"
export PYTHONDONTWRITEBYTECODE=1
export OP_DIR="$OPMODEL_WORKSPACE/operators/my_operator"
```

完整 case 输出不能位于系统 `/tmp` 下；搜索会话必须位于 `OPMODEL_WORKSPACE`
的子目录。将 Python 缓存和编译、预测的临时文件留在用户环境，避免向 Skill 与安装包写入。相对的 `work/` 均指当前用户项目中的目录。每次实验使用新的输出目录。

## 联网安装 wheel

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade --pre --index-url https://repo.huaweicloud.com/repository/pypi/simple opmodel
python -c "from importlib.metadata import version; print(version('opmodel'))"
opmodel-assets list
```

`python3` 须为受支持的版本，可改用 `python3.12` 等解释器。缺少 `venv/ensurepip`
时使用包含 venv 的解释器或补齐系统对应支持。新终端重新激活环境并设置上述路径。
`--upgrade` 会检查并升级已有安装，`--pre` 将开发版和其他预发布版本纳入选择；
pip 根据环境兼容性与依赖约束选择版本，说明见 [pip 安装文档](https://pip.pypa.io/en/stable/cli/pip_install/#pre-release-versions)。
运行依赖由 pip 按包声明安装。保存命令输出中的实际版本，便于复现和排查问题。

教程使用随 skill 提供的 `assets/examples/matmul/`，见[快速入门](quickstart.md)。
`opmodel-assets list` 列出可独立导出的模型目录，`opmodel-assets export --output models` 将清单中的模型与硬件资源写入新目录。内置模型的 ID 另用 [Python API](python-api.md) 查询。仅编辑用户副本，安装包和 skill 目录均可只读。
可用资源以本次 `opmodel-assets list` 和实际导出结果为准，不依赖包中未提供的批量
回归清单或历史产物。项目 case 和验证集在用户目录维护，升级后重新核对资源与接口。

## 离线安装

已有完整的本地 wheel 和依赖时跳过下载。否则，在获准联网且与目标 Python/平台相同的环境中准备安装包。

```bash
python -m pip download --pre --index-url https://repo.huaweicloud.com/repository/pypi/simple --only-binary=:all: \
  --dest wheelhouse opmodel
```

将完整 skill 和 `wheelhouse` 复制到离线机器，创建并激活对应 Python 环境，设置
上述路径后安装。pip 从本地目录选择兼容版本；该目录中的包版本以下载时为准。

```bash
python -m pip install --upgrade --pre --no-index --find-links wheelhouse opmodel
python -c "from importlib.metadata import version; print(version('opmodel'))"
```

## 保存本次环境以便复现（可选）

完成项目验证后，在该项目专用的虚拟环境中记录实际安装的包及依赖，并下载对应
wheel。记录文件和 wheelhouse 保存在用户项目中，由本次环境生成。

```bash
python -m pip freeze > requirements-opmodel.txt
python -m pip download --index-url https://repo.huaweicloud.com/repository/pypi/simple --only-binary=:all: \
  -r requirements-opmodel.txt --dest wheelhouse-repro
```

将记录文件、wheelhouse 和项目输入一同保留。需要复现时，在相同 Python/平台的
机器上创建并激活新的虚拟环境，再安装保存的包：

```bash
python -m pip install --no-index --find-links wheelhouse-repro --only-binary=:all: \
  -r requirements-opmodel.txt
python -c "from importlib.metadata import version; print(version('opmodel'))"
```

环境记录只对应本次验证；后续升级后重新运行项目检查并保存新的记录。
安装后可直接运行目标模型；需要演示时参阅[最小 MatMul 示例](quickstart.md)。

## 指定本地 wheel

本轮已提供发行文件时，在独立环境中设置 `OPMODEL_WHEEL` 为该文件的绝对路径。先核对解释器、架构、wheel 的 Python 和 ABI 标签。manylinux 的 glibc 下限必须与当前系统兼容，可从 `python -m pip debug --verbose` 查看可用标签。离线时将依赖文件放在 `WHEELHOUSE`。

```bash
python -m pip install --no-index --find-links "$WHEELHOUSE" "$OPMODEL_WHEEL"
python -m pip check
python -IB "$OPMODEL_SKILL_DIR/scripts/check_interfaces.py"
```

按[版本与验证](distribution.md)对所用功能运行冒烟与回归。这里只消费已有发行文件。若可选编译器、硬件包、VF 运行库或设备不可用，保留对应能力缺口。

## 独立工作区

`OPMODEL_SKILL_DIR` 指向随附脚本和模板的安装根目录。将 `OPMODEL_WORKSPACE` 指到用户可写的绝对路径，置于 Skill、安装包和系统临时目录以外。此目录可以不受 Git 管理。模型放在 `operators/`，设计草稿放在 `plans/`，搜索、跟踪和验证分别使用新的子目录，避免写回模型原件。文档使用 `work/…` 的示例假定从用户项目根目录运行并按上文设置工作区。换目录时同步调整示例路径。

用激活环境的 Python 运行脚本，无需额外设置模块搜索路径。建议设置 `PYTHONDONTWRITEBYTECODE=1` 避免生成缓存。只读取可信来源的模型，运行前检查 Python hooks 和自定义评价器。纯设计表和文档检查只需要 Python 和 PyYAML，仿真、估时和搜索需安装相应版本的 OpModel。先检查[能力矩阵](capabilities.md)，必要时按[升级排查](troubleshooting.md)保留具体缺失接口。
