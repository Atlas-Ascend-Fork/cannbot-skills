# 构建与验证的一致性检查

限时任务使用[验证与回退入口](../references/timed-cycle.md)，每次构建后先验证再计时。同步、缓冲区复用和排序的[实测探针](../references/device-lifetimes.md)可离线复核。

适用 Linux 上的 `build.sh --pkg`、`build/binary/<soc>` 和可通过 Makeself 解包的可信 run 包。其他布局按同样的证据逐项核对，不能把“脚本不适用”填为通过。所有命令在工程根目录执行。隔离评测中的基线和隐藏输入留在评测端。

## 1. 预检与预算

```bash
# 先加载目标工具链。EXPECTED_OPP 是隔离工作区预先约定的路径。
python3 "$ROUTE_DIR/scripts/preflight_env.py" --runner pytest --strict \
  --expected-opp "$EXPECTED_OPP" --workdir . --json > preflight.json || exit $?
```

在同一隔离策略、文件系统和 shell 下验证。若构建入口会再次加载 SDK，在子 shell 重放相同的环境加载顺序，再运行上面的探针。核对实际 OPP 路径、依赖缓存和解包权限。构建前无需已有自定义 vendor。已有独立直调时另选 `--runner aclnn`，可重复指定 `--require 模块名`。用 `--installed` 检查安装后环境，只检查可发现性。动态导入、实际加载和同步需另验。

限时任务导出 `MIGRATION_DEADLINE_EPOCH`（截止 Unix 秒）、`VERIFY_RESERVE_SECONDS`（安装、冒烟、完整验证、性能与归档）、`BUILD_ESTIMATE_SECONDS`（预计本次构建耗时）。脚本按截止和 `BUILD_SECONDS` 中更紧的限制执行，给超时退出另留 10 秒。余额不足时保持现有缓存并停止。用每轮 `status` 更新估计，安装和测试分别计时。剩余时间不足时如实交付最后一个已核实版本及未完成项。

## 2. 分清源文件、编译副本和安装对象

- `OP_NAME` 是逗号分隔的目标集合。`OP_DIRS` 按同序用冒号分隔源码目录，末级名称须与目标相同。省略时从 `*/<op>` 唯一定位。只含 host 的伴随项仍须核实注册、符号和调用。工具要求至少一个设备目标。
- [构建脚本](../scripts/build_target.sh) 在构建前后核对 `build.sh`、目标目录下的 CMake 入口、op_host、op_api 和 op_kernel。逐目标比对 op_kernel 与编译副本的相对文件集合和 SHA-256，缺文件、多出旧文件、空对象均会阻断。额外公共头文件、生成器、宏与外部依赖不在该集合时，另存输入摘要并核实编译依赖，构建图变化用干净工作区。
- 重试自动比较上次成功构建。设备源码变化但该目标所有对象字节未变时阻断，即使伴随项变化也不放行。涉及外部头文件时可预先设置 `EXPECT_KERNEL_CHANGE` 指定必须变化的目标（逗号分隔）。只有核实注释、未启用分支等确实不影响编译时，才允许以 `EQUIVALENT_KERNEL_REASON` 记录具体依据。该说明不能覆盖必须变化的目标，归档后取消设置。
- [对象检查](../scripts/check_artifacts.py) 通过重新校验并解包本轮包，按目标逐个比较 `.o`。安装后再对照安装目录的全部目标对象、API 库和 tiling 实体库。路径来自本轮构建输出，不能传入旧解包目录。脚本适用 `vendors/<vendor>/op_api/lib` 和 `op_impl/ai_core/tbe/kernel/<soc>/<op>` 结构。先按[阶段 3](../stages/stage_3_build.md) 验证和安装。
- `package.json` 和 `installed.json` 证明文件一致。运行时另在实际调用进程核实 API 映射，并用调度日志或隔离直调证明执行到目标内核。映射存在不能排除框架回退。遇到异常现象，先检查四处摘要，再改变算法、同步或编译选项。

## 3. 将验证计划绑定到本轮包

在阶段 2 先设计计划，阶段 3 冒烟前冻结。独立端使用自己的计划，不向迁移端提供答案。下面是仅供独立冒烟的最小格式。`quick` 不能通过 `full` 检查。准备正式验收时，包括快速路径，都要在冒烟前冻结完整计划。

```json
{
  "mode": "quick",
  "performance": true,
  "outputs": ["result"],
  "coverage": [{"axis": "length", "period": 2, "cuts": [8]}],
  "cases": [
    {"id": "whole", "groups": ["smoke", "matrix"], "inputs": {"length": 8, "dtype": "fp32"}, "seed": 7, "outputs": ["result"]},
    {"id": "tail", "groups": ["matrix", "performance"], "inputs": {"length": 9, "dtype": "fp32"}, "seed": 9, "outputs": ["result"]}
  ]
}
```

- 正式验收用 `full`，矩阵至少 30 个不同的 inputs。不同种子不能替代新输入配置。输入必须包含影响分支的实际尺寸、类型、布局、有效长度、掩码、输出开关等。将特殊分布、对齐和输入模式显式写入。一次输入可属于多个组。历史失败例加入 `regression`。空输出确有契约依据时按例标记 `"empty": true`。
- `coverage` 从实际切分逻辑推导。小周期用 `period` 逐一覆盖正长度的所有余数。大周期或合法长度受限时按可达的相邻边界列 `cuts`，每个 c 检查 c 和 c+1。用 `"when": {"layout":"ND"}` 等条件分别约束不同路径。交叉阈值应固定另外一个变量分别生成规则。无此类分支才可填空列表并给出 `no_split_reason`。
- 用 `crossings` 为合法的多轴容量组合声明同种子、同其他参数的所有边界点，见[交叉检查](dependency-checks.md)。优化前把 [benchmark](performance-contract.md) 写入正式计划。无合法交叉须在计划顶层填写 no_crossing_reason，并在 interface_review 中注明依据。单独冻结精度计划仅支持正确性验证。
- 优先调用 `cycle.py test`。独立适配器在比较为假时立即调用 `check_cases.record_failure(run, case, repeat, "comparison", output_pass)` 并停止。相同内容在同一工程里的其他运行目录仍会被阻断。

```bash
python3 "$ROUTE_DIR/scripts/check_cases.py" freeze "$RUN_DIR" --plan "$PLAN" || exit $?
export PYTHONPATH="$ROUTE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
export RUN_DIR
```

在实际测试进程中，流同步、读回和对照完成后追加一行。以冻结的 plan.json 驱动调用，`case` 的 inputs 和 seed 用实际传入值回填，逐项与计划比对，`loaded_api_path` 是本进程实际调用的动态库文件。独立 ACLNN 示例的 buffers 值使用连续数组的 `tobytes()`。不能把黄金输出当作设备输出传入。

```python
from check_cases import observe
import json, os
from pathlib import Path

run = Path(os.environ["RUN_DIR"])
record = observe(run, case, repeat, output_pass, loaded_api_path, buffers)
with (run / "observations.jsonl").open("a", encoding="utf-8") as log:
    print(json.dumps(record), file=log, flush=True)
```

`output_pass` 与 `buffers` 都是以输出名为键的字典，前者每个值为布尔型。多进程需先分文件记录，再按唯一用例和重复编号合并。冒烟只运行 smoke 组第 0 次。阶段 4 保留该行，补齐每例的 0、1、2 三次记录，禁止重复写第 0 次。任一次失败都保留，修复后新建证据目录重测。仅调整验证脚本时可沿用原构建，复制 `build.json` 与包摘要到新的证据目录，重跑 `package` 和 `installed` 再冻结计划。不要复制成功标记和观测记录。安装或包变动令原记录失效。

```bash
# 分别在冒烟和全量完成后运行
python3 "$ROUTE_DIR/scripts/check_cases.py" smoke "$RUN_DIR" || exit $?
python3 "$ROUTE_DIR/scripts/check_cases.py" full "$RUN_DIR" || exit $?
```

检查会复算工作区、编译副本、目标对象、包和安装文件摘要，抓取本进程的 API 路径并检查逐输出指纹。任何遗漏、重复、旧证据、超差或跨轮输出不稳定均返回非零。成功的 `case-check.json` 标明检查范围和证据摘要。`full` 仅证明观测与完整计划相符。脚本无法替代框架绑定、标杆语义审查、实际设备调度证据和性能验收。使用非 Linux 或静态链接的工程须以等价证据替代进程映射核实。
