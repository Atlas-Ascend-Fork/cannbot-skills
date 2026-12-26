# msopprof 优化前后对比

适用于已能执行且通过相同功能校验的原版和候选。用同一批用例、设备、CANN 环境、重放模式和预热条件对比。先在目标环境确认 `msopprof` 或 `msprof op` 支持 `BasicInfo`、`--kernel-name`、`--launch-count`、`--warm-up` 和 kernel replay，并记录版本和 SoC。MC²／fork 多 rank 及明确约定的应用级计时按 `ops-profiling` Skill 的「工具选择」执行。

## 准备对比计划

每个用例的基线和候选各有一个 runner。每版只启动一次 runner，在进程内连续执行 `repeat` 次完整目标调用，并在每次调用后同步设备。每次调用须有相同的 Kernel 组成和次数。准备、构建、功能与精度验证由调用方完成。

从两版实际运行的 `OpBasicInfo*.csv` 的 `Op Name` 列取完整 Kernel 名称，保留大小写和后缀。手头没有 CSV 时，对同一 runner 和代表性用例先做一次 BasicInfo 采集，设置足够的 `--launch-count` 覆盖初始化和一次完整目标调用，再结合调用顺序确认目标 Kernel。逐版将目标调用的完整名册写入 `kernels`，同名 Kernel 在一次调用里执行几次就写几次。在线计划仅填写由字母、数字和下划线组成的完整名称。

在 `argv` 中用独立参数 `{samples}` 接收 `repeat`，并让工程 runner 将它作为循环次数。已有只调用一次的 runner 可按下面的方式改造。输入可以在进程内复用，若某次调用会修改后续样本使用的输入，为各次调用准备等价的输入。

```python
parser.add_argument("--samples", type=int, required=True)
args = parser.parse_args()
inputs = make_inputs(args)
for _ in range(args.samples):
    invoke_target(inputs)
    synchronize()
```

```json
{
  "device_id": 0,
  "repeat": 10,
  "warm_up": 5,
  "environment": {"soc": "填写实际 SoC", "cann": "填写版本", "msopprof": "填写版本"},
  "cases": [
    {
      "id": "add-fp16-4096",
      "shape": [4096],
      "dtype": "float16",
      "baseline": {
        "cwd": "baseline",
        "argv": ["./add_demo", "4096", "--samples", "{samples}"],
        "kernels": ["add_original"]
      },
      "candidate": {
        "cwd": "candidate",
        "argv": ["./add_demo", "4096", "--samples", "{samples}"],
        "kernels": ["add_optimized"]
      }
    }
  ]
}
```

`cwd` 相对计划文件或为绝对路径，`argv` 是程序与参数列表。设备号传给 runner 的方式由工程决定，`device_id` 用于校验报告实际采到的设备。留存两版的源码和构建身份，供报告复核。

## 执行采集或复用已有数据

脚本从 `tools/tool-msopprof/` 的 `scripts/compare_performance.py` 进入。`--out` 指向尚未创建的目录，父目录需已存在。

```bash
python3 scripts/compare_performance.py --plan /path/to/plan.json --out ./comparison
```

每个用例的基线和候选各启动一次 profiler。省略 `repeat` 时，runner 默认在进程内执行 10 次目标调用。每个被采集的 Kernel 使用 BasicInfo、kernel replay 和默认 5 次 profiler 预热。每版将 `kernels` 去重后以 `|` 拼成一个 `--kernel-name` 参数，例如 `--kernel-name=add_stage|add_finish`。采集上限为 `repeat × 一次目标调用的 Kernel 数 + 1`，保留同名 Kernel 的执行次数，多出的名额用于发现额外 launch。保留每版的实际命令和日志，并等待 runner 正常退出。

`msopprof` 的 `--kernel-name` 支持前缀匹配。脚本读取逐 launch 的 `OpBasicInfo*.csv`，按完整 `Op Name` 核对每个 Kernel 的实际次数、设备、进程和编号连续性，再按一次目标调用的 Kernel 名册分组。目标缺失、额外同名 launch 或误采同前缀 Kernel 都会使该用例失败。若初始化或其他调用会触发同名或同前缀 Kernel，调整 runner 以隔离目标调用后重采。

已有采集数据时，用 `--offline`，每版保留 `kernels`，将 `cwd` 和 `argv` 换成下列一种字段。一个计划内统一使用同一种采样方式，路径可相对于计划文件。

- **一次采集包含多次目标调用**。用 `"capture": "baseline/profile"` 指向原始采集目录或 OPPROF 目录。填写原计划的 `repeat`，省略时按 10 次验证。脚本按同样的编号规则分组。
- **每个样本分别启动采集**。保留 `"samples": ["baseline/sample-01", "baseline/sample-02", ...]`。每个路径可指向 OPPROF、包含唯一 OPPROF 的目录、`OpBasicInfo.csv` 或 `summary.csv`。省略 `repeat` 时，采用首个用例的基线样本数，并核对全部用例和两版的样本数。

离线计划中的 `warm_up` 用于记录原采集的预热次数。省略时，报告将该值记为未知。

```bash
python3 scripts/compare_performance.py --offline --plan /path/to/plan.json --out ./comparison
```

## 读结果

每个样本汇总完整目标调用的 Kernel Task 耗时，逐用例对两侧各取样本中位数。加速比为基线中位耗时除以候选中位耗时，耗时降幅为 `100 × (1 − 候选 / 基线)`。汇总用有效用例加速比的几何平均。对于存在重叠执行的多 Kernel，报告中的和是 Task 耗时之和。需要完整调用的墙钟延迟或应用执行边界时，按工程基准或 msprof 应用级协议测量。

- `performance.json` 给出采样方式、每版采集证据、逐用例样本、频率字段和原件 CSV 行号。
- `performance.log` 记录逐样本耗时和失败信息。
- `perf_report.md` 给出逐用例中位数、加速比与耗时降幅。

任何用例缺失有效样本时，脚本标记该用例失败并返回非零退出码，仍保留其他用例的证据。比较之后，按需对同一用例另采 Memory、L2Cache、PipeUtilization 等指标，解释耗时变化。 [瓶颈定位](msprof-op-guide.md#step-5瓶颈定位与优化)

## 批量比较

快速对比用同一计划格式，将 `repeat` 设为 1，标明结果是一次采集的观测。正式对比按已冻结的重复次数重新采两版。

多个算子或多设备的独立计划可放在一个 JSON 数组里，例如 `["add/plan.json", "matmul/plan.json"]`。相对路径以列表文件所在目录为准。每份计划继续指定自身的设备号和 runner；同一设备的计划串行执行，不同设备可并行。

```bash
python3 scripts/batch_compare.py --plans /path/to/plans.json --out ./batch --jobs 2
```

批量也可传 `--offline`。输出 `batch_summary.json`、`batch_report.md` 和每份计划的报告与日志。个别计划失败时，保留其他计划的结果，批量命令返回非零退出码。
