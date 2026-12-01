# VF 逐调用计时与成本绑定

新建 VF、改变实现或改变 tile 时，以单个 AIV 的一次实际调用为单位。核对目标硬件、实现、dtype、满块与尾块的有效形状、UB 字节视图和控制输入。按以下顺序为每种实际调用选择成本来源。

1. 有匹配的冻结编译预测时，在原生 DAG 的 `vec.vfmodel` 或公共图的 `costs.vf` 变体中选 `vfmodel_compiled`，通过 `artifact` 绑定完整制品并离线回放。核对函数体、工具链、硬件签名、调用绑定及预测状态是否符合本次接受条件。
2. 有设备 ELF 和预测环境时，通过 `vf_predict prepare` 提交 ELF 及真实入口绑定。需要编译时使用实际 VF 源码；只有公式时，先按其精度、舍入和访问范围准备等价源码。保存制品与单次周期，回到完整 case 核对调用次数和总耗时。
3. 缺少所需的编译或预测环境且没有匹配制品时，使用有来源的周期公式或解析计划。记录系数、单位、时钟、各分片代入值和适用域。源码错误、符号歧义、制品或调用绑定不匹配时，保留诊断并修正后重评。

指令流搜索用于候选初筛或显式对照，记录搜索预算、最低已评周期与独立回放结果。切换成本来源后，用同一口径重评基线与候选。图级融合与拆分见[Vec 计划](vec-plans.md)。

## 单次调用的生成与回放

以下示例演示指令流初筛，在 `ascend_950DT` 上给 65 个 FP32 元素做加法。两个输入及输出各占 260 字节，基址按 32 字节对齐。65 个元素含一个完整向量包和一个尾元素。运行目录使用用户项目中新建的目录。

```python
import json
from pathlib import Path
import yaml
from accel_model.model.case import resolve_cli_hardware
from accel_model.model.vf.stream_binding import bind_invocation
from accel_model.model.vf.workflow import evaluate_program, replay_frozen

hw = yaml.safe_load(Path(resolve_cli_hardware(".", "ascend_950DT")).read_text())
views = {name: {"shape": [65], "dtype": "fp32"} for name in ("a", "b", "out")}
offsets = {"a": 0, "b": 288, "out": 576}
program = {
    "inputs": ["a", "b"], "outputs": {"out": "v"},
    "steps": [{"id": "v", "op": "add", "inputs": ["a", "b"], "dtype": "fp32"}],
}
binding = bind_invocation(hw, [65], views, offsets)
prediction = evaluate_program(program, binding, hw, policy={"max_candidates": 4})
proof = prediction.provenance
search = proof["search"]
winner = proof["winner"]
print(search["baseline_cycles"], search["best_cycles"], search["coverage"], search["budget"])
print(search["stop_reason"], proof["proxies"])
assert replay_frozen(winner, refresh=True).require_cycles() == prediction.cycles
out = Path("work/vf_add")
out.mkdir(parents=True, exist_ok=False)
(out / "winner.json").write_text(json.dumps(winner))
(out / "request.json").write_text(json.dumps({
    "program": program, "binding": binding, "max_candidates": 4, "accept_estimated": True,
}))
```

也可以在独立进程搜索并回放上述请求：

```bash
python -m accel_model.optimize.graph.global_search.vf_stream_search search work/vf_add/request.json > work/vf_add/search.json
python -m accel_model.optimize.graph.global_search.vf_stream_search replay work/vf_add/winner.json > work/vf_add/replay.json
```

`allow_proxy` 控制时序替代，`accept_estimated` 控制是否接受预测器返回的估计状态。预测采用替代序列时保留原数值程序、替代依据和适用条件。950、960 由硬件的 `compute.vec.target_family` 选择；记录返回的实际时序模型和适用范围。单次 `rv_full_cycles` 使用 RV 时钟，换算目标设备周期时注明两侧频率。整图另外计入实际调用次数、外部搬运和等待。

例如，显式 `offsets` 漏掉 `out` 会在绑定阶段报错。保存该调用的分片和缺失视图，周期留空；其余已覆盖调用仍可分别记录。搜索报告的 `records`（逐候选）、`coverage` 和终止原因说明实际评了多少方案；数值与设备精度分别验收。

## 放入模型

原生 DAG 中，下列片段放在执行阶段的指令序列内。这里的 65 个元素已经属于单个 AIV。将同一次调用的视图与程序写入 `vec.vfmodel` 后，无需另填 `cycles`。

```yaml
- vec:
    name: add65
    aiv_presplit: true
    vfmodel:
      model: vfmodel_stream
      shape: [65]
      tensors:
        a: {shape: [65], dtype: fp32}
        b: {shape: [65], dtype: fp32}
        out: {shape: [65], dtype: fp32}
      ub_offsets: {a: 0, b: 288, out: 576}
      program:
        inputs: [a, b]
        outputs: {out: v}
        steps: [{id: v, op: add, inputs: [a, b], dtype: fp32}]
      search: {max_candidates: 4}
```

公共图在 `implementation_blocks` 声明 `numeric_program`，对应的 `costs.vf` 变体可声明 `{model: vfmodel_stream}`。改变控制输入、视图或目标系列后重新绑定和评分。

## 常量和公式

```yaml
- vec: {name: measured, cycles: {expr: measured_vf_cycles}, aiv_presplit: true}
- vec: {name: formula, cycles: {expr: rows * cols * vec_factor}}
```

这是两种独立写法，按实际操作选用。第一行假设成本已属于单 AIV；
第二行的 rows/cols 与分摊规则应符合当前模型的 workload。
`costs.yaml` 使用 `source/coefficients/native/vf/sensitivity`，系数说明单位和来源。
公共 VF 成本的 `model: affine` 使用用户声明的系数；未给成本不等于零成本。

## 解析对照与历史成本

需要公式回退或显式解析对照时，用 [estimate_vf 示例](vec-plans.md#单次预测示例)提供完整程序、实际调用、计划与有来源的操作参数。复现已有模型时沿用当次使用的固定周期、affine 或实测记录，注明时钟、计费边界和适用域。改变成本后，同口径重评受影响的基线与候选。

## 实现绑定与适用域

本节的实现、源码和实现指纹均指用户算子实现；硬件摘要标识本次实际运行配置。

`costs.yaml:vf.<块名>.<变体>` 的 affine 条目可增加以下字段；这是字段示意，
摘要占位符须由实际内容替换，工作量名称使用该 VF 声明的 measure 或 `invocations`。

```yaml
implementation:
  file: source/kernel.cpp
  symbol: MyVF
  fingerprint: sha256:实际源码摘要
scope:
  hardware_signature: sha256:实际硬件内容摘要
  dtypes: [bf16, fp32]
  workload:
    elements: [1, 4096]
  includes: 单 AIV 单次 VF 计算，不含已独立计费的搬运和等待
  evidence: 对应实现的测量记录及版本
  environment: 编译器与选项、设备频率及计时协议
```

硬件摘要由公开辅助函数计算，输入是本次实际使用的硬件字典：

```python
from accel_model.kernel.core.implementation_cost import cost_hardware_signature

hardware_signature = cost_hardware_signature(hardware)
```

`scope` 要求非空 `hardware_signature/dtypes/workload/includes`；工作量范围是非负整数
闭区间，硬件不能只按 `name` 匹配。有作用域必须有实现身份；实测条目还要求
`evidence/environment`，来源文件须有真实 SHA256。证据引用不等于自动设备验收，
作用域检查也不推断未声明的布局、数据依赖或编译环境是否兼容。

原生成本 `native.<参数名>` 在原有 `refs/unit` 外可一起提供
`implementation/scope/dtype_params`。例如 `dtype_params: [dtype]` 从最终参数读取
类型；此路径的 `scope.workload` 键对应最终运行参数，图 VF 路径对应单次调用 measure。
随后仍用 `vec.cycles: {expr: 参数名}` 引用。硬件、dtype、工作量越界，源码失效或
加载后覆盖绑定成本会被拒绝；重新估算或测量并更新定义，不能钳制输入或改签名绕过。

理论估计可以绑定作用域，保持 `calibrated: false`；无源码的设计使用明确的设计指纹，
不伪造 SHA256。旧 affine 条目的值可复现，但单独的 `calibrated: true` 不再授予
实现绑定后的测量资格。原生历史条目的 `calibrated_declared` 与 `implementation_bound`
分别表示声明和绑定状态，任一字段都不能证明硬件已校准。内联 `vec.cycles` 数字
仍是估计／历史预算，不会自动获得源码绑定。

导出采用实现绑定成本的候选时，保留来源文件相对路径、实现与硬件摘要，在新目录独立重载并复评。涉及指令流时一并保存实际绑定和冻结赢家。
