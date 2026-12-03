# 采集加速驱动:单 case 构建 + 仿真预算自定时

> 来源:2026-10-21 RainFusionAttention(202_RainFusionAttention,opt-round-1/rounds2+rounds3)实测落地的两项驱动改造,经用户确认纳入本 skill 作为可选加速策略。
> 定位:可选驱动改造,不改变采集产物结构与判据(四类产物齐全 + 日志独立 DONE 行);**使用时必须在 round_meta 记录改造点与等价性验证**。

## 1. 问题:采集窗口的默认语义

`collect.sh --timeout N` 的窗口统计的是**整个应用进程的墙钟**,不只有 kernel 仿真:

```
import torch (~60s) → 输入构建(全量 case,可达 ~90s+) → triton 强制重编译(~30-90s) → kernel 仿真
                      └────────────── 全部计入窗口 ──────────────────────┘
```

后果:多 case/大构建任务在默认 180s 窗口内,真正用于仿真的时间所剩无几(实测:窗口耗尽时
仿真刚起步,CSV=no);即使产物齐全,大部分窗口也被非仿真开销吃掉。

与认知 8(`--cpu-construct`)的关系:`--cpu-construct` 治的是**构建期 NPU 发射被逐指令
统计放大百倍**(判别:裸跑秒级 DONE、采集态卡在构建);下面两项改造治的是**窗口墙钟被
非仿真开销占用**——正交,可叠加。

## 2. 方法一:单 case 构建接口 `get_input_case(idx)`

### 2.1 问题

驱动选 case 的写法 `task.get_input_groups()[CASE_IDX-1]` 受 Python 语义约束:取下标前
函数必须执行完,**全量构建所有 case 不可避免**(即使只用 1 个 case)。构建在 CPU 时,
这段墙钟照样吃窗口;`--cpu-construct` 只重定向 device 侧构建,治不了 CPU 构建墙钟。

### 2.2 前提约束(硬性)

- **每 case 独立播种**:`gen = torch.Generator().manual_seed(SEED0 + case_idx)`,case 间
  RNG 状态零耦合——单 case 构建结果与全量构建取 `[idx-1]` **逐字节一致**。
  **不满足此约束的任务(如 case 间共享随机状态/存在跨 case 依赖)禁止使用本方法。**
- **加法式接入**:`get_input_groups()` 原签名与行为不得改动(verify/benchmark 契约零影响);
  新接口只能是可选参数或新增函数。
- **接入闸门(强制)**:首次接入必须跑一次 `torch.equal` 双路对拍
  (`get_input_groups()[idx-1]` vs `get_input_case(idx)` 逐张量逐字节),PASS 才可用于采集;
  对拍脚本与结果记入 round_meta。
- **指纹影响**:task 文件改动 → `task_sha256` 变化 → 与改动前的历史轮 `comparability=false`
  (与策略 B 变更 spec 同级)。应一次性接入并保持稳定;确需跨轮对比时同步重探矩阵。

### 2.3 task 侧参照实现(模板)

```python
def get_input_groups(case_idx=None):
    """case_idx=None(缺省)全量构建(与历史 verify/benchmark 契约一致);
    传入 1-based case_idx 时仅构建该 case——每 case 独立播种(SEED0+下标),
    与顺序/子集无关,结果与全量构建取 [case_idx-1] 逐字节一致。"""
    ...
    input_groups = []
    wanted = range(len(cases)) if case_idx is None else (case_idx - 1,)
    for case_idx, case in [(i, cases[i]) for i in wanted]:
        gen = torch.Generator().manual_seed(SEED0 + case_idx)   # 每 case 独立播种(前提)
        ...  # 原构建逻辑不动
    return input_groups


def get_input_case(case_idx):
    """单 case 构建(1-based),语义与 get_input_groups()[case_idx-1] 逐字节一致。
    simulator 采集驱动专用;verify/benchmark 仍走 get_input_groups() 原路径。"""
    return get_input_groups(case_idx)[0]
```

已验证实例:`triton_ascend_output/202_RainFusionAttention-mcts-plugin/opt-round-1/202_RainFusionAttention.py`
(50 case,2026-10-21 torch.equal 双路对拍 12/12 输入 PASS);参照拷贝见
`references/examples/rain_fusion_attention_task_case_interface.py`。

## 3. 方法二:仿真预算自定时

### 3.1 做法

驱动在 **forward 之前**启动自定时线程,预算到点对自身发 SIGINT——与 collect.sh 外部
SIGINT 走同一通路(`KillBinaryProcess` → "existing data has been saved" 部分保存)。
效果:import/构建/编译期**不计入预算**,`SIM_BUDGET_S` 全部留给 kernel 仿真;
collect.sh `--timeout` 退化为兜底(放大到 900s,不再承担预算职责)。

```python
timer = threading.Thread(...)          # 见 examples/sim_case_simbudget_template.py
# forward 前: timer.start()  →  预算到点 os.kill(os.getpid(), signal.SIGINT)
# forward 后: timer.cancel()
```

预算默认建议 180s(`SIM_BUDGET_S` 可覆盖);kernel 在预算内跑完且驱动打印独立
`DONE` 行 → 执行完整;未跑完 → 前段部分数据,**按认知 4 偏置处理,不得流入稳态诊断**。

### 3.2 完整性判定(产物完整 + 执行完整)

四类非空产物只证明 `artifacts_complete`;日志中的独立 `DONE` 行证明
`execution_complete`。两者同时成立且 `verdict=complete` 才允许交接。

无 `DONE` 一律 `fail`:它可能来自窗口截断,也可能来自执行异常;即使 trace 尾段看似
epilogue 也不能替代应用完成证据。trace 尾段仅用于辅助排查截断位置。profiler 在
`DONE` 之后的拆解阶段崩溃不影响该判定,因为完成证据已经写入日志。

## 4. 驱动参照模板与实例

| 文件 | 内容 |
|---|---|
| `references/examples/sim_case_simbudget_template.py` | 通用驱动模板:单 case 构建 + 可选 overrides(策略 B)+ 仿真预算 + VALIDATE 复验钩子 |
| `references/examples/rain_fusion_attention_task_case_interface.py` | task 侧参照格式(get_input_groups(case_idx) + get_input_case,含逐字节一致 docstring) |
| 实战记录 | `triton_ascend_output/202_RainFusionAttention-mcts-plugin/opt-round-1/simulator/rounds2(shrunk 完整)/rounds3(策略 A 前段)` + 各自 round_meta.json |

## 5. round_meta 记录要求(强制)

使用本改造的轮次,round_meta 必须记录:①两项改造点;②torch.equal 对拍结论;
③指纹影响(task_sha 变化,与历史轮不可比);④完整性判定依据(独立 DONE 行 + 四类产物;
trace 尾段仅作辅助排查)。
