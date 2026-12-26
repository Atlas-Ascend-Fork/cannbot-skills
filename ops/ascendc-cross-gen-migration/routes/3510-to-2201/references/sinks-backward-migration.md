# 带 sinks 的反向算子迁移指引

仅适用于每行有一个额外 sink logit，且它只参与 softmax 归一化的路径。先从 A5 接口和源码确认缩放、掩码、前向统计量与广播维度。若损失还直接依赖 sink 概率或其他辅助输出，须补上对应梯度，不能直接套用下式。

## 1. 逐行推导

对一行有效位置，记普通 logits 为 `s_i`，sink logit 为 `t`。定义 `m = max(t, max_i s_i)`，`Z = exp(t-m) + Σ_i exp(s_i-m)`，`p_i = exp(s_i-m)/Z`，`p_sink = exp(t-m)/Z`。

令 `g_i = ∂L/∂p_i`，`u = Σ_i p_i g_i`。sink 无独立 value，故 `∂L/∂p_sink = 0`。对 softmax 求导可得

- 普通 logit 梯度 `ds_i = ∂L/∂s_i = p_i (g_i − u)`。
- 本行 sink 梯度 `dt = ∂L/∂t = −p_sink u = −Σ_i ds_i`。按共享同一参数的行累加得到 `d_sinks`。

两种写法任选一种。对已经修正的 `ds_i` 求和后再乘 `p_sink` 会重复缩放。例如两个普通 logits 和 sink 都为零，`g = [1, 2]` 时，正确的 `dt = −1/3`，重复缩放会得到 `−1/9`。

## 2. 分块与写回

| 环节 | 核对项 |
|---|---|
| 概率恢复 | 若前向输出为含 sink 的自然对数 log-sum-exp，则 `p_sink = exp(t − lse)`。其他统计量按实际定义还原 |
| 分块归约 | `u` 覆盖整行有效位置。跨块先合并局部贡献，再用全行结果计算各块梯度。每行只计一次 sink |
| 共享参数 | 按前向广播关系反向归约。对同一地址的多核贡献明确唯一写入者、分段 workspace 归约或已核实支持的原子累加。确定性要求下核对归约次序 |
| 边界 | 单块、多块、尾块、空有效集合、开关关闭分别按接口约定核对。不能假设未启用的输出仍需写入 |

## 3. 验收

使用 [阶段 4](../stages/stage_4_precision.md) 的标杆与阈值。按接口检查全部输出，分别记录误差。优先用单行核对 `Σ_i ds_i + dt = 0`，再检查多行共享参数归约。隔离评测只使用前向定义和独立标杆。

## 4. CPU 公式探针

用线性损失 `L = Σ_i p_i g_i` 作中心差分。下列 Python 3.14.7 标准库探针用两行、每行两个普通 logits、一个共享 sink，检验六个逐行偏导与一个共享偏导。实测最大绝对误差约 `8.92e-12`。这里只验证数学公式，设备精度与性能仍须独立实测。

```python
from math import exp, fsum

# 两行共享一个 sink，最后一项仅参与分母。
rows = [([0.0, 0.0], [1.0, 2.0]), ([2.0, -1.0], [-0.5, 1.5])]

def row(scores, grad, sink):
    m = max(*scores, sink)
    w = [exp(x - m) for x in scores + [sink]]
    p = [x / fsum(w) for x in w]
    value = fsum(x * g for x, g in zip(p[:-1], grad))
    ds = [x * (g - value) for x, g in zip(p[:-1], grad)]
    return value, ds, -p[-1] * value

h = 1e-5
errors = []
for scores, grad in rows:
    _, ds, dt = row(scores, grad, 0.0)
    assert abs(fsum(ds) + dt) < 1e-12
    for i, expected in enumerate(ds + [dt]):
        def loss(delta):
            x = scores + [0.0]
            x[i] += delta
            return row(x[:-1], grad, x[-1])[0]

        errors.append(abs((loss(h) - loss(-h)) / (2 * h) - expected))
def total(t):
    return fsum(row(s, g, t)[0] for s, g in rows)

shared = fsum(row(s, g, 0.0)[2] for s, g in rows)
errors.append(abs((total(h) - total(-h)) / (2 * h) - shared))
print(len(errors), max(errors))
assert max(errors) < 1e-9
```
