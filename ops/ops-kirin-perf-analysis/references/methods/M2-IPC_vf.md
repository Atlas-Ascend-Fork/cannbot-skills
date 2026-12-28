# M2: IPC_vf

## 元数据

- id: M2
- applies_when: M1 的 `vector_busy` 非空（多核为任一核）时启用；为空跳过（见 [INDEX.md](INDEX.md)）
- requires:
  - `camodel_log/<case>/sim_log/`（veccore `instr_log` + `instr_popped_log`）
  - 算子源码（kernel / host / tiling，只读）
- produces:
  - 独立报告 `M2-IPC_vf.md`（按 `templates/M2-IPC_vf-report.md`）
  - 中间产物 `M2-IPC_vf.json`
- depends_on: [M1]
- shared_refs:
  - ../../SKILL.md

## 指标口径

以 `compute_vf_ipc.py` 和 `M2-IPC_vf.json` 为准：

- `ipc_vf`
  - 分母：VF 段窗口，从 `PUSHQ VF` 的 popped issue cycle 到同 ID 在 `instr_log` 的 completion cycle；
  - 分子：归属该窗口的 `RVECEX` 条数（重叠 VF 时每条 `RVECEX` 仅计入最新启动的活跃 VF，不重复计数）；
  - case 级 `summary.ipc_vf`（报告"平均IPC_vf"列）= ΣRVECEX ÷ Σ`vf_cycles`，是 cycle 加权平均；per-VF 比值的算术平均另见 `summary.per_vf.vf.mean`，两者通常不等；
  - 包含 RVECSU/RVECLD/RVECST、依赖气泡和 VF 队列等待；若存在 VF 重叠，同时记录 `vf_cycles_union` 与 `overlap_vf_cycles`；
  - 是“VF 窗口内每 cycle 的 EX 产出”，不是纯计算 IPC_vf。
- `below_threshold_vfs`
  - `ipc_vf < min_ipc` 的 VF 数；默认 `min_ipc=0.6`；
  - 只是诊断标记，不是验收门禁。
- `mode` / `status`
  - 日志均为长格式（带 `(ID: n) VF` 尾），能构造 VF 窗口时 `mode=per_vf`，给出 per-VF 分布；
  - 构造不出 VF 窗口（popped 日志缺失、无 VF marker、无 RVECEX 或 ID 匹配失败）时 `status=unavailable` 并给出 reason，**不产出任何兜底 ipc_vf**（case 级单窗口与 per-VF 口径不同，数字会误导）。
- `core_prefix` / `available_cores`
  - `ipc_vf` 是单 veccore 日志口径，不跨核聚合；多核须逐核计算（`--all-cores` 或 `--core-id`）；
  - 未加核参数时默认只分析 `available_cores` 中的一个核（通常 `core0.veccore0`），`core_prefix` 即实际分析核；核号与 M1 `cores` 键互通（`core0.1` ↔ `core0.veccore1`）。

## 判据表

| 现象 | 证据 | 判读/下一步 |
|---|---|---|
| `ipc_vf` 低 | `summary.ipc_vf` 低于 `min_ipc` | 从 `groups`/`per_vf` 定位拉低 `ipc_vf` 的 `vf_pc` 与 cycle 区间；伴随的 M1 pipe 占比仅作关联证据引用 |
| 少数 VF 很低、均值正常 | `summary.per_vf.vf` 的 min 低、`below_threshold_vfs` 少 | 定位这些 VF 的 `vf_pc`、`vf_cycles`（是否短 VF、首尾 VF） |
| 多数 VF 都低 | `summary.per_vf.vf` 的 median/mean 低 | 对照 `vf_count` 与 `groups` 的 `vf_cycles`/`ex_instr` 分布，确认 VF 规模与单 VF 产出 |
| `ipc_vf` 达标且无低离群 | `summary.ipc_vf` ≥ `min_ipc` 且 `below_threshold_vfs` = 0 | 本方法无异常可报；主瓶颈以 M1 报告为准，不在此延伸 |
| `available_cores` 多核但未逐核 | `available_cores` > 1 且未加 `--all-cores`/`--core-id`，默认只分析了 `core_prefix` | 补 `--all-cores` 逐核重跑；引用当前结果须在报告标注「仅覆盖 `core_prefix`」 |
| `status=unavailable` 或 JSON 缺失/不可用 | popped 缺失、无 VF marker、无 RVECEX、ID 匹配失败或脚本失败 | 记 `ipc_unavailable` + reason；不引用任何 ipc_vf 数字，不用理论值补齐 |

以上判读只做定位；机制解释（依赖、搬运、同步等待、VF 切分/结构性问题等）只写入报告推断条目，不进结论。

## 步骤

1. **生成/读取 M2 结果**：先看 `M2-IPC_vf.json`；没有则运行 `compute_vf_ipc.py`，读取每个 case 的 `status`、`summary.ipc_vf`、`summary.vf_count`、`summary.below_threshold_vfs` 及 `available_cores`（多核场景）。
2. **生成命令**：

   ```bash
   python3 scripts/compute_vf_ipc.py \
     --sim-log <camodel-root>/<case>/sim_log \
     --case-id <case> \
     --out-json <analysis-dir>/M2-IPC_vf.json
   ```

   （多核场景可追加 `--core-id core0.1` / `--core-id core1` 指定核，或加 `--all-cores` 逐核汇总；批量：）

   ```bash
   python3 scripts/compute_vf_ipc.py \
     --log-root <camodel-root> \
     --out-json <analysis-dir>/M2-IPC_vf.json
   ```

3. **定位低 IPC_vf（仅异常 / `below_threshold` case）**：
   - 从 `M2-IPC_vf.json` 的 `groups` 和 `per_vf` 找出拉低 `ipc_vf` 的 `vf_pc` 与 cycle 区间（明细留在 JSON，报告不逐条展开）；
   - 结合 `M1-camodel-pipeline.json` 的 `vector_busy`、MTE2/MTE3、scalar 占比与源码说明低 `IPC_vf` 的伴随现象；可能原因（等待、依赖或 VF 碎片）只记入报告推断条目（见 `../../SKILL.md` §5）。
4. **写报告**：按 `templates/M2-IPC_vf-report.md` 独立输出 `M2-IPC_vf.md`（汇总表 + 证据缺口 + 结论），明确 `ipc_vf` 是 VF 窗口口径。

## 证据要求

遵循 `../../SKILL.md` §5，补充要求：

- 引用 case、`core_prefix`、`ipc_vf`、VF 数及低 IPC_vf VF 的 cycle 区间，并关联 `M1-camodel-pipeline` 与源码；
- `status=unavailable` 时明确标注 `ipc_unavailable` 及脚本 reason。

## 输出报告

按 `templates/M2-IPC_vf-report.md` 独立输出 `M2-IPC_vf.md`。

## 限制

- `ipc_vf` 包含非 EX 工作与气泡，不是纯 vector 计算 IPC；
- `min_ipc=0.6` 与 `below_threshold` 仅为诊断标记，不是验收门禁；
- `IPC_vf` 低不等于“不可优化”；构造不出 VF 窗口时记 `ipc_unavailable`，不产出兜底统计。
