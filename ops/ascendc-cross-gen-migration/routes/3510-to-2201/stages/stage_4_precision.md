# 阶段 4：精度验证

按[验证与回退入口](../references/timed-cycle.md)组织完整矩阵。先完成[依赖与交叉边界检查](../references/dependency-checks.md)。逐例比较所有启用的输出，同时检查值、身份与填充。设备故障后其余用例按未验证处理。同一构建发生过错误输出时，重跑成功仍保留阻断，直到完成归因和修复。

**目标**：证明 A2 实现在业务 dtype/shape 上达到 `ops-precision-standard`，并把迁移引入的差异（FTZ、dtype 转换）说清楚。

## 必读

- `[LOADED] precision-verification`
- `ops-precision-standard`（阈值与标杆构造，唯一真源）

## Step 4.1 标杆

1. 用 CPU 高精度实现（numpy/torch float64）实现语义，**含边界分支**。
2. 自检：float32 vs float64 互验，确认标杆自身误差远小于阈值。
3. 记录标杆版本、代码位置、容差来源。

> A5 输出不能当标杆（FTZ 差异）；只能作为"行为参考"记录。

## Step 4.2 用例设计

按 `precision-verification.md` §3 的矩阵，用至少 30 种不同的输入配置构造小矩阵，单例 ≤200K 元素。超出小矩阵范围的真实验收输入单列，仍须按原尺寸核对：

- 每个 dtype ≥2 例；每个迁移 dtype ≥3 例。
- 非对齐/尾块/多核尾核 shape 必含。
- 涉及序列轴（`S1, S2`）或主 Token/行维（`T`）的算子，真实验收与性能输入须覆盖**短序列（`S1, S2 ≤ 8K`）与长序列（`8K ≤ S1, S2 ≤ 256K`，含 `≥32K` 中超长档与至少 2 种不同长序列形状）**双区间；大尺寸 CPU golden 与 `reference.py` 须沿输出外轴分块流式计算防 OOM，**严禁把头数/通道等非序列典型维缩水到 `1`/`2` 来逃避 OOM**（在 `plan.json` 冻结 `scale_coverage` 与可选 `min_dim_floors` 由 `check_cases.py` 机审），充分验证长序列下的 tiling 切换、大偏移防溢出与 `workspace` 复用。
- 涉及分组、跨行搬运或多核分工时，固定其余维度，分别覆盖单行、相邻两行和跨分组边界。各行使用可区分的输入，逐行记录有效区与填充区的差异，检查后续行是否被遗漏或覆盖。
- 将冒烟、精度矩阵及性能输入都纳入正确性验证。对有关联的多个输出，按同一位置或对应索引联合核对。可选输出至少有一例显式启用并读取，不能用空输出代替验证。
- 特殊值：0、±max、subnormal、Inf/NaN（按算子约定）。
- **稀疏/索引与块粒度性能用例防退化过拟合**：若算子包含稀疏索引、gather/scatter、动态路由或块粒度参数（如 `block_size`/`sparse_block_size`/`bs`），冻结 `performance` 用例**严禁全部使用恒等/常量或跨行广播共享索引（如 `identity`/`constant`/`random_batch`/`shared`）**，且若精度矩阵支持粒度 `1` 则性能用例**严禁全部仅测大块连续粒度（`>1`）**，必须覆盖逐行独立分散随机索引与最细支持粒度（`check_cases.py` 机审拦截），防止阶段 5 仅围绕理想化连续/共享块捷径过拟合而放任通用路径退化。
- 重复执行 ≥3 次验证确定性。
- 迁移特有：FTZ 回退、dtype 等价、恢复项（int4/4:2/ZZ）、workspace 中转。

## Step 4.3 分层执行与逐项验收

沿用阶段 3 冻结的完整计划、输入种子、预期输出清单和标杆。按[逐输出记录](../references/evidence-checks.md) 接入测试，保留冒烟第 0 次，补齐全部用例的三次记录。正式验收按全局要求使用 `EXEC_NPU_CMD` 绑定的 `torch.ops.npu.<op>`。独立端已有的直调可另行审计，结论单列。先用阶段 3 的目标包复跑历史失败例、最小合法输入和整块/尾块边界，再跑完整矩阵。每次换包重新加载 vendor 环境并作废旧包对应的验证结论。隔离评测中的失败例只取本次任务已产生的结果。

即使完整矩阵通过，任一独立冒烟或性能输入精度失败也要保留失败状态。单列验证通过的输入可用于定位性能瓶颈，不能据此宣告整体达标。

```bash
set -o pipefail
source "${CANN_SET_ENV}" || exit 1
source "${INSTALL_DIR}/vendors/${VENDOR}/bin/set_env.bash" || exit 1
export RUN_DIR PYTHONPATH="$ROUTE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
timeout -k 10s "${PRECISION_SECONDS}" python3 -m pytest "${TEST_DIR}" -v -ra \
    2>&1 | tee "${RUN_DIR}/precision.log" || exit $?
python3 "$ROUTE_DIR/scripts/check_cases.py" full "$RUN_DIR" || exit $?
```

- 以实际绑定目标实现的接口执行，记录调用路径、包摘要和同步结果。禁止用 PyTorch 同名参考算子替代。无现成用例时按 [验证通道](../references/verification-harness.md) 补齐绑定和测试。
- **先对齐官方比对与语义再跑全量**：动手写测试前先核实官方容差标准、`-0.0/+0.0` 与等值并列（tie）索引优先规则、多布局下变长参数（累积前缀 vs 逐 batch 长度）语义及多核原子累加非 bitwise 波动的处理方式，避免反复因标杆脚本偏差消耗调试轮次。
- 逐例逐输出记录名称、shape、dtype、布局、阈值、matched_ratio、max_abs_error 与首个失败位置。索引和整数输出按契约核对，排序类先核实并列值规则。仅检查 finite、非零、相关系数或 API 返回码均不够。
- 反向算子按接口逐项验证全部约定梯度，包括条件启用的输出。先核对前向中间量，再分开比较各归约维度与缩放。涉及 sinks 时按 [反向语义](../references/sinks-backward-migration.md) 推导。
- 对照原计划按用例 ID 去重，一例的全部必验输出及重复执行均通过才计 1。未执行、跳过、超时、缺输出分别列出，分母保持原计划数。用户要求 A5 回归时另列原架构构建和数值结果，缺设备时明确标记该项 `BLOCKED`。

## Step 4.4 失败分诊

按 `precision-verification.md` §5：

1. 先分桶（normal / subnormal / zero / 极值）。
2. 再定位（最小 shape 二分、打印中间张量、对照 Cast 前后）。
3. NaN/Inf 必须根因定位。
4. 归类：实现错误 / FTZ 差异 / dtype 表示粒度 / 标杆问题。
5. 无返回时转 [卡死分诊](../references/pitfalls.md#hang)。实现错误回阶段 2，修复后重建、冒烟并重跑全量。标杆问题保留修正理由和原失败输入，用修正后的标杆重跑。

## Step 4.5 条件接受（如需要）

仅限非缺陷差异，且用户明确接受；输出 `CONDITIONAL` + `USER_ACCEPTED` + 豁免明细。禁止用调阈值/删用例达成 PASS。

## Step 4.6 BF16 舍入诊断

用 FP64 标杆按目标语义转 BF16。除容差外，分别统计位模式不一致、相差 1 ULP 和更大偏差的元素数，按标准单独处理特殊值。仅有 `1ulp_bad=0` 不能证明位级一致，也不能反推内部累加顺序。

## 完成判据与 Gate

全量执行完成、每个约定输出均达标、报告包含原始计划和逐项证据时才允许输出 `[GATE-4] PRECISION=N/N_PASS`，且 N 必须大于零。

其余情况输出 `[GATE-4] PRECISION=N/M_PASS BLOCKED`，附未通过和缺失项，禁止进入性能验收。条件接受单列，不计作全通过。
