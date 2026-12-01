---
name: model-recommend-delegate-graph-surgery
description: delegate(pt2) 图手术性能优化。在 pt2 FX 图层做逐位等价的图改写，消除 GE 落地后的性能陷阱：expand 零拷贝视图物化消除、广播 BMM 降维、topk 编码链删改与窄整型降精度（按芯片型号分叉）、Axpy 前置 Cast/BroadcastTo/Pack 物化链广播下推、int64→int32 dtype 链、AICPU 算子逃逸（Index→embedding/gather）。每步手术以 eager 逐位对拍 + epair 层对拍为门禁。触发：pt2 优化、GE 图慢、expand 物化、BroadcastTo 多、AICPU 慢算子、Index 落 AICPU、topk 慢、int64 慢、autofuse 数值缺陷、降精度、图改写、图手术。
---

# delegate(pt2) 图手术性能优化

## 流水位置（强制）

model-recommend-delegate-convert（转换适配 Skill）产出可执行 epair 基线**之后**的性能优化第一站：在 pt2 FX 图层做等价改写，再经 convert 重转、重过对拍门禁。与运行期手段（GE 编译选项/融合开关，见 [ge-graph-optimization](../model-recommend-ge-graph-optimization/SKILL.md)）正交：本 skill 改"图长什么样"，那边改"图怎么编译"。**转换都过不了的模型先回 delegate-convert**。

## Prerequisites

- model-recommend-delegate-convert（转换适配 Skill）已跑通（epair 基线 + 对拍门禁可用）
- 芯片型号已知（dtype 优化第一步）：`python3 -c "import acl; print(acl.get_soc_name())"`
- profiling 数据定位了瓶颈（聚合/微基准工具随编排插件的 delegate 部署基座发布，见文末"工具落点"脚注）

## 目标

在不改变计算语义的前提下改写 pt2 图，消除 GE 落地性能陷阱（物化/AICPU/慢 dtype/冗余 kernel），每个手术可被对拍证明等价。

## 输入 / 输出契约

**输入**：可转换的 pt2（含基线 epair 性能数据、profiling op_summary、芯片型号）；真实输入包（对拍必需）。

**输出**：改写后 pt2 + 重转的 epair；每个手术的对拍记录（eager 逐位 PASS + epair 层 md5 一致）；前后性能对比（同窗口背靠背口径）。

## 重要原则

- **逐位等价是默认红线**：改写后 `compare_pt2_parity.py` 真实输入逐位对拍 PASS 才可继续；换了 GE kernel 的改写还须 epair 层比输出 md5。非逐位手段（autofuse/低精度）容忍度按业务定且单独复核
- **每步只做一个手术**：归因唯一，对拍失败能定位到具体改写
- **先微基准后外推**：反直觉行为常见（topk `sorted=False` 慢 70 倍、整型 topk 慢 49.5 倍、编码链在 af 下本为零成本）【实测】
- **测量纪律**：同窗口背靠背 A/B（共享机 load 抖动可致 2 倍偏差，跨时段绝对值不可比）；kernel 耗时为主、墙钟为辅【实测】
- **工具落点**：跨模型结构模式的 worked example 随本 skill `examples/` 发布；模型族特化模式（编码链 fp32 化/解码链 int32/索引改写）只沉淀为 [`references/PERF_TUNING_PLAYBOOK.md`](references/PERF_TUNING_PLAYBOOK.md) 中的代码摘录模板，按 pattern 现场改写

## 决策入口（按收益排序的 checklist）

0. **芯片×dtype 支持矩阵**（dtype 优化第一步）：fp32/fp16/int32 全系支持；int64 全系慢（AIV 无 64 位向量化）；**int16/int8/fp8 仅 Ascend950\* 系支持**，Ascend910\* 上限 fp16/fp32【实测】。矩阵之外的窄 dtype / 高收益算子改写，先用微基准实测目标芯片真实行为，或与用户确认支持情况后再动手
1. **算子落点**：AI_CPU 是头号元凶。`Index`（花式索引）→ `F.embedding`(GatherV2) 或末轴 `gather`(GatherElements)；3D 非末轴 gather 摊平 2D；整型 topk 必须 float32
2. **dtype 链**：int64 整数链降 int32 或升 float32（Equal/FloorMod/Sub 慢 9~22 倍）；不能一刀切——超 int32 的 ID 与契约 int64 的输出必须保留
3. **expand 物化消除**：PyTorch expand 零拷贝视图被 GE 物化成全量复制 → `examples/patch_expand_elim.py` 六类等价改写【实测 -48%】
4. **广播 BMM 降维**：`(N,1,K)×(1,K,M)` → 2D matmul；额外收益是根除 autofuse 数值缺陷（缺陷与广播 B 融合区强绑定）【实测】
5. **topk 编码链**：topk 自带保序（并列按原始下标取值），mul+add 编码链的平局裁决冗余可删；删后按芯片选 dtype（950：int16/int8，910：保留编码链 fp32 或全链 fp32 化）。**编码链防并列慢路径的结论只对 fp32 kernel 成立，int16/int8 kernel 行为不同**【实测】
6. **Axpy/广播物化链**：add(mul(广播 mask,α)) 前的 Cast/BroadcastTo/Pack 链 → 广播算子直收原始小张量（`examples/patch_axpy_mask.py`）；kernel 降幅小但每 iter 少数百次 kernel 下发，对 host 下发贵的机器重要【实测】
7. **GatherV2=high_performance**：多元素行 gather 15 倍收益；**单元素行反而慢**（慢 4.76ms）→ 该场景注释 implmode.ini 该行并改 GatherElements
8. **autofuse + jit_executor_v2**：passes 含 matmul，可断图 5→2【实测 -23.7%】；**改变数值输出，对拍 PASS 才可用**；数值缺陷指纹（Jaccard ~0.82x + 分数偏移 ~1.1x）出现时优先怀疑广播 BMM 融合区，用第 4 项根治

各模式的完整判定条件、值域安全论证、代码摘录模板：[`references/PERF_TUNING_PLAYBOOK.md`](references/PERF_TUNING_PLAYBOOK.md)。

## 工作流步骤

### Step 1: 定位瓶颈

```bash
./run.sh model.epair --profiling --profiling-output ./profiler --warmup 2 --iters 5   # 采集+自动解析
python3 agg_prof.py profiler/PROF_*/mindstudio_profiler_output/op_summary_*.csv       # 工具见文末脚注
```

看四件事：AI_CPU 算子（落点问题）、大 `Task Duration` 的重复小算子（物化问题）、BroadcastTo/Cast 计数（expand 物化）、慢 dtype 算子（dtype 链）。

### Step 2: 选手术并核对等价性论证

按决策入口命中 pattern → 读 playbook 对应节确认**值域安全**（如编码链 key ≤13999 < 2^24 才可 fp32；int8 需值域 ≤127 且芯片支持）→ 有 worked example 直接跑，特化 pattern 按摘录模板现场改写。每个 example 脚本自带模式匹配条件，不命中输出 0 改写即安全跳过。

### Step 3: 实施与逐位对拍

```bash
python3 examples/patch_<pattern>.py model.pt2 model_patched.pt2
python3 compare_pt2_parity.py model.pt2 model_patched.pt2 --pack <输入包> --device npu:0   # 必须 PASS（工具见文末脚注）
```

对拍不过 → 回退该手术，不进下一步。

### Step 4: 重转 + epair 层对拍 + 性能复测

重走 delegate-convert 的 Step 4-6（转换/裁剪/脚手架/对拍）；换了 GE kernel 的手术加 epair 层 md5 比对。性能复测**同窗口背靠背**跑新旧 epair，以 kernel 耗时为主判据；无收益或劣化 → 回退并在台账记录（勿保留"看起来更快"的改动）。

### Step 5: 交付

产出链固化记录：基线 pt2 → 手术序列（每步对拍记录）→ 最终 epair + 性能对比。手术后的 pt2 成为新基线，继续下一 pattern（回 Step 1）。

## 产物目录约束

改写产物按 `_patched`/`_trim` 后缀放 `model/`；对拍记录与 profiling 落 `docs/`/`profiling/`；产物当轮落盘，禁止事后补写。

## 验收标准

1. 每个手术 eager 层逐位对拍 PASS（换 kernel 的加 epair 层 md5）
2. 每个手术有同窗口前后性能对比与结论（采纳/回退）
3. 最终 epair 的 autofuse（如启用）单独对拍 PASS
4. 手术序列全记录可复现（patch 脚本/参数/输入版本）

## 依据

- 【实测】全部收益数字与反直觉结论：两轮推荐召回模型调优实录（26.2→14.8ms 跨模型验证），见 [`references/PERF_TUNING_PLAYBOOK.md`](references/PERF_TUNING_PLAYBOOK.md) §三/§四
- 【技能库经验】芯片×dtype 矩阵、autofuse 缺陷指纹、测量纪律：同上 §四
- 【框架】worked examples：本 skill `examples/`（patch_expand_elim / patch_bmm_mm / patch_axpy_mask / patch_topk_score）

> **工具落点脚注**：`agg_prof.py`（profiling 聚合）、`bench_op_torchair.py`（单算子微基准）、`compare_pt2_parity.py`（eager 逐位对拍）等通用工具不随本 skill 发布，由编排该 skill 的插件（model-recommend-infer-optimize）在其 delegate 部署基座 `framework/delegate_deploy_demo/tools/` 下统一提供，须已就位才可执行本 skill 工作流。
