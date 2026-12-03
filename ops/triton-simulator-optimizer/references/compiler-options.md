---
type: Reference
title: 编译选项查表（双流水 debug）
description: 影响双流水形成的编译选项速查表——Triton 侧入口、bishengir flag、默认值、影响的 pass、IR 表征、典型失效模式
status: stable
platforms: [ascend910b, ascend910_95]
created_at: 2026-11-04
updated_at: 2026-11-04
---

# 编译选项查表（双流水 debug）

**信息源**（引用前以本机实际版本复核）：

- bishengir-compile `--help`：CANN 9.2.0（`/usr/local/Ascend/cann-9.2.0/bin/bishengir-compile`）
- Triton 侧入口：`triton/backends/ascend/compiler.py` 的 `NPUOptions`（triton_ascend 3.6.0+dev20261013），入口形式为 kernel 启动参数 / `parse_options` 字典
- pass 实现：见 `dual-pipeline-compilation-chain.md`（逐 pass 源码摘录）

**查表方法**：拿到 IR / trace 症状 → 按「症状索引」（末节）定位候选 pass → 查对应表确认选项、默认值与 IR 表征 → 用 `scripts/profiling.py ir diff-pass <kernel.ttadapter> <pass名>` 验证该 pass 是否真实变换。

---

## 表 A：多缓冲形成链（mark → plan-memory → enable-multi-buffer）

| Triton 入口 (`NPUOptions`) | bishengir flag | 默认 | 影响的 pass | IR 表征 / grep 签名 | 典型失效模式 |
|---|---|---|---|---|---|
| `multibuffer=True` / `num_stages=1` | `--enable-auto-multi-buffer=<bool>` | TableGen 默认 **false**；Triton 链路默认下发 True（`num_stages==1` 时强制 False） | `hivm-mark-multi-buffer` | `annotation.mark {hivm.multi_buffer = N}` | 开关关闭 → alloc 无 mark，全链不启动；copy 两端皆 GM 或 alloc 不在 `scf.for`/`scf.while` 内 → 不打标 |
| `multibuffer_mode={gm,l1,l0c,ub: N}` | `--multibuffer-mode="[(gm,N),(l1,N),(l0c,N),(ub,N)]"` | 空 = 走 deprecated 行为；MixedCV 典型值 A3: `gm=4,l1=2,l0c=1,ub=1`，A5: `gm=2,l1=2,l0c=1,ub=2` | `hivm-mark-multi-buffer`（深度 N） | mark 属性值 N | N=1 该层关闭；深度 2 不够（生产链延迟 > 消耗服务时间×(N−1)）→ 加深对应层 |
| `set_workspace_multibuffer=<int>` | `--set-workspace-multibuffer=<uint>` | A3: 4；A5(RegBase): 2 | workspace 分配 | — | GM workspace 未多缓冲 → GM 读写跨迭代串行 |
| `limit_auto_multi_buffer_only_for_local_buffer` | `--limit-auto-multi-buffer-only-for-local-buffer` | **DEPRECATED**（BiShengIR 1.4.0 移除），用 `multibuffer_mode` 的 `gm=1` 等价表达 | — | — | 历史缓存目录可能仍带此 flag，判读旧产物时注意 |
| `limit_auto_multi_buffer_of_local_buffer`（`no-limit`/`no-l0c`） | `--limit-auto-multi-buffer-of-local-buffer` | **DEPRECATED**（1.4.0 移除），用 `multibuffer_mode` 的 `l0c` 表达 | — | — | 同上 |
| `limit_auto_multi_buffer_buffer`（`no-limit`/`only-cube`/`only-vector`） | `--limit-auto-multi-buffer-buffer` | **DEPRECATED**（1.4.0 移除），用 `multibuffer_mode` 表达 | — | — | 同上 |
| —（bishengir 直配） | `--disable-multi-buffer-on-ub` | 关 | `hivm-mark-multi-buffer`（gate Load/Store mark） | UB buffer 无 mark | V 侧搬运无多缓冲 → V_MTE2↔VEC 不掩盖 |
| `num_stages`（语义重载） | 经 `multibuffer` 间接表达 | None | 见上 | — | Triton 语义下 `num_stages=1` = 关闭 auto multi-buffer；勿与 GPU 端 stages 语义混淆 |

**成形签名核对表**（编译链 ⑤ 关，详见 `dual-pipeline-compilation-chain.md` §200-207）：

| 关卡 | 缺失 grep 签名 | 结论 |
|---|---|---|
| 打标 | 无 `hivm.multi_buffer` | 先查 `enable-auto-multi-buffer` 与 mark 触发条件 |
| 地址 | `pointer_cast(A, B)` 双参不存在 | UB 容量溢出 → 生命周期互补缓冲同址复用；计划失败 → AIV 摘标记退化 |
| 轮换 | 无 `arith.select` 地址/ID 轮换链 | `hivm-enable-multi-buffer` 无合法父循环 → 轮换不生效 |

---

## 表 B：CV pipelining（cv-pipelining pass，跨核掩盖）

| Triton 入口 | bishengir flag | 默认 | 影响的 pass | IR 表征 / grep 签名 | 典型失效模式 |
|---|---|---|---|---|---|
| `enable_dynamic_cv_pipeline=<bool>`（910_95 临时开关） | ttir pass `add_dynamic_cv_pipeline`（非 bishengir flag） | 未提供时取 `compile_on_910_95`；SSBUFFER 探测失败回落 False | `triton_ascend.dynamic_cv_pipeline.rc` 探测 + ttir pass | `set_workspace_multibuffer=0`（开启动态 CV 时强制清零） | 探测 rc 非 0 → 回落静态路径 |
| `buf_slot_num_of_veccore=<int>` | 同上 pass 参数 | — | `add_dynamic_cv_pipeline` | — | V 侧槽位数不足 → 跨核同步粒度粗 |
| `buf_slot_num_of_crosscore=<int>` | 同上 pass 参数 | — | `add_dynamic_cv_pipeline` | — | 跨核缓冲份数不足 → C/V 互等 |
| `buf_slot_num_of_gm=<int>` | 同上 pass 参数 | — | `add_dynamic_cv_pipeline` | — | GM 侧槽位不足 |
| `enable_preload=<bool>` | `--enable-preload=<bool>` | 关 | cv-pipelining（skew/preload 模式） | 对应 `--set-cv-pipeline-mode=skew` 形态 | 关 = 标准 unroll 模式；依赖链长的 kernel 无 skew 时首迭代延迟暴露 |
| —（bishengir 直配） | `--set-cv-pipeline-mode=<off\|unroll\|skew\|dynamic>` | unroll | cv-pipelining | — | `off` = CV 流水完全关闭；`dynamic` 开发中 |
| `enable_hivm_auto_cv_balance=<bool>` | `--enable-hivm-auto-cv-balance=<bool>` | 关 | cv-pipelining（均衡） | — | C/V 工作量失衡时无均衡 → 快核等慢核 |
| `enable_mixed_cv=<bool>` | —（内部路径选择） | — | mix kernel  lowering | — | aiv/aic 路径选择错误时 CV 不重叠 |
| `tile_mix_cube_loop` / `tile_mix_vector_loop` | `--tile-mix-cube-loop` / `--tile-mix-vector-loop` | — | mix kernel 循环分块 | — | 分块不合理 → C/V tile 粒度不匹配 |

---

## 表 C：同步求解（graph-sync-solver → set/wait_flag 着色）

| Triton 入口 | bishengir flag | 默认 | 影响的 pass | IR 表征 / grep 签名 | 典型失效模式 |
|---|---|---|---|---|---|
| `sync_solver=<bool>` | `--enable-hivm-graph-sync-solver=<bool>` | 关（走 inject-sync） | `hivm-graph-sync-solver` | `hivm.hir.set_flag/wait_flag` + EVENT_ID | 关 = 粗粒度 inject-sync，多缓冲在飞也可能被同键边串行化 |
| — | `--enable-hivm-cross-core-gss=<bool>` / `--enable-hivm-delayed-cross-core-gss=<bool>` | 关 | 跨核 sync solver | 跨核 wait_flag | 跨核依赖边拿不到多 ID → 跨迭代串行 |
| `unit_flag=<bool>` | `--enable-hivm-unit-flag-sync=<bool>` | 关 | sync lowering | 旗语宽度 | 资源冲突高（ResourceConflictRatio 高）时查此 |
| `inject_barrier_all=<bool>` | `--enable-hivm-inject-barrier-all-sync=<bool>` | 关 | inject-sync | 全核 barrier | 着色失败兜底形态：出现 barrier-all = EVENT_ID 着色失败证据 |
| `inject_block_all=<bool>` | `--enable-hivm-inject-block-all-sync=<bool>` | 关 | inject-block-sync | block 级全同步 | 同上，block 粒度 |
| `disable_auto_inject_block_sync=<bool>` | `--disable-auto-inject-block-sync=<bool>` | 关 | inject-block-sync | — | 误开 → block 间同步缺失（正确性风险） |

**EVENT_ID 判读**（详见 `dual-pipeline-judgment.md`）：`wait_flag` 的 ID 为**常量** → 同键边恒定 ID → 同代串行；为 **`%变量`** → 按迭代着色，多缓冲可轮换。着色失败 → 退化为 barrier-all。

---

## 表 D：其他影响流水结构的相关选项

| Triton 入口 | bishengir flag | 默认 | 影响 | 典型失效模式 |
|---|---|---|---|---|
| `superblock_factor=<int>`（2 的幂） | `--super-block-factor=<uint>` | 1（无 super-block） | super-block 调度 | 多 kernel 融合粒度 |
| `plan_memory_strategy=<default\|largest-first>` | `--plan-memory-strategy=<default\|largest-first>` | default | `hivm-plan-memory` 分配顺序 | 大 buffer 后分配 → 容量碎片化 → 同址复用退化 |
| `enable_ubuf_saving=<bool>` | `--enable-ubuf-saving=<bool>` | 关 | UB 节省模式 | 开 → buffer 复用激进，可能牺牲多缓冲份数 |
| `disable_tightly_coupled_buffer_reuse=<bool>` | `--disable-tightly-coupled-buffer-reuse=<bool>` | 关 | TCB 复用 | TCB（L1/L0C 紧耦合）复用与多缓冲冲突时查 |
| `num_warps=<int>` | `--num-warps=<int>` | 32 | 发射配置 | warp 数与 tile 不匹配 → 发射域（SCALAR）占比升高 |
| `enable_flatten` | `--enable-flatten=<bool>` | 关 | flatten pass | 嵌套循环未展平 → 内层流水不形成 |
| `enable_auto_bind_sub_block` / `skip_hivm_bind_sub_block_pass` | — | — | bind-sub-block | 子块绑定失败 → blockify 循环结构异常 |

---

## 症状索引（IR / trace 症状 → 先查选项）

| 症状（IR 或 trace 证据） | 定位关卡 | 首查选项 |
|---|---|---|
| 无 `annotation.mark {hivm.multi_buffer}` | mark（表 A） | `enable-auto-multi-buffer`（默认 false 陷阱）；alloc 是否在循环内；copy 是否 GM↔GM |
| 有 mark 但 `pointer_cast` 单参 / 全同址 | plan-memory（表 A） | `multibuffer_mode` 各层 N；UB 容量（`enable_ubuf_saving` 抢占）；`plan_memory_strategy` |
| `pointer_cast(A,B)` 双参存在但无 `arith.select` 轮换链 | enable-multi-buffer（表 A） | 父循环是否 `scf.for`；`multibuffer_mode` 对应层 N≥2 |
| mark 深度 N=2 但生产-消费延迟链长 | mark 深度（表 A） | `multibuffer_mode=[(ub,3),...]` 加深对应层 |
| GM workspace 跨迭代串行 | workspace（表 A） | `set_workspace_multibuffer` |
| UB buffer 无 mark、其余层正常 | mark gate（表 A） | `--disable-multi-buffer-on-ub`（bishengir 直配） |
| CV 核间无重叠 / 互等 | cv-pipelining（表 B） | `enable_dynamic_cv_pipeline`（910_95）；`buf_slot_num_of_*`；`enable_preload`（skew） |
| C/V 工作量失衡、快核等慢核 | cv 均衡（表 B） | `enable_hivm_auto_cv_balance` |
| `wait_flag` ID 为常量 | sync 着色（表 C） | `sync_solver`（graph-sync-solver）；跨核查 `hivm-cross-core-gss` |
| 出现 barrier-all | sync 兜底（表 C） | EVENT_ID 着色失败证据 → 《编译器需求单》，非用户侧可修 |
| ResourceConflictRatio 高 | sync 粒度（表 C） | `unit_flag` |
| 嵌套循环内层不流水 | 循环结构（表 D） | `enable_flatten`；`auto_blockify_size`（函数属性，pass 内不可配） |

---

## 使用约束

1. **版本锚定**：上表默认值基于 CANN 9.2.0 / triton_ascend 3.6.0+dev20261013；跨版本判读旧产物前先以本机 `--help` 复核。
2. **判读入口优先级**：Triton 链路产物以 `NPUOptions` 字段为准（决定实际下发的 bishengir flag）；直接重放 bishengir-compile 时以 flag 为准。两者不一致（如 deprecated 字段残留）时按 deprecated 注记换算。
3. **DEPRECATED 字段**：`limit_auto_multi_buffer_*` 三件套在 BiShengIR 1.4.0 移除，历史报告/缓存中遇到时换算为 `multibuffer_mode` 等价表达，禁止照搬旧值重放。
4. **验证手段**：选项改动是否真实生效，用 `scripts/profiling.py ir diff-pass <kernel.ttadapter> <pass名>` 做 pass 级前后 IR diff，禁止凭选项名推断生效。

## A3/A5 差异附录（掩盖归因必读）

**默认形态差异**（判读「掩盖未形成」前先核对默认预期，默认预期内不成立 ≠ 编译器异常）：

| 层级 | A3（membase，910B/9372） | A5（RegBase，950） | 归因含义 |
|---|---|---|---|
| gm | 4 | 2 | 两侧默认均开 |
| l1 | 2 | 2 | 两侧默认均开 |
| l0c | **1** | **1** | 两侧默认均关——FIXP↔CUBE 串行是**预期默认形态**，首查 `[(l0c,2)]` 而非编译器缺陷 |
| ub | **1** | **2** | A3 上 V 侧默认不形成；A5 上默认形成，未形成即异常 → 直接 IR 取证 |

**操作纪律**：

1. 归因任何层级前，必须先确认 `multibuffer_mode` **实际下发值**（读编译缓存的 options 记录，`scripts/profiling.py ir variants` 辅助），禁止凭默认表推断——默认表只定「预期」，实际值才是「事实」。
2. A3 上 V 侧掩盖失效的处置顺序：核实下发值 → 若 ub=1 则首查配置加深 `[(ub,2)]` → 加深后仍失效才进 IR 取证。
3. A5 的 VECTOR 在 trace 中按寄存器维度拆分为多个 pipe，掩盖分析前须经 pipe 归一化合并（`profiling.py trace analyze` 内建，见脚本 `--pipe-map`）。
