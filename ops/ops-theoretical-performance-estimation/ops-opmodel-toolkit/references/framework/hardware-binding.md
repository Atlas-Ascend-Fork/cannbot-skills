# 硬件与成本输入

使用 `operator.yaml:hardware` 选择安装包中的 profile，或将 YAML 复制到用户项目后修改。
导出及覆盖命令见[硬件配置](../hardware.md)。不同模型入口对 `--hardware` 的支持不同，
以[CLI](../cli.md)和调用帮助为准。独立评估的 `resolve_eval_hardware` 选择规则见
[硬件选择](../hardware.md#选择评估配置)；接续已有搜索或对照实验时继承既定配置。

## 输入含义

- 时钟用于周期与时间的换算；容量、核数和 AIV 配比必须对应目标 profile。
- 搬运路由使用 `src/dst/pipe/bw`，可选 `bw_tiers`；单位按 profile 约定填写。
- `t_up/t_down` 和 `compute.cube.overhead` 是不接受的旧字段，应删除键而非设为零。
  移除该键不表示启动、接收或完成延迟全部为零；以实际公开配置与输出为准。
- 张量 dtype、形状、实际搬运量和缓冲区容量由模型声明，不能靠修改带宽掩盖数量错误。
- 已预切分到单 AIV 的工作量使用相应的 `aiv_presplit` 声明，避免重复分摊。
- `pipeline_execution` 等可选配置只用于版本支持的模型组合；配置值须有来源和适用范围。

没有独立依据时保留现有 profile，并在结果中注明假设。合成配置、理论参数、
拟合参数和设备规格分别记录；增加一个参数不证明该硬件行为已被测量。

## 输出和限制

记录本次有效 profile、版本/摘要、时钟、覆盖项及成本来源，核对结果中的身份。
硬件变更后重跑基线与候选，不混用旧评分。
显式选择 L2 档位表示输入假设，不能单独证明设备缓存命中。
容量检查通过不替代实际编译布局或设备运行验证。细化配置的路由覆盖、简化项与
物理绑定逐项记录，文件存在不证明整个模型已校准。FP32 输入的计算口径见
[计算 dtype](../hardware.md#计算-dtype)，不要从累加器 dtype 推断输入计算速率。

实现搜索固定硬件服务率、物理容量与队列深度；软件 buffer、分块、phase 和合法
发射选择属于用户实现维度。`joint_search` 拒绝候选构造器改变硬件内容。排队等待
不作为带宽、硬件延迟或统一惩罚回填；模型不能区分的机制保留限制并按需复核。

## 950 系列的流水配置迁移

硬件 YAML 用四个顶层字段分别选择搬运流水的执行合同。各字段均可写 `{family: ascend_950}`。按模型实际使用的路由和后端选择。

| 字段 | 路由与作用 | 迁移时核对 |
| --- | --- | --- |
| `mte1_profile` | L1 → L0A/L0B，描述接收、载荷及完成 | 对应的本地执行合同 |
| `mte2_profile` | GM → L1/UB，选择读取供给 | 原读侧 `read_profile` 的层级和激活上下文 |
| `mte3_profile` | UB → L1/GM，选择本地执行与写供给 | 原 `write_profile` 中属于 UB 路径的设置，分别核对 `local_execution`、`activation` |
| `fixpipe_profile` | L0C → L1/UB/GM，选择 FIX 执行及适用的写供给 | L0C 写出及类型转换的计费 |

旧的 `read_profile`、`write_profile` 和 `pipeline_execution.profile` 出现时加载器会报错。迁移旧的组合预设时按每条路由恢复原先启用的合同。MTE2 与 MTE3 的 `activation` 可取 `default/physical/explicit`；MTE1 和 FIX 声明即启用。逐路径保存实际生效设置和供给来源。
