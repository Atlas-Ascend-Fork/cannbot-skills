## IR 顶层通用原则

本文规定各级 IR 的通用写法。决策域、合法输入及验证范围由本级规则确定。⑤的入口与 kernel 组织见[无 VF 计算流规则](../ir-stages/ir_after_p0/RULE.md)。

## 以辅助最终的代码生成为核心目标

Python+numpy用于验证设计并辅助kernel代码生成。范式要求的搬运、计算、布局和状态必须真实表达，不能因numpy可省略或数学结果相同而简化。

## 融合优先

融合计算流、搬运排布、分支及复用可能不同于单一基础范式；差异须有来源和推导，并遵循本级偏离处理要求。

## 预处理元数据与原始张量

原始接口、形态映射及轴角色来源在IR头部声明。预处理元数据不代表tensor已物理转换；实际寻址、搬运及计算遵循本级规范和已定映射，检查层按数学DAG接口准备独立等值输入并核输出。

## 忠实转写原则

完整转写本级决策域内的范式动作，包括无算子专属计算但模板仍要求的阶段和依赖。硬件原语及具体指令参数可按本级规范注释；本级应执行的数值、索引、范围、排布及程序序不能由注释替代。

### 显式表达 CopyIn / CopyOut

- GM输入先经独立CopyIn语句进入UB，搬入变量使用`ub_`前缀；最终输出显式CopyOut到GM。
- GM数值仅在搬入语句读取，shape/ndim/dtype等元数据可直接访问；输出变量或地址只作搬出目的。
- 不将GM读取混入计算，不用隐式切片冒充CopyIn。结构核对看真实代码，API注释不作行为证据。

### 对齐 API 语义

一条计算语句对应一个API，按主技能的 `{abs_skill}/references/common/paradigm-api-inventory.md` 拆分多API的numpy表达式。逐条标注API名称、层级；搬运另注明广播、格式转换或CopyOut功能。

```python
ub_tile = copy_in_pad(...)                 # [API:DataCopyPad, 基础] CopyIn
ub_clear = clear_extension(ub_tile, ...)    # [API:ClearChunkExtensionVf, VF]
ub_acc = ub_clear.sum(axis=1)               # [API:ReduceSum, 高阶]
copy_out(out, ub_acc)                      # [API:DataCopyPad(CopyOut), 基础]
```

不能把上述流程缩为对有效切片直接sum，丢掉规定的搬入、清零或写回。

| 豁免 | 说明 |
|---|---|
| 标量计算、循环和控制流 | tile边界、索引、循环本身不要求标为vector API |
| check / golden / 自测 | 属验证代码，不受IR逐API表达约束 |
| buffer声明与初始化 | 按本级规范表达，不当作算子计算API |

### 物化/重算的 IR 体现

- 物化：一次产生，后续消费使用该结果，保持其存活至最后消费；不意味着必需新增独立物理槽位。
- 重算：每个消费点前重新从源计算，不跨消费点使用先前结果；不同产生实例之间不视为持续存活。
- 步骤5的判定及临时UB计数按 Fusion 插件的 `agents/design-template-spec/references/materialize-rule.md`。

### in-place 的 IR 体现

仅[ir-ascendc-inplace-basic-api.md](ir-ascendc-inplace-basic-api.md)明确支持的API允许原地操作，核具体约束。源和目的表达为同一UB值的更新，如`ub_acc = ub_acc + ub_tmp`；旧值的后续使用须与本级关系一致。

### 运行期多分支的逐分支完整性

- 从spec支持集与范式分支共同派生候选，区分循环、参数化动作和实际分支；被排除形态须有spec或范式依据，不收窄合法域。
- 对每个分支核对地址、搬运、计算/广播、清零、写回及本级负责的同步。布局或轴角色变化时重新核参数、索引、范围和操作，不能直接套用原分支语义。
- 范式给不同动作体时保留各自骨架；同一API仅参数变化时可共用参数化实现，但须验证每个分支的结果。步骤5矩阵按 Fusion 插件的 `agents/design-template-spec/references/branch-rule.md`。
- 各case地位相同，逐支核地址、搬运、计算/广播、清零、写回及本级负责的同步。布局或轴角色变化时重新核参数、索引、范围和操作，不能直接套用原分支语义。
- 若上游存在 PhasePlan（producer→barrier→consumer），IR 必须保留 phase 划分、`domain`、`partition`、`publish/consume` 与 `sync_after`；顺序模拟只用于 golden，不改变设备侧合同。
- `block_dim = max(|phase.domain|)`；`usedCoreNum` 只表示 producer 域核数，不能当作 `block_dim`。
- 顺序模拟可按 `for block_idx in range(block_dim)` 逐 phase 模拟，但必须保留 per-block 分区和 phase 边界；⛔ 不得把 per-block 循环改写成 block 0 顺序执行。
- barrier 为全启动核参与（含空核/尾核），次数一致；数据相关/动态同步按适用协议，不混入静态 phase 模型。

### 例子（正反对照）

| 动作 | 判定及依据 |
|---|---|
| 无spec或范式依据，以“合轴后恒为某pattern”删另一形态 | 错误：遗漏合法分支 |
| 布局翻转后仍使用原归约轴、广播轴或搬运范围 | 错误：复用的实际语义不适用 |
| 用numpy切片省略规定清零，或用顺序加代替二分缓存树 | 错误：数学相同不保证动作符合范式 |
| spec明确排除某维=1，省略该退化case | 合法：有上游依据 |
| 按VF级规范封装连续动作，具体寄存器指令尚未展开 | 合法：表达本级语义骨架，不遗漏本级必须执行的行为 |

## 自检

按本级spec及上述规则核完整IR，确认真实语义与API标注一致。
