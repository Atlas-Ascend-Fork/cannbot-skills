# UB buffer规范（Python + NumPy可执行形式）

本规范用于步骤7及后续IR中的具名物理UB分配、视图、DB和复用。完整规划与计数见 Fusion 插件的 `agents/design-buffer-planner/references/buffer-plan-rule.md`，完整物理IR/PhasePlan见[物理访问 IR 规则](RULE.md)与[CHECK](CHECK.md)。

## 具名物理buffer声明

顶层以唯一赋值声明`UB_BUFFERS`，每行代表一组容量相同、按同一规则使用的物理槽；整个kernel无UB时明确写字面量`UB_BUFFERS=[]`。保留如下字段并明确实际分配：

| 字段 | 含义 |
|---|---|
| `name` | `ub_`开头的组名；组本身不额外占一块存储 |
| `role` | 单角色用字符串；跨范式共享用非空字符串列表列全部范式角色，并在规划中合并约束 |
| `stages` | 非空字符串列表，列出本组实际使用的阶段；不由容量大小推定阶段 |
| `residency` | RESIDENT / STREAMING，按实际跨迭代/阶段存活、独占约束和已实现的载一次驻留判定 |
| `resident_scope` | 驻留或独占的真实循环/阶段/Process范围；STREAMING写`None` |
| `db` | 本组物理槽份数，单缓冲为1、双缓冲为2；按实际来源确定 |
| `shape` / `dtype` | 单槽存储的符号上界和存储dtype；多种类型视图分别在绑定表注明 |
| `slots` | 长度为`db`的有序唯一槽名列表，每个名对应一次实际分配；组间不重复 |
| `capacity_bytes` | 单槽容量表达式，覆盖全部挂载值并满足当前范式的域内统一容量或具名资源要求；不含DB乘数 |
| `alignment` | 该组所需字节对齐的符号及来源 |

```python
UB_BUFFERS = [
    {"name": "ub_in", "role": "input", "stages": ["主阶段"],
     "residency": "STREAMING",
     "resident_scope": None, "db": 2,
     "shape": "input_slot_bytes", "dtype": "uint8",
     "slots": ["ub_in_0", "ub_in_1"],
     "capacity_bytes": "td.input_slot_bytes", "alignment": "platform.block_bytes"},
]
```

这是表达示例，阶段、角色、DB、容量及对齐按当前范式和实际IR选取；不由名称或其他模板示例补出特殊要求。`shape`/`capacity_bytes`中的表达式对应本文件实际计算，不通过任意`eval`或声明自身推定已实现。单dtype数组或按字节分配后创建类型视图均可，须核真实容量与布局。`capacity_bytes`按元素个数×类型位宽/8计算。4位类型（float4_e2m1/float4_e1m2/int4/uint4）位宽为4、两个值共用1字节（偶数位在低4bit），元素个数须为偶数。

## 实际分配与视图

普通Python分配函数接收物理槽名和本次容量，返回一个普通NumPy数组。例如：

```python
def _alloc_ub(name, capacity_bytes):
    return np.empty(capacity_bytes, dtype=np.uint8)

# Process内，具体容量由最终tiling计算：
# ub_in_0 = _alloc_ub("ub_in_0", td.input_slot_bytes)
```

槽名参数供分配取证，不以返回对象携带自造属性或数组子类。各物理槽独立分配一次；切片、reshape和dtype视图保留原存储身份，用真实共享内存和字节范围核验。逻辑变量的槽选择、字节偏移、shape、dtype、有效范围及生命周期写入`buffer_plan.md`绑定表，源码实际执行这些绑定。

分配域、适用条件和容量来源记录在 `buffer_plan.md`。单槽容量覆盖全部挂载值、适用分支、dtype 和对齐要求。范式要求域内统一容量时，各槽按同一上界分配。

多角色共用同一实际资源时只计一次。类型视图的字节范围不得超出实际存储；`astype` 或 `.copy()` 创建的独立数组不能作为同槽复用证据。

`UB_BUFFERS` 只包含物理 UB。不能仅因模拟单个 API 或寄存器临时值时创建了 NumPy 数组，就将它计入物理 UB。GM输入、输出、workspace及Host元数据单独表达。原地操作须有具体API许可，使用真实目的写入；单纯同名重新赋值不能证明原地址未变。

## DB轮换

按实际迭代序号选择对应独立槽并用于真实计算：

```python
# ub_in = (ub_in_0, ub_in_1)
# for chunk_idx in range(chunk_count):
#     db_idx = chunk_idx % 2
#     ub_x = ub_in[db_idx].view(input_dtype)[:valid_count]
#     copy_in(ub_x, source_chunk)
```

示例只说明槽选择。实际IR保留既定寻址、搬运与语义循环。DB主阶段内所有槽均预留；阶段外复用须符合范式及生命周期。声明、物理份数和实际轮换一致，不模拟硬件异步完成。

## 验证

步骤7按 Fusion 插件的 `agents/design-buffer-planner/references/validation.md` 核对算子特定的实际分配、别名、生命周期、DB、物理存活、最终字段及字节预算；公共结构校验（含 PhasePlan/每核 partition/GM handoff）按[ir_after_buffer CHECK](CHECK.md) C01–C07、C07b 与 stage `check_ir_after_buffer.py` 执行；C08/C09 由算子验证文件核验。错误复用和数值不变的错分配都须有检查；同槽合法别名保留正例。P₀/P₁不使用本声明补物理槽。

## 禁止清单

物理IR不得用假数组轨迹替代真实计算，不得把GM或寄存器数组列UB，不得用独立复制冒充复用。步骤7数值体不含Mutex、事件或屏障；真实硬件API不在Python中调用。
