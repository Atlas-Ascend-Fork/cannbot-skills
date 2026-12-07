# LayoutTransform 能力谓词契约

> **层级**：通用知识层（generic/），语言中立。
>
> 通用层文档中依赖硬件/语言能力的量，统一抽象为本文档的**能力谓词**；通用层只引用谓词名，不出现具体语言 API 与数值。每个语言适配层必须在其 `capability-mapping.md` 中对全部谓词给出真值与 API 实体对照；"待验证"项必须以假设 + 验证义务的形式输出。

## 1 使用规则

1. **通用层**：场景模型、切分分析与 Tiling 算法遇到能力依赖点时，引用本文档谓词名，不写具体数值或 API 名
2. **适配层**：`adapters/<lang>/capability-mapping.md` 逐项填写谓词真值与对应的 API 实体
3. **可填性检验**：新语言适配层必须能对每个谓词给出真值；填不出真值说明通用层抽象有缺陷，应修订抽象而非绕过
4. **冲突处理**：适配层真值与通用层假设冲突时（如某语言搬运不支持随路广播），以适配层真值为准，并在该能力点标注设计影响（如广播退化为 for 循环重读、路径闸门改判）

## 2 谓词定义表

| 谓词 | 类型 | 含义 | 影响的通用层知识点 |
|------|------|------|------------------|
| `ONCHIP_TOTAL_BYTES` | int | 片上存储总量（字节） | tiling §5 buffer 预算上限 |
| `TRANSFER_MAX_BLOCK_BYTES` | int | 单块搬运 buffer 字节上限 | tiling §5 bufferSize 取 min 的上限项；§6 切分 break 条件 |
| `CACHE_LINE_BYTES` | int | cache line 大小（字节） | tiling §6 startAxis 定位与最小切分因子 |
| `ALIGN_GRANULARITY` | bytes | 片上侧步距/占用的对齐粒度（字节） | scene §4.3 alignedBL 对齐修正、目的侧步距换算 |
| `TRANSFER_STACK_LEVELS` | int | 栈式块搬运（DMA）单次调用的栈位层数上限 | scene §4 Step 框架入栈轴数；§4.5 栈容量降级 |
| `TRANSFER_MAX_DIMS` | int | 多维步距搬运（NDDMA）单条指令的维数上限 | 转置/切片/广播 NDDMA 路入栈维数；§4.5 栈容量降级 |
| `CAP_BLOCK_GAP_TRANSFER` | bool | 搬入是否支持"连续块 + 源/目的侧间隙"参数化 | scene §2.2 闸门 1（DMA 路径可用性） |
| `CAP_MULTIDIM_TRANSFER` | bool | 搬入是否支持多维步距参数化（跨步/重复/转置随路完成） | scene §2.2 闸门 2（NDDMA 路径可用性） |
| `CAP_ZERO_STRIDE_REREAD` | bool | 源侧步距是否支持 0（回退重读，随路广播） | broadcast NDDMA 路广播轴实现 |
| `MULTIDIM_TRANSFER_DIRECTION` | desc | 多维步距搬运支持的数据通路方向 | scene §3 CopyIn/CopyOut 分工（搬出统一块搬运的依据） |

## 3 谓词使用示例

通用层 [scene.md](scene.md) §2.2 的写法：

> 闸门 1（DMA）前提：`CAP_BLOCK_GAP_TRANSFER`

适配层（如 AscendC）capability-mapping 的填值：

> `CAP_BLOCK_GAP_TRANSFER` = **true**（块搬运接口支持连续块长 + 源/目的侧间隙参数，配合循环模式两层硬件循环）

若某语言搬入只能整块连续拷贝（该谓词为 false），则闸门 1 判"否"，本范式场景需回退该语言的通用方法论，并在产出中报告能力缺口。
