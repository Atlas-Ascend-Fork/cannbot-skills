# 场景模型与选择规则

> **层级**：通用知识层（generic/），语言中立。范式入口与语言路由见 [../patterns.md](../patterns.md)；能力依赖以 [capability-contract.md](capability-contract.md) 的谓词表达，不出现语言 API。

## 1 坐标系与术语

### 1.1 输出视角约定

- Tiling 沿**输出轴**切分，for 循环以**输出坐标**驱动
- 搬入（GM→UB）：输出轴 → 输入轴映射决定源侧地址推进，映射不连续时源侧存在跳变
- 搬出（UB→GM）：输出视角下必然连续写入，尾轴对齐即可单次搬出

### 1.2 坐标映射与映射表

每个输出元素由坐标公式决定来源：

```
output[o0][o1]...[oN-1] = input[f0(o0)][f1(o1)]...[fN-1(oN-1)]
```

推导方法：列出**输出轴 → 输入轴映射表**，对每对 (输出轴 o_k, 对应输入轴 i_j) 给出：

- **ΔinOffset（+1）**：输出轴 o_k 步进 1 时输入 GM 地址的变化量（源侧步距），由输入 stride 与映射公式导出
- **ΔoutOffset（+1）**：输出轴 o_k 步进 1 时输出 GM 地址的变化量（目的侧步距），即 outStride[k]

映射表是后续伪码与搬运参数表的唯一依据；不同场景的差异全部体现在 ΔinOffset 的取值规律上（见 §2 场景特征表）。

### 1.3 物理轴与逻辑轴

- **物理轴**：tensor 的实际 shape 维度
- **逻辑轴**：物理轴经 reshape 展开（`%`/`/` 分解）后的语义维度；一根物理轴可拆为多根逻辑轴（各逻辑轴步距 sI 不同），多根物理轴也可合并
- 转置场景每根物理轴只有 1 根逻辑轴；含隐藏 reshape 的场景一根物理轴拆为多根逻辑轴，搬运参数表按**逻辑轴**的步距排序（见 [logical-axis.md](logical-axis.md)）

### 1.4 切分词汇

| 词汇 | 含义 |
|------|------|
| ubAxis | 切分轴（沿输出轴选择） |
| ubFactor | 切分轴上每 block 的搬运长度 |
| `o.o` / `o.i` | 切分轴的外层块号 / 内层块号；末块 `min(ubFactor, dimSize − o.o × ubFactor)` |
| 主块 / 尾块 | 内层块数满 ubFactor 的块 / 末尾不足 ubFactor 的块（整除时无尾块） |

### 1.5 搬入路径代号

本范式用两条搬入路径代号表述选择规则与推导框架（**硬件搬运机制类别，非语言 API 名**；各语言的 API 实体映射由命中语言的 capability-mapping 提供）：

| 代号 | 机制 | 能力前提（谓词） |
|------|------|----------------|
| **DMA** | 栈式块搬运：连续块 + 间隙参数化，栈位分层填参 | `CAP_BLOCK_GAP_TRANSFER` |
| **NDDMA** | 多维步距搬运：多维 stride 单次调用完成跨步/重复/转置 | `CAP_MULTIDIM_TRANSFER`、`CAP_ZERO_STRIDE_REREAD`（广播随路） |

### 1.6 模板选择键

模板选择键由两部分组成，各语言据此分发 Kernel 模板：

- **CopyMode**：DMA / NDDMA（§2 路径闸门判定）
- **ubAxesInBlock**：UB block 内需要处理的物理轴数量 = `合轴后 rank − ubAxis`

## 2 模板分类与选择规则

### 2.1 四类场景模板

| 模板 | 坐标映射特征 | 典型算子 | 场景模型 |
|------|------------|---------|---------|
| 转置 transpose | 输出轴顺序 ≠ 输入轴顺序，轴尺寸不变 | Transpose, Permute | [transpose.md](transpose.md) |
| 切片 slice | 输出轴 = 输入轴的子范围（begin/end/stride） | Slice, StridedSlice, Crop | [slice.md](slice.md) |
| 广播 broadcast | 输入某轴 = 1 输出 > 1（广播）；或某轴 = K 输出 = K×R（复制） | Broadcast, ExpandDims | [broadcast.md](broadcast.md) |
| 隐藏 reshape logical-axis | 物理轴折叠多个语义维度（`%`/`/`），一根物理轴拆为多根逻辑轴 | BatchToSpace, SpaceToBatch, SpaceToDepth, DepthToSpace | [logical-axis.md](logical-axis.md) |

每个模板内部再按路径闸门分 DMA / NDDMA 两路推导；模板选择与各模板数据流骨架以本节为准。

### 2.2 路径闸门

三道闸门逐次判定：**适用性 → DMA → NDDMA**。适用性前置判定（含计算语义 / 多 tensor / 四种语义白名单）在范式入口 [../patterns.md](../patterns.md) §场景判定完成；进入本节后按两道闸门选路：

```
闸门 1（DMA）：
条件：输入可拆为连续块 + 固定间隙搬入？
  ├─ 是 → DMA
  └─ 否 → 继续

闸门 2（NDDMA）：
条件：Broadcast（inShape[i]==1 && outShape[i]>1）
      / 尾轴跳读（最内层 stride>1）
      / 尾轴转置（输出尾轴≠输入尾轴）？
  ├─ 是 → NDDMA
  └─ 否 → 继续（UB 转换预留路径，见 §2.3）
```

规则：

- **同一算子不同参数可能走不同分支**。format 影响尾轴判定。
- 前提能力以谓词表达：闸门 1 需 `CAP_BLOCK_GAP_TRANSFER`，闸门 2 需 `CAP_MULTIDIM_TRANSFER`；真值见命中语言的 capability-mapping。前提不满足时报告能力缺口，不默认换路。

### 2.3 UB 转换（预留，当前不路由）

CopyIn→UB→UB 重排→CopyOut 的四段路径，适用于 stride 不均匀 / index table 场景。当前决策树不路由到此路径；预留描述见 [tiling.md](tiling.md) §8。

### 2.4 场景组合

同一算子可能同时命中多个场景（如带切片的转置）。按场景组合处理：每个场景独立推导搬运参数表后合并，重叠轴以坐标映射公式统一核对。

## 3 数据流骨架

所有路径共享同一条数据流：

```
GM ──CopyIn（DMA 或 NDDMA）──► UB（ping-pong 双缓冲）──CopyOut（统一块搬运）──► GM
```

- **CopyIn / CopyOut 分工**：CopyIn 按路径选择引擎；CopyOut 统一块搬运（`MULTIDIM_TRANSFER_DIRECTION` 谓词限制多维搬运方向，见 [capability-contract.md](capability-contract.md)）
- **每 block 流程**：`blockIdx` → 各轴输出起始坐标（外层/切分轴由 `blockIdx × perCoreCount` 反推，内层为 0）→ 经算子坐标映射公式直接算出 `inOffset` → 算 `outOffset` → 按参数表填搬入参数 → 搬出
- **缓冲**：单块 UB buffer 开 ping-pong 双缓冲，预算见 [tiling.md](tiling.md) §5

## 4 通用切分分析框架

四个场景模板的切分分析共用同一 Step 框架；每个模板文档内按此框架逐 ubAxis 展开。

### 4.1 Step 框架

对每个候选 ubAxis（从最内轴到最外轴）：

- **Step 1：确定 UB 内轴**——列出该 ubAxis 下 UB block 内包含的输出轴（切分轴内层块 + 全部更内层轴），对照 `TRANSFER_STACK_LEVELS` / `TRANSFER_MAX_DIMS` 谓词给出入栈轴数（如 `入栈 2/4`）
- **Step 2：伪码**——从该场景完整循环伪码展开，标注切分位置（`o.o`/`o.i`、主块/尾块分支）；在 `═══ DMA 指令上限 ═══`（或 `═══ NDDMA 指令上限 ═══`）marker 下方放入栈轴驱动的循环
- **Step 3：栈位排列**——UB 内轴按 **ΔinOffset 从小到大**排列，位置 0 为最内层；填栈位表（迭代数、源侧步距 ΔinOffset、目的侧步距 ΔoutOffset），再按命中语言适配层的参数映射规则换算为指令参数

**伪码要求**：每个 ubAxis 的 Step 2 必须填写完整伪码（从该场景完整循环展开，标注切分位置）。marker 下方（含最内层）的循环层数 = 搬运参数表容量（硬件固定，`TRANSFER_STACK_LEVELS` / `TRANSFER_MAX_DIMS` 谓词，不随 ubAxis 变化）；超出栈容量的轴用 for 循环驱动。

### 4.2 切分模式

切分轴按 `o.o`（外层块）/ `o.i`（内层块）拆分，末块 `min(ubFactor, dimSize − o.o × ubFactor)`。**inOffset / outOffset 公式与完整循环完全相同，不随切分变化**。

### 4.3 参数表推导约定

- 栈位排列：UB 内轴按 ΔinOffset 升序入栈，位置 0 为最内层
- 对齐修正：记 `alignedBL = CeilAlign(blockLen, ALIGN_GRANULARITY)`、`outBlocks[k] = ΔoutOffset[k] / (blockLen / sizeof(T))`；目的侧步距的物理换算依赖 `ALIGN_GRANULARITY` 谓词
- 指令字段的填法（各栈位对应哪个参数、单位、间隙 vs 完整跨度）由命中语言适配层的参数映射规则给出，通用层不定义

### 4.4 CopyOut 判定

- UB 排列 = 输出顺序 → 单次连续写出
- UB 排列 ≠ 输出顺序 → 搬出需带源侧步距消除间隙（仅写有效数据，不能把对齐填充写出）

### 4.5 分支降级规则

- **栈容量降级**：UB 内逻辑轴数超出 `TRANSFER_STACK_LEVELS` / `TRANSFER_MAX_DIMS` → 超出部分改为 for 循环驱动（维度限制，正常设计）
- **分支数降级**：某切分场景的分支数（由裁剪、偏移回绕、整除性产生的 First/Middle/Last 分段组合）> 4 时，仅该场景降级为 for 循环驱动（参数表减少一层），其他场景仍按分支写伪码

### 4.6 验证

伪码 Python 验证：将每个 ubAxis 的伪码转为 Python，用 ≥5 组不同参数（覆盖不同切分因子、裁剪/偏移、块大小、场景分支）执行，验证所有 (inOffset, outOffset) 与参考坐标映射一致。

## 5 能力边界

通用层算法依赖的能力全部收敛为 [capability-contract.md](capability-contract.md) 的谓词：片上容量（`ONCHIP_TOTAL_BYTES`）、单块搬运上限（`TRANSFER_MAX_BLOCK_BYTES`）、cache line（`CACHE_LINE_BYTES`）、对齐粒度（`ALIGN_GRANULARITY`）、栈容量（`TRANSFER_STACK_LEVELS` / `TRANSFER_MAX_DIMS`）、搬入能力（`CAP_BLOCK_GAP_TRANSFER` / `CAP_MULTIDIM_TRANSFER` / `CAP_ZERO_STRIDE_REREAD`）、多维搬运方向（`MULTIDIM_TRANSFER_DIRECTION`）。真值见命中语言的 capability-mapping；真值缺失或冲突时报告能力缺口，不默认换路。
