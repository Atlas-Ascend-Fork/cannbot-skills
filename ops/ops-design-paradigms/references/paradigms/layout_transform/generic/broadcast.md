# 广播场景模型

> **层级**：通用知识层（generic/），语言中立。模板分类与路径闸门见 [scene.md](scene.md) §2；通用切分分析框架见 [scene.md](scene.md) §4；栈位 → 指令参数换算由命中语言适配层给出（AscendC 见 [../adapters/ascendc/templates/broadcast/kernel.md](../adapters/ascendc/templates/broadcast/kernel.md)）。能力量以 [capability-contract.md](capability-contract.md) 谓词表达。
>
> **坐标映射特征**：复制（输入某轴 = K > 1，输出 = K×R）；广播（输入某轴 = 1，输出 > 1）。典型算子：Broadcast、ExpandDims。

## 1 场景定义与路径分流

| 分支 | 公式 | 条件 | 路径 |
|------|------|------|------|
| 复制 | `output[...][o_ax][...] = input[...][o_ax / R][...]`（R 为重复次数） | 非广播轴的重复/复制 | DMA |
| 广播 | `output[...][o_ax][...] = input[...][0][...]` | `inShape[ax] == 1 && outShape[ax] > 1` | NDDMA |

- **复制轴 ΔinOffset**：一个重复周期内 = 0，跨周期 = inStride[ax]
- **广播轴 ΔinOffset**：恒 = 0（始终读输入第 0 个元素）→ 输入不前进，需路径支持源侧步距 0 回退重读（谓词 `CAP_ZERO_STRIDE_REREAD`）

路径能力前提：DMA 需 `CAP_BLOCK_GAP_TRANSFER`，NDDMA 需 `CAP_MULTIDIM_TRANSFER` + `CAP_ZERO_STRIDE_REREAD`。

## 2 DMA 路（复制）：完整推导示例

以 `(A, B, C, D, E) → (A, B, C, D, E×2)`（尾轴复制 R=2）为例。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[o0][o1][o2][o3][o4 / 2]`

**输出轴 → 输入轴映射表**：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i0 | inStride[0] = B×C×D×E | outStride[0] = B×C×D×E×2 |
| o1 | i1 | inStride[1] = C×D×E | outStride[1] = C×D×E×2 |
| o2 | i2 | inStride[2] = D×E | outStride[2] = D×E×2 |
| o3 | i3 | inStride[3] = E | outStride[3] = E×2 |
| o4 | i4（复制） | 周期内 0，跨周期 1 | outStride[4] = 1 |

> o4 +1 → o4/2 不一定变化：o4=0→0, o4=1→0, o4=2→1, o4=3→1。每 R=2 个输出元素读同一个输入元素。

**完整循环与偏移公式**：

```
for o0 in range(A):
  // ═══ DMA 指令上限 ═══
  for o1 in range(B):
    for o2 in range(C):
      for o3 in range(D):
        for o4 in range(E×2):
          inOffset  = o0×B×C×D×E + o1×C×D×E + o2×D×E + o3×E + o4 / 2
          outOffset = o0×B×C×D×E×2 + o1×C×D×E×2 + o2×D×E×2 + o3×E×2 + o4
```

> 设计产出约束：实际设计文档必须从本算子自身的复制轴位置和重复次数出发推导同等完整的映射表（含 ΔinOffset 周期内/跨周期值）与嵌套循环伪码，禁止以"同示例"省略（见 [../adapters/ascendc/design-spec.md](../adapters/ascendc/design-spec.md)）。

## 3 DMA 路：每个 ubAxis 的切分分析

切分模式与主块/尾块规则见 [scene.md](scene.md) §4.2，inOffset / outOffset 公式与完整循环完全相同，不随切分变化。复制轴按 ΔinOffset 排列时取周期内值 0（排最内层）。

### 3.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4.i | 末块 `min(ubFactor, E×2 − o4.o × ubFactor)` | 1（跨周期）/ 0（周期内） | 1 |

### 3.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E×2 | 1 / 0（周期内） | 1 |
| 1 | o3.i | 末块 `min(ubFactor, D − o3.o × ubFactor)` | E | E×2 |

### 3.3 ubAxis = 2

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E×2 | 1 / 0（周期内） | 1 |
| 1 | o2.i | 末块 `min(ubFactor, C − o2.o × ubFactor)` | D×E | D×E×2 |
| 2 | o3 | D | E | E×2 |

### 3.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_STACK_LEVELS`（栈满）。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E×2 | 1 / 0（周期内） | 1 |
| 1 | o3 | D | E | E×2 |
| 2 | o2 | C | D×E | D×E×2 |
| 3 | o1.i | 末块 `min(ubFactor, B − o1.o × ubFactor)` | C×D×E | C×D×E×2 |

### 3.5 ubAxis = 0（栈容量降级示例）

- **Step 1**：UB 内 5 轴，超出 `TRANSFER_STACK_LEVELS` → o0.i 改为 for 循环驱动（[scene.md](scene.md) §4.5），剩余 4 轴入栈。
- **Step 2**：切分伪码（从完整循环展开，降级后切分轴循环移到 marker 上方）：

```
for o0.o in range(ceil(A / ubFactor)):        // ← 切分轴 ubAxis=0
  if (o0.o < A / ubFactor):                   // 主块
    for o0.i in range(ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(B):
        for o2 in range(C):
          for o3 in range(D):
            for o4 in range(E×2):
              inOffset  = (o0.o × ubFactor + o0.i)×B×C×D×E + o1×C×D×E + o2×D×E + o3×E + o4 / 2
              outOffset = (o0.o × ubFactor + o0.i)×B×C×D×E×2 + o1×C×D×E×2 + o2×D×E×2 + o3×E×2 + o4
  else:                                        // 尾块：A % ubFactor，整除时无尾块
    for o0.i in range(A - o0.o * ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(B):
        for o2 in range(C):
          for o3 in range(D):
            for o4 in range(E×2):
              inOffset  = (o0.o × ubFactor + o0.i)×B×C×D×E + o1×C×D×E + o2×D×E + o3×E + o4 / 2
              outOffset = (o0.o × ubFactor + o0.i)×B×C×D×E×2 + o1×C×D×E×2 + o2×D×E×2 + o3×E×2 + o4
```

- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E×2 | 1 / 0（周期内） | 1 |
| 1 | o3 | D | E | E×2 |
| 2 | o2 | C | D×E | D×E×2 |
| 3 | o1 | B | C×D×E | C×D×E×2 |

## 4 NDDMA 路（广播）：完整推导示例

以 `(1, A, 1, B, C) → (N, A, M, B, C)` 为例。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[0][o1][0][o3][o4]`

**输出轴 → 输入轴映射表**：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i0（广播） | 0（inShape[0]=1） | outStride[0] = A×M×B×C |
| o1 | i1 | inStride[1] = B×C | outStride[1] = M×B×C |
| o2 | i2（广播） | 0（inShape[2]=1） | outStride[2] = B×C |
| o3 | i3 | inStride[3] = C | outStride[3] = C |
| o4 | i4 | inStride[4] = 1 | outStride[4] = 1 |

**完整循环与偏移公式**：

```
// ═══ NDDMA 指令上限 ═══
for o0 in range(N):
  for o1 in range(A):
    for o2 in range(M):
      for o3 in range(B):
        for o4 in range(C):
          inOffset  = 0×A×1×B×C + o1×1×B×C + 0×B×C + o3×C + o4
          outOffset = o0×A×M×B×C + o1×M×B×C + o2×B×C + o3×C + o4
```

> 设计产出约束：实际设计文档必须从本算子自身的广播轴位置和 shape 出发推导同等完整的映射表、嵌套循环伪码与维度排列（含广播轴源侧步距 0），禁止以"同示例"省略。

## 5 NDDMA 路：每个 ubAxis 的切分分析

广播轴 ΔinOffset=0，按 ΔinOffset 排列时排最内层（位置 0），实现回退重读。入栈上限 `TRANSFER_MAX_DIMS`。

### 5.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4.i | 1 | 1 | 末块 `min(ubFactor, C − o4.o × ubFactor)` |

### 5.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 1 | 1 | C |
| 1 | o3.i | C | C | 末块 `min(ubFactor, B − o3.o × ubFactor)` |

### 5.3 ubAxis = 2（切广播轴）

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_MAX_DIMS`。o2 为广播轴。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 1 | 1 | C |
| 1 | o3 | C | C | B |
| 2 | o2.i（广播） | 0 | B×C | 末块 `min(ubFactor, M − o2.o × ubFactor)` |

### 5.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_MAX_DIMS`。o2 为广播轴。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 1 | 1 | C |
| 1 | o3 | C | C | B |
| 2 | o2（广播） | 0 | B×C | M |
| 3 | o1.i | B×C | M×B×C | 末块 `min(ubFactor, A − o1.o × ubFactor)` |

### 5.5 ubAxis = 0（切广播轴）

- **Step 1**：UB 内 5 轴，入栈 5/`TRANSFER_MAX_DIMS`（刚好入栈）。o0、o2 为广播轴。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 1 | 1 | C |
| 1 | o3 | C | C | B |
| 2 | o2（广播） | 0 | B×C | M |
| 3 | o1 | B×C | M×B×C | A |
| 4 | o0.i（广播） | 0 | A×M×B×C | 末块 `min(ubFactor, N − o0.o × ubFactor)` |

## 6 验证

伪码 Python 验证：将每个 ubAxis 的伪码转为 Python，用 ≥5 组不同参数执行，验证所有 (inOffset, outOffset) 与参考坐标映射一致（[scene.md](scene.md) §4.6）。
