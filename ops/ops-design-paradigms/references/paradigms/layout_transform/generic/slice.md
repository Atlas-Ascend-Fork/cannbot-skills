# 切片场景模型

> **层级**：通用知识层（generic/），语言中立。模板分类与路径闸门见 [scene.md](scene.md) §2；通用切分分析框架见 [scene.md](scene.md) §4；栈位 → 指令参数换算由命中语言适配层给出（AscendC 见 [../adapters/ascendc/templates/slice/kernel.md](../adapters/ascendc/templates/slice/kernel.md)）。能力量以 [capability-contract.md](capability-contract.md) 谓词表达。
>
> **坐标映射特征**：输出轴 = 输入轴的子范围（begin/end/stride）。典型算子：Slice、StridedSlice、Crop。

## 1 场景定义与路径分流

每轴切片参数 `begin[ax]`、`end[ax]`、`stride[ax]`，输出 shape `outShape[ax] = CeilDiv(end[ax] - begin[ax], stride[ax])`：

```
output[o0][o1]...[oN-1] = input[o0×s0+b0][o1×s1+b1]...[oN-1×sN-1+bN-1]
```

| 分支 | 条件 | 路径 | 原因 |
|------|------|------|------|
| 连续切片 | 尾轴 stride = 1 | DMA | 输入尾轴连续读取 |
| 跳读切片 | 尾轴 stride > 1 | NDDMA | 输入尾轴跳读 |

- **begin 偏移**在 inOffset 中一次性加入（只影响 inOffset 基地址），不影响步距与路径选择
- stride ≠ 1 的非尾轴：ΔinOffset = stride[ax] × inStride[ax]

路径能力前提：DMA 需 `CAP_BLOCK_GAP_TRANSFER`，NDDMA 需 `CAP_MULTIDIM_TRANSFER`。

## 2 DMA 路（连续切片）：完整推导示例

以 5D 连续多维切片为例：输入 `[A, B, C, D, E]`，输出 `[A', B', C', D', E']`，`begin = [b0, b1, b2, b3, b4]`，`stride = [1, 1, 1, 1, 1]`。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[o0+b0][o1+b1][o2+b2][o3+b3][o4+b4]`

**输出轴 → 输入轴映射表**：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i0 | inStride[0] = B×C×D×E | outStride[0] = B'×C'×D'×E' |
| o1 | i1 | inStride[1] = C×D×E | outStride[1] = C'×D'×E' |
| o2 | i2 | inStride[2] = D×E | outStride[2] = D'×E' |
| o3 | i3 | inStride[3] = E | outStride[3] = E' |
| o4 | i4 | inStride[4] = 1 | outStride[4] = 1 |

**完整循环与偏移公式**：

```
for o0 in range(A'):
  // ═══ DMA 指令上限 ═══
  for o1 in range(B'):
    for o2 in range(C'):
      for o3 in range(D'):
        for o4 in range(E'):
          inOffset  = (o0+b0)×B×C×D×E + (o1+b1)×C×D×E + (o2+b2)×D×E + (o3+b3)×E + (o4+b4)
          outOffset = o0×B'×C'×D'×E' + o1×C'×D'×E' + o2×D'×E' + o3×E' + o4
```

> 设计产出约束：实际设计文档必须从本算子自身的 begin/end/stride 和 shape 出发推导同等完整的映射表与嵌套循环伪码，禁止以"同示例"省略（见 [../adapters/ascendc/design-spec.md](../adapters/ascendc/design-spec.md)）。

## 3 DMA 路：每个 ubAxis 的切分分析

切分模式与主块/尾块规则见 [scene.md](scene.md) §4.2，inOffset / outOffset 公式与完整循环完全相同，不随切分变化。

### 3.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4.i | 末块 `min(ubFactor, E' − o4.o × ubFactor)` | 1 | 1 |

### 3.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E' | 1 | 1 |
| 1 | o3.i | 末块 `min(ubFactor, D' − o3.o × ubFactor)` | E | E' |

### 3.3 ubAxis = 2

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E' | 1 | 1 |
| 1 | o2.i | 末块 `min(ubFactor, C' − o2.o × ubFactor)` | D×E | D'×E' |
| 2 | o3 | D' | E | E' |

### 3.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_STACK_LEVELS`（栈满）。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E' | 1 | 1 |
| 1 | o3 | D' | E | E' |
| 2 | o2 | C' | D×E | D'×E' |
| 3 | o1.i | 末块 `min(ubFactor, B' − o1.o × ubFactor)` | C×D×E | C'×D'×E' |

### 3.5 ubAxis = 0（栈容量降级示例）

- **Step 1**：UB 内 5 轴，超出 `TRANSFER_STACK_LEVELS` → o0.i 改为 for 循环驱动（[scene.md](scene.md) §4.5），剩余 4 轴入栈。
- **Step 2**：切分伪码（从完整循环展开，降级后切分轴循环移到 marker 上方）：

```
for o0.o in range(ceil(A' / ubFactor)):        // ← 切分轴 ubAxis=0
  if (o0.o < A' / ubFactor):                   // 主块
    for o0.i in range(ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(B'):
        for o2 in range(C'):
          for o3 in range(D'):
            for o4 in range(E'):
              inOffset  = (o0.o × ubFactor + o0.i + b0)×B×C×D×E + (o1+b1)×C×D×E + (o2+b2)×D×E + (o3+b3)×E + (o4+b4)
              outOffset = (o0.o × ubFactor + o0.i)×B'×C'×D'×E' + o1×C'×D'×E' + o2×D'×E' + o3×E' + o4
  else:                                        // 尾块：A' % ubFactor，整除时无尾块
    for o0.i in range(A' - o0.o * ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(B'):
        for o2 in range(C'):
          for o3 in range(D'):
            for o4 in range(E'):
              inOffset  = (o0.o × ubFactor + o0.i + b0)×B×C×D×E + (o1+b1)×C×D×E + (o2+b2)×D×E + (o3+b3)×E + (o4+b4)
              outOffset = (o0.o × ubFactor + o0.i)×B'×C'×D'×E' + o1×C'×D'×E' + o2×D'×E' + o3×E' + o4
```

- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E' | 1 | 1 |
| 1 | o3 | D' | E | E' |
| 2 | o2 | C' | D×E | D'×E' |
| 3 | o1 | B' | C×D×E | C'×D'×E' |

## 4 NDDMA 路（跳读切片）：完整推导示例

以尾轴 stride = 2 的 5D 切片为例：输入 `[A, B, C, D, E]`，输出 `[A', B', C', D', E']`，`stride = [1, 1, 1, 1, 2]`。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[o0+b0][o1+b1][o2+b2][o3+b3][o4×2+b4]`

**输出轴 → 输入轴映射表**：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i0 | inStride[0] = B×C×D×E | outStride[0] = B'×C'×D'×E' |
| o1 | i1 | inStride[1] = C×D×E | outStride[1] = C'×D'×E' |
| o2 | i2 | inStride[2] = D×E | outStride[2] = D'×E' |
| o3 | i3 | inStride[3] = E | outStride[3] = E' |
| o4 | i4（stride=2） | stride[4] × inStride[4] = 2 | outStride[4] = 1 |

**完整循环与偏移公式**：

```
// ═══ NDDMA 指令上限 ═══
for o0 in range(A'):
  for o1 in range(B'):
    for o2 in range(C'):
      for o3 in range(D'):
        for o4 in range(E'):
          inOffset  = (o0+b0)×B×C×D×E + (o1+b1)×C×D×E + (o2+b2)×D×E + (o3+b3)×E + (o4×2+b4)
          outOffset = o0×B'×C'×D'×E' + o1×C'×D'×E' + o2×D'×E' + o3×E' + o4
```

## 5 NDDMA 路：每个 ubAxis 的切分分析

NDDMA 维度排列规则：UB 内轴按 ΔinOffset 由内向外排列，每轴一个维度。入栈上限 `TRANSFER_MAX_DIMS`。跳读轴 ΔinOffset = stride × inStride。

### 5.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4.i | 2 | 1 | 末块 `min(ubFactor, E' − o4.o × ubFactor)` |

### 5.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 2 | 1 | E' |
| 1 | o3.i | E | E' | 末块 `min(ubFactor, D' − o3.o × ubFactor)` |

### 5.3 ubAxis = 2

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 2 | 1 | E' |
| 1 | o3 | E | E' | D' |
| 2 | o2.i | D×E | D'×E' | 末块 `min(ubFactor, C' − o2.o × ubFactor)` |

### 5.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 2 | 1 | E' |
| 1 | o3 | E | E' | D' |
| 2 | o2 | D×E | D'×E' | C' |
| 3 | o1.i | C×D×E | C'×D'×E' | 末块 `min(ubFactor, B' − o1.o × ubFactor)` |

### 5.5 ubAxis = 0

- **Step 1**：UB 内 5 轴，入栈 5/`TRANSFER_MAX_DIMS`（刚好入栈；实际算子按本算子 rank 对照谓词判断是否降级）。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4 | 2 | 1 | E' |
| 1 | o3 | E | E' | D' |
| 2 | o2 | D×E | D'×E' | C' |
| 3 | o1 | C×D×E | C'×D'×E' | B' |
| 4 | o0.i | B×C×D×E | B'×C'×D'×E' | 末块 `min(ubFactor, A' − o0.o × ubFactor)` |

## 6 验证

伪码 Python 验证：将每个 ubAxis 的伪码转为 Python，用 ≥5 组不同参数执行，验证所有 (inOffset, outOffset) 与参考坐标映射一致（[scene.md](scene.md) §4.6）。
