# 转置场景模型

> **层级**：通用知识层（generic/），语言中立。模板分类与路径闸门见 [scene.md](scene.md) §2；通用切分分析框架（Step 框架）见 [scene.md](scene.md) §4；栈位 → 指令参数的换算由命中语言适配层给出（AscendC 见 [../adapters/ascendc/templates/transpose/kernel.md](../adapters/ascendc/templates/transpose/kernel.md)）。能力量以 [capability-contract.md](capability-contract.md) 谓词表达。
>
> **坐标映射特征**：输出轴顺序 ≠ 输入轴顺序，轴尺寸不变。典型算子：Transpose、Permute。与逻辑轴场景的区别：转置每根物理轴只有 1 根逻辑轴（见 [logical-axis.md](logical-axis.md)）。

## 1 场景定义与路径分流

`perm = [p0, p1, ..., pN-1]`，输出第 i 轴 = 输入第 pᵢ 轴，`outShape[i] = inShape[pᵢ]`。坐标映射：

```
output[o0][o1]...[oN-1] = input[o_{p0⁻¹}]...   // 输入第 j 轴由输出第 invPerm[j] 轴提供
```

按尾轴判定分流（`perm[N-1]` 为输出尾轴对应的输入轴）：

| 分支 | 条件 | 路径 | 原因 |
|------|------|------|------|
| 非尾轴转置 | `perm[N-1] == N-1` | DMA | 输入尾轴连续读取 |
| 尾轴转置 | `perm[N-1] != N-1` | NDDMA | 输入尾轴跳读 |

路径能力前提：DMA 需 `CAP_BLOCK_GAP_TRANSFER`，NDDMA 需 `CAP_MULTIDIM_TRANSFER`（见 [scene.md](scene.md) §2.2 闸门）。

## 2 DMA 路：完整推导示例

以 `perm = [1, 2, 3, 0, 4]` 为例：输入 `[A, B, C, D, E]`，输出 `[B, C, D, A, E]`。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[o3][o0][o1][o2][o4]`

**输出轴 → 输入轴映射表**（ΔinOffset = 源侧步距，ΔoutOffset = 目的侧步距）：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i1 | inStride[1] = C×D×E | outStride[0] = C×D×A×E |
| o1 | i2 | inStride[2] = D×E | outStride[1] = D×A×E |
| o2 | i3 | inStride[3] = E | outStride[2] = A×E |
| o3 | i0 | inStride[0] = B×C×D×E | outStride[3] = E |
| o4 | i4 | inStride[4] = 1 | outStride[4] = 1 |

**完整循环与偏移公式**：

```
for o0 in range(B):
  // ═══ DMA 指令上限 ═══
  for o1 in range(C):
    for o2 in range(D):
      for o3 in range(A):
        for o4 in range(E):
          inOffset  = o3×B×C×D×E + o0×C×D×E + o1×D×E + o2×E + o4
          outOffset = o0×C×D×A×E + o1×D×A×E + o2×A×E + o3×E + o4
```

> 设计产出约束：实际设计文档必须从本算子自身的 perm 和 shape 出发推导同等完整的映射表与嵌套循环伪码，禁止以"同示例"省略（见 [../adapters/ascendc/design-spec.md](../adapters/ascendc/design-spec.md)）。

## 3 DMA 路：每个 ubAxis 的切分分析

以下以 §2 示例为准展示分析过程；实际算子必须从自己的完整循环伪码出发。切分模式与主块/尾块规则见 [scene.md](scene.md) §4.2，inOffset / outOffset 公式与完整循环完全相同，不随切分变化。

### 3.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_STACK_LEVELS`。
- **Step 3**：按 ΔinOffset 从小到大排列的栈位：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4.i | 末块 `min(ubFactor, E − o4.o × ubFactor)` | 1 | 1 |

### 3.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E | 1 | 1 |
| 1 | o3.i | 末块 `min(ubFactor, A − o3.o × ubFactor)` | B×C×D×E | E |

### 3.3 ubAxis = 2

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_STACK_LEVELS`。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E | 1 | 1 |
| 1 | o2.i | 末块 `min(ubFactor, D − o2.o × ubFactor)` | E | A×E |
| 2 | o3 | A | B×C×D×E | E |

### 3.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_STACK_LEVELS`（栈满）。
- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E | 1 | 1 |
| 1 | o2 | D | E | A×E |
| 2 | o1.i | 末块 `min(ubFactor, C − o1.o × ubFactor)` | D×E | D×A×E |
| 3 | o3 | A | B×C×D×E | E |

### 3.5 ubAxis = 0（栈容量降级示例）

- **Step 1**：UB 内 5 轴（o4, o3, o2, o1, o0.i），超出 `TRANSFER_STACK_LEVELS` → 按降级规则（[scene.md](scene.md) §4.5）o0.i 改为 for 循环驱动，剩余 4 轴入栈。
- **Step 2**：切分伪码（从完整循环展开，标注切分位置；降级后切分轴循环移到 marker 上方）：

```
for o0.o in range(ceil(B / ubFactor)):        // ← 切分轴 ubAxis=0
  if (o0.o < B / ubFactor):                   // 主块
    for o0.i in range(ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(C):
        for o2 in range(D):
          for o3 in range(A):
            for o4 in range(E):
              inOffset  = o3×B×C×D×E + (o0.o × ubFactor + o0.i)×C×D×E + o1×D×E + o2×E + o4
              outOffset = (o0.o × ubFactor + o0.i)×C×D×A×E + o1×D×A×E + o2×A×E + o3×E + o4
  else:                                        // 尾块：B % ubFactor，整除时无尾块
    for o0.i in range(B - o0.o * ubFactor):
      // ═══ DMA 指令上限 ═══
      for o1 in range(C):
        for o2 in range(D):
          for o3 in range(A):
            for o4 in range(E):
              inOffset  = o3×B×C×D×E + (o0.o × ubFactor + o0.i)×C×D×E + o1×D×E + o2×E + o4
              outOffset = (o0.o × ubFactor + o0.i)×C×D×A×E + o1×D×A×E + o2×A×E + o3×E + o4
```

- **Step 3**：

| 排序位置 | 输出轴 | 迭代数 | ΔinOffset | ΔoutOffset |
|---------|--------|--------|-----------|-----------|
| 0 | o4 | E | 1 | 1 |
| 1 | o2 | D | E | A×E |
| 2 | o1 | C | D×E | D×A×E |
| 3 | o3 | A | B×C×D×E | E |

## 4 NDDMA 路：完整推导示例

以 `perm = [0, 1, 3, 4, 2]` 为例：输入 `[A, B, C, D, E]`，输出 `[A, B, D, E, C]`。

**坐标映射**：`output[o0][o1][o2][o3][o4] = input[o0][o1][o4][o2][o3]`

**输出轴 → 输入轴映射表**：

| 输出轴 | 对应输入轴 | ΔinOffset（+1） | ΔoutOffset（+1） |
|--------|-----------|----------------|-----------------|
| o0 | i0 | inStride[0] = B×C×D×E | outStride[0] = B×D×E×C |
| o1 | i1 | inStride[1] = C×D×E | outStride[1] = D×E×C |
| o2 | i3 | inStride[3] = E | outStride[2] = E×C |
| o3 | i4 | inStride[4] = 1 | outStride[3] = C |
| o4 | i2 | inStride[2] = D×E | outStride[4] = 1 |

**完整循环与偏移公式**：

```
// ═══ NDDMA 指令上限 ═══
for o0 in range(A):
  for o1 in range(B):
    for o2 in range(D):
      for o3 in range(E):
        for o4 in range(C):
          inOffset  = o0×B×C×D×E + o1×C×D×E + o4×D×E + o2×E + o3
          outOffset = o0×B×D×E×C + o1×D×E×C + o2×E×C + o3×C + o4
```

## 5 NDDMA 路：每个 ubAxis 的切分分析

NDDMA 维度排列规则：UB 内轴按 ΔinOffset 由内向外排列，每轴一个维度。入栈上限 `TRANSFER_MAX_DIMS`。切分模式同 §3。

### 5.1 ubAxis = 4（切尾轴）

- **Step 1**：UB 内 1 轴（o4.i），入栈 1/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o4.i | D×E | 1 | 末块 `min(ubFactor, C − o4.o × ubFactor)` |

### 5.2 ubAxis = 3

- **Step 1**：UB 内 2 轴（o4, o3.i），入栈 2/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o3.i | 1 | C | 末块 `min(ubFactor, E − o3.o × ubFactor)` |
| 1 | o4 | D×E | 1 | C |

### 5.3 ubAxis = 2

- **Step 1**：UB 内 3 轴（o4, o3, o2.i），入栈 3/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o3 | 1 | C | E |
| 1 | o2.i | E | E×C | 末块 `min(ubFactor, D − o2.o × ubFactor)` |
| 2 | o4 | D×E | 1 | C |

### 5.4 ubAxis = 1

- **Step 1**：UB 内 4 轴（o4, o3, o2, o1.i），入栈 4/`TRANSFER_MAX_DIMS`。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o3 | 1 | C | E |
| 1 | o2 | E | E×C | D |
| 2 | o4 | D×E | 1 | C |
| 3 | o1.i | C×D×E | D×E×C | 末块 `min(ubFactor, B − o1.o × ubFactor)` |

### 5.5 ubAxis = 0

- **Step 1**：UB 内 5 轴（o4, o3, o2, o1, o0.i），入栈 5/`TRANSFER_MAX_DIMS`（刚好入栈；实际算子按本算子 rank 对照谓词判断是否降级）。
- **Step 3**：

| 排序位置 | 输出轴 | ΔinOffset | ΔoutOffset | 迭代数 |
|---------|--------|-----------|-----------|--------|
| 0 | o3 | 1 | C | E |
| 1 | o2 | E | E×C | D |
| 2 | o4 | D×E | 1 | C |
| 3 | o1 | C×D×E | D×E×C | B |
| 4 | o0.i | B×C×D×E | B×D×E×C | 末块 `min(ubFactor, A − o0.o × ubFactor)` |

## 6 验证

伪码 Python 验证：将每个 ubAxis 的伪码转为 Python，用 ≥5 组不同参数执行，验证所有 (inOffset, outOffset) 与参考坐标映射一致（[scene.md](scene.md) §4.6）。
