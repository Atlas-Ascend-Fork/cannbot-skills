# 逻辑轴场景模型（隐藏 reshape）

> **层级**：通用知识层（generic/），语言中立。模板分类与路径闸门见 [scene.md](scene.md) §2；通用切分分析框架见 [scene.md](scene.md) §4；DMA 参数换算由命中语言适配层给出（AscendC 见 [../adapters/ascendc/datacopy-pad.md](../adapters/ascendc/datacopy-pad.md)）。
>
> **坐标映射特征**：物理轴折叠多个语义维度（`%`/`/`），一根物理轴拆为多根逻辑轴（各逻辑轴步距 sI 不同）。典型算子：BatchToSpace、SpaceToBatch、SpaceToDepth、DepthToSpace。与转置的区别见 [transpose.md](transpose.md)：转置每根物理轴只有 1 根逻辑轴，DMA 栈按物理轴排列；本场景栈按**逻辑轴**的 sI 排列。

## 1 场景定义与逻辑轴拆分

输出视角约定同 [scene.md](scene.md) §1.1；搬入时输出轴 → 输入轴映射含 `%`/`/` 分解，inOffset 由 padded 坐标算出。先 reshape 展开物理轴得到逻辑 shape（rank > 物理 rank），再做坐标映射：

| 算子 | 原始输入 | reshape 后输入（标注拆分来源） | reshape 后输出 | 输出（标注合并） |
|------|---------|---------------------------|---------------|------|
| BatchToSpace | `[batch, H, W, C]` | `[bs, bs, N, H, W, C]`（batch 拆为 bs×bs×N） | `[N, H, bs, W, bs, C]` | `[N, H×bs, W×bs, C]`（H 与 bs 合并, W 与 bs 合并） |
| SpaceToBatch | `[N, H×bs, W×bs, C]` | `[N, H, bs, W, bs, C]`（axis1 拆为 H×bs, axis2 拆为 W×bs） | `[bs, bs, N, H, W, C]` | `[N×bs², H, W, C]`（bs×bs×N 合并） |
| SpaceToDepth | `[N, H, W, C]` | `[N, H/bs, bs, W/bs, bs, C]`（axis1 拆为 H/bs×bs, axis2 拆为 W/bs×bs） | `[N, H/bs, W/bs, bs, bs, C]` | `[N, H/bs, W/bs, C×bs²]`（bs×bs×C 合并） |
| DepthToSpace | `[N, H, W, C]` | `[N, H, W, bs, bs, C/bs²]`（axis3 拆为 bs×bs×C/bs²） | `[N, H, bs, W, bs, C/bs²]` | `[N, H×bs, W×bs, C/bs²]`（H 与 bs 合并, W 与 bs 合并） |

> 校验：展开前后元素总数不变；crop/pad 偏移在 padded 坐标系内回绕。

## 2 示例：BatchToSpace 伪码

**原始公式伪码**（4D 输出循环，`o1 = hPos×bs + block1`、`o2 = wPos×bs + block2`）：

```
for o0 in range(N):
  for o1 in range(H×bs):
    for o2 in range(W×bs):
      for o3 in range(C):
        block1 = o1 % bs
        hPos   = o1 / bs
        block2 = o2 % bs
        wPos   = o2 / bs
        batchIdx = block1 × bs × N + block2 × N + o0
        inOffset  = batchIdx × H×W×C + hPos × W×C + wPos × C + o3
        outOffset = o0 × H×bs×W×bs×C + o1 × W×bs×C + o2 × C + o3
        output[outOffset] = input[inOffset]
```

**reshape 后伪码**（6D 逻辑轴展开）：

```
for n in range(N):
  for hPos in range(H):
    // ═══ DMA 指令上限 ═══
    for block1 in range(bs):
      for wPos in range(W):
        for block2 in range(bs):
          for c in range(C):
            batchIdx = block1 × bs × N + block2 × N + n
            inOffset  = batchIdx × H×W×C + hPos × W×C + wPos × C + c
            outOffset = n × H×bs×W×bs×C + (hPos×bs + block1) × W×bs×C + (wPos×bs + block2) × C + c
            output[outOffset] = input[inOffset]
```

## 3 每 ubAxis 切分分析方法论

> 以下分析仅展示思路，具体算子必须从 §2 的 6D 展开伪码出发，按本算子的实际逻辑轴排列和 sI 值分析，禁止照抄。

**前置检查**：进入 ubAxis 分析前，先判断每根输出轴包含的逻辑轴个数：

- 逻辑轴个数 = 1 → 干净轴，ubFactor 直接作用于该轴，无回绕、无 First/Middle/Last 分段
- 逻辑轴个数 > 1 → 含 block 轴，ubFactor 可能落在不同逻辑轴范围内，产生多个场景；场景数 = 该轴包含的 reshape 轴个数（含 2 根 reshape 轴 → 2 个场景，3 根 → 3 个场景）

**栈排列**：UB 内逻辑轴按 **sI 从小到大**排列（位置 0 为最内层），即 [scene.md](scene.md) §4.1 Step 3 的 ΔinOffset 排列在逻辑轴上的展开。入栈上限 `TRANSFER_STACK_LEVELS`（DMA）/`TRANSFER_MAX_DIMS`（NDDMA），超出改 for 循环驱动。

**分段规则**：block 轴（`% bs`）在 ub 切分边界处可能回绕 → 按 First/Middle/Last 分段；crop/pad 偏移影响回绕起始位置（如 BatchToSpace 的 `offset = (oStart + crop) % bs`）。

**切分边界场景**（以切分轴包含 block2（范围 bs）、wPos（范围 W）两根逻辑轴为例）：

| 场景 | 条件 | 含义 |
|------|------|------|
| A | ubFactor ≤ bs | 切分落在 block 轴范围内，外层逻辑轴固定 |
| B | ubFactor > bs | 切分跨越 block 轴边界，外层逻辑轴变化 |

场景 A 切分伪码骨架（block 轴不回绕/回绕两分支；回绕时源侧步进到下一外层逻辑轴）：

```
for 外层循环:
  offset = (o.o × ubFactor + crop) % bs
  if (offset + ubFactor ≤ bs):                   // block 轴不回绕
    for block in range(offset, offset + ubFactor):
      …inOffset / outOffset 公式与完整循环相同…
  else:                                           // block 轴回绕
    for block in range(offset, bs):
      …
    for block in range(0, ubFactor - (bs - offset)):
      …源侧坐标 +1 个外层逻辑轴单位…
```

场景 B：切分轴覆盖多组（block, 外层逻辑轴）对；主块内 block 轴全量遍历（起始偏移仅首轮生效），尾块用 `virtual = o.o × ubFactor + o.i + crop` 直接反解 `外层 = virtual / bs`、`block = virtual % bs`。

**分支降级判定**：分支数 = First/Middle/Last 分段组合数（由裁剪、偏移回绕、整除性产生）。以场景 A/B（含 crop 与否）为例：

| 场景 | 裁剪 | offset | 整除 | First 段 | Middle 段 | Last 段 | 分支数 |
|------|------|--------|------|----------|-----------|---------|--------|
| A | 无 | 0 | — | — | — | — | 1 |
| A | 无 | >0 | — | — | — | — | 2 |
| A | 有 | 0 / >0 | — | — | — | — | 1 / 2 |
| B | 无 | 0 | 是 | 无 | 有 | 无 | 1 |
| B | 无 | 0 | 否 | 无 | 有 | 有 | 2 |
| B | 无 | >0 | 是/否 | 有 | 有 | 无/有 | 2 / 3 |
| B | 有 | 同上 | 同上 | 同上 | 同上 | 同上 | 同上 |

总分支数 > 4 → 按 [scene.md](scene.md) §4.5 该场景降级为 for 循环驱动（仅该场景；其他场景仍按分支写伪码），并汇总采用上一个可行 ubAxis 的栈位参数。

**多 block 轴叠加**：切分轴外层再包 block 轴时（如 ubAxis=0 覆盖 block1、block2、N），各 block 轴分段独立计算，总分支数相乘（如两根 block 轴各 3 分支 → 9 > 4 → 降级）。

## 4 验证

伪码 Python 验证：将每个 ubAxis 的伪码转为 Python，用 ≥5 组不同参数（覆盖不同 bs、crop/pad、ubFactor、场景 A/B）执行，验证所有 (inOffset, outOffset) 与参考坐标映射一致（[scene.md](scene.md) §4.6）。
