# Empty 模板 DSL Tiling

> **层级**：CANNBotDSL 语言适配层模板文档。语言中立规则见 [通用切分算法](../../../../generic/splitting.md) §5 与 [通用轴预处理](../../../../generic/axis-preprocessing.md) §2；DSL 场景组织见 [../../scenarios.md](../../scenarios.md) §4。

## 1 片上存储切分

- EMPTY_A：输出为空 tensor，host 直接返回，不 launch；必须启动时用 1 个 block，kernel 首行早退
- EMPTY_R：按 aTotal 切分，`aUbFactor` 受 UB 总量（见编译目标的 `get_mem_size("ub")` 容量表）与 DMA burst 约束
- fill 用 `vdups` + `vstore` 写常量，`mem_copy` 搬出；禁止在 host 用 `torch.zeros/full` 补算

## 2 多核切分

- EMPTY_A：使用核数 0；按 `BLOCK_DISPATCH_MIN=1` 启动（或 host 短路），kernel 内 `usedCoreNum=0` 早退
- EMPTY_R：`aUbFactor = min(max(下界, CeilDiv(aTotal, maxCores)), UB 上限, aTotal)`；`usedCoreNum = min(maxCores, CeilDiv(aTotal, aUbFactor))`，再做大小核均衡；启动 block 数 ≥ 1
- 未分到任务的核不写输出

## 3 切分策略微调

- fill 的 Buffer 长度静态；超过一个 VL 时按 chunk 循环，尾 chunk 用 `update_mask`。输出不足一个 VL 时，整块循环必须用编译期 `if` 跳过：0 次迭代的循环体仍会被编译校验，按整寄存器分块的搬出会因 GM 访问范围超过输出存储而编译失败（参照实现已实测，规则见 [../../language-rules.md](../../language-rules.md) §8）
- 输出为 f16/bf16 时，先在 f32 暂存，再统一 `vcast` + `vstore_pack`
- EMPTY_R 用算子规定的空 R 值替代归约结果，例如 sum 为 0、浮点 mean 通常为 NaN。随后执行适用的 PostElewise、额外输入和输出转换

## 4 整体切分伪码

```text
普通 Python 入口:
  分配输出
  if A_axis_has_zero: return empty_output
  if R_axis_has_zero:
      totalTiles = CeilDiv(aTotal, aUbFactor)
      blocks = min(totalTiles, maxCores)       # 本次 stream 可用的有效 AIV 核数 > 0
      由 @host 启动 blocks 个 block
kernel(blockIdx):
  for tile in range(blockIdx, totalTiles, blocks):
      start = tile * aUbFactor
      end = min(start + aUbFactor, aTotal)
      将 [start, end) 内各项的归约结果初始化为 empty_r_output_value
      读取该 tile 的可选 post 输入，执行 PostElewise / 转换并写回有效输出
```

## 5 切分后处理

### 5.1 片上存储大小计算

`postBufSize = CeilAlign(aUbFactor × maxDtypeBytes, alignBytes)`，其中 `maxDtypeBytes` 取所需的最大元素字节数，`alignBytes` 为目标访问要求的对齐字节数。将所有并存 Buffer 的对齐分配和后处理所需空间计入目标 UB 总预算。

### 5.2 Workspace 分配

不涉及。

### 5.3 TilingKey 设置

不涉及（DSL 用 kernel 实例特化或 `const_expr` 区分）。

### 5.4 TilingData 设置

不涉及（切分参数由 host 计算后传入/作为编译期常量）。

### 5.5 ScheduleMode 设置

不涉及。
