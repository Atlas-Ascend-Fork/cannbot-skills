# base 模板 Kernel（AscendC）

> EleWise 单模板 `base` 的 AscendC kernel 落地。切片消费模型定义源：[generic/tiling.md](../../../../generic/tiling.md) §4。

## 1 kernel 概述

- 输入展平为 `dim0`，1D 线性处理（见 [generic/scene.md](../../../../generic/scene.md) §1 Step 1）
- kernel 按多核切分参数认领本核数据块，块内按 UB 切分参数循环消费；首 block 与尾 block 的循环次数/尾部大小可能不同，须先判定再消费（见 §2）

## 2 Kernel 骨架代码

```cpp
// 0. 空输入：Host 按 1 核发起，Kernel 直接返回
if (blockNum == 0) {
    return;
}

// 1. 判断当前处理的是否是最后一个 block
bool isLastBlock = (blockIdx == blockNum - 1);

// 2. 获取当前 block 的循环次数和尾部大小
//    首 block 和尾 block 的循环次数/尾部大小可能不同
loopNum = isLastBlock ? ubLoopOfTailBlock : ubLoopOfFormerBlock;
tailNum = isLastBlock ? ubTailOfTailBlock : ubTailOfFormerBlock;

// 3. 初始化本核起始 GM 元素偏移
int64_t offset = blockFormer * GetBlockIdx();

// 4. 主循环（处理完整的 UB 块）
for (uint64_t i = 0; i < loopNum - 1; i++) {
    ProcessTile(offset, ubFormer);
    offset += ubFormer;
}

// 5. 尾部处理（处理最后一个不完整的 UB 块）
ProcessTile(offset, tailNum);
```

为什么要区分首/尾 block：

- `blockFormer` 按 512 元素对齐，可能略大于平均分配
- 最后一个 block 分配的原始数据量 `blockTail` 可能小于 `blockFormer`
- 导致 `ubLoopOfFormerBlock` ≠ `ubLoopOfTailBlock`，`ubTailOfFormerBlock` ≠ `ubTailOfTailBlock`

## 3 地址偏移计算

```cpp
template <typename DataType>
__aicore__ inline int64_t CalcBlockOffset() {
    // 返回本核起始 GM 元素偏移，GlobalTensor<T>::operator[] 可直接消费
    return blockFormer * GetBlockIdx();
}
```

## 4 CopyIn 逻辑

本范式参考未展开。按 §2 的消费循环逐段搬入，每段元素数取当前循环的 `ubFormer` 或尾部大小；搬运与对齐的公共规则见 [../../../../../common/datacopypad-rules.md](../../../../../common/datacopypad-rules.md)。

## 5 Compute 逻辑

本范式参考未展开（源内容未覆盖逐算子 Compute 写法）。分支落地约定：

- 原 dtype 直算分支：按输入 dtype 直接计算
- 升精度分支：Cast→FP32 计算→Cast，引入 K 份 FP32 中间 Buffer；具体 Cast/计算调用、RoundMode、dst/src 别名写法由 Compute 阶段落地时确定，K 的取值回填 Tiling（见 [tiling.md](tiling.md) §5.1）；Cast 链公共规则见 [../../../../../common/cast-rules.md](../../../../../common/cast-rules.md)，VF 写法公共规则见 [../../../../../common/vf-programming-rules.md](../../../../../common/vf-programming-rules.md)

## 6 CopyOut 逻辑

本范式参考未展开。按 §2 的消费循环逐段写回，分段参数与 CopyIn 一致。

## 7 同步

### 7.1 流水同步（核内）

范式不展开。CopyIn → Compute → CopyOut（MTE2 → V → MTE3）的流水依赖与同步按 [../../../../../common/sync-and-consistency.md](../../../../../common/sync-and-consistency.md) 与主设计流程落地。§2 骨架未包含同步代码，照抄前须补齐对应事件/队列同步，不得默认无同步。

### 7.2 核间同步

不涉及。EleWise 各核数据块相互独立，无核间数据依赖。
