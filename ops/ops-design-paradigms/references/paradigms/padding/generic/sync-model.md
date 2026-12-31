<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
You may refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Padding 同步模型

> 语言中立。定义 SIMD 分 tile 模板双缓冲硬件事件同步点与 RAW/WAR 依赖；SIMT 逐元素模板无片上阶段切换、无同步点。
> 同步原语真值见对应适配层 `` `HARD_EVENT_SYNC` `` / `` `DOUBLE_BUFFER` ``（Ascend C 见 [../adapters/ascendc/capability-mapping.md](../adapters/ascendc/capability-mapping.md)）。

## 1 依赖分析

### 1.1 SIMT 逐元素模板

无片上 buffer、无阶段切换、无同步点：单遍输出驱动 grid-stride + GM 直拷，输出元素无冲突写，输入只读。`` `GM_DIRECT_COPY` `` 的跨核缓存一致性真值见适配层（非栅栏）。

### 1.2 SIMD 分 tile 模板（`` `DOUBLE_BUFFER` `` 双缓冲）

每 tile 内部三阶段流水：

| 阶段 | 生产者 | 消费者 | 同步点（依赖方向） |
|------|--------|--------|------------------|
| CopyIn（搬运 GM→UB） | 搬运引擎写 UB | 向量引擎读 UB | 搬运→向量（搬运完成通知向量） |
| Pad（向量算边界列） | 向量引擎写 UB | 搬运引擎读 UB | 向量→搬运（向量完成通知写回） |
| CopyOut（搬运 UB→GM） | 搬运引擎读 UB | 复用 UB 填下一 tile | 搬运→向量（写回完成通知复用） |

- **边界列补齐需「搬运→向量」同步**：当尾维非对齐、向量要读搬运搬入的数据做 `` `REG_MASK_PAD` `` 补齐时，CopyIn 后须「搬运→向量」同步。
- **无 padding 直拷旁路「搬运→搬运」**：tile 完全对齐且无需边界补齐时，CopyIn 直接 CopyOut，用「搬运→搬运」旁路跳过向量。

## 2 双缓冲硬件事件序列

双缓冲下两块 buffer（`idx & 1` 交替）交错，每 tile 的典型事件序列（`` `HARD_EVENT_SYNC` ``，具体原语名见适配层）：

```text
（当前 tile）Wait(向量→搬运, 复用放行) → CopyIn → [Signal(搬运→向量,补齐)] → Pad → [Signal(向量→搬运)] → CopyOut → Signal(搬运→向量)
（下一 tile 准备）Wait(搬运→向量,复用) → 填常量(`` `DUPLICATE_FILL` ``) → Signal(向量→搬运)
```

- **两套同步标识**：对应 buffer 0/1，交替使用避免两 tile 事件串扰。
- **事件方向说明**：「搬运→向量」包含两个不同硬件事件——MTE2→V（搬入完成，通知向量可读 UB）与 MTE3→V（写回完成，通知向量 buffer 可复用）。CopyIn 前的 Wait 为向量→搬运（V→MTE2，向量放行后搬运才能复用 vendor buffer），对应适配层 `WaitFlag(V_MTE2)`（kernel-skeleton.md §6.4）。
- **首尾特判**：首 tile 先填常量双 buffer 并预热；尾 tile 不再发「写回完成」信号（无下一 tile 复用）。
- **dirty 标记**：只有真正搬入过输入的 buffer 才需在复用前重新 `` `DUPLICATE_FILL` `` 填常量，纯填充 tile 跳过。

## 3 内存可见性

- UB tile 的读写都在核内，`` `HARD_EVENT_SYNC` `` 保证搬运/向量/写回三引擎间可见性；向量引擎内部无跨线程共享。
- GM 输出无跨核收敛需求（每输出元素恰被一个 tile 写一次），无需原子/栅栏；跨核只需 host 侧 `` `GRID_DIM` `` 正确切分保证 tile 不重叠。
- **dtype improve 常量反解**：SIMT 模板从 GM 读常量字节按 origin dtype 字节宽循环复制到宽 dtype，读发生在核内，无跨核可见性问题。

## 4 与纯 SIMD 全流水线同步的区别

| 维度 | 本范式 SIMD 分 tile（`` `DATA_COPY_PAD` `` + `` `REG_MASK_PAD` ``） | 纯 SIMD 全流水线（队列交接） |
|------|---------------------------------------------|---------------------------|
| 同步原语 | `` `HARD_EVENT_SYNC` ``（硬件事件，双缓冲两套标识） | 队列交接 + 互斥锁 |
| 同步粒度 | 搬运 / 向量 / 写回引擎间 | 流水线阶段间 |
| 数据一致性 | UB 静态 buffer + 硬件事件 + dirty 标记 | 队列入队出队 |

本范式的 SIMD 模板用 `` `DOUBLE_BUFFER` `` 双缓冲 + 硬件事件重叠三级流水，属范式覆盖；需要更复杂多阶段软件流水时（如搬运/标量/向量全重叠）应改自定义核函数，本范式不覆盖。
