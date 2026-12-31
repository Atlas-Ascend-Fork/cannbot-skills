# Reduction 范式 DSL Buffer 与同步

> **层级**：CANNBotDSL 语言适配层专题文档。Buffer 预算见 [survival-node.md](survival-node.md)；VF 边界见 [vf-fusion-rules.md](vf-fusion-rules.md)；硬规则见 [language-rules.md](language-rules.md)。

## 1 Buffer 规划

1. buffer 数量按通用层存活节点模型推导；DSL 中 `Buffer` 对应一个物理缓冲，`RingBuffer(depth)` 对应 depth 份。
2. 阶段内临时量（stage、cache、输出暂存）用 `Buffer`；跨 chunk/阶段的多槽流水用 `RingBuffer`。
3. **RingBuffer 选槽在 VF 外**：`slot = rb.next_read()` 后再进入 `with vf`；`mem_copy(rb.next_write(), ...)` 也在 VF 外。
4. 单 Buffer 的可用字节数须从目标架构的 `get_mem_size("ub")` 扣除其余分配及对齐开销。
5. `Buffer`/`RingBuffer` 形状静态；容量预算要包含 `depth` 因子和对齐填充。
6. 树缓存和 partial 缓存按目标 UB 访问要求对齐字节跨步，保证每行首次 `vload` 的地址有效。
7. 本范式 Base 路径不需要 RingBuffer 也能正确；RingBuffer 是流水/预取优化，启用后必须回归 WAR 与深度。

## 2 同步模型

| 范围 | DSL 机制 | 说明 |
|------|---------|------|
| 核内 | 编译器按 Buffer/Tensor 访问自动插入同步 | 不手写 event id；跨 VF 复用同一 Buffer 的 RAW/WAR 由自动同步处理 |
| 同 pipe 覆盖 | `vec_pipe_barrier(PIPE.MTE2)` 等显式屏障 | 同一 Buffer 连续两次 MTE2 纯写等场景，自动同步可能不覆盖 |
| 跨核 | `all_vec_to_vec` 通知与等待 | Group Phase 1→2；全部启动 block 必须执行 |
| EMPTY_A | 无计算、无同步 | kernel 早退即可 |

同步点推导仍按通用层持有法则（[../../generic/sync-model.md](../../generic/sync-model.md)），DSL 自动同步降低手写量，但设计文档必须说明跨核/跨阶段依赖和栅栏参与集。

## 3 Group 两阶段

以下示例仅适用于纯 AIV 路径。仅构造 BlockSync 不产生同步。flag_id 为示例值，须与仍在使用的通知隔离。

```text
Phase 1: 本核负责的 R 片 -> partial -> ws[rGroup, aGroup 所辖的全部有效 A 位置]
vec_pipe_barrier(PIPE.ALL)
ready = BlockSync("all_vec_to_vec", flag_id=1)
ready.arrive(PIPE.MTE3)
ready.wait(PIPE.S)
Phase 2: 读 ws 的 rGroupCnt 行 -> 二次归约 -> 输出
```

- 全部启动 block 必须能一次驻留并经过同一栅栏。纯 AIV 路径在普通 Python 入口用 `get_platform_info(stream=torch.npu.current_stream(x.device)).vector_core_num` 查询本次 stream 配额，确认可用且为正，再约束 `block_dim`。kernel 内的 `get_block_num()` 只返回已经启动的逻辑 block 数。
- 普通 Python 入口用 `torch.empty` 分配 GM workspace，再传给 `@host`。此处每个将被读取的 partial 都由 Phase 1 覆盖写入；如改成读改写累加，须另行建立初值。
- Phase 2 可复用 Phase 1 的 reduce src 槽、树缓存槽；复用条件见 [survival-node.md](survival-node.md) §2。
- Phase 2 的第二次归约按 `RA` pattern 处理，无 R 切分、无二分树。

## 4 检查清单

- [ ] `RingBuffer.next_write/next_read` 都在 VF 外
- [ ] Buffer/RingBuffer 形状静态；depth 因子计入预算
- [ ] 树缓存/partial 字节行跨步满足目标 UB 访问的对齐粒度
- [ ] Group 栅栏全部 block 参与，启动数满足本 stream 单波驻留条件
- [ ] 同 pipe 覆盖场景已识别并显式屏障
- [ ] 跨 VF 复用 Buffer 的 RAW/WAR 已回归
