# Stateful 根索引

> Stateful 是修饰范式；本表回答"哪段知识挂在主范式开发的哪一步"。步骤为固定词：`formula` / `infershape` / `buffer` / `tiling` / `kernel`。范式入口见 [patterns.md](patterns.md)。

| 开发步骤 | 知识 | 说明 |
|----------|------|------|
| `kernel` | [generic/inplace-constraints.md](generic/inplace-constraints.md) | in-place（assign）GM 地址重叠的片上能力边界、buffer 独立性、CopyOut 顺序与多核写回约束 |
| `tiling` | [generic/inplace-constraints.md#5-tiling-参数约束](generic/inplace-constraints.md#5-tiling-参数约束) | in-place 不改变切分逻辑，tiling 参数不新增字段 |
| `buffer` | [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md#3-bufferringbuffer-规划) | DSL 侧 Buffer/RingBuffer 与 `mem_copy` 非重叠约束；in-place 不新增 buffer |
| `tiling` | [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md#4-多核切分与区域归属) | DSL 不新增 Stateful 字段；要求同一区域读写同核，跨核顺序不一致时显式同步或重映射 |
| `kernel` | [adapters/dsl/capability-mapping.md](adapters/dsl/capability-mapping.md) | DSL 能力真值：GM 别名可绑定、跨参数别名默认不可见、片上原位更新仅限寄存器域 |
| `kernel` | [adapters/dsl/implementation-guide.md](adapters/dsl/implementation-guide.md#1-hostwrapperin-place-绑定与校验) | Host 零拷贝 in-place 绑定、单参数优先、双参数区域化顺序与验证义务 |
