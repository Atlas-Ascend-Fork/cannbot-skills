# Tiling 前处理

> **层级**：AscendC 语言适配层（adapters/ascendc/）。承载 tiling 全流程中与语言绑定的前两步：平台信息获取、算子输入获取及校验。轴合并算法与后续 ubAxis/ubFactor 计算为通用层算法，见 [../../generic/tiling.md](../../generic/tiling.md) §3/§6，本文不重复。

## 1 算子信息获取

### 1.1 平台信息获取

平台参数必须从接口获取，禁止写死（硬约束见 [interface-conventions.md](interface-conventions.md)）：

```cpp
uint64_t ubSize        = platform.GetUbSize();
uint32_t coreNum       = platform.GetCoreNum();
uint32_t ubBlockSize   = platform.GetUbBlockSize();
uint32_t cacheLineSize = platform.GetCacheLineSize();
```

各量与通用层能力谓词的对应见 [capability-mapping.md](capability-mapping.md) §2。

### 1.2 算子输入输出获取及校验

```
GetInputShape  → inShape[]
GetOutputShape → outShape[]
GetAttrs       → 算子属性（perm / strides / paddings / block_size 等）
```

常用 utility 接口（头文件与用途见 [interface-conventions.md](interface-conventions.md) §3.4）：

- `Ops::Base::CeilDiv` / `Ops::Base::CeilAlign`：取整与对齐，禁止 kernel 自行实现
- `GetSizeByDataType`：取 dtype 字节宽度
- `GetAttrs` / `GetAttrPointer`：取算子 attribute
- `GetConstIntToShape`：取 const tensor 数据；非 const 返回 false（回退策略见 [value-dependency.md](value-dependency.md)）

**值依赖校验**：infershape 或 tiling 阶段要解引用的取值型输入（crops、paddings、offsets、axes 等）必须完成值依赖三处声明并在此读取数值（契约见 [value-dependency.md](value-dependency.md)）。

## 2 合轴

语言中立算法定义在 [../../generic/tiling.md](../../generic/tiling.md) §3（transpose 合轴 / 切片合轴 / 广播合轴，含限制条件与示例），AscendC 侧落地要点：

- 合轴在 TilingFunc 内以 C++ 类方法实现（tiling 封装约定见 [interface-conventions.md](interface-conventions.md) §3.2，不需要继承 `TilingBaseClass`）
- 合轴后的 `inShape'`、`outShape'`、`newPerm`（如有）替代原值，直接用于 Layout 填参（DMA / NDDMA 使用合并后的多维 shape 和 perm）
- 合轴结果决定 TilingKey 中的 `mergedRank`（[overview.md](overview.md) §3）
