# 值依赖输入契约

> **层级**：AscendC 语言适配层（adapters/ascendc/）。部分输入张量（crops、paddings、offsets、axes 等）不是属性，但 host 端**必须读其数值**才能做 infershape / tiling；framework 默认只传 shape/dtype，必须显式声明"值依赖"。通用层在 [../../generic/tiling.md](../../generic/tiling.md) §2 只声明该类输入的存在；本文给出 AscendC 的声明契约。跨范式流程参考 [../../../common/value-depend-process.md](../../../common/value-depend-process.md)。

## 1 契约声明

这类输入要求 `ValueDepend(OPTIONAL)`——可传入编译期常量或运行期张量，配合 `GetConstIntToShape` 回退策略即可兼容两种路径。

**三处契约（缺一不可）**：

| # | 位置 | 声明 |
|---|------|------|
| 1 | `op_def.cpp` 输入定义 | `this->Input("crops").ParamType(REQUIRED).ValueDepend(OPTIONAL)...` |
| 2 | `IMPL_OP_INFERSHAPE` 注册块 | `.InputsDataDependency({idx})` |
| 3 | `IMPL_OP_OPTILING` 注册块 | `.TilingInputsDataDependency({idx})` |

- `idx` = 该输入在 Input 链中的索引（从 0 开始）。例：`x` 在 0、`crops` 在 1 → 填 `{1}`
- `ValueDepend(OPTIONAL)`：可以是图编译期常量或运行期张量，与回退策略配合

## 2 判定法则

**infershape 或 tiling 阶段要解引用该张量的 `GetData<T>()` → 必须值依赖。** 反之（只读 shape/dtype）→ 不需要。

常见落网：Pad 的 `paddings`、BatchToSpace 的 `crops`、StridedSlice 的 `offsets`。

## 3 读取与回退

- host 侧经 `GetConstIntToShape` 读取数值；非 const 张量返回 false → 按回退策略处理（如要求显式输入或报错），详见 [../../../common/value-depend-process.md](../../../common/value-depend-process.md)
- 读到的数值进入合轴 / crop 分段 / padded 坐标计算（[../../generic/tiling.md](../../generic/tiling.md) §3、[../../generic/logical-axis.md](../../generic/logical-axis.md) §3）
- 约束：`op_host` 目录禁止 `#include` `op_api` 头文件，取值判断一律用 `GetConstIntToShape` 返回值（[interface-conventions.md](interface-conventions.md) §4.3）

## 4 自查

- [ ] 取值型输入已声明 `ValueDepend(OPTIONAL)` 且三处契约齐全
- [ ] `idx` 与 Input 链索引一致
- [ ] 未在 op_host 侧 include op_api 头文件
