# 能力下沉快速路径（feature down-port）

> 适用：A5 已实现某语义，A2 只是被**门禁/工程限制**挡住，而不是算法缺失。
> 本文件只给方法与判断，具体实验数据、环境、真实路径见文末「案例索引」。

## 何时走这条路

- A5 上有实现、A2 编译能过（或只差少量接线），但运行报“参数不支持 / 仅 950 支持”；
- 同一参数在 host tiling 与 aclnn/metadata 两处被校验；
- 目标是把既有语义“放开”，不是重写计算主体。

若命中 RegBase/SIMT/A5 专有通路，按本路线 `route.md` 的 D2/D3 主流程执行。

## 四处门禁（缺一不可）

| # | 位置 | 典型症状 | 处理 |
|---|---|---|---|
| 1 | `op_host/<op>_tiling.cpp` | 语义开关（mask/residual/layout 等）被拒 | 放开目标 dtype/quant/layout 组合，保留其他限制 |
| 2 | `<op>_metadata/op_host/op_api/aclnn_*.cpp` | 主算子放开了，metadata 仍报同样错误 | 同步放开，注意 `isArch35 && quant==0` 类条件 |
| 3 | `op_kernel/*_tilingkey.h` + 入口 `*.cpp` | 新组合没有 key，运行落不到新分支 | 按既有 bitfield 加 key，旧 key 不动；入口加 `TILING_KEY_IS` 与实例化 |
| 4 | `op_kernel/arch22/*_kernel*.h` | 编译过、结果错（边界/尾块） | 照 arch35 的 `if constexpr` 改可见范围、尾块、计数上限 |

**边界**：只动 arch22、tilingKey、两处 host 门禁；arch35 只读（接口签名必须同步时改一行）。

## 验证下限

1. 按 [构建契约](build-and-config.md#build-retry) 首编或增量重试，核对包摘要、独立安装和实际加载路径；
2. 可见用例（回归路径）；
3. 至少 1 个自造边界用例（可见用例覆盖不到的新语义）；
4. 上述用例是冒烟下限。按 [精度验收](../stages/stage_4_precision.md) 逐输出跑完整矩阵并记录门禁变更，超时转 [分段定位](pitfalls.md#hang)。

## 常见错法

- 只改 tiling，不改 metadata → 仍被拒；
- 只加 key 不改 kernel → 走旧逻辑，精度错；
- tilingKey 手写数值与 host 计算不一致；
- 尾块/边界重复计算；
- 顺手重构 arch35，扩大回归面。

## 预算

门禁型 ≤ 120 次工具调用 / ≤ 20 min；内核扩展型 ≤ 200 次 / ≤ 40 min。超出则停止扩大调研，先交付最小可验证改动；有性能要求或为简单搬运类时，精度通过后仍须实测。

## 常见下沉场景模式

| 场景类别 | 典型特征 | 通用处置要点 |
|---|---|---|
| 语义开关型（非因果/隐式尾块等） | 单参数语义被 host/op_api 门禁挡住 | 同步放开主算子与伴随接口四处门禁、扩展 tilingKey 位域并补齐边界精度验证 |
| 布局扩展型（新增 layout 组合） | 目标 layout 仅在 A5 注册或分发 | 核对 host 门禁、tilingKey 注册表与 arch22 分发分支，验证非连续与尾块 |
| 新架构接入类（无 A2 注册） | A2 缺少 `AddConfig`/config/kernel 入口 | 补齐 DAV_2201 注册、tiling 与专用 arch22 kernel，并做全量精度与性能验证 |
| 简单搬运类 | 复用 A5 通用大模板/大 tiling 带来固定开销 | 编写独立轻量 arch22 kernel 与小 POD tiling，实测核时对照（见 [内核模板](../assets/simple-arch22-kernel.md)） |
