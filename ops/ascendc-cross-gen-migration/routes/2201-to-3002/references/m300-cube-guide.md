# 310B（dav-m300）Cube 类算子迁移指南

> **适用对象**：kernel 含 `Mmad` / 高阶 Matmul API（`mm`）/ `LoadData` / `Fixpipe` 等 cube API 的算子（route.md Step R 判定后 MUST READ 本文件，LOADED token：`[LOADED] m300-cube-guide`）。
>
> **适用范围**：310B cube 的 API 实现面与预算以工具链目录和平台 ini 为准；dtype 范围、形参语义与数据通路 MUST 按 §3 的关闭途径逐项实证。禁止把 310P 路线的 m200-cube-guide（cube fp16-only、Fixpipe NOT_SUPPORT 等 310P 事实）或 3510 路线的 cube-migration-guide 当作 3002 事实使用。

## 1. 平台与 API 约束

| 事实 | 值 | 核对来源 |
|------|-----|---------|
| cube API 实现面 | `tikcfw/impl/dav_m300/` 含 `mm` / `fixpipe(+v2)` / `set_atomic` / `set_spr` 等（经典 MemBase cube 全集） | 8.5.1 工具链目录学证据（`tikcfw/impl/dav_m300/`） |
| L0C | **128KB**（与源平台 2201 相同；2002/3510 为 256KB） | 平台 ini（8.5.1 与 9.0.0 一致） |
| L1 | 1MB | 平台 ini |
| 稀疏 | ini 声明 `sparsity=1`（4:2），可用性未实证（T9） | 平台 ini |
| 核型 | 三合一 AICore + VectorCore + CubeCore（单核集成，非 AIC/AIV 分离形态的独立核群） | 平台 ini `core_type_list` |

## 2. Cube 迁移处置程序（阶段 1 扫描 → 阶段 2 适配）

### 2.1 扫描（阶段 1 Step 1.3，登记制）

| 扫描项 | grep 特征 | 登记去向 |
|--------|----------|---------|
| 裸 Mmad 链 / Matmul 对象用法 | `Mmad` / `REGIST_MATMUL_OBJ` / `IterateAll` | 分析摘要 §7 |
| Fixpipe / LoadData 类搬出搬入 | `Fixpipe` / `FixpipeParams` / `LoadData` | 分析摘要 §7 |
| L0C 分形/base 块尺寸假设 | 源 tiling 中 baseM/baseN、C 分形字节数与双缓冲份数声明的 L0C 占用 | §3 预算重排 |
| cube dtype 契约 | `Mmad` 模板参数 / def.cpp dtype 表 | T1 实证清单（**不预设 fp16-only 或支持 bf16**） |
| 稀疏路径 | `sparsity` / 4:2 相关调用 | T9 |
| AIC/AIV 分核分支包裹的 cube 调用 | `ASCEND_IS_AIC` / `ASCEND_IS_AIV` | T7 |

### 2.2 适配（阶段 2，按实证结果）

1. **L0C 预算重排**：以 128KB 为预算上限核对来源 C 分形/base 块与双缓冲驻留方案（源平台 2201 同为 128KB；按更大 L0C——如 3510 的 256KB——设计的方案须减半或分段 Fixpipe 回写重排）；L1 操作数驻留按 1MB 重算
2. **dtype 处置**：cube 输入 dtype 范围按 T1 实证结果裁剪/降级/保留；fp32 契约的精度路线（直送/拆分/vector 回退）在 dtype 范围实证后按门禁语义选型并记录依据——实证完成前不预置决策树
3. **同步处置**：cube↔vector 交错的核内流水同步按 `m300-port-guide.md` §5 盘点（T7 未证项不沿用）
4. **精度回归**：所有 cube 适配项在 stage 4 用例覆盖触发/不触发两侧

## 3. 待实证清单（关闭途径见 m300-port-guide.md §7）

| 项 | 状态 | 关闭途径 |
|----|------|---------|
| cube 输入 dtype 范围（fp16/bf16/int8/…） | 未实证 | T1 |
| Mmad 形参/分形参数语义（M/N/K、fractal 布局） | 未实证 | T1（最小 matmul kernel 逐 dtype 实测）+ 8.5.1 头文件核对 |
| Fixpipe(+v2) 参数字段与单位 | 未实证 | T1（对照公共 `ascendc-api-best-practices` 的 fixpipe 知识，须核对版本与架构声明） |
| L0C→UB 读出行为（寻址/行主序陷阱） | 未实证 | T2（实机验证） |
| 4:2 稀疏可用性 | 未实证 | T9 |
| 三合一核上 cube/vector 并发与流水比画像 | 未实证 | T10（profiler 冒烟）+ stage_5 |

## 4. 调试提示

- cube 类算子结果错误/卡死时：先查 `m300-port-guide.md` §6 errata 空表有无登记，再按"多核隔离（block_dim=1）→ 固定输入 → 缩小 shape → 插桩"的控制变量顺序定位
- 插桩输出无法到达的卡死（同步点缺 Set 类）：不依赖插桩，用"触发条件分析 + 禁用可疑同步路径复测"验证
- 新发现（errata / dtype 事实 / 寻址陷阱）一律回写本文件或 `m300-port-guide.md` §6，标注实证环境与日期
