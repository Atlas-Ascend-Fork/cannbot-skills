# 草图冗余归因流程（分析层 A3 总纲）

本文件是 A3「草图冗余」的单一流程来源。搬运冗余只做一件事：**从同指纹 TTIR
统计逻辑搬运量，与任务语义必需量直接比较**。不使用 trace 或 CSV 通道对账，也不把
硬件事务计数当作 IR 冗余判定的前置条件。

草图设计与理论性能上限的细节见 `design-ceiling-derivation.md`，按需加载。

## 输入与判定

| 输入 | 来源 | 用途 |
|---|---|---|
| 语义必需量 | `hints.json` 的 `semantic_read_mb` / `semantic_write_mb` | 正确实现至少需要完成的读写量 |
| TTIR | 与本轮代码同指纹的 `*_ttir.mlir` | `tt.load` / `tt.store` 站点、张量类型和循环结构 |
| 循环界 | `--symbols` JSON | 结算动态 `scf.for` 次数 |
| 参数名（可选） | `--arg-names` 或 hints 中的 `arg_names` | 将根入参映射为报告变量名 |

逐站点 IR 量 = 单次逻辑字节数 × 循环次数，按读、写方向求和。判定规则：

- IR 量 = 语义必需量：`无冗余`；
- IR 量 > 语义必需量：`存在冗余`，按变量、循环和源码站点定位；
- IR 量 < 语义必需量：`口径异常`，检查语义量、IR 层级和解析覆盖范围；
- 缺语义量、缺循环符号、存在未解析站点，或通道内含 `scf.if` 条件站点：`待确认`。

条件站点求得的 IR 量只是执行上界，不能据此确认实际重复搬运。循环次数用于定位候选
站点，不能单独证明同址重复、缓存行为或硬件事务放大。

## 执行链

```text
agent   ① 根据任务输入、输出契约计算语义必需读写量 → hints.json
agent   ② 如有 kernel_sketch.json，先运行 profiling.py sketch model 校验表达式和指纹
脚本    ③ profiling.py sketch traffic --mlir <TTIR> --symbols '<JSON>' --hints hints.json
          [--arg-names names.json] --json variable_traffic.json --md variable_traffic.md
agent   ④ 对“存在冗余”的变量补可去除性判断；可去除项进建议表，其余写明边界
```

`sketch model` 用于草图与理论模型校验，不是 `sketch traffic` 的数据来源。只做搬运冗余
判定时，hints、TTIR 和循环界齐备即可直接执行第③步。

脚本返回码：0 = 得到有效结论（包括`存在冗余`）；3 = 证据不足或口径异常；2 = 参数错误。

## 报告准入

- 第一节使用 `variable_traffic.json` 的 `summary` 和 `rows`，列示语义必需量、IR 量、
  冗余量与判定；
- `存在冗余` 只说明 IR 逻辑搬运超过语义必需量，不等于全部可删除；建议表仍需变量级
  可去除性判断；
- `待确认` 和`口径异常`不得改写为无冗余，也不得进入可删除收益估算；
- 计算冗余不由 `sketch traffic` 推断，缺少独立证据时标`缺实测数据`或`待确认`。
