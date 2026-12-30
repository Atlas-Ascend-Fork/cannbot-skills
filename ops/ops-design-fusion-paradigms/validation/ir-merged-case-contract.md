# 合并IR到DSL的用例交付契约

适用于⑬、⑭及其审核。⑬承接各kernel最终正式IR与⑧的补充验证，交付可执行的完整用例口径；⑭复刻该口径，不从被测结果产生期望值。

## 1. 固定产物与公开对象

⑬交付`docs/design/ir_after_merge.py`与同目录`check_ir_after_merge.py`。合并IR公开host入口`ir_after_merge`，参数、默认值、返回结构及输出shape/dtype取③及各kernel冻结契约。

检查器导入时不触发全量执行，明确导出以下对象；正常用例与拒绝用例分开登记：

| 对象 | 契约 |
|---|---|
| `CASES` | 正常数值用例非空列表，覆盖各kernel原用例及⑧的补例；每例含全局唯一`id`、`kernel`、原`source_id`及原配方/seed，ID与来源可逆定位 |
| `CASE_BINDINGS` | 按全局用例 ID 保存实际来源、当前版本及下列绑定 |
| `build_inputs(case)` | 返回`(args, kwargs)`，args为tuple/list、kwargs为dict；构造公开输入及必要参数，不执行被测物或从被测模块取数值 |
| `compare_outputs(actual, expected, case)` | 按case的有效契约比较完整输出；返回None、True或指标对象，显式False或异常为失败 |
| `REJECTION_CASES` | 仅列已有正式契约要求的拒绝或让出检查，保留适用入口层级、输入、期望异常类型/消息或让出结果及其出处；没有适用项时为空并说明依据 |

按dtype构造输入数组时可复用`resources/dtype_support.py`的`random_tensor(shape, name, seed)`：返回numpy数组；hifloat8为uint8位模式（`decode_bits`解码为float32），float8_e8m0只取2的幂，4位类型（float4_e2m1/float4_e1m2/int4/uint4）为打包的uint8：相邻两值共用1字节、偶数位在低4bit、尾轴长度减半（`unpack_nibbles`还原），shape尾轴须为偶数。

每条 `CASE_BINDINGS` 记录包括以下内容。

- 来源与入口：原用例、合并 IR 入口 `ir_after_merge`、用于对等验证的⑦原文件及真实入口。
- 构造与比较：输入构造、独立 `reference` / `reference_entry` 和比较器。
- 适配与依赖：可选的 `adapter` / `adapter_config` 和具名 `dependencies`。

⑬在`merge_ir.md`的接口契约中定位上述对象、逐例运行命令和必要依赖，并标明统一入口的公共预处理、各候选准入／最终切分及命中计算段的实际调用位置。⑭据此翻译完整 Host 和设备调用链。

重复用例只在输入、构造及判据均相同且保留来源时合并，不能按同名ID覆盖。合法输入、具体kernel的准入域及算子整体域分别核对。

⑧补例及其证据须覆盖全部kernel，并与当前正式IR和依赖绑定。缺项报告主Agent协调。

## 2. 执行接口与输入隔离

构造、比较和适配沿用 Fusion 插件的 `agents/design-generalization/references/validation.md`「输入与执行」一节中的Parts/Source及Adapter接口；`CASE_BINDINGS`只承接现有参数与来源，不新增公共执行框架。适配器采用`invoke(module, entry, args, kwargs, case)`及可选`configure(context)`，只整理真实参数、正式tiling与结果，不补算输出、不筛case、不改路由。

各组用例的真实入口、参考入口、适配配置及依赖必须能实际调用。登记“原kernel入口→合并host入口→DSL 公开入口”的参数、返回结构和platform映射，不能仅把原kernel级参数直接传给host入口。合并IR与命中原IR对等检查、合并IR与独立参考检查分别说明证据范围。

每侧独立构造等值输入，调用前核容器、shape、dtype、stride、实值及契约规定的别名；两侧不共享可被修改的存储。不能无依据地contiguous、改dtype或复制改变合法布局，不以相同seed代替等值证据。CPU到NPU的必要搬运保持值及约定布局，结果比较先核完整输出结构再核数值。

Source使用实际来源、当前文本及具名依赖；变异必须执行当前Parts文本，源码或依赖变化使旧结果失效。独立参考取原始数学DAG、spec及已确认数值契约，不能取被测IR、DSL或实际输出反推golden。

## 3. 正常返回与拒绝检查

正常用例沿用公共数值执行器“异常即失败”的含义。原kernel未准入的让出、算子公开入口的合法拒绝及正常数值返回分开检查；只对职责明确承担拒绝的入口核守卫，不给数学入口新增接口校验要求。

拒绝检查独立运行，核本层实际行为、异常类型和消息或正式让出语义。不将数值执行器抛异常解释为预期PASS，不把未执行、导入失败、环境缺失或设备错误登记为契约拒绝。

## 4. 合并 IR 审核

R⑬核交付协议、来源及实际可调用性。
