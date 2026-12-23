---
name: ops-mssanitizer
description: 使用mssanitizer对Ascend C和Triton算子执行内存访问、泄漏、未初始化、竞争与同步检查，自动识别工程类型，运行可复现用例并生成结构化报告。适用于开发完成后的主动内存安全验证和已知内存异常复核；不用于一般崩溃、性能或精度问题诊断。支持结合检测证据区分算子缺陷与 mssanitizer 工具误报。
---

# 算子 mssanitizer 内存检测

对目标算子执行可复现的内存安全检查，并区分“检测通过”“检测到问题”和“工具未完成”。不要把工具执行失败、测试未命中目标算子或空日志误判为通过。

## 执行原则

- **报错定位、根因分析和误报鉴别必须交付 Markdown 定位报告。** 按第 7 节复制并填写[报告模板](assets/mssanitizer-alert-result-analysis-report.md)，禁止从空白文件重写、删减必填项或用历史报告、解析器摘要替代。默认模板必须通过脚本校验和全文复核后才能交付。用户指定其他模板时按其模板逐项复核，交付用户指定格式。

- 优先复用目标算子已有且能够稳定运行的UT/ST或pytest用例；确认用例实际调用目标kernel，不得用其他实现fallback后宣称目标算子通过。
- CANN路径来自用户参数或当前环境的`ASCEND_HOME_PATH`。不要写死用户名、conda环境、安装目录或版本。
- 标记检测通过需要确认目标 kernel 命中且适用检测器实际覆盖，mssanitizer 退出码为 0，且没有结构化错误条目。
- 默认情况下，非零退出码按检测失败或未完成处理，并保留退出码。启用 `--error-exitcode` 时，按[自定义退出码](#自定义退出码)区分工具检出异常与运行失败。
- 一次只检测用户指定的工程或脚本。生成日志、构建目录或测试脚本前，说明输出位置并避免覆盖已有文件。

## 参考资料路由

- Ascend C工程识别、测试载体和常见错误模式：阅读[Ascend C最佳实践](references/ascendc_best_practices.md)。
- Triton 场景阅读 [Triton 最佳实践](references/triton_best_practices.md)，按需核对环境变量、pytest 用例和 kernel 过滤。给出检测方案时也要在最终回复说明如何联合判定结果，包括 mssanitizer 实际退出码、结构化 ERROR 条目数和目标 kernel 命中及检测覆盖证据。
- 解释具体日志字段、严重程度和修复顺序：阅读[错误类型详解](references/error_types.md)。
- 定位告警根因，排查告警缺失、检测中断或挂起：阅读 [mssanitizer 告警分析指南](references/mssanitizer-alert-analysis-guide.md)。

- 撰写或复核告警定位报告时，可参考 FAG（FlashAttentionScoreGrad）tiling key `147558` 的实际案例，了解如何归并原始 ERROR、结合指令和对照复跑区分算子问题与工具误报，并追踪告警对有效输出的影响。新报告仍按第 7 节填写模板并引用当前用例的证据。 [FAG 算子报错分析报告](references/fag-operator-error-analysis-report.md)

只读取当前任务需要的分支资料，不要把两套完整流程同时加载。

## 工作流

### 1. 确认目标和检测边界

收集并验证：

- 算子工程目录或可运行测试脚本；
- 目标CANN根目录；
- NPU设备可用性；
- 希望运行的工具，默认是`memcheck`、`racecheck`、`initcheck`和`synccheck`；
- 用于核对目标的完整 kernel 名。可从已知用例的实际运行日志中获取。

用户只要求分析已有日志时，使用原始报告和已有记录定位，注明未重新执行检测并列出证据缺口。只解释日志字段时可直接使用日志解析器。

### 2. 识别算子类型

统一入口按以下信号路由：

| 信号 | 类型 | 执行方式 |
|---|---|---|
| 工程含`op_graph/`或`examples/test_geir_*.cpp` | Ascend C ops工程 | C++/GE IR |
| 工程含`examples/test_aclnn_*.cpp` | Ascend C ops工程 | C++/aclnn |
| Python脚本调用`torch.ops.customize` | Ascend C自定义算子 | Python |
| Python脚本含`@triton.jit` | Triton算子 | Python/pytest |

多个信号冲突或均未命中时，停止自动执行并请用户指定类型；不要猜测。

### 3. 选择能够命中目标kernel的测试

1. 优先使用仓库已有测试，并先在不启用mssanitizer时证明用例能够运行。
2. Triton优先精确到单个pytest用例，并尽量提供`--kernel-name`，避免框架kernel污染结果。
3. Ascend C自定义算子没有可用测试时，可用生成器创建基础用例：

```bash
python3 scripts/ascendc/gen_test_script.py \
  --operator <operator_name> \
  --dtypes float16 float32 \
  --output <new_test_script.py>
```

生成器仅适用于单输入、单输出且可用随机 Tensor 构造输入的基础算子。复杂签名应扩展现有 UT/ST 用例。目标算子未注册时立即让用例失败并报告注册问题；修复注册并确认实际调用目标 kernel 后，再进行检测。不要用 `torch.nn.functional` 等其他实现替代目标算子。

### 4. 加载用户指定的CANN环境

```bash
source <cann_root>/set_env.sh
```

若安装包使用其他环境脚本，以实际安装目录为准。随后确认：

```bash
test -n "${ASCEND_HOME_PATH:-}"
test -x "<cann_root>/tools/mssanitizer/bin/mssanitizer"
npu-smi info
```

### 5. 执行检测

常规检测和定位复跑均使用 `--log-level=error`。统一入口、Ascend C 和 Triton 脚本通过共享运行器自动传入此参数。手动调用 mssanitizer 时显式传入。

优先使用统一入口：

```bash
bash scripts/run_unified_mssanitizer.sh <project_or_test_script> <cann_root> --kernel-name <完整kernel名>
```

`--kernel-name` 可选。工具允许子串过滤，运行器仅对完整名称匹配的目标自动判定通过。省略时可先查看原始日志中的实际 kernel 名，再核实目标与覆盖。Triton 也可以直接使用对应脚本：

```bash
bash scripts/triton/run_mssanitizer_triton.sh \
  <test_script.py> <cann_root> --kernel-name <kernel_name>
```

工具脚本职责：

| 脚本 | 职责 |
|---|---|
| `scripts/run_unified_mssanitizer.sh` | 识别工程类型并路由 |
| `scripts/ascendc/run_mssanitizer.sh` | Ascend C Python测试 |
| `scripts/ascendc/run_mssanitizer_geir.sh` | Ascend C C++测试构建与检测 |
| `scripts/triton/run_mssanitizer_triton.sh` | Triton测试与kernel过滤 |
| `scripts/common/parse_mssanitizer_log.py` | 解析日志并生成Markdown |

### 6. 判定结果

每个检测项必须同时记录：

- mssanitizer 实际退出码，启用了 `--error-exitcode` 时同时记录配置值和应用退出状态；
- 按结构化记录的起始标记统计错误条目。一条错误跨多行仍计为一条。保留完整多行记录及调用栈，用于核对访问地址、block、`serialNo` 和访问大小。
- 原始日志路径；
- 用例是否实际命中目标算子或 kernel，以及本次插桩方式能否覆盖该检测器。

状态判定：

未传 `--error-exitcode`、设为 `0`，或配置值截断后为 `0` 时，沿用默认判定。

| 条件 | 状态 |
|---|---|
| 命中目标 kernel，检测器实际覆盖且完成检测，退出码为 0，错误条目为 0 | 通过 |
| 命中目标 kernel，退出码为 0，错误条目大于 0 | 发现告警，参考[工具报错鉴别及报告生成](#7-工具报错鉴别及报告生成)给出分析结论 |
| 命中目标 kernel，退出码非0 | 未完成/失败，结果不完整，参考[工具报错鉴别及报告生成](#7-工具报错鉴别及报告生成)给出分析结论 |
| 未证明命中目标kernel | 无效检测 |
| 目标已命中，但检测器未生效、记录丢失或收尾不完整 | 检测未完成，保留并单独分析已取得的 ERROR |

运行器逐项核对同名 kernel 的开始记录、当前检测器是否生效及每次收尾，另存 `*.console.log` 以核实记录丢失或检测中断。缺少可识别的覆盖证据时须回查实际运行日志。只有同次证据证明算子行为符合约束，且定位到工具产生错误告警的具体偏差时，才能判为工具误报。

日志为空且退出码非零时，标记为未完成或失败，错误条目数记为未知。设备不可用、CANN 环境异常或工具自身失败都可能导致空日志。报告保留实际退出码、原始日志路径和 stderr 等阻塞证据；排除故障后，用同一测试、输入和检测参数重新运行。

空日志只有在退出码为 0、用例命中目标 kernel 且相应检测器已覆盖并完成检查时，才能支持“在本次检测范围内未发现问题”。A2/A3 动态插桩的 kernel 记录可能被 `racecheck`、`synccheck` 过滤，实际覆盖按当前 SoC、CANN 和工具版本核对。 [插桩与覆盖](references/mssanitizer-alert-analysis-guide.md#插桩与覆盖)

#### 自定义退出码

先用当前 `mssanitizer --help` 确认支持 `--error-exitcode`。需要设置该选项时直接运行 mssanitizer，统一脚本入口按默认退出码规则汇总。工具按低 8 位解释配置值（`N & 255`），例如 `--error-exitcode=273` 的实际值为 `17`。

按以下顺序结合应用状态和结构化报告判断：

1. 参数或配置错误、启动失败、应用被信号终止或应用返回非零时，记录实际退出码，判定运行失败或检测未完成。应用非零退出的原值优先于自定义检测退出码，已检出的告警随原报告保留。
2. 应用正常返回 `0`、工具检出 `ERROR` 级异常且退出码等于有效自定义值时，记录为“发现问题”。通过报告确认检测范围和记录完整性。数值恰好相同或日志为空时，先核对应用退出与检测报告，证据不足时标记未完成或待确认。
3. 工具返回 `0` 时，继续核对命中、覆盖和结构化报告。`WARNING` 级告警不会触发自定义非零退出码，不纳入 ERROR 定位分析。

### 7. 工具报错鉴别及报告生成

定位复跑先用当前版本的 help 核对选项，再在 mssanitizer 命令中传入 `--log-level=error`。定位与报告只分析检测器的结构化 ERROR。旧日志混有 WARNING 或 INFO 时，只提取 ERROR 及其调用栈进入归因。应用退出、检测覆盖和必要的 debug 记录用于验证运行及解释 ERROR。

1. 按[相似报错归并](references/mssanitizer-alert-analysis-guide.md#1-现场记录与相似报错归并)整理原始 ERROR。先去重并聚类相似现象，再用源码、指令和复跑证据确认共同根因。不同输入、数据类型、tiling 或调用点触发同一根因时归为一个问题。同一报错文案或调用点包含不同根因时分组记录。每组保留代表告警和可回查全部原始记录的索引。缺少告警时从未完成的 launch、缺失的记录或预期应命中的检测事件开始。
2. 对照算子真实访存和同步语义，结合 mssanitizer、msopcom debug 和同次 CANN plog，沿注入、插桩、下发、设备回读、传输、解析和检测判定定位首次偏差。若读写确实重叠、实现缺少适用的显式同步，且适用的 CANN 文档未明确保证该组合的先后关系，则按实现缺少同步定责。冲突位于 CANN API 内部时，根因写在该 API 的实现处。隐式同步需要有明确适用的规范依据。怀疑工具误报时，指出实际访问或同步语义与工具记录的具体偏差。
3. **深度定位是完成前的强制步骤。** 逐组判断。只要用户要求深度定位、告警已复现但归因证据仍不足、怀疑工具偏差、检测与实际语义冲突或无法解释判定过程，立即执行[深度定位](references/mssanitizer-alert-analysis-guide.md#深度定位)。一旦触发，即使后来改变归因也必须保留本次深度定位证据。已有误报结论、历史复跑、预填消警、功能正确或报告格式通过都不能替代本次取证。
4. 在隔离工作区核对工具版本，修改工具源码补点，重编相关产物，验证目标进程实际加载，再以相同输入、tiling 和检测配置上板复跑。补点未命中目标告警对应的执行路径或关键事件时，按深度定位指南重新定位并补点，再重编和复跑。对比原始记录和判定，未闭环就继续取证。保留用户改动，不替换共享安装。耗时、编译复杂、用例多均不能作为停止理由。
5. 仅在根因闭环、用户明确限定范围或要求停止、实际尝试后仍有技术阻塞时停止。阻塞须记录命令、退出码、错误日志、恢复尝试和证据缺口，继续其他可执行组。受限或未闭环时只能交付阶段性结果，不得宣称完成深度定位。

**影响评估（算子问题必做）**。逐组明确回答「当前告警会不会改变有效输出，影响算子精度」。从告警涉及的字节、lane 或状态沿实际触发路径追踪，直到证明其在影响有效数据或控制流前被屏蔽、覆盖或截断，或指出其进入有效输出的具体路径。**真实的未初始化读取在数据未被有效消费时，对当前路径的有效输出无影响。** 只凭输出校验通过，无法证明无影响。写明适用的输入、tiling 或分支。 [影响评估判定与示例](references/mssanitizer-alert-analysis-guide.md#有效输出影响评估)

**生成定位报告（必做）**

摘要条数大于零时，在「代表告警」字段内用独立代码块粘贴一条完整多行 ERROR，保留该类型输出的地址、大小、block、serialNo 和调用栈。竞争告警保留冲突双方，同步告警保留同步操作与参与者。原始报告缺少符号时保留原文并说明原因。无 ERROR 的检测中断在第 2 节记录运行状态与缺失证据。

1. 阅读完整[报告模板](assets/mssanitizer-alert-result-analysis-report.md)。在本 skill 根目录执行以下命令，先将 `report` 设为未占用的报告路径。只在副本上填写，保留标题、表头、字段名称及顺序。将模板中的指南相对链接改为从报告可访问的路径。

   ```bash
   test ! -e "${report:?请设置新报告路径}" && cp -n assets/mssanitizer-alert-result-analysis-report.md "$report"
   ```

2. 第 1 节按「算子缺陷」「工具误报」「无法复现」列独立摘要表，省略空分组。每个归并后的问题一行，给出原始 ERROR 条数、归因、涉及的 API 或触发路径及共同根因。归因用「工具误报」「算子问题」或「无法复现」。已复现的告警继续取证，直至判定为算子问题或工具误报。「算子缺陷」表包含「影响评估」列，首句写明当前触发路径的影响结论，后接截断位置、实际后果或证据缺口。「工具误报」和「无法复现」表各使用四列。第 2 节填写运行异常、原始命令和证据。缺失材料填「未获取」并说明原因。无 ERROR 时记录预期检测事件和实际状态。仅发生中断或覆盖不足时，在第 2 节说明检测未完成，按阶段性结果交付。
3. 第 3 节沿用摘要的分组和顺序，每个问题使用相同编号和标题。摘要编号跳到对应分析，分析开头链接回对应摘要行。锚点与标题见模板。每个问题复制一个分析单元，只展开一个代表用例和一条完整多行告警，保留三个必填字段。不同 API 或分支归并后，用简表列出触发点、位置和关键参数、各自条数及证据链接。按[归因分类](references/mssanitizer-alert-analysis-guide.md#归因分类)只保留对应归因小节。无法复现时，在对应小节写明同条件复跑结果或阻止复现的具体条件，并引用原始记录。
4. 工具误报填完整核对节点表。算子问题写明各 API 的用途、实参和触发分支，以及它们如何进入共同违规位置。涉及 CANN 基础库时注明函数。在分析正文给出告警数据到截断点或有效输出的依据，并记录输出校验结果及范围。诊断补丁同时改变多个变量时，注明对照能证明的范围。
5. 将支撑归因和输出影响评估的关键记录及出处直接写入 Markdown，例如代表告警、补点前后的关键字段和输出对照。已执行深度定位时，在报告中摘录补点位置、构建及实际加载的证据和同条件复跑结果。中间材料预计清理时，将原始位置记为文本并保留必要摘录。交付前运行以下命令检查报告格式，非零退出时按提示修正并重验。

   ```bash
   python3 scripts/common/validate_analysis_report.py --report "$report"
   ```

6. 校验通过后回读报告全文，对照原始 ERROR 核实分组覆盖、证据链接和归因，并逐组核对算子问题的影响结论能否由实际数据流支持。深度定位逐项核对补点位置、重编产物、实际加载证据、同输入复跑日志及前后差异。用户范围限制或技术阻塞写入对应单元。修改后重新校验。脚本检查报告结构、分组、代表告警代码块、必填字段及链接。人工核实证据真实性、同次运行和根因推导。

## 单独解析已有日志

```bash
python3 scripts/common/parse_mssanitizer_log.py \
  <mssanitizer.log> --output <analysis_report.md>
```

## 输出位置

执行脚本默认在工程或测试脚本所在目录创建`mssanitizer_logs/`，保存原始日志、控制台日志和 Markdown 汇总报告。工具执行失败或指定了目标但覆盖不完整时脚本返回非零。未指定目标时，脚本退出码仅反映执行状态，需结合报告核实目标命中和实际覆盖。

## 权威资料

- [CANN官方mssanitizer使用指南](https://www.hiascend.com/document/detail/zh/canncommercial/850/devaids/devtoolquickstart/atlasopdev_16_0006.html)
- [mssanitizer 用户指南（工具退出码）](https://gitcode.com/Ascend/mssanitizer/blob/master/docs/zh/user_guide/mssanitizer_user_guide.md)
