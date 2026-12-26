# check_links_replaced.py（链接替换完整性检查）

检查指定目录下 `update_links.py` 应替换的 `master`/`latest` 链接是否已**完全替换**。
用于链接版本更新执行后的完备性自检 / 幂等验证，可直接作为 CI 门禁使用。

## 功能

- 递归扫描目标目录下全部 `.md` 文件（或检查单个 `.md` 文件），查找仍残留的
  `master`/`latest` 链接（即 `update_links.py` 会替换但尚未替换的链接）；
- CANN 版本分支**手动指定**（脚本入参），不依赖当前 git 分支，可在任意工作目录执行；
- 直接 `import` 同目录的 `update_links.py`，复用其替换规则表与分支映射，
  **检查口径与替换逻辑完全一致**（规则新增或调整时本脚本无需同步修改）；
- 只读检查，**不修改任何文件**。

检查范围 = `update_links.py` 的 7 类替换规则，命中以下规则形状的 `master`/`latest`
即视为未替换：

| 规则 | 匹配范围 | 应替换为（分支 `9.3.0-beta.1` 示例） |
| --- | --- | --- |
| cann | `gitcode.com/cann` 仓的 `/blob/master/`、`/tree/master/`（`cann-samples`、`pypto-gym` 仓除外） | `9.3.0-beta.1` |
| cann/pypto-gym | `cann/pypto-gym` 仓的 master 链接 | `9.2.0` |
| Ascend | `gitcode.com/Ascend` 仓的 master 链接（`Ascend/docs`、`Ascend/pytorch` 仓除外） | `26.2.0` |
| pytorch仓 | `Ascend/pytorch` 仓的 master 链接 | 在线查询（如 `v2.14.0-26.2.0`） |
| hiascendCANN | `CANNCommunityEdition` 的 `/latest/` | `930beta1` |
| hiascendPytorch | `Pytorch` 的 `/latest/` | `2620` |
| hiascendTF | `TensorFlowCommunity` 的 `/latest/` | `920` |

与 `update_links.py` 一致的边界行为：

- `master` 为完整分支段（后跟 `/`、`?`、`#`、`)`、空格等任意非分支字符或链接结尾），
  `master-backup`、`masterDocs` 等前缀分支不计；链接是否带 scheme 前缀均可检出；
- 分支不符合版本号规则（或中间位为 0 的 beta 分支探测上一个正式版本失败）时，
  无法映射的规则与 `update_links.py` 一样按"保持原样"处理，**不计为未替换**：逐条列入
  stdout 清单"保持原样、不计入检查的链接"部分（按规则分组、每组一行原因），并按规则
  以 `[NOTE]` 汇总处数（stderr）；中间位为 0 的 beta（如 `9.0.0-beta.1`、
  `10.0.0-beta.1`）**探测成功**时与 `update_links.py` 一致按探测到的上一个存在的正式
  版本分组（探测经 `git ls-remote --heads origin`，锚定 `-d` 目标所在 git 仓），
  相关链接正常计入检查；
- `pytorch仓` 规则懒加载：仅当扫描到该类链接时才在线查询映射分支（整个运行只查询
  一次）。查询失败属"**本次未能检查**"的运行级事件，**不属于"保持原样"类别**：仅以
  单条 `[NOTE]` 汇总具体原因与处数（stderr，原因含 Ascend/docs 仓未创建汇总 md、
  网络不可用、表格第三列无 pytorch 链接等），不逐条列、不计入检查结果，建议稍后
  重跑或人工确认；
- 分支为 `master`/`main`/`HEAD` 时拒绝执行。

不在检查范围：已被替换为其他版本号的链接（`update_links.py` 本就不处理非
master/latest 链接）、修改后链接的在线有效性（该检查由 `update_links.py`
修改完成时自动执行）。

## 用法

需与 `update_links.py` 位于同一目录（通过 import 复用其规则），从任意位置执行均可。

```bash
python3 check_links_replaced.py <分支> [-d <目录|文件>]
```

| 参数 | 是否可选 | 说明 |
| --- | --- | --- |
| `branch` | 必填（位置参数） | CANN 版本分支，如 `9.3.0-beta.1`，手动指定 |
| `-d, --dir` | 可选 | 目标目录（递归全部 `.md`）或单个 `.md` 文件，默认 `<仓库根>/docs/zh` |

## 输出

- **stdout**（结果输出）：
  - 首行输出 `true`（完全替换，退出码 0）或 `false`（存在残留，退出码 1）；
  - `false` 时随后输出未替换链接清单，按文件与行号排序，每条格式：
    `- <文件>:<行号> [<规则>] <匹配文本> (应替换为 <期望值>)`，文件路径相对 `-d`
    目标根显示（Windows 跨盘符等无法取相对路径时回退绝对路径）；
  - 存在映射失败的链接时，在其后输出"保持原样、不计入检查的链接"逐条清单：按规则
    分组（每组一行 `[<规则>] 原因: ...`），组内按文件与行号排序，每条格式
    `- <文件>:<行号> [<规则>] <匹配文本>`；**不影响 true/false 判定与退出码**，
    `true` 时同样输出。中间位为 0 的 beta 探测上一个正式版本失败时，分组原因与
    `[NOTE]` 会附上探测失败的具体原因（如"未找到早于当前分支的正式版本分支"、
    "无法获取远端分支列表"，与 `update_links.py` 的告警口径一致）。
- **stderr**（过程信息）：`[INFO]` 分支与扫描文件数；`[NOTE]` 未计入结果的汇总——
  分支映射失败（规则、原因与处数，含探测失败具体原因，逐条见 stdout"保持原样"
  清单）、pytorch 在线查询失败（具体原因与未能检查的处数），不影响判定结果。
- **退出码**：`0` 完全替换；`1` 存在未替换；`2` 参数/环境错误（目标不存在、目标不是
  `.md` 文件、分支为 `master`/`main`/`HEAD`）。
- **输出编码**：跟随运行环境的区域设置（中文 Windows 重定向/管道默认 GBK，Linux 通常
  UTF-8），清单行含中文。程序解析清单行时请设 `PYTHONIOENCODING=utf-8` 以获得确定的
  UTF-8 输出；仅依赖退出码与首行 `true`/`false`（纯 ASCII）则不受编码影响。

示例（存在残留；分支 `9.0.0-beta.1` 为中间位为 0 的 beta 且**探测上一个正式版本失败**，
部分规则附"保持原样"清单。探测成功时这些规则按探测到的正式版本分组，相关链接
计入未替换清单而非"保持原样"）：

```
$ python3 check_links_replaced.py 9.0.0-beta.1 -d docs/zh
false

未替换链接清单 (共 2 处):
- aclnn/Add.md:12 [cann] gitcode.com/cann/docs/blob/master (应替换为 9.0.0-beta.1)
- aclnn/Add.md:45 [hiascendCANN] www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/ (应替换为 900beta1)

---- 保持原样、不计入检查的链接 (共 2 处) ----
[Ascend] 原因: 分支 9.0.0-beta.1 无法映射 Ascend 分支
- ascendc/Softmax.md:7 [Ascend] gitcode.com/Ascend/adapter/blob/master
[hiascendPytorch] 原因: 分支 9.0.0-beta.1 无法映射 Ascend 分支
- model/infer.md:3 [hiascendPytorch] www.hiascend.com/document/detail/zh/Pytorch/latest/
$ echo $?
1
```

完全替换且无映射失败链接时仅输出一行 `true`（退出码 0）；存在"保持原样"链接时
首行仍为 `true`，其后附逐条清单。可直接以退出码作 CI 门禁判断。

## 门禁使用注意

- **404 回退残留会判为 `false`**：`update_links.py` 会把替换目标经在线校验为 404 的
  链接**有意回退为原 `master`/`latest` 链接**（不保留无效修改，见其修改清单"404 回退
  明细"部分），这类链接会被本脚本计为未替换残留。门禁拿到 `false` 时，应结合上轮
  `update_links.py` 清单的"404 回退明细"对账，区分"真未替换"与"有意回退保留"；
- **不排除报告目录**：本脚本扫描 `-d` 目标下全部 `.md`，不排除
  `reports/docs-branch-update/`（`update_links.py` 自身处理时会排除该目录下的历史
  报告）。若 `-d` 覆盖报告目录，历史报告清单中的 `master` 示例链接会计入残留——
  扫描整仓时请勿把报告目录纳入 `-d`，或在门禁判定时忽略该目录下的命中。
